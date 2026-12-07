"""Resource feasibility, client admission, and replay-aware FedAvg."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .environment import PublishedReplayEnvironment
from .federation import ClientTrainer, ClientUpdate, clone_state, train_client, weighted_average
from .model import create_model
from .reproducibility import keyed_seed


def model_payload_bytes(state: Mapping[str, torch.Tensor]) -> int:
    """Tensor bytes in a full state dict, excluding serialization overhead."""
    return sum(value.numel() * value.element_size() for value in state.values())


def admission_constraint_reasons(
    *,
    admitted_count: int,
    reserved_upload_seconds: float,
    candidate_upload_seconds: float,
    count_limit: int,
    upload_window_seconds: float,
) -> tuple[str, ...]:
    """Return the public count/upload reasons that reject one candidate."""
    reasons: list[str] = []
    if admitted_count >= count_limit:
        reasons.append("client_count")
    if reserved_upload_seconds + candidate_upload_seconds > upload_window_seconds + 1e-12:
        reasons.append("upload_capacity")
    return tuple(reasons)


def round_timing_fits(
    compute_seconds: float, upload_seconds: float, round_period_seconds: float
) -> bool:
    """Apply the production synchronous-boundary comparison to one reservation."""
    return compute_seconds + upload_seconds <= round_period_seconds + 1e-12


@dataclass(frozen=True)
class AdmissionResult:
    scan_order: tuple[str, ...]
    admitted: tuple[str, ...]
    rejected: tuple[str, ...]
    reserved_upload_seconds: float
    rejection_reasons: dict[str, tuple[str, ...]]


class RandomOrderFeasibleAdmission:
    """Shuffle eligible clients, then greedily reserve count and upload capacity."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def admit(
        self,
        eligible_clients: Sequence[str],
        upload_seconds: Mapping[str, float],
        *,
        count_limit: int,
        upload_window_seconds: float,
    ) -> AdmissionResult:
        if count_limit <= 0 or upload_window_seconds < 0:
            raise ValueError("Admission limits are invalid")
        if any(client not in upload_seconds or upload_seconds[client] < 0 for client in eligible_clients):
            raise ValueError("Every eligible client needs a nonnegative reservation")
        positions = self._rng.permutation(len(eligible_clients))
        order = [eligible_clients[int(position)] for position in positions]
        admitted: list[str] = []
        rejected: list[str] = []
        rejection_reasons: dict[str, tuple[str, ...]] = {}
        reserved = 0.0
        for client_id in order:
            duration = upload_seconds[client_id]
            reasons = admission_constraint_reasons(
                admitted_count=len(admitted),
                reserved_upload_seconds=reserved,
                candidate_upload_seconds=duration,
                count_limit=count_limit,
                upload_window_seconds=upload_window_seconds,
            )
            if not reasons:
                admitted.append(client_id)
                reserved += duration
            else:
                rejected.append(client_id)
                rejection_reasons[client_id] = reasons
        return AdmissionResult(
            tuple(order), tuple(admitted), tuple(rejected), reserved, rejection_reasons
        )


@dataclass(frozen=True)
class SynchronousRoundTiming:
    max_compute_seconds: float
    reserved_upload_seconds: float
    reserved_completion_seconds: float
    scheduled_idle_seconds: float


def synchronous_round_timing(
    admitted_clients: Sequence[str],
    compute_seconds: Mapping[str, float],
    upload_seconds: Mapping[str, float],
    *,
    round_period_seconds: float,
) -> SynchronousRoundTiming:
    """Validate the admitted plan against the next fixed round opportunity."""
    if round_period_seconds <= 0:
        raise ValueError("round_period_seconds must be positive")
    if any(client not in compute_seconds or client not in upload_seconds for client in admitted_clients):
        raise ValueError("Every admitted client needs compute and upload durations")
    if any(
        compute_seconds[client] < 0 or upload_seconds[client] < 0
        for client in admitted_clients
    ):
        raise ValueError("Reserved durations must be nonnegative")
    max_compute = max((compute_seconds[client] for client in admitted_clients), default=0.0)
    reserved_upload = sum(upload_seconds[client] for client in admitted_clients)
    completion = max_compute + reserved_upload
    if not round_timing_fits(max_compute, reserved_upload, round_period_seconds):
        raise ValueError(
            "Admitted execution overruns next round start: "
            f"compute={max_compute}, upload={reserved_upload}, period={round_period_seconds}"
        )
    return SynchronousRoundTiming(
        max_compute_seconds=max_compute,
        reserved_upload_seconds=reserved_upload,
        reserved_completion_seconds=completion,
        scheduled_idle_seconds=max(0.0, round_period_seconds - completion),
    )


def validate_round_capacity(
    compute_seconds: Mapping[str, float],
    *,
    upload_window_seconds: float,
    round_period_seconds: float,
) -> SynchronousRoundTiming:
    """Conservatively validate all preselection-feasible admitted sets."""
    if upload_window_seconds < 0:
        raise ValueError("upload_window_seconds must be nonnegative")
    max_compute = max(compute_seconds.values(), default=0.0)
    return synchronous_round_timing(
        ("worst-case",),
        {"worst-case": max_compute},
        {"worst-case": upload_window_seconds},
        round_period_seconds=round_period_seconds,
    )


@dataclass(frozen=True)
class EnvironmentRoundPlan:
    eligible_client_ids: tuple[str, ...]
    admission: AdmissionResult
    client_records: dict[str, dict[str, Any]]
    payload_bytes: int
    upload_phase_start_seconds: float
    timing: SynchronousRoundTiming


@dataclass(frozen=True)
class ClientPublicObservation:
    current_status: str
    eligible: bool
    individually_feasible: bool
    individual_infeasibility_reasons: tuple[str, ...]
    training_examples: int
    predicted_compute_seconds: float
    reserved_upload_seconds: float


@dataclass(frozen=True)
class PublicRoundObservations:
    """Read-only public state available before admission."""

    client_ids: tuple[str, ...]
    clients: Mapping[str, ClientPublicObservation]


@dataclass(frozen=True)
class GroupFeasibility:
    feasible: bool
    reasons: tuple[str, ...]
    max_compute_seconds: float
    reserved_upload_seconds: float
    reserved_completion_seconds: float


def evaluate_group_feasibility(
    group: Sequence[str],
    observations: PublicRoundObservations,
    *,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
) -> GroupFeasibility:
    """Evaluate one canonical group with the production reservation rules."""
    members = tuple(group)
    if len(set(members)) != len(members):
        raise ValueError("Group client IDs must be unique")
    if any(client_id not in observations.clients for client_id in members):
        raise ValueError("Group contains a client outside the configured population")
    reasons: list[str] = []
    if any(not observations.clients[client_id].eligible for client_id in members):
        reasons.append("current_eligibility")
    if len(members) > clients_per_round:
        reasons.append("client_count")
    max_compute = max(
        (observations.clients[client_id].predicted_compute_seconds for client_id in members),
        default=0.0,
    )
    reserved_upload = sum(
        observations.clients[client_id].reserved_upload_seconds for client_id in members
    )
    if reserved_upload > upload_window_seconds + 1e-12:
        reasons.append("upload_capacity")
    completion = max_compute + reserved_upload
    if not round_timing_fits(max_compute, reserved_upload, round_period_seconds):
        reasons.append("round_timing")
    return GroupFeasibility(
        feasible=not reasons,
        reasons=tuple(reasons),
        max_compute_seconds=max_compute,
        reserved_upload_seconds=reserved_upload,
        reserved_completion_seconds=completion,
    )


def iter_feasible_groups(
    candidates: Sequence[str],
    observations: PublicRoundObservations,
    *,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
) -> Iterator[tuple[tuple[str, ...], GroupFeasibility]]:
    """Yield feasible subsets by size and then in candidate order."""
    for size in range(min(len(candidates), clients_per_round) + 1):
        for group in combinations(candidates, size):
            feasibility = evaluate_group_feasibility(
                group,
                observations,
                clients_per_round=clients_per_round,
                upload_window_seconds=upload_window_seconds,
                round_period_seconds=round_period_seconds,
            )
            if feasibility.feasible:
                yield group, feasibility


def individual_feasibility(
    *,
    eligible: bool,
    compute_seconds: float,
    upload_seconds: float,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
) -> tuple[bool, tuple[str, ...]]:
    """Check whether one currently eligible client could be admitted alone."""
    if not eligible:
        return False, ()
    reasons = list(admission_constraint_reasons(
        admitted_count=0,
        reserved_upload_seconds=0.0,
        candidate_upload_seconds=upload_seconds,
        count_limit=clients_per_round,
        upload_window_seconds=upload_window_seconds,
    ))
    if not round_timing_fits(compute_seconds, upload_seconds, round_period_seconds):
        reasons.append("round_timing")
    return not reasons, tuple(reasons)


def plan_environment_round(
    *,
    client_ids: Sequence[str],
    train_example_counts: Mapping[str, int],
    environment: PublishedReplayEnvironment,
    admission: RandomOrderFeasibleAdmission,
    simulated_round_start_seconds: float,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
    payload_bytes: int,
    batch_size: int,
    local_epochs: int,
    reference_batch_seconds: float,
    pre_admission_callback: Callable[[PublicRoundObservations], None] | None = None,
    group_selection_callback: (
        Callable[[PublicRoundObservations], Sequence[str]] | None
    ) = None,
) -> EnvironmentRoundPlan:
    """Build the shared pre-training environment/admission plan."""
    records: dict[str, dict[str, Any]] = {}
    eligible: list[str] = []
    compute_seconds: dict[str, float] = {}
    upload_seconds: dict[str, float] = {}
    public_clients: dict[str, ClientPublicObservation] = {}
    for client_id in client_ids:
        current = environment.current_status(client_id, simulated_round_start_seconds)
        computation = environment.computation_seconds(
            client_id,
            train_examples=train_example_counts[client_id],
            batch_size=batch_size,
            local_epochs=local_epochs,
            reference_batch_seconds=reference_batch_seconds,
        )
        upload = environment.upload_seconds(client_id, payload_bytes)
        compute_seconds[client_id] = computation
        upload_seconds[client_id] = upload
        is_eligible = current == "eligible"
        is_feasible, infeasibility_reasons = individual_feasibility(
            eligible=is_eligible,
            compute_seconds=computation,
            upload_seconds=upload,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        public_clients[client_id] = ClientPublicObservation(
            current_status=current,
            eligible=is_eligible,
            individually_feasible=is_feasible,
            individual_infeasibility_reasons=infeasibility_reasons,
            training_examples=train_example_counts[client_id],
            predicted_compute_seconds=computation,
            reserved_upload_seconds=upload,
        )
        records[client_id] = {
            "status": current if current != "eligible" else None,
            "failure_reason": current if current != "eligible" else None,
            "training_examples": train_example_counts[client_id],
            "predicted_compute_seconds": computation,
            "reserved_upload_seconds": upload,
            "upload_start_seconds": None,
            "upload_end_seconds": None,
            "mean_training_loss": None,
        }
        if is_eligible:
            eligible.append(client_id)

    public_observations = PublicRoundObservations(
        client_ids=tuple(client_ids),
        clients=MappingProxyType(dict(public_clients)),
    )
    if pre_admission_callback is not None and group_selection_callback is not None:
        raise ValueError("Use either random-admission observation or planned group selection")
    if pre_admission_callback is not None:
        pre_admission_callback(public_observations)
    if group_selection_callback is None:
        admission_result = admission.admit(
            eligible,
            upload_seconds,
            count_limit=clients_per_round,
            upload_window_seconds=upload_window_seconds,
        )
        for client_id in admission_result.rejected:
            reasons = admission_result.rejection_reasons[client_id]
            records[client_id]["status"] = "capacity_rejected"
            records[client_id]["failure_reason"] = "+".join(reasons)
    else:
        selected = tuple(group_selection_callback(public_observations))
        if selected != tuple(sorted(selected)):
            raise ValueError("Planned group must use canonical sorted upload order")
        feasibility = evaluate_group_feasibility(
            selected,
            public_observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not feasibility.feasible:
            raise ValueError(
                "Planned group is infeasible at execution: " + "+".join(feasibility.reasons)
            )
        rejected = tuple(client_id for client_id in eligible if client_id not in selected)
        rejection_reasons = {
            client_id: ("planner_not_selected",) for client_id in rejected
        }
        admission_result = AdmissionResult(
            scan_order=selected,
            admitted=selected,
            rejected=rejected,
            reserved_upload_seconds=feasibility.reserved_upload_seconds,
            rejection_reasons=rejection_reasons,
        )
        for client_id in rejected:
            records[client_id]["status"] = "planner_not_selected"
            records[client_id]["failure_reason"] = "planner_not_selected"

    timing = synchronous_round_timing(
        admission_result.admitted,
        compute_seconds,
        upload_seconds,
        round_period_seconds=round_period_seconds,
    )
    if abs(timing.reserved_upload_seconds - admission_result.reserved_upload_seconds) > 1e-9:
        raise RuntimeError("Admission and timing upload reservations disagree")
    upload_phase_start = simulated_round_start_seconds + timing.max_compute_seconds
    cursor = upload_phase_start
    for client_id in admission_result.admitted:
        end = cursor + upload_seconds[client_id]
        records[client_id]["upload_start_seconds"] = cursor
        records[client_id]["upload_end_seconds"] = end
        cursor = end
    return EnvironmentRoundPlan(
        eligible_client_ids=tuple(eligible),
        admission=admission_result,
        client_records=records,
        payload_bytes=payload_bytes,
        upload_phase_start_seconds=upload_phase_start,
        timing=timing,
    )


@dataclass(frozen=True)
class RoundResult:
    accepted_updates: tuple[ClientUpdate, ...]
    eligible_client_ids: tuple[str, ...]
    admission: AdmissionResult
    client_records: dict[str, dict[str, Any]]
    payload_bytes: int
    upload_phase_start_seconds: float
    timing: SynchronousRoundTiming
    client_execution_host_seconds: float


class EnvironmentFedAvgCoordinator:
    def __init__(
        self,
        *,
        client_ids: Sequence[str],
        train_datasets: Mapping[str, Dataset],
        environment: PublishedReplayEnvironment,
        admission: RandomOrderFeasibleAdmission,
        device: torch.device,
        learning_rate: float,
        batch_size: int,
        local_epochs: int,
        run_seed: int,
        reference_batch_seconds: float,
        dataloader_num_workers: int = 0,
        client_trainer: ClientTrainer | None = None,
        model_factory: Callable[[], torch.nn.Module] = create_model,
    ) -> None:
        if set(client_ids) != set(environment.clients):
            raise ValueError("Environment mapping must exactly cover configured clients")
        self.client_ids = list(client_ids)
        self.train_datasets = train_datasets
        self.environment = environment
        self.admission = admission
        self.device = device
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.run_seed = run_seed
        self.reference_batch_seconds = reference_batch_seconds
        self.dataloader_num_workers = dataloader_num_workers
        self.client_trainer = (
            client_trainer if client_trainer is not None else partial(train_client, model_factory=model_factory)
        )
        self.model = model_factory().to(device)

    def run_round(
        self,
        round_index: int,
        *,
        simulated_round_start_seconds: float,
        clients_per_round: int,
        upload_window_seconds: float,
        round_period_seconds: float,
        pre_admission_callback: Callable[[PublicRoundObservations], None] | None = None,
        group_selection_callback: (
            Callable[[PublicRoundObservations], Sequence[str]] | None
        ) = None,
        completion_check: Callable[[str, int], bool] | None = None,
    ) -> RoundResult:
        round_start_state = clone_state(self.model.state_dict())
        payload_bytes = model_payload_bytes(round_start_state)
        plan = plan_environment_round(
            client_ids=self.client_ids,
            train_example_counts={
                client_id: len(self.train_datasets[client_id]) for client_id in self.client_ids
            },
            environment=self.environment,
            admission=self.admission,
            simulated_round_start_seconds=simulated_round_start_seconds,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
            payload_bytes=payload_bytes,
            batch_size=self.batch_size,
            local_epochs=self.local_epochs,
            reference_batch_seconds=self.reference_batch_seconds,
            pre_admission_callback=pre_admission_callback,
            group_selection_callback=group_selection_callback,
        )
        records = plan.client_records

        accepted: list[ClientUpdate] = []
        client_execution_started = time.perf_counter()
        for client_id in plan.admission.admitted:
            try:
                update = self.client_trainer(
                    client_id,
                    self.train_datasets[client_id],
                    clone_state(round_start_state),
                    device=self.device,
                    learning_rate=self.learning_rate,
                    batch_size=self.batch_size,
                    local_epochs=self.local_epochs,
                    shuffle_seed=keyed_seed("local-shuffle", self.run_seed, round_index, client_id),
                    dataloader_num_workers=self.dataloader_num_workers,
                )
            except Exception as error:  # a client failure is data, not a run-level invariant failure
                records[client_id]["status"] = "training_failed"
                records[client_id]["failure_reason"] = f"{type(error).__name__}: {error}"
                continue
            records[client_id]["mean_training_loss"] = update.mean_training_loss
            upload_end = records[client_id]["upload_end_seconds"]
            if not self.environment.interval_available(
                client_id, simulated_round_start_seconds, upload_end
            ):
                records[client_id]["status"] = "availability_failed"
                records[client_id]["failure_reason"] = "not continuously ready through reserved upload"
                continue
            if completion_check is not None and not completion_check(client_id, round_index):
                records[client_id]["status"] = "controlled_completion_failed"
                records[client_id]["failure_reason"] = "synthetic completion stress"
                continue
            records[client_id]["status"] = "success"
            records[client_id]["failure_reason"] = None
            accepted.append(update)
        client_execution_host_seconds = time.perf_counter() - client_execution_started

        if accepted:
            self.model.load_state_dict(weighted_average(accepted), strict=True)
        if any(record["status"] is None for record in records.values()):
            raise RuntimeError("Every client must have exactly one terminal status")
        return RoundResult(
            accepted_updates=tuple(accepted),
            eligible_client_ids=plan.eligible_client_ids,
            admission=plan.admission,
            client_records=records,
            payload_bytes=payload_bytes,
            upload_phase_start_seconds=plan.upload_phase_start_seconds,
            timing=plan.timing,
            client_execution_host_seconds=client_execution_host_seconds,
        )
