"""Revision Phase 2B deadline, metadata, and dispatch primitives."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

from .reproducibility import keyed_seed

TOLERANCE = 1e-12


@dataclass(frozen=True)
class DeadlineConfig:
    opportunity_period_seconds: float
    service_deadline_seconds: float
    upload_window_seconds: float
    scheduler_reserve_seconds: float
    client_count_limit: int
    report_header_bytes: int = 0

    def validate(self) -> None:
        values = (
            self.opportunity_period_seconds,
            self.service_deadline_seconds,
            self.upload_window_seconds,
            self.scheduler_reserve_seconds,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("deadline configuration values must be finite seconds")
        if not 0 < self.service_deadline_seconds <= self.opportunity_period_seconds:
            raise ValueError("require 0 < D <= H")
        if self.upload_window_seconds < 0 or self.scheduler_reserve_seconds < 0:
            raise ValueError("upload and scheduler reservations must be nonnegative")
        if self.client_count_limit <= 0:
            raise ValueError("client_count_limit must be positive")
        if not isinstance(self.report_header_bytes, int) or self.report_header_bytes < 0:
            raise ValueError("report_header_bytes must be a nonnegative integer")

    @property
    def metadata_cutoff_seconds(self) -> float:
        return self.service_deadline_seconds - self.scheduler_reserve_seconds


@dataclass(frozen=True)
class ResourceReservation:
    client_id: str
    candidate: bool
    compute_seconds: float
    upload_seconds: float

    def validate(self) -> None:
        if not self.client_id:
            raise ValueError("client_id must be nonempty")
        if not all(math.isfinite(value) and value >= 0 for value in (self.compute_seconds, self.upload_seconds)):
            raise ValueError("resource reservations must be finite and nonnegative")


@dataclass(frozen=True)
class PostDispatchTiming:
    seed: int
    compute_factor: tuple[float, float] = (1.0, 1.0)
    upload_factor: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        for lower, upper in (self.compute_factor, self.upload_factor):
            if not 0 < lower <= upper or not math.isfinite(upper):
                raise ValueError("post-dispatch factors must be positive, ordered and finite")

    def realize(self, group, reservations, round_id):
        realized = {}
        factors = {}
        for client in group:
            resource = reservations[client]
            compute = random.Random(keyed_seed("deadline-pressure-compute", self.seed, round_id, client))
            upload = random.Random(keyed_seed("deadline-pressure-upload", self.seed, round_id, client))
            compute_factor = compute.uniform(*self.compute_factor)
            upload_factor = upload.uniform(*self.upload_factor)
            factors[client] = {"compute": compute_factor, "upload": upload_factor}
            realized[client] = replace(resource, compute_seconds=resource.compute_seconds * compute_factor,
                                       upload_seconds=resource.upload_seconds * upload_factor)
        return realized, factors


@dataclass(frozen=True)
class DeadlineFeasibility:
    feasible: bool
    reasons: tuple[str, ...]
    max_compute_seconds: float
    serial_upload_seconds: float
    service_seconds: float
    completion_from_round_start_seconds: float


def evaluate_deadline_group(
    group: Sequence[str],
    reservations: Mapping[str, ResourceReservation],
    config: DeadlineConfig,
    *,
    metadata_seconds: float,
    scheduler_seconds: float | None = None,
) -> DeadlineFeasibility:
    config.validate()
    metadata_seconds = float(metadata_seconds)
    scheduler = config.scheduler_reserve_seconds if scheduler_seconds is None else float(scheduler_seconds)
    if not math.isfinite(metadata_seconds) or metadata_seconds < 0 or not math.isfinite(scheduler) or scheduler < 0:
        raise ValueError("metadata and scheduler durations must be finite and nonnegative")
    members = tuple(group)
    if len(members) != len(set(members)):
        raise ValueError("group members must be unique")
    if any(client not in reservations for client in members):
        raise ValueError("group contains an unknown client")
    for reservation in reservations.values():
        reservation.validate()
    reasons: list[str] = []
    if any(not reservations[client].candidate for client in members):
        reasons.append("candidate_membership")
    if len(members) > config.client_count_limit:
        reasons.append("client_count")
    maximum_compute = max((reservations[client].compute_seconds for client in members), default=0.0)
    serial_upload = sum(reservations[client].upload_seconds for client in members)
    if serial_upload > config.upload_window_seconds + TOLERANCE:
        reasons.append("upload_window")
    service = maximum_compute + serial_upload
    completion = metadata_seconds + scheduler + service
    if completion > config.service_deadline_seconds + TOLERANCE:
        reasons.append("service_deadline")
    return DeadlineFeasibility(not reasons, tuple(reasons), maximum_compute, serial_upload, service, completion)


def opportunity_timing(group, reservations, config, metadata_seconds, scheduler_seconds):
    feasibility = evaluate_deadline_group(group, reservations, config, metadata_seconds=metadata_seconds,
                                          scheduler_seconds=scheduler_seconds)
    dispatch = metadata_seconds + scheduler_seconds
    end = feasibility.completion_from_round_start_seconds
    return {
        "group": list(group), "metadata_end_seconds": metadata_seconds, "dispatch_seconds": dispatch,
        "parallel_compute_end_seconds": dispatch + feasibility.max_compute_seconds if group else None,
        "serial_upload_end_seconds": end if group else None,
        "serial_upload_seconds": feasibility.serial_upload_seconds,
        "deadline_slack_seconds": config.service_deadline_seconds - end if group else None,
        "feasible": feasibility.feasible, "reasons": list(feasibility.reasons),
    }


def report_upload_seconds(payload_bytes: int, rate_kib_per_second: float) -> float:
    """FLHetBench convention: bytes/1024 gives KiB, divided by KiB/s."""
    if not isinstance(payload_bytes, int) or payload_bytes <= 0:
        raise ValueError("payload_bytes must be a positive integer")
    if not math.isfinite(rate_kib_per_second) or rate_kib_per_second <= 0:
        raise ValueError("upload rate must be positive finite KiB/s")
    return (payload_bytes / 1024.0) / rate_kib_per_second


@dataclass(frozen=True)
class ProbeCalibration:
    client_id: str
    warmup_count: int
    raw_timing_seconds: tuple[float, ...]
    median_host_seconds: float
    model_state_sha256: str
    representation_dimension: int
    tensor_payload_bytes: int
    semantics: str = "reference-host median mapped by dimensionless relative-computation multiplier; not phone time"


def calibrate_probe(
    client_id: str,
    collect: Callable[[], tuple[float, str, int, int]],
    *,
    warmups: int = 2,
    repetitions: int = 5,
) -> ProbeCalibration:
    if warmups < 0 or repetitions <= 0:
        raise ValueError("invalid calibration repetition counts")
    for _ in range(warmups):
        collect()
    timings: list[float] = []
    identity: tuple[str, int, int] | None = None
    for _ in range(repetitions):
        elapsed, model_hash, dimension, payload = collect()
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("calibration timing must be finite and nonnegative")
        current = (model_hash, dimension, payload)
        if identity is not None and current != identity:
            raise RuntimeError("calibration probe identity changed between repetitions")
        identity = current
        timings.append(elapsed)
    assert identity is not None
    ordered = sorted(timings)
    return ProbeCalibration(client_id, warmups, tuple(timings), ordered[len(ordered) // 2], identity[0], identity[1], identity[2])


@dataclass(frozen=True)
class MetadataClientResult:
    client_id: str
    round_start_status: str
    compute_seconds: float
    report_upload_seconds: float
    unconstrained_receipt_seconds: float | None
    receipt_status: str
    decision_status: str
    dispatch_status: str
    attempted: bool
    valid_current_report: bool


@dataclass(frozen=True)
class MetadataResult:
    client_results: Mapping[str, MetadataClientResult]
    attempted_client_ids: tuple[str, ...]
    valid_report_client_ids: tuple[str, ...]
    upload_order: tuple[str, ...]
    parallel_compute_seconds: float
    serial_upload_seconds: float
    reserved_phase_seconds: float
    cutoff_seconds: float
    attempted_count: int
    valid_report_count: int


def evaluate_metadata_phase(
    *,
    client_ids: Sequence[str],
    round_start_status: Mapping[str, str],
    compute_seconds: Mapping[str, float],
    upload_seconds: Mapping[str, float],
    cutoff_seconds: float,
    scheduler_reserve_seconds: float,
    current_status_at: Callable[[str, float], str],
    interval_available: Callable[[str, float, float], bool],
) -> MetadataResult:
    if len(set(client_ids)) != len(client_ids):
        raise ValueError("metadata client IDs must be unique")
    if not math.isfinite(cutoff_seconds) or cutoff_seconds < 0:
        raise ValueError("metadata cutoff must be finite and nonnegative")
    if not math.isfinite(scheduler_reserve_seconds) or scheduler_reserve_seconds < 0:
        raise ValueError("scheduler reserve must be finite and nonnegative")
    if any(client not in round_start_status or client not in compute_seconds or client not in upload_seconds for client in client_ids):
        raise ValueError("metadata mappings must cover the population")
    attempted = tuple(sorted(client for client in client_ids if round_start_status[client] == "eligible"))
    for client in attempted:
        if not all(math.isfinite(value) and value >= 0 for value in (compute_seconds[client], upload_seconds[client])):
            raise ValueError("metadata durations must be finite and nonnegative")
    parallel_compute = max((compute_seconds[client] for client in attempted), default=0.0)
    upload_cursor = parallel_compute
    receipts: dict[str, float] = {}
    for client in attempted:
        upload_cursor += upload_seconds[client]
        receipts[client] = upload_cursor
    decision_time = min(upload_cursor, cutoff_seconds)
    dispatch_time = decision_time + scheduler_reserve_seconds
    results: dict[str, MetadataClientResult] = {}
    valid: list[str] = []
    for client in client_ids:
        started = client in attempted
        receipt = receipts.get(client)
        if not started:
            receipt_status = "not_attempted_round_start_unavailable"
        elif receipt is not None and receipt > cutoff_seconds + TOLERANCE:
            receipt_status = "metadata_cutoff_missed"
        elif not interval_available(client, 0.0, float(receipt)):
            receipt_status = "metadata_availability_failed"
        else:
            receipt_status = "valid_report_received"
        decision_status = current_status_at(client, decision_time)
        dispatch_status = current_status_at(client, dispatch_time)
        is_valid = receipt_status == "valid_report_received" and decision_status == "eligible"
        if is_valid:
            valid.append(client)
        results[client] = MetadataClientResult(
            client, round_start_status[client], float(compute_seconds[client]), float(upload_seconds[client]),
            receipt, receipt_status, decision_status, dispatch_status, started, is_valid,
        )
    return MetadataResult(
        results, attempted, tuple(valid), attempted, parallel_compute,
        sum(upload_seconds[client] for client in attempted), upload_cursor,
        cutoff_seconds, len(attempted), len(valid),
    )


@dataclass(frozen=True)
class DispatchDecision:
    selected_group: tuple[str, ...]
    preferred_group: tuple[str, ...]
    used_fallback: bool
    scheduler_reserve_exceeded: bool
    metadata_scheduler_overrun: bool
    preferred_infeasible_at_dispatch: bool
    empty_after_overrun: bool
    feasibility: DeadlineFeasibility
    scheduler_seconds: float


def dispatch_with_fallback(
    *,
    preferred_group: Sequence[str],
    evaluated_incumbents_best_first: Sequence[Sequence[str]],
    reservations: Mapping[str, ResourceReservation],
    config: DeadlineConfig,
    metadata_seconds: float,
    measured_scheduler_seconds: float,
) -> DispatchDecision:
    if not math.isfinite(measured_scheduler_seconds) or measured_scheduler_seconds < 0:
        raise ValueError("measured scheduler duration must be finite and nonnegative")
    preferred = tuple(preferred_group)
    preferred_fit = evaluate_deadline_group(preferred, reservations, config, metadata_seconds=metadata_seconds,
                                            scheduler_seconds=measured_scheduler_seconds)
    selected = preferred
    fit = preferred_fit
    used_fallback = False
    if not preferred_fit.feasible:
        selected = ()
        fit = evaluate_deadline_group((), reservations, config, metadata_seconds=metadata_seconds,
                                      scheduler_seconds=measured_scheduler_seconds)
        used_fallback = True
        seen: set[tuple[str, ...]] = set()
        for raw in evaluated_incumbents_best_first:
            candidate = tuple(raw)
            if candidate in seen:
                continue
            seen.add(candidate)
            candidate_fit = evaluate_deadline_group(candidate, reservations, config,
                                                     metadata_seconds=metadata_seconds,
                                                     scheduler_seconds=measured_scheduler_seconds)
            if candidate_fit.feasible:
                selected, fit = candidate, candidate_fit
                break
    reserve_exceeded = measured_scheduler_seconds > config.scheduler_reserve_seconds + TOLERANCE
    overrun = metadata_seconds + measured_scheduler_seconds > config.service_deadline_seconds + TOLERANCE
    return DispatchDecision(selected, preferred, used_fallback, reserve_exceeded, overrun,
                            not preferred_fit.feasible, selected == () and (reserve_exceeded or overrun),
                            fit, measured_scheduler_seconds)


@dataclass(frozen=True)
class UpdateOutcome:
    client_id: str
    status: str
    unconstrained_completion_seconds: float
    cutoff_enforced_completion_seconds: float | None
    invited: bool
    accepted: bool
    deadline_miss: bool
    dropout: bool
    availability_failed: bool
    late_return: bool


def evaluate_update_outcomes(
    *, group: Sequence[str], reservations: Mapping[str, ResourceReservation], metadata_seconds: float,
    scheduler_seconds: float, deadline_seconds: float, dropped: Mapping[str, bool],
    interval_available: Callable[[str, float, float], bool],
) -> tuple[UpdateOutcome, ...]:
    members = tuple(group)
    max_compute = max((reservations[client].compute_seconds for client in members), default=0.0)
    cursor = metadata_seconds + scheduler_seconds + max_compute
    outcomes: list[UpdateOutcome] = []
    for client in members:
        cursor += reservations[client].upload_seconds
        deadline_miss = cursor > deadline_seconds + TOLERANCE
        unavailable = not interval_available(client, metadata_seconds + scheduler_seconds, cursor)
        is_dropped = bool(dropped.get(client, False))
        if is_dropped:
            status = "dropout"
        elif unavailable:
            status = "availability_failed"
        elif deadline_miss:
            status = "late_return"
        else:
            status = "success"
        outcomes.append(UpdateOutcome(client, status, cursor, cursor if status == "success" else None,
                                      True, status == "success", deadline_miss, is_dropped, unavailable,
                                      status == "late_return"))
    return tuple(outcomes)


@dataclass(frozen=True)
class DeadlineMetrics:
    planned_infeasible_dispatches: int
    scheduler_reserve_exceeded: int
    metadata_scheduler_overruns: int
    nonempty_attempted_round_overruns: int
    attempted_nonempty_rounds: int
    invited_deadline_misses: int
    invited_updates: int
    deadline_miss_rate: float | None
    nonempty_round_overrun_rate: float | None
    dropout_count: int
    availability_failure_count: int
    late_return_count: int


def summarize_deadline_metrics(
    *, planned_preferred_feasible: bool, dispatch: DispatchDecision,
    outcomes: Sequence[UpdateOutcome], deadline_seconds: float,
) -> DeadlineMetrics:
    if not math.isfinite(deadline_seconds) or deadline_seconds <= 0:
        raise ValueError("deadline_seconds must be positive and finite")
    invited = len(outcomes)
    misses = sum(outcome.deadline_miss for outcome in outcomes)
    attempted_rounds = int(bool(dispatch.selected_group))
    round_overrun = int(
        bool(dispatch.selected_group)
        and bool(outcomes)
        and max(outcome.unconstrained_completion_seconds for outcome in outcomes)
        > deadline_seconds + TOLERANCE
    )
    return DeadlineMetrics(
        int(not planned_preferred_feasible), int(dispatch.scheduler_reserve_exceeded),
        int(dispatch.metadata_scheduler_overrun), round_overrun, attempted_rounds,
        misses, invited, misses / invited if invited else None,
        round_overrun / attempted_rounds if attempted_rounds else None,
        sum(outcome.dropout for outcome in outcomes),
        sum(outcome.availability_failed for outcome in outcomes),
        sum(outcome.late_return for outcome in outcomes),
    )
