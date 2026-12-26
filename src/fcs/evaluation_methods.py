"""One frozen, paired, nine-method Revision Phase 3B development pilot."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import resource
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import load_prepared_femnist
from .environment import PublishedReplayEnvironment
from .federation import clone_state, evaluate_clients, train_client, weighted_average
from .gradient_coverage import build_similarity, collect_gradient_probe, model_state_sha256
from .model import create_model
from .reproducibility import keyed_seed, seed_global, sha256_file, write_json
from .target_accounting import RevisionAccountingLedger
from .baselines import BaselineClient, PolicyFeedback, adapt_native_proposal, create_baseline_policy
from .extended_baselines import EXTENDED_POLICIES
from .evaluation_config import (
    config_sha256, load_phase3b_config, software_versions, source_identity,
)
from .partitioning import load_revision_partition
from .deadlines import (
    DeadlineConfig, PostDispatchTiming, ResourceReservation, calibrate_probe, evaluate_deadline_group,
    evaluate_metadata_phase, evaluate_update_outcomes, opportunity_timing, report_upload_seconds,
)
from .direct_ga import RevisionGAConfig
from .dropout import ControlledTierDropout
from .training_runtime import (
    _current_loss, _model_change, _partition_dataset, _readiness,
)
from .direct_scheduler import RevisionScheduler, RevisionSchedulerConfig
from .rounds import ClientPublicObservation, PublicRoundObservations, model_payload_bytes


BASELINES = ("random", "fedcs", "oort", "powd", "fedfair3")
ROWS = {
    "row_a": ("selection", False, False),
    "row_b": ("accepted", False, False),
    "row_c": ("accepted", True, False),
    "row_d": ("accepted", True, True),
}
GREEDY_CREDITS = {"greedy_accepted": "accepted", "greedy_invitation": "selection"}
GREEDY_ABLATION_METHODS = (*GREEDY_CREDITS, "row_b", "row_c", "row_d")
EXTENDED_BASELINE_METHODS = (*EXTENDED_POLICIES, "powd", "fedfair3", "row_d", "greedy_accepted")
LABELS = {
    "random": "Random feasible scanning",
    "fedcs": "FedCS adaptation",
    "oort": "Oort port/adaptation",
    "powd": "Pow-d adaptation",
    "fedfair3": "FedFair3 selection adapter",
    "row_a": "Row A: selection credit; repair off; memory off",
    "row_b": "Row B: accepted credit; repair off; memory off",
    "row_c": "Row C: accepted credit; repair on; memory off",
    "row_d": "Row D: accepted credit; repair on; memory on",
    "greedy_accepted": "Greedy: accepted-update credit",
    "greedy_invitation": "Greedy: invitation credit",
    "fedcsga": "FedCSGA shared-uplink source port",
    "divfl": "DivFL shared-uplink final-layer gradient adaptation",
    "rbcsf": "RBCS-F shared-uplink replay adaptation",
    "longfed": "LongFed shared-uplink final-layer gradient adaptation",
}


def method_seed(method: str, seeds: Mapping[str, int]) -> int:
    if method in EXTENDED_POLICIES:
        return keyed_seed("extended-baselines-policy", int(seeds["row_shared"]), method)
    return int(seeds[method] if method in BASELINES else seeds["row_shared"])


def _fresh(root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root.resolve() / f"paired-alpha05-delta03-8op-{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _jain(counts: Mapping[str, int | float]) -> float | None:
    values = np.asarray(list(counts.values()), dtype=np.float64)
    denominator = len(values) * float(values @ values)
    return float(values.sum() ** 2 / denominator) if denominator else None


def eligibility_fairness(accepted_counts: Mapping[str, int], eligible_counts: Mapping[str, int]) -> dict[str, Any]:
    if accepted_counts.keys() != eligible_counts.keys():
        raise ValueError("accepted and round-start eligibility counts must cover the same clients")
    if any(not 0 <= accepted_counts[key] <= count for key, count in eligible_counts.items()):
        raise ValueError("accepted counts exceed round-start eligible opportunities")
    rates = {key: accepted_counts[key] / count for key, count in eligible_counts.items() if count}
    return {
        "jain_accepted_count": _jain(accepted_counts),
        "jain_accepted_per_eligible_opportunity": _jain(rates),
        "eligible_opportunity_counts": dict(eligible_counts),
        "clients_with_zero_eligible_opportunities": len(eligible_counts) - len(rates),
        "total_accepted_updates": sum(accepted_counts.values()),
    }


def _post_dispatch(timing, round_id, favored, selected, planned, rechecked, deadline,
                   metadata_seconds, check_seconds, measured_seconds, fallback):
    if timing is None:
        return planned, measured_seconds, None
    actual, factors = timing.realize(selected, rechecked, round_id)
    realized_seconds = max(check_seconds, measured_seconds)
    return actual, realized_seconds, {
        "planned": opportunity_timing(favored, planned, deadline, metadata_seconds,
                                      deadline.scheduler_reserve_seconds),
        "rechecked": opportunity_timing(selected, rechecked, deadline, metadata_seconds, check_seconds),
        "realized": opportunity_timing(selected, actual, deadline, metadata_seconds, realized_seconds),
        "used_fallback": fallback, "timing_factors": factors,
    }


def _auc(validations: list[dict[str, Any]]) -> float:
    values = np.asarray([item["sample_weighted_accuracy"] for item in validations])
    return float(np.trapz(values, dx=1.0) / (len(values) - 1))


def _state_hash(state: Mapping[str, torch.Tensor]) -> str:
    model = create_model().cpu()
    model.load_state_dict(state, strict=True)
    return model_state_sha256(model)


def _status_counts(status: Mapping[str, str]) -> dict[str, int]:
    return {key: list(status.values()).count(key) for key in sorted(set(status.values()))}


def _candidate_competition(
    candidates: Mapping[str, BaselineClient], deadline: DeadlineConfig,
    metadata_seconds: float, limit: int,
) -> dict[str, Any]:
    return _readiness(candidates, deadline, metadata_seconds, limit=limit)


def ablation_switch_contract(config: Any) -> dict[str, dict[str, Any]]:
    """Return and validate the only permitted A--D differences."""
    common = {
        "coverage_weight": config.coverage_weight,
        "archive_cap": config.archive_cap,
        "reference_seed": config.reference_archive_seed,
        "ga_population_size": config.ga_population_size,
        "ga_generations": config.ga_generations,
        "ga_tournament_size": config.ga_tournament_size,
        "ga_crossover_probability": config.ga_crossover_probability,
        "ga_elites": config.ga_elites,
        "ga_max_fitness_requests": config.ga_max_fitness_requests,
        "probe_seed": config.probe_seed,
        "local_shuffle_seed": config.local_shuffle_seed,
    }
    result = {}
    for method, (credit, repair, memory) in ROWS.items():
        result[method] = {**common, "credit_mode": credit,
                          "repair_enabled": repair, "memory_enabled": memory}
    common_keys = set(common)
    if any({key: row[key] for key in common_keys} != common for row in result.values()):
        raise RuntimeError("ablation common settings diverged")
    return result


def _resources(config: Any, environment: Any, population: tuple[str, ...],
               sample_counts: Mapping[str, int], payload: int,
               feedback_bytes: int = 0, feedback_probe_seconds: float = 0.0) -> dict[str, BaselineClient]:
    return {
        client: BaselineClient(
            client, int(sample_counts[client]),
            environment.computation_seconds(
                client, train_examples=int(sample_counts[client]),
                batch_size=config.batch_size, local_epochs=config.local_epochs,
                reference_batch_seconds=config.full_update_reference_batch_seconds,
            ) + feedback_probe_seconds * environment.clients[client].computation_multiplier,
            environment.upload_seconds(client, payload + feedback_bytes),
            environment.clients[client].computation_multiplier,
        )
        for client in population
    }


def _terminal_statuses(population, start_status, outcomes):
    by_client = {item.client_id: item.status for item in outcomes}
    return {
        client: (
            ("deadline_missed" if by_client[client] == "late_return" else by_client[client])
            if client in by_client else
            ("trace_exhausted" if start_status[client] == "trace_exhausted" else
             "not_eligible" if start_status[client] != "eligible" else "planner_not_selected")
        )
        for client in population
    }


def _run_baseline(
    *, method: str, config: Any, output: Path, prepared: Any, partition: Any,
    population: tuple[str, ...], train_data: Mapping[str, Any], validation_data: Mapping[str, Any],
    environment: Any, dropout: Any, initial_state: Mapping[str, torch.Tensor],
    deadline: DeadlineConfig, payload: int, first_op_callback: Any,
    validation_diagnostic: Any = None, final_state_callback: Any = None,
    calibration: Any = None,
    post_dispatch_timing: PostDispatchTiming | None = None,
) -> dict[str, Any]:
    method_started = time.perf_counter()
    model = create_model().cpu()
    model.load_state_dict(initial_state, strict=True)
    initial_hash = model_state_sha256(model)
    sample_counts = partition.manifest["client_sample_counts"]
    probe_feedback = method in ("divfl", "longfed")
    if probe_feedback and calibration is None:
        raise ValueError("gradient baselines require a probe calibration")
    feedback_bytes = {"oort": 16, "fedfair3": 16, "fedcsga": 8}.get(method, 0)
    feedback_probe_seconds = 0.0
    if probe_feedback:
        feedback_bytes = calibration.tensor_payload_bytes
        feedback_probe_seconds = calibration.median_host_seconds
    client_map = _resources(config, environment, population, sample_counts, payload,
                            feedback_bytes, feedback_probe_seconds)
    policy = create_baseline_policy(method, tuple(client_map.values()), config.method_policy_seeds[method])
    initial = evaluate_clients(initial_state, validation_data, device=torch.device("cpu"),
                               batch_size=config.batch_size, dataloader_num_workers=0)
    validations = [initial.__dict__]
    class_diagnostics = [validation_diagnostic(initial_state) if validation_diagnostic else None]
    accepted_counts = {client: 0 for client in population}
    eligible_counts = dict.fromkeys(population, 0)
    admission_changes = []

    def probe(client):
        return collect_gradient_probe(
            model=model, prepared=prepared, partition=partition, client_id=client,
            probe_seed=config.probe_seed, maximum_examples=config.max_probe_examples,
            configuration_sha256=config_sha256(config),
        )

    totals = {"invitations": 0, "accepted": 0, "examples": 0, "metadata_bytes": 0,
              "metadata_modeled_seconds": 0.0, "metadata_host_seconds": 0.0,
              "scheduler_seconds": 0.0, "training_seconds": 0.0,
              "deadline_misses": 0, "attempted_nonempty_rounds": 0,
              "round_overruns": 0, "scheduler_reserve_exceeded": 0,
              "metadata_scheduler_overruns": 0}
    metric_path = output / "metrics.jsonl"
    with metric_path.open("x", encoding="utf-8") as stream:
        for round_id in range(1, config.rounds + 1):
            round_started = time.perf_counter()
            simulated = (round_id - 1) * config.opportunity_period_seconds
            before = clone_state(model.state_dict())
            status = {client: environment.current_status(client, simulated) for client in population}
            available = tuple(client for client in population if status[client] == "eligible")
            for client in available:
                eligible_counts[client] += 1
            request = policy.declare_reports(round_id, available, config.client_count_limit)
            if request.kind == "gradient_probe":
                request = replace(request, payload_bytes_each=calibration.tensor_payload_bytes)
            report_compute: dict[str, float] = {}
            report_upload: dict[str, float] = {}
            reports: dict[str, Any] = {}
            report_host = 0.0
            for client in request.client_ids:
                if request.kind == "current_full_loss" and status[client] == "eligible":
                    reports[client], elapsed = _current_loss(before, train_data[client], config.batch_size)
                    report_host += elapsed
                    batches = math.ceil(int(sample_counts[client]) / config.batch_size)
                    report_compute[client] = (
                        batches * config.forward_report_reference_batch_seconds
                        * environment.clients[client].computation_multiplier
                    )
                elif request.kind == "gradient_probe":
                    report = probe(client)
                    reports[client] = report.raw
                    report_host += report.host_probe_seconds
                    report_compute[client] = feedback_probe_seconds * environment.clients[client].computation_multiplier
                else:
                    report_compute[client] = 0.0
                report_upload[client] = report_upload_seconds(
                    request.payload_bytes_each + config.report_header_bytes,
                    environment.clients[client].upload_kib_per_second,
                )
            if request.client_ids:
                metadata = evaluate_metadata_phase(
                    client_ids=request.client_ids, round_start_status=status,
                    compute_seconds=report_compute, upload_seconds=report_upload,
                    cutoff_seconds=deadline.metadata_cutoff_seconds,
                    scheduler_reserve_seconds=deadline.scheduler_reserve_seconds,
                    current_status_at=lambda client, when: environment.current_status(client, simulated + when),
                    interval_available=lambda client, left, right: environment.interval_available(
                        client, simulated + left, simulated + right),
                )
                metadata_seconds = min(metadata.reserved_phase_seconds, deadline.metadata_cutoff_seconds)
                valid = set(metadata.valid_report_client_ids)
                attempted = metadata.attempted_count
                metadata_detail = {
                    "attempted": attempted, "valid": metadata.valid_report_count,
                    "valid_ids": sorted(valid), "modeled_seconds": metadata_seconds,
                    "parallel_compute_seconds": metadata.parallel_compute_seconds,
                    "serial_upload_seconds": metadata.serial_upload_seconds,
                    "client_results": {key: asdict(value) for key, value in metadata.client_results.items()},
                }
            else:
                metadata_seconds, valid, attempted = 0.0, set(), 0
                metadata_detail = {"attempted": 0, "valid": 0, "valid_ids": [],
                                   "modeled_seconds": 0.0, "parallel_compute_seconds": 0.0,
                                   "serial_upload_seconds": 0.0, "client_results": {}}
            if request.kind in ("fedcs_resource", "current_full_loss", "fedcsga_resources", "rbcsf_context"):
                eligible = valid
            else:
                eligible = {
                    client for client in available
                    if environment.current_status(
                        client, simulated + metadata_seconds + deadline.scheduler_reserve_seconds
                    ) == "eligible"
                }
                if request.kind == "gradient_probe":
                    eligible.difference_update(set(request.client_ids) - valid)
            candidates = {}
            exclusions = {}
            for client in population:
                if client not in eligible:
                    exclusions[client] = status[client] if status[client] != "eligible" else "metadata_or_dispatch_unavailable"
                    continue
                item = client_map[client]
                reservation = {client: ResourceReservation(client, True, item.compute_seconds, item.upload_seconds)}
                fit = evaluate_deadline_group((client,), reservation, deadline, metadata_seconds=metadata_seconds)
                if fit.feasible or method in EXTENDED_POLICIES:
                    candidates[client] = item
                else:
                    exclusions[client] = "+".join(fit.reasons)
            reports = {key: value for key, value in reports.items() if key in valid}
            decision_started = time.perf_counter()
            decision = policy.prepare_selection(round_id, candidates, reports, deadline, metadata_seconds)
            scheduler_seconds = time.perf_counter() - decision_started
            preferred = decision.final_group
            verification_seconds = None
            dispatch_candidates = candidates
            if method in EXTENDED_POLICIES or post_dispatch_timing is not None:
                verification_seconds = max(scheduler_seconds + getattr(config, "dispatch_allowance_seconds", 0.005),
                                           deadline.scheduler_reserve_seconds)
                dispatch_candidates = {
                    key: item for key, item in candidates.items() if environment.current_status(
                        key, simulated + metadata_seconds + verification_seconds
                    ) == "eligible"
                }
                decision = adapt_native_proposal(
                    policy.policy_name, decision.native_proposal, dispatch_candidates, deadline,
                    metadata_seconds, decision.evidence, scheduler_seconds=verification_seconds,
                )
                scheduler_seconds = time.perf_counter() - decision_started
                if method in EXTENDED_POLICIES:
                    admission_changes.append({"round": round_id, "report_kind": request.kind,
                                              "report_bytes": attempted * (request.payload_bytes_each + config.report_header_bytes),
                                              **decision.to_dict()})
            selected = decision.final_group
            resources = {
                client: ResourceReservation(client, client in candidates,
                                            client_map[client].compute_seconds,
                                            client_map[client].upload_seconds)
                for client in population
            }
            planned = evaluate_deadline_group(selected, resources, deadline,
                                              metadata_seconds=metadata_seconds, scheduler_seconds=verification_seconds)
            realized_resources, realized_scheduler, pressure = _post_dispatch(
                post_dispatch_timing, round_id, preferred, selected, resources,
                {key: resources[key] for key in dispatch_candidates}, deadline,
                metadata_seconds, verification_seconds, scheduler_seconds, preferred != selected,
            )
            updates = []
            training_host = 0.0
            for client in selected:
                one = time.perf_counter()
                updates.append(train_client(
                    client, train_data[client], before, device=torch.device("cpu"),
                    learning_rate=config.learning_rate, batch_size=config.batch_size,
                    local_epochs=config.local_epochs,
                    shuffle_seed=keyed_seed("revision-phase3b-local-shuffle", config.local_shuffle_seed,
                                            round_id, client),
                    dataloader_num_workers=0, collect_loss_second_moment=True,
                ))
                training_host += time.perf_counter() - one
            outcomes = evaluate_update_outcomes(
                group=selected, reservations=realized_resources, metadata_seconds=metadata_seconds,
                scheduler_seconds=realized_scheduler,
                deadline_seconds=deadline.service_deadline_seconds,
                dropped={client: dropout.dropped(round_id, client) for client in selected},
                interval_available=lambda client, left, right: environment.interval_available(
                    client, simulated + left, simulated + right),
            )
            outcome_by_id = {item.client_id: item for item in outcomes}
            accepted = [item for item in updates if outcome_by_id[item.client_id].accepted]
            gradient_feedback = {}
            if probe_feedback:
                for update in accepted:
                    model.load_state_dict(before if method == "longfed" else update.state, strict=True)
                    report = probe(update.client_id)
                    training_host += report.host_probe_seconds
                    gradient_feedback[update.client_id] = report.raw
            if accepted:
                model.load_state_dict(weighted_average(accepted), strict=True)
            feedback = [PolicyFeedback(
                item.client_id, True, item.accepted, item.status,
                resources[item.client_id].compute_seconds + resources[item.client_id].upload_seconds,
                next(update.loss_squared_sum for update in updates if update.client_id == item.client_id)
                if item.accepted else None,
                next(update.loss_observations for update in updates if update.client_id == item.client_id)
                if item.accepted else 0,
                next(update.mean_training_loss for update in accepted if update.client_id == item.client_id)
                if item.accepted and method == "fedcsga" else None,
                gradient_feedback.get(item.client_id),
            ) for item in outcomes]
            policy.receive_feedback(round_id, feedback)
            accepted_ids = tuple(item.client_id for item in accepted)
            for client in accepted_ids:
                accepted_counts[client] += 1
            validation = evaluate_clients(model.state_dict(), validation_data, device=torch.device("cpu"),
                                          batch_size=config.batch_size, dataloader_num_workers=0)
            validations.append(validation.__dict__)
            class_diagnostic = validation_diagnostic(model.state_dict()) if validation_diagnostic else None
            class_diagnostics.append(class_diagnostic)
            completion = max((item.unconstrained_completion_seconds for item in outcomes), default=0.0)
            totals["invitations"] += len(selected)
            totals["accepted"] += len(accepted_ids)
            totals["examples"] += sum(item.num_examples for item in accepted)
            metadata_bytes = attempted * (request.payload_bytes_each + config.report_header_bytes)
            totals["metadata_bytes"] += metadata_bytes
            totals["metadata_modeled_seconds"] += metadata_seconds
            totals["metadata_host_seconds"] += report_host
            totals["scheduler_seconds"] += scheduler_seconds
            totals["training_seconds"] += training_host
            totals["deadline_misses"] += sum(item.deadline_miss for item in outcomes)
            totals["attempted_nonempty_rounds"] += int(bool(selected))
            totals["round_overruns"] += int(bool(selected) and completion > deadline.service_deadline_seconds + 1e-12)
            totals["scheduler_reserve_exceeded"] += int(scheduler_seconds > deadline.scheduler_reserve_seconds + 1e-12)
            totals["metadata_scheduler_overruns"] += int(metadata_seconds + scheduler_seconds > deadline.service_deadline_seconds + 1e-12)
            record = {
                "round": round_id, "simulated_start_seconds": simulated,
                "nominal_status_counts": _status_counts(status), "nominal_available_ids": list(available),
                "report_request": asdict(request), "metadata": metadata_detail,
                "metadata_payload_bytes": metadata_bytes,
                "metadata_host_seconds": report_host, "candidate_ids": sorted(candidates),
                "candidate_count": len(candidates), "exclusions": exclusions,
                "competition": _candidate_competition(
                    candidates, deadline, metadata_seconds, config.exact_group_inspection_limit),
                "decision": decision.to_dict(), "selected_ids": list(selected),
                "accepted_ids": list(accepted_ids), "outcomes": [asdict(item) for item in outcomes],
                "accepted_training_examples": sum(item.num_examples for item in accepted),
                "accepted_training_losses": {item.client_id: item.mean_training_loss for item in accepted},
                "shadow_accepted_counts": dict(accepted_counts),
                "completion_estimator": "not_applicable",
                "accounting": "not_applicable; shadow accepted counts only",
                "planned_timing": asdict(planned), "realized_completion_seconds": completion,
                "scheduler_seconds": scheduler_seconds,
                "scheduler_reserve_exceeded": scheduler_seconds > deadline.scheduler_reserve_seconds + 1e-12,
                "metadata_scheduler_overrun": metadata_seconds + scheduler_seconds > deadline.service_deadline_seconds + 1e-12,
                "global_model_change": _model_change(before, model.state_dict()),
                "validation": validation.__dict__, "training_host_seconds": training_host,
                "validation_class_diagnostics": class_diagnostic,
                "round_host_seconds": time.perf_counter() - round_started,
                "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            }
            if pressure is not None:
                record["deadline_pressure"] = pressure
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            if round_id == 1 and method == "random":
                first_op_callback(record["round_host_seconds"], time.perf_counter() - method_started)
    summary = {
        "method": method, "label": LABELS[method], "policy_name": policy.policy_name,
        "completed_opportunities": config.rounds, **totals,
        "failed_attempts": totals["invitations"] - totals["accepted"],
        "distinct_accepted_contributors": sum(value > 0 for value in accepted_counts.values()),
        "jain_accepted_count_all_50": _jain(accepted_counts),
        "accepted_counts": accepted_counts, "initial_validation": validations[0],
        "final_validation": validations[-1], "validation_trajectory": validations,
        "validation_class_diagnostic_trajectory": class_diagnostics,
        "normalized_validation_accuracy_auc": _auc(validations),
        "deadline_miss_rate": totals["deadline_misses"] / totals["invitations"] if totals["invitations"] else None,
        "nonempty_round_overrun_rate": totals["round_overruns"] / totals["attempted_nonempty_rounds"] if totals["attempted_nonempty_rounds"] else None,
        "raw_operational_shortfall": "not_applicable",
        "total_host_seconds": time.perf_counter() - method_started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "initial_model_sha256": initial_hash, "policy_state": policy.state_dict(),
        "source_fidelity": "docs/paper_evidence/BASELINES_AND_FIDELITY.md",
    }
    if method in EXTENDED_POLICIES:
        summary["admission_audit"] = admission_changes
        summary["feedback_bytes_per_accepted_update"] = feedback_bytes
        summary["reserved_feedback_bytes"] = feedback_bytes * totals["invitations"]
        summary["accepted_feedback_bytes"] = feedback_bytes * totals["accepted"]
        if probe_feedback:
            # Incomplete runs restart from their seeds. Keep a compact audit without duplicating the vectors.
            diagnostics = summary.pop("policy_state")
            diagnostics["extra"]["cached_gradient_clients"] = sorted(diagnostics["extra"].pop("gradients"))
            summary["policy_state_diagnostics"] = diagnostics
    summary.update(eligibility_fairness(accepted_counts, eligible_counts))
    if final_state_callback is not None:
        summary.update(final_state_callback(clone_state(model.state_dict())))
    write_json(output / "summary.json", summary)
    write_json(output / "policy_state.json", policy.state_dict())
    return summary


def _run_row(
    *, method: str, config: Any, output: Path, prepared: Any, partition: Any,
    population: tuple[str, ...], train_data: Mapping[str, Any], validation_data: Mapping[str, Any],
    environment: Any, dropout: Any, initial_state: Mapping[str, torch.Tensor],
    deadline: DeadlineConfig, payload: int, calibration: Any, report_payload: int,
    validation_diagnostic: Any = None, final_state_callback: Any = None,
    aco_config: Any = None,
    post_dispatch_timing: PostDispatchTiming | None = None,
) -> dict[str, Any]:
    method_started = time.perf_counter()
    greedy_only = method in GREEDY_CREDITS
    credit, repair, memory = (GREEDY_CREDITS[method], False, False) if greedy_only else ROWS[method]
    model = create_model().cpu()
    model.load_state_dict(initial_state, strict=True)
    scheduler = RevisionScheduler(
        config=RevisionSchedulerConfig(
            credit, repair, memory, config.coverage_weight, config.archive_cap,
            getattr(config, "dispatch_allowance_seconds", 0.005),
            greedy_only=greedy_only,
        ),
        ga_config=RevisionGAConfig(
            config.ga_population_size, config.ga_generations, config.ga_tournament_size,
            config.ga_crossover_probability, config.ga_elites,
            config.ga_max_fitness_requests, repair,
        ), deadline=deadline, reference_seed=config.reference_archive_seed,
        ga_seed=config.method_policy_seeds[method], aco_config=aco_config,
    )
    ledger = RevisionAccountingLedger(
        population, request_rate=config.request_rate, credit_mode=credit,
        estimator_p0=config.estimator_p0, estimator_alpha=config.estimator_alpha,
    )
    sample_counts = partition.manifest["client_sample_counts"]
    client_map = _resources(config, environment, population, sample_counts, payload)
    initial = evaluate_clients(initial_state, validation_data, device=torch.device("cpu"),
                               batch_size=config.batch_size, dataloader_num_workers=0)
    validations = [initial.__dict__]
    class_diagnostics = [validation_diagnostic(initial_state) if validation_diagnostic else None]
    accepted_counts = {client: 0 for client in population}
    eligible_counts = dict.fromkeys(population, 0)
    totals = {"invitations": 0, "accepted": 0, "examples": 0, "metadata_bytes": 0,
              "metadata_modeled_seconds": 0.0, "metadata_host_seconds": 0.0,
              "scheduler_seconds": 0.0, "training_seconds": 0.0,
              "deadline_misses": 0, "attempted_nonempty_rounds": 0,
              "round_overruns": 0, "scheduler_reserve_exceeded": 0,
              "metadata_scheduler_overruns": 0, "ga_improved_rounds": 0,
              "ga_improvement_total": 0.0, "ga_selected_improved_group_rounds": 0,
              "ga_fitness_requests": 0, "ga_generations_completed": 0,
              "fallback_rounds": 0, "witness_invalidations": 0,
              "witness_unable_to_verify": 0,
              "brier_sum": 0.0, "brier_observations": 0}
    metric_path = output / "metrics.jsonl"
    with metric_path.open("x", encoding="utf-8") as stream:
        for round_id in range(1, config.rounds + 1):
            round_started = time.perf_counter()
            simulated = (round_id - 1) * config.opportunity_period_seconds
            before = clone_state(model.state_dict())
            status = {client: environment.current_status(client, simulated) for client in population}
            nominal_available = [client for client in population if status[client] == "eligible"]
            for client in nominal_available:
                eligible_counts[client] += 1
            probe_reports = {}
            probe_host = 0.0
            for client in population:
                if status[client] == "eligible":
                    report = collect_gradient_probe(
                        model=model, prepared=prepared, partition=partition, client_id=client,
                        probe_seed=config.probe_seed, maximum_examples=config.max_probe_examples,
                        configuration_sha256=config_sha256(config),
                    )
                    probe_reports[client] = report
                    probe_host += report.host_probe_seconds
            compute_metadata = {
                client: calibration.median_host_seconds * environment.clients[client].computation_multiplier
                for client in population
            }
            upload_metadata = {
                client: report_upload_seconds(report_payload, environment.clients[client].upload_kib_per_second)
                for client in population
            }
            metadata = evaluate_metadata_phase(
                client_ids=population, round_start_status=status,
                compute_seconds=compute_metadata, upload_seconds=upload_metadata,
                cutoff_seconds=deadline.metadata_cutoff_seconds,
                scheduler_reserve_seconds=deadline.scheduler_reserve_seconds,
                current_status_at=lambda client, when: environment.current_status(client, simulated + when),
                interval_available=lambda client, left, right: environment.interval_available(
                    client, simulated + left, simulated + right),
            )
            metadata_seconds = min(metadata.reserved_phase_seconds, deadline.metadata_cutoff_seconds)
            preliminary = {
                client: ResourceReservation(
                    client, client in metadata.valid_report_client_ids,
                    client_map[client].compute_seconds, client_map[client].upload_seconds,
                ) for client in population
            }
            candidates = []
            exclusions = {}
            for client in population:
                if status[client] != "eligible":
                    exclusions[client] = status[client]
                elif client not in metadata.valid_report_client_ids:
                    exclusions[client] = metadata.client_results[client].receipt_status
                else:
                    fit = evaluate_deadline_group((client,), preliminary, deadline,
                                                  metadata_seconds=metadata_seconds)
                    if fit.feasible:
                        candidates.append(client)
                    else:
                        exclusions[client] = "+".join(fit.reasons)
            candidate_ids = tuple(sorted(candidates))
            resources = {
                client: ResourceReservation(client, client in candidate_ids,
                                            preliminary[client].compute_seconds,
                                            preliminary[client].upload_seconds)
                for client in population
            }
            similarity = build_similarity([probe_reports[client] for client in candidate_ids])
            observations = PublicRoundObservations(population, {
                client: ClientPublicObservation(
                    status[client], status[client] == "eligible", client in candidate_ids,
                    () if client in candidate_ids else (exclusions.get(client, "not_candidate"),),
                    int(sample_counts[client]), resources[client].compute_seconds,
                    resources[client].upload_seconds,
                ) for client in population
            })
            raw_requests = np.asarray([
                config.request_rate if status[client] == "eligible" else 0.0
                for client in population
            ])
            pre_archive = tuple(entry.group for entry in scheduler.archive.entries)
            plan = scheduler.plan_round(
                round_id=round_id, population=population, similarity=similarity,
                resources=resources, metadata_seconds=metadata_seconds,
                raw_requests=raw_requests, observations=observations, ledger=ledger,
                exclusion_reasons=exclusions,
                dispatch_status_at=lambda client, relative: environment.current_status(
                    client, simulated + relative),
            )
            selected = plan.dispatch.selected_group
            realized_resources, realized_scheduler, pressure = _post_dispatch(
                post_dispatch_timing, round_id, plan.dispatch.preferred_group, selected, resources,
                resources, deadline, metadata_seconds, plan.reference_witness.verification_scheduler_seconds,
                plan.scheduler_seconds, plan.dispatch.used_fallback,
            )
            updates = []
            training_host = 0.0
            for client in selected:
                one = time.perf_counter()
                updates.append(train_client(
                    client, train_data[client], before, device=torch.device("cpu"),
                    learning_rate=config.learning_rate, batch_size=config.batch_size,
                    local_epochs=config.local_epochs,
                    shuffle_seed=keyed_seed("revision-phase3b-local-shuffle", config.local_shuffle_seed,
                                            round_id, client),
                    dataloader_num_workers=0,
                ))
                training_host += time.perf_counter() - one
            outcomes = evaluate_update_outcomes(
                group=selected, reservations=realized_resources, metadata_seconds=metadata_seconds,
                scheduler_seconds=realized_scheduler,
                deadline_seconds=deadline.service_deadline_seconds,
                dropped={client: dropout.dropped(round_id, client) for client in selected},
                interval_available=lambda client, left, right: environment.interval_available(
                    client, simulated + left, simulated + right),
            )
            outcome_by_id = {item.client_id: item for item in outcomes}
            accepted = [item for item in updates if outcome_by_id[item.client_id].accepted]
            accepted_ids = tuple(item.client_id for item in accepted)
            if accepted:
                model.load_state_dict(weighted_average(accepted), strict=True)
            accounting = ledger.commit_round(
                plan.prepared_accounting, invited_client_ids=selected,
                accepted_client_ids=accepted_ids,
                terminal_statuses=_terminal_statuses(population, status, outcomes),
                invitation_feasible={client: True for client in selected},
                witness_valid_at_dispatch=plan.target_witness_valid_at_dispatch,
            )
            scheduler.observe_plan(plan)
            for client in accepted_ids:
                accepted_counts[client] += 1
            validation = evaluate_clients(model.state_dict(), validation_data, device=torch.device("cpu"),
                                          batch_size=config.batch_size, dataloader_num_workers=0)
            validations.append(validation.__dict__)
            class_diagnostic = validation_diagnostic(model.state_dict()) if validation_diagnostic else None
            class_diagnostics.append(class_diagnostic)
            completion = max((item.unconstrained_completion_seconds for item in outcomes), default=0.0)
            base_candidates = {client: client_map[client] for client in candidate_ids}
            ga_gain = plan.ga.selected.fitness - plan.ga.incumbent.fitness
            brier_terms = {
                item.client_id: (
                    float(plan.prepared_accounting.prior_acceptance_estimates[item.client_id])
                    - float(item.accepted)
                ) ** 2
                for item in outcomes if item.status != "training_failed"
            }
            totals["invitations"] += len(selected)
            totals["accepted"] += len(accepted_ids)
            totals["examples"] += sum(item.num_examples for item in accepted)
            totals["metadata_bytes"] += metadata.attempted_count * report_payload
            totals["metadata_modeled_seconds"] += metadata_seconds
            totals["metadata_host_seconds"] += probe_host
            totals["scheduler_seconds"] += plan.scheduler_seconds
            totals["training_seconds"] += training_host
            totals["deadline_misses"] += sum(item.deadline_miss for item in outcomes)
            totals["attempted_nonempty_rounds"] += int(bool(selected))
            totals["round_overruns"] += int(bool(selected) and completion > deadline.service_deadline_seconds + 1e-12)
            totals["scheduler_reserve_exceeded"] += int(plan.dispatch.scheduler_reserve_exceeded)
            totals["metadata_scheduler_overruns"] += int(plan.dispatch.metadata_scheduler_overrun)
            totals["ga_improved_rounds"] += int(ga_gain > 1e-12)
            totals["ga_improvement_total"] += ga_gain
            totals["ga_selected_improved_group_rounds"] += int(ga_gain > 1e-12 and selected == plan.ga.selected.group)
            ga_audit = plan.ga.audit
            totals["ga_fitness_requests"] += ga_audit["fitness_requests"]
            totals["ga_generations_completed"] += ga_audit["generations_completed"]
            totals["fallback_rounds"] += int(plan.dispatch.used_fallback)
            totals["witness_invalidations"] += int(plan.reference_witness.status == "reference_witness_invalid")
            totals["witness_unable_to_verify"] += int(plan.reference_witness.status == "unable_to_verify")
            totals["brier_sum"] += sum(brier_terms.values())
            totals["brier_observations"] += len(brier_terms)
            archive_after = tuple(entry.group for entry in scheduler.archive.entries)
            record = {
                "round": round_id, "simulated_start_seconds": simulated,
                "nominal_status_counts": _status_counts(status),
                "nominal_available_ids": nominal_available,
                "metadata": {
                    "attempted": metadata.attempted_count, "valid": metadata.valid_report_count,
                    "valid_ids": list(metadata.valid_report_client_ids),
                    "modeled_seconds": metadata_seconds, "probe_host_seconds": probe_host,
                    "payload_bytes_each": report_payload,
                    "total_payload_bytes": metadata.attempted_count * report_payload,
                    "parallel_compute_seconds": metadata.parallel_compute_seconds,
                    "serial_upload_seconds": metadata.serial_upload_seconds,
                    "client_results": {key: asdict(value) for key, value in metadata.client_results.items()},
                },
                "candidate_ids": list(candidate_ids), "candidate_count": len(candidate_ids),
                "exclusions": exclusions,
                "competition": _candidate_competition(
                    base_candidates, deadline, metadata_seconds, config.exact_group_inspection_limit),
                "plan": plan.to_dict(), "selected_ids": list(selected),
                "accepted_ids": list(accepted_ids), "outcomes": [asdict(item) for item in outcomes],
                "accepted_training_examples": sum(item.num_examples for item in accepted),
                "accepted_training_losses": {item.client_id: item.mean_training_loss for item in accepted},
                "shadow_accepted_counts": dict(accepted_counts), "accounting": accounting,
                "completion_estimates_prior": dict(plan.prepared_accounting.prior_acceptance_estimates),
                "completion_brier_terms_attempted_valid_outcomes": brier_terms,
                "completion_estimator_observations": {
                    client: ledger.participation.to_dict()["clients"][client]["estimator_observation_count"]
                    for client in population
                },
                "planned_timing": asdict(plan.dispatch.feasibility),
                "realized_completion_seconds": completion,
                "global_model_change": _model_change(before, model.state_dict()),
                "validation": validation.__dict__, "training_host_seconds": training_host,
                "validation_class_diagnostics": class_diagnostic,
                "round_host_seconds": time.perf_counter() - round_started,
                "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "archive_detail": {
                    "pre_groups": [list(group) for group in pre_archive],
                    "post_groups": [list(group) for group in archive_after],
                    "pre_size": len(pre_archive), "post_size": len(archive_after),
                    "selected_pre_dispatch_was_historical": plan.ga.selected.group in pre_archive,
                    "historical_slots": ga_audit["historical_slots"],
                    "historical_repeats": ga_audit["historical_repeats"],
                    "unique_historical_groups": ga_audit["unique_historical_groups"],
                    "empty_historical_slots": (
                        ga_audit["historical_slots"] if pre_archive == ((),) else
                        sum(1 for index in range(ga_audit["historical_slots"])
                            if pre_archive and pre_archive[index % len(pre_archive)] == ())
                    ),
                },
            }
            if pressure is not None:
                record["deadline_pressure"] = pressure
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
    ledger_state = ledger.to_dict()
    raw_clients = ledger_state["participation"]["clients"]
    raw_positive = sum(max(float(value["signed_balance"]), 0.0) for value in raw_clients.values())
    operational_positive = sum(max(float(value), 0.0) for value in ledger_state["operational_signed_balances"].values())
    summary = {
        "method": method, "label": LABELS[method], "ablation_switches": {
            "credit_mode": credit, "repair_enabled": repair, "memory_enabled": memory},
        "selection_strategy": "greedy" if greedy_only else "genetic",
        "completed_opportunities": config.rounds, **totals,
        "failed_attempts": totals["invitations"] - totals["accepted"],
        "distinct_accepted_contributors": sum(value > 0 for value in accepted_counts.values()),
        "jain_accepted_count_all_50": _jain(accepted_counts),
        **eligibility_fairness(accepted_counts, eligible_counts),
        "accepted_counts": accepted_counts, "initial_validation": validations[0],
        "final_validation": validations[-1], "validation_trajectory": validations,
        "validation_class_diagnostic_trajectory": class_diagnostics,
        "normalized_validation_accuracy_auc": _auc(validations),
        "deadline_miss_rate": totals["deadline_misses"] / totals["invitations"] if totals["invitations"] else None,
        "nonempty_round_overrun_rate": totals["round_overruns"] / totals["attempted_nonempty_rounds"] if totals["attempted_nonempty_rounds"] else None,
        "raw_positive_shortfall_final_all_50": raw_positive,
        "operational_positive_shortfall_final_all_50": operational_positive,
        "virtual_queue_sum_final_all_50": sum(ledger_state["virtual_queues"].values()),
        "withheld_demand_total": sum(
            raw_clients[client]["accumulated_requests"]
            - ledger_state["cumulative_operational_requests"][client]
            for client in population),
        "archive_size_final": len(scheduler.archive.entries),
        "completion_brier_mean": (
            totals["brier_sum"] / totals["brier_observations"]
            if totals["brier_observations"] else None),
        "total_host_seconds": time.perf_counter() - method_started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "initial_model_sha256": _state_hash(initial_state),
    }
    if final_state_callback is not None:
        summary.update(final_state_callback(clone_state(model.state_dict())))
    write_json(output / "summary.json", summary)
    write_json(output / "accounting.json", ledger_state)
    write_json(output / "archive.json", {"entries": [asdict(entry) for entry in scheduler.archive.entries]})
    return summary


def _plots(root: Path, summaries: list[dict[str, Any]]) -> None:
    labels = [item["method"] for item in summaries]
    rounds = np.arange(0, len(summaries[0]["validation_trajectory"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for item in summaries:
        trajectory = item["validation_trajectory"]
        axes[0].plot(rounds, [100 * row["sample_weighted_accuracy"] for row in trajectory], marker="o", label=item["method"])
        axes[1].plot(rounds, [row["loss"] for row in trajectory], marker="o", label=item["method"])
    axes[0].set(xlabel="Opportunity", ylabel="Weighted validation accuracy (%)")
    axes[1].set(xlabel="Opportunity", ylabel="Validation loss")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(root / "validation_trajectories.png", dpi=180); plt.close(fig)

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, [item["accepted"] for item in summaries])
    axes[1].bar(x, [item["examples"] for item in summaries])
    for axis in axes:
        axis.set_xticks(x, labels, rotation=45, ha="right")
    axes[0].set_ylabel("Accepted updates"); axes[1].set_ylabel("Accepted training examples")
    fig.tight_layout(); fig.savefig(root / "accepted_service.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, [item["distinct_accepted_contributors"] for item in summaries])
    axes[1].bar(x, [item["jain_accepted_count_all_50"] or 0 for item in summaries])
    for axis in axes:
        axis.set_xticks(x, labels, rotation=45, ha="right")
    axes[0].set_ylabel("Distinct accepted contributors"); axes[1].set_ylabel("Jain accepted-count index")
    fig.tight_layout(); fig.savefig(root / "contributor_breadth_fairness.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, [item["metadata_host_seconds"] for item in summaries], label="metadata host")
    axes[0].bar(x, [item["scheduler_seconds"] for item in summaries],
                bottom=[item["metadata_host_seconds"] for item in summaries], label="scheduler")
    axes[1].bar(x, [item["metadata_bytes"] for item in summaries])
    for axis in axes:
        axis.set_xticks(x, labels, rotation=45, ha="right")
    axes[0].set_ylabel("Host seconds"); axes[0].legend(); axes[1].set_ylabel("Metadata bytes")
    fig.tight_layout(); fig.savefig(root / "metadata_scheduler_overhead.png", dpi=180); plt.close(fig)


def run(config_path: Path) -> Path:
    overall_started = time.perf_counter()
    config = load_phase3b_config(config_path)
    torch.set_num_threads(config.intraop_threads)
    torch.set_num_interop_threads(config.interop_threads)
    prepared = load_prepared_femnist(Path(config.prepared_dir))
    partition = load_revision_partition(Path(config.partition_dir), prepared)
    population = tuple(sorted(partition.client_ids))
    if len(population) != 50:
        raise RuntimeError("Phase 3B requires the frozen 50-client partition")
    train_data = {client: _partition_dataset(prepared, partition, client) for client in population}
    validation_data = {writer: prepared.dataset(writer, "validation") for writer in prepared.writer_ids}
    environment = PublishedReplayEnvironment(
        Path(config.environment_path), population, mapping_seed=config.environment_mapping_seed)
    if environment.document.get("provider_kind") != "published_replay":
        raise RuntimeError("Phase 3B requires published processed replay")
    dropout = ControlledTierDropout.create(
        population, delta=config.controlled_dropout_delta,
        assignment_seed=config.dropout_assignment_seed, outcome_seed=config.dropout_outcome_seed)
    seed_global(config.model_seed)
    initial_model = create_model().cpu()
    initial_state = clone_state(initial_model.state_dict())
    initial_hash = model_state_sha256(initial_model)
    payload = model_payload_bytes(initial_state)
    deadline = DeadlineConfig(
        config.opportunity_period_seconds, config.provisional_service_deadline_seconds,
        config.upload_window_seconds, config.provisional_scheduler_reserve_seconds,
        config.client_count_limit, config.report_header_bytes)
    cfg_hash = config_sha256(config)

    def calibration_collect():
        report = collect_gradient_probe(
            model=initial_model, prepared=prepared, partition=partition,
            client_id=config.reference_client_id, probe_seed=config.probe_seed,
            maximum_examples=config.max_probe_examples, configuration_sha256=cfg_hash)
        return report.host_probe_seconds, report.model_state_sha256, report.dimension, report.tensor_payload_bytes
    calibration = calibrate_probe(config.reference_client_id, calibration_collect)
    report_payload = calibration.tensor_payload_bytes + config.report_header_bytes
    output = _fresh(Path(config.output_root))
    source_files = (
        "federation.py", "gradient_coverage.py", "target_accounting.py",
        "baselines.py", "capacity_reference.py", "evaluation_config.py",
        "deadlines.py", "direct_ga.py", "dropout.py",
        "evaluation_methods.py", "direct_scheduler.py",
    )
    pairing_payload = {
        "environment_mapping": environment.mapping_record(),
        "dropout_tiers": dropout.mapping_record(),
        "dropout_uniform_digest": _hash_json([
            [round_id, client, dropout.uniform(round_id, client)]
            for round_id in range(1, config.rounds + 1) for client in population]),
        "local_shuffle_digest": _hash_json([
            [round_id, client, keyed_seed("revision-phase3b-local-shuffle",
                                          config.local_shuffle_seed, round_id, client)]
            for round_id in range(1, config.rounds + 1) for client in population]),
    }
    manifest = {
        "phase": "evaluation_methods_paired_development_pilot", "development_only": True,
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "source_sha256": {name: sha256_file(Path(__file__).resolve().parent / name) for name in source_files},
        "configuration": config.__dict__, "configuration_sha256": cfg_hash,
        "configuration_file": str(config_path), "configuration_file_sha256": sha256_file(config_path),
        "protocol_file": "docs/paper_evidence/EVALUATION_AND_STATISTICS.md",
        "protocol_sha256": sha256_file(Path("docs/paper_evidence/EVALUATION_AND_STATISTICS.md")),
        "software_versions": software_versions(), "prepared_manifest_sha256": prepared.manifest_sha256,
        "partition_manifest_sha256": partition.manifest_sha256,
        "environment": environment.identity, "client_ids": list(population),
        "initial_model_sha256": initial_hash, "full_update_payload_bytes": payload,
        "probe_calibration": asdict(calibration), "probe_report_bytes": report_payload,
        "pairing_identity_sha256": _hash_json(pairing_payload),
        "ablation_switch_contract": ablation_switch_contract(config),
        "test_evaluation": "disabled and not loaded",
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "pairing_audit.json", {
        "verified": True, "policy_access_to_prospective_outcomes": False,
        "shared_identity": pairing_payload,
        "method_initial_model_hashes": {},
        "checks": ["same model root", "same environment mapping", "same tier assignment",
                   "same hidden keyed outcome draws", "same keyed local shuffles",
                   "isolated method policy/search roots"],
    })
    budget_path = output / "budget_decision.json"
    def first_op_callback(round_seconds: float, elapsed: float) -> None:
        projected = elapsed + round_seconds * (config.rounds * len(config.method_order) - 1) * 1.5
        decision = {"first_method": "random", "first_opportunity_seconds": round_seconds,
                    "elapsed_through_first_opportunity_seconds": elapsed,
                    "projection_margin": 1.5, "projected_total_seconds": projected,
                    "budget_seconds": config.maximum_execution_seconds,
                    "continue": projected <= config.maximum_execution_seconds}
        write_json(budget_path, decision)
        if projected > config.maximum_execution_seconds:
            raise TimeoutError("conservative Phase 3B projection exceeds 15-minute budget")

    summaries = []
    initial_hashes = {}
    for method in config.method_order:
        if time.perf_counter() - overall_started > config.maximum_execution_seconds:
            raise TimeoutError("Phase 3B exceeded its frozen 15-minute budget")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 > config.maximum_peak_rss_mib:
            raise MemoryError("Phase 3B exceeded its frozen peak-RSS bound")
        method_output = output / method
        method_output.mkdir()
        run_identity = {"method": method, "label": LABELS[method],
                        "policy_seed": config.method_policy_seeds[method],
                        "initial_model_sha256": initial_hash,
                        "source_fidelity": "docs/paper_evidence/BASELINES_AND_FIDELITY.md" if method in BASELINES else "docs/paper_evidence/METHOD_AND_MATHEMATICS.md"}
        write_json(method_output / "run.json", run_identity)
        if method in BASELINES:
            summary = _run_baseline(
                method=method, config=config, output=method_output, prepared=prepared,
                partition=partition, population=population, train_data=train_data,
                validation_data=validation_data, environment=environment, dropout=dropout,
                initial_state=initial_state, deadline=deadline, payload=payload,
                first_op_callback=first_op_callback)
        else:
            summary = _run_row(
                method=method, config=config, output=method_output, prepared=prepared,
                partition=partition, population=population, train_data=train_data,
                validation_data=validation_data, environment=environment, dropout=dropout,
                initial_state=initial_state, deadline=deadline, payload=payload,
                calibration=calibration, report_payload=report_payload)
        initial_hashes[method] = summary["initial_model_sha256"]
        summaries.append(summary)
    if set(initial_hashes.values()) != {initial_hash}:
        raise RuntimeError("paired methods did not begin from identical tensors")
    pairing = json.loads((output / "pairing_audit.json").read_text())
    pairing["method_initial_model_hashes"] = initial_hashes
    pairing["verified"] = True
    write_json(output / "pairing_audit.json", pairing)
    aggregates = {"methods": summaries, "method_order": config.method_order,
                  "total_method_opportunities": config.rounds * len(config.method_order),
                  "total_host_seconds": time.perf_counter() - overall_started,
                  "runtime_projection": json.loads(budget_path.read_text()),
                  "descriptive_differences": {
                      "row_b_minus_row_a": {}, "row_c_minus_row_b": {}, "row_d_minus_row_c": {},
                      "row_d_minus_each_baseline": {}, "row_d_minus_rows_a_to_c": {},
                  }}
    by_method = {item["method"]: item for item in summaries}
    keys = ("accepted", "examples", "distinct_accepted_contributors",
            "normalized_validation_accuracy_auc", "scheduler_seconds")
    for left, right, name in (("row_b", "row_a", "row_b_minus_row_a"),
                              ("row_c", "row_b", "row_c_minus_row_b"),
                              ("row_d", "row_c", "row_d_minus_row_c")):
        aggregates["descriptive_differences"][name] = {
            key: by_method[left][key] - by_method[right][key] for key in keys}
    aggregates["descriptive_differences"]["row_d_minus_each_baseline"] = {
        baseline: {key: by_method["row_d"][key] - by_method[baseline][key] for key in keys}
        for baseline in BASELINES}
    aggregates["descriptive_differences"]["row_d_minus_rows_a_to_c"] = {
        row: {key: by_method["row_d"][key] - by_method[row][key] for key in keys}
        for row in ("row_a", "row_b", "row_c")}
    write_json(output / "aggregates.json", aggregates)
    _plots(output, summaries)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen Revision Phase 3B paired pilot")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    output = run(args.config.resolve())
    print(json.dumps({"output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
