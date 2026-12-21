"""Bounded genuine Revision Phase 3A baseline integration checks."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import resource
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import TensorImageDataset, load_prepared_femnist
from .environment import PublishedReplayEnvironment
from .federation import clone_state, evaluate_clients, train_client, weighted_average
from .model import create_model
from .reproducibility import keyed_seed, seed_global, sha256_file, write_json
from .baselines import (
    BaselineClient, PolicyFeedback, PowerOfChoicePolicy, create_baseline_policy,
)
from .evaluation_config import (
    config_sha256, load_phase3a_config, software_versions, source_identity,
)
from .partitioning import RevisionPartition, load_revision_partition
from .deadlines import (
    DeadlineConfig, ResourceReservation, evaluate_deadline_group,
    evaluate_metadata_phase, evaluate_update_outcomes, report_upload_seconds,
)
from .dropout import ControlledTierDropout
from .rounds import model_payload_bytes


def _fresh(root: Path, label: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root.resolve() / f"{label}-{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _partition_dataset(prepared: Any, partition: RevisionPartition, client: str) -> TensorImageDataset:
    locations = {int(source): i for i, source in enumerate(prepared.arrays["source_indices"].tolist())}
    positions = np.asarray([locations[int(source)] for source in partition.sources_for(client)], dtype=np.int64)
    return TensorImageDataset(prepared.arrays["images"][positions], prepared.arrays["labels"][positions])


def _current_loss(state: Mapping[str, torch.Tensor], dataset: TensorImageDataset, batch_size: int) -> tuple[float, float]:
    started = time.perf_counter()
    model = create_model().cpu()
    model.load_state_dict(state, strict=True)
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
            values = nn.functional.cross_entropy(model(inputs), targets, reduction="sum")
            total += float(values)
            count += int(targets.shape[0])
    value = total / count
    if not math.isfinite(value):
        raise RuntimeError("nonfinite current full loss report")
    return value, time.perf_counter() - started


def _model_change(before, after) -> dict[str, Any]:
    squared = 0.0
    changed = 0
    for key, value in before.items():
        if torch.is_floating_point(value):
            delta = after[key].double() - value.double()
            changed += int(torch.count_nonzero(delta))
            squared += float(torch.sum(delta * delta))
    return {"changed_elements": changed, "l2": squared ** .5, "bitwise_unchanged": changed == 0}


def _readiness(candidates: Mapping[str, BaselineClient], deadline: DeadlineConfig,
               metadata_seconds: float, limit: int = 20876) -> dict[str, Any]:
    ids = tuple(sorted(candidates))
    resources = {key: ResourceReservation(key, True, item.compute_seconds, item.upload_seconds)
                 for key, item in candidates.items()}
    complete = evaluate_deadline_group(ids, resources, deadline, metadata_seconds=metadata_seconds)
    all_fit = len(ids) <= deadline.client_count_limit and complete.feasible
    maximal = []
    inspected = 0
    feasible = []
    for size in range(1, min(len(ids), deadline.client_count_limit) + 1):
        for group in itertools.combinations(ids, size):
            inspected += 1
            if inspected > limit:
                break
            if evaluate_deadline_group(group, resources, deadline, metadata_seconds=metadata_seconds).feasible:
                feasible.append(group)
        if inspected > limit:
            break
    feasible_sets = [set(group) for group in feasible]
    for index, group in enumerate(feasible_sets):
        if not any(group < other for j, other in enumerate(feasible_sets) if j != index):
            maximal.append(tuple(sorted(group)))
    return {
        "all_current_candidates_fit_one_group": all_fit,
        "candidate_count_exceeds_k": len(ids) > deadline.client_count_limit,
        "complete_candidate_set_violates_resources": bool(ids) and not complete.feasible,
        "complete_candidate_reasons": list(complete.reasons),
        "competing_maximal_feasible_groups": len(set(maximal)) > 1,
        "maximal_feasible_group_count": len(set(maximal)),
        "bounded_groups_inspected": inspected,
        "inspection_complete": inspected <= limit,
    }


def run(config_path: Path, method: str, rounds_override: int | None = None) -> Path:
    started = time.perf_counter()
    config = load_phase3a_config(config_path)
    rounds = config.rounds if rounds_override is None else rounds_override
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    torch.set_num_threads(config.intraop_threads)
    torch.set_num_interop_threads(config.interop_threads)
    prepared = load_prepared_femnist(Path(config.prepared_dir))
    partition = load_revision_partition(Path(config.partition_dir), prepared)
    population = tuple(sorted(partition.client_ids))
    train_data = {key: _partition_dataset(prepared, partition, key) for key in population}
    validation_data = {writer: prepared.dataset(writer, "validation") for writer in prepared.writer_ids}
    environment = PublishedReplayEnvironment(Path(config.environment_path), population,
                                             mapping_seed=config.environment_mapping_seed)
    if environment.document.get("provider_kind") != "published_replay":
        raise RuntimeError("Phase 3A requires published processed replay")
    dropout = ControlledTierDropout.create(
        population, delta=config.controlled_dropout_delta,
        assignment_seed=config.dropout_assignment_seed, outcome_seed=config.dropout_outcome_seed,
    )
    seed_global(config.model_seed)
    model = create_model().cpu()
    payload = model_payload_bytes(model.state_dict())
    sample_counts = partition.manifest["client_sample_counts"]
    post_feedback_bytes = 16 if method in ("oort", "fedfair3") else 0
    base_clients = tuple(BaselineClient(
        key, int(sample_counts[key]),
        environment.computation_seconds(
            key, train_examples=int(sample_counts[key]), batch_size=config.batch_size,
            local_epochs=config.local_epochs,
            reference_batch_seconds=config.full_update_reference_batch_seconds,
        ),
        environment.upload_seconds(key, payload + post_feedback_bytes),
        environment.clients[key].computation_multiplier,
    ) for key in population)
    policy_seeds = {"random": config.random_seed, "fedcs": config.fedcs_seed,
                    "oort": config.oort_seed, "powd": config.powd_seed,
                    "fedfair3": config.fedfair3_seed}
    policy = create_baseline_policy(method, base_clients, policy_seeds[method])
    deadline = DeadlineConfig(
        config.opportunity_period_seconds, config.provisional_service_deadline_seconds,
        config.upload_window_seconds, config.provisional_scheduler_reserve_seconds,
        config.client_count_limit, config.report_header_bytes,
    )
    output = _fresh(Path(config.output_root) / method,
                    f"phase3a-{method}-alpha{str(config.alpha).replace('.', '')}-{rounds}op")
    cfg_hash = config_sha256(config)
    write_json(output / "run.json", {
        "phase": "training_runtime_bounded_genuine_baseline_check",
        "method": method, "policy_name": policy.policy_name,
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "configuration": config.__dict__, "configuration_sha256": cfg_hash,
        "configuration_file": str(config_path), "configuration_file_sha256": sha256_file(config_path),
        "executed_rounds": rounds, "software_versions": software_versions(),
        "source_sha256": {name: sha256_file(Path(__file__).resolve().parent / name)
                          for name in ("federation.py", "baselines.py", "training_runtime.py")},
        "prepared_manifest_sha256": prepared.manifest_sha256,
        "partition_manifest_sha256": partition.manifest_sha256,
        "environment": environment.identity, "environment_mapping": environment.mapping_record(),
        "dropout": dropout.mapping_record(), "client_ids": list(population),
        "full_update_payload_bytes": payload,
        "post_outcome_feedback_bytes_in_reserved_upload": post_feedback_bytes,
        "imported_package": source_identity(Path(__file__).resolve().parents[2])["imported_fcs_path"],
        "test_evaluation": "disabled and not loaded",
        "fidelity_contract": "docs/paper_evidence/BASELINES_AND_FIDELITY.md",
    })
    initial = evaluate_clients(model.state_dict(), validation_data, device=torch.device("cpu"),
                               batch_size=config.batch_size, dataloader_num_workers=0)
    write_json(output / "initial_validation.json", initial.__dict__)
    metrics_path = output / "metrics.jsonl"
    total_invited = total_accepted = accepted_examples = 0
    with metrics_path.open("x", encoding="utf-8") as stream:
        for round_id in range(1, rounds + 1):
            round_started = time.perf_counter()
            if time.perf_counter() - started > config.maximum_execution_seconds:
                raise TimeoutError("Phase 3A run exceeded the frozen execution budget")
            simulated_start = (round_id - 1) * config.opportunity_period_seconds
            before = clone_state(model.state_dict())
            start_status = {key: environment.current_status(key, simulated_start) for key in population}
            available = tuple(key for key in population if start_status[key] == "eligible")
            report_request = policy.declare_reports(round_id, available, config.client_count_limit)
            report_compute = {}
            report_upload = {}
            report_host = 0.0
            report_values: dict[str, float] = {}
            for key in report_request.client_ids:
                if report_request.kind == "current_full_loss" and start_status[key] == "eligible":
                    value, host = _current_loss(before, train_data[key], config.batch_size)
                    report_values[key] = value
                    report_host += host
                    batches = math.ceil(int(sample_counts[key]) / config.batch_size)
                    report_compute[key] = batches * config.forward_report_reference_batch_seconds * environment.clients[key].computation_multiplier
                else:
                    report_compute[key] = 0.0
                report_upload[key] = report_upload_seconds(
                    report_request.payload_bytes_each + config.report_header_bytes,
                    environment.clients[key].upload_kib_per_second,
                )
            if report_request.client_ids:
                metadata = evaluate_metadata_phase(
                    client_ids=report_request.client_ids, round_start_status=start_status,
                    compute_seconds=report_compute, upload_seconds=report_upload,
                    cutoff_seconds=deadline.metadata_cutoff_seconds,
                    scheduler_reserve_seconds=deadline.scheduler_reserve_seconds,
                    current_status_at=lambda key, when: environment.current_status(key, simulated_start + when),
                    interval_available=lambda key, left, right: environment.interval_available(
                        key, simulated_start + left, simulated_start + right),
                )
                metadata_seconds = min(metadata.reserved_phase_seconds, deadline.metadata_cutoff_seconds)
                valid_reports = {
                    key for key in metadata.valid_report_client_ids
                    if metadata.client_results[key].dispatch_status == "eligible"
                }
                metadata_record = {
                    "attempted": metadata.attempted_count, "valid": metadata.valid_report_count,
                    "modeled_seconds": metadata_seconds, "parallel_compute_seconds": metadata.parallel_compute_seconds,
                    "serial_upload_seconds": metadata.serial_upload_seconds,
                    "valid_report_ids": sorted(valid_reports),
                }
            else:
                metadata_seconds = 0.0
                valid_reports = set()
                metadata_record = {"attempted": 0, "valid": 0, "modeled_seconds": 0.0,
                                   "parallel_compute_seconds": 0.0, "serial_upload_seconds": 0.0,
                                   "valid_report_ids": []}
            base_map = {item.client_id: item for item in base_clients}
            if report_request.kind in ("fedcs_resource", "current_full_loss"):
                eligible_for_policy = valid_reports
            else:
                eligible_for_policy = {
                    key for key in available
                    if environment.current_status(
                        key, simulated_start + metadata_seconds + deadline.scheduler_reserve_seconds
                    ) == "eligible"
                }
            candidates = {}
            for key in sorted(eligible_for_policy):
                item = base_map[key]
                reservation = {key: ResourceReservation(key, True, item.compute_seconds, item.upload_seconds)}
                if evaluate_deadline_group((key,), reservation, deadline, metadata_seconds=metadata_seconds).feasible:
                    candidates[key] = item
            report_values = {key: value for key, value in report_values.items() if key in valid_reports}
            decision_started = time.perf_counter()
            decision = policy.prepare_selection(
                round_id, candidates, report_values, deadline, metadata_seconds
            )
            scheduler_seconds = time.perf_counter() - decision_started
            selected = decision.final_group
            resources = {key: ResourceReservation(key, key in candidates,
                                                  base_map[key].compute_seconds,
                                                  base_map[key].upload_seconds)
                         for key in population}
            updates = []
            training_host = 0.0
            for key in selected:
                training_started = time.perf_counter()
                updates.append(train_client(
                    key, train_data[key], before, device=torch.device("cpu"),
                    learning_rate=config.learning_rate, batch_size=config.batch_size,
                    local_epochs=config.local_epochs,
                    shuffle_seed=keyed_seed("revision-phase3a-local-shuffle", config.local_shuffle_seed, round_id, key),
                    dataloader_num_workers=0, collect_loss_second_moment=True,
                ))
                training_host += time.perf_counter() - training_started
            outcomes = evaluate_update_outcomes(
                group=selected, reservations=resources, metadata_seconds=metadata_seconds,
                scheduler_seconds=scheduler_seconds, deadline_seconds=deadline.service_deadline_seconds,
                dropped={key: dropout.dropped(round_id, key) for key in selected},
                interval_available=lambda key, left, right: environment.interval_available(
                    key, simulated_start + left, simulated_start + right),
            )
            by_outcome = {item.client_id: item for item in outcomes}
            accepted_updates = [item for item in updates if by_outcome[item.client_id].accepted]
            if accepted_updates:
                model.load_state_dict(weighted_average(accepted_updates), strict=True)
            after = clone_state(model.state_dict())
            feedback = []
            updates_by_id = {item.client_id: item for item in updates}
            for outcome in outcomes:
                update = updates_by_id[outcome.client_id]
                feedback.append(PolicyFeedback(
                    outcome.client_id, True, outcome.accepted, outcome.status,
                    resources[outcome.client_id].compute_seconds + resources[outcome.client_id].upload_seconds,
                    update.loss_squared_sum if outcome.accepted else None,
                    update.loss_observations if outcome.accepted else 0,
                ))
            policy.receive_feedback(round_id, feedback)
            accepted_ids = tuple(item.client_id for item in accepted_updates)
            total_invited += len(selected)
            total_accepted += len(accepted_ids)
            accepted_examples += sum(item.num_examples for item in accepted_updates)
            record = {
                "round": round_id, "simulated_start_seconds": simulated_start,
                "start_status_counts": {status: list(start_status.values()).count(status) for status in set(start_status.values())},
                "report_request": asdict(report_request), "metadata": metadata_record,
                "report_host_seconds": report_host, "candidate_ids": list(candidates),
                "decision": decision.to_dict(), "scheduler_seconds": scheduler_seconds,
                "readiness": _readiness(candidates, deadline, metadata_seconds),
                "invited_ids": list(selected), "accepted_ids": list(accepted_ids),
                "outcomes": [item.__dict__ for item in outcomes],
                "accepted_training_examples": sum(item.num_examples for item in accepted_updates),
                "accepted_training_losses": {item.client_id: item.mean_training_loss for item in accepted_updates},
                "policy_state_after_feedback": policy.state_dict(),
                "global_model_change": _model_change(before, after),
                "validation": "not evaluated per opportunity; initial/final only",
                "training_host_seconds": training_host,
                "round_host_seconds": time.perf_counter() - round_started,
                "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    final = evaluate_clients(model.state_dict(), validation_data, device=torch.device("cpu"),
                             batch_size=config.batch_size, dataloader_num_workers=0)
    write_json(output / "policy_state.json", policy.state_dict())
    write_json(output / "summary.json", {
        "method": method, "policy_name": policy.policy_name, "alpha": config.alpha,
        "rounds": rounds, "invited_updates": total_invited, "accepted_updates": total_accepted,
        "failed_updates": total_invited-total_accepted, "accepted_training_examples": accepted_examples,
        "initial_validation": initial.__dict__, "final_validation": final.__dict__,
        "total_host_seconds": time.perf_counter()-started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a bounded genuine Phase 3A baseline check")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=("random", "fedcs", "oort", "powd", "fedfair3"), required=True)
    parser.add_argument("--rounds", type=int)
    args = parser.parse_args()
    output = run(args.config.resolve(), args.method, args.rounds)
    print(json.dumps({"output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
