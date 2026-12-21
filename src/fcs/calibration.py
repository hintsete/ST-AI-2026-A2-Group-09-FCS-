"""Revision Phase 3C timing calibration, witness audit, and paired learning check."""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_prepared_femnist
from .environment import PublishedReplayEnvironment
from .federation import clone_state
from .gradient_coverage import SimilarityMatrix, collect_gradient_probe, model_state_sha256
from .model import create_model
from .reproducibility import keyed_seed, seed_global, sha256_file, write_json
from .target_accounting import RevisionAccountingLedger
from .baselines import BaselineClient, create_baseline_policy
from .capacity_reference import (
    CapacityReferenceResult, OperationalArrivals, ReferenceArchive, ReferenceGroup,
)
from .evaluation_config import (
    config_sha256, load_phase3c_learning_config, load_phase3c_timing_config,
    software_versions, source_identity,
)
from .partitioning import load_revision_partition
from .deadlines import (
    DeadlineConfig, ResourceReservation, calibrate_probe, evaluate_deadline_group,
)
from .direct_ga import RevisionFitnessState, RevisionGAConfig
from .dropout import ControlledTierDropout
from .training_runtime import _partition_dataset
from .evaluation_methods import (
    LABELS, _hash_json, _run_baseline, _run_row,
)
from .direct_scheduler import (
    RevisionScheduler, RevisionSchedulerConfig, verify_reference_witness,
)
from .rounds import ClientPublicObservation, PublicRoundObservations, model_payload_bytes


ROWS = {
    "row_a": ("selection", False, False),
    "row_b": ("accepted", False, False),
    "row_c": ("accepted", True, False),
    "row_d": ("accepted", True, True),
}
BASELINES = ("random", "fedcs", "oort", "powd", "fedfair3")


def _state_fixture(spec: Mapping[str, Any], root_seed: int, scheduler_reserve: float):
    state_seed = keyed_seed("revision-phase3c-timing-state", root_seed, spec["id"])
    rng = np.random.default_rng(state_seed)
    count = int(spec["candidate_count"])
    dimension = int(spec["vector_dimension"])
    clients = tuple(f"c{index:02d}" for index in range(count))
    vectors = rng.normal(size=(count, dimension))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = SimilarityMatrix(clients, np.clip(np.maximum(0.0, vectors @ vectors.T), 0, 1))
    mode = spec["resource_mode"]
    if mode == "light":
        upload = rng.uniform(0.04, 0.12, count)
        compute = rng.uniform(0.03, 0.10, count)
    elif mode == "competing":
        upload = rng.uniform(0.22, 0.58, count)
        compute = rng.uniform(0.08, 0.32, count)
    else:
        upload = rng.uniform(0.42, 0.78, count)
        compute = rng.uniform(0.12, 0.40, count)
    resources = {
        client: ResourceReservation(client, True, float(compute[index]), float(upload[index]))
        for index, client in enumerate(clients)
    }
    deadline = DeadlineConfig(3600, 5.0, 1.5, scheduler_reserve, 3, 0)
    observations = PublicRoundObservations(clients, {
        client: ClientPublicObservation("eligible", True, True, (), 100 + index,
                                       float(compute[index]), float(upload[index]))
        for index, client in enumerate(clients)
    })
    queues = {client: float(rng.uniform(0, 1)) for client in clients}
    identity = {
        "spec": dict(spec), "state_seed": state_seed, "clients": list(clients),
        "similarity": similarity.values.tolist(),
        "resources": {key: asdict(value) for key, value in resources.items()},
        "queues": queues, "deadline": asdict(deadline),
    }
    return clients, similarity, resources, deadline, observations, queues, identity


def _scheduler_for_fixture(spec, row, timing_config, scheduler_reserve):
    credit, repair, memory = ROWS[row]
    clients, similarity, resources, deadline, observations, queues, identity = _state_fixture(
        spec, timing_config.synthetic_state_seed, scheduler_reserve)
    scheduler = RevisionScheduler(
        config=RevisionSchedulerConfig(
            credit, repair, memory, 1.0, 128,
            timing_config.dispatch_allowance_seconds),
        ga_config=RevisionGAConfig(24, 20, 3, 0.9, 2, 1500, repair),
        deadline=deadline, reference_seed=keyed_seed("phase3c-reference", timing_config.synthetic_state_seed, spec["id"]),
        ga_seed=keyed_seed("phase3c-ga", timing_config.synthetic_state_seed, spec["id"], row),
    )
    ledger = RevisionAccountingLedger(clients, request_rate=0.1, credit_mode=credit,
                                      estimator_p0=0.5, estimator_alpha=0.2)
    ledger.virtual_queues = dict(queues)
    if memory and int(spec["preload_memory_groups"]):
        fixture_state = RevisionFitnessState(
            similarity, queues, {client: 0.5 for client in clients}, resources,
            deadline, float(spec["metadata_seconds"]), 1.0)
        groups = []
        for index in range(int(spec["preload_memory_groups"])):
            order = list(clients)
            np.random.default_rng(keyed_seed("phase3c-memory", timing_config.synthetic_state_seed,
                                             spec["id"], index)).shuffle(order)
            group = []
            for client in order:
                candidate = tuple(sorted((*group, client)))
                if evaluate_deadline_group(
                    candidate, resources, deadline,
                    metadata_seconds=float(spec["metadata_seconds"])).feasible:
                    group.append(client)
                if len(group) == 3:
                    break
            groups.append(tuple(sorted(group)))
        scheduler.archive.update(fixture_state, groups, round_id=0)
        identity["preloaded_archive_groups"] = [list(entry.group) for entry in scheduler.archive.entries]
    return scheduler, ledger, clients, similarity, resources, deadline, observations, identity


def _time_row(spec, row, timing_config, scheduler_reserve):
    scheduler, ledger, clients, similarity, resources, _, observations, identity = _scheduler_for_fixture(
        spec, row, timing_config, scheduler_reserve)
    started = time.perf_counter()
    plan = scheduler.plan_round(
        round_id=1, population=clients, similarity=similarity, resources=resources,
        metadata_seconds=float(spec["metadata_seconds"]),
        raw_requests=np.full(len(clients), 0.1), observations=observations,
        ledger=ledger, exclusion_reasons={},
        dispatch_status_at=lambda client, when: "eligible", enforce_budget=False)
    elapsed = time.perf_counter() - started
    return {
        "method": row, "scheduler_seconds": plan.scheduler_seconds,
        "external_elapsed_seconds": elapsed, "components": dict(plan.component_seconds),
        "ga_components": dict(plan.ga.audit["component_seconds"]),
        "ga_stop_reason": plan.ga.audit["stop_reason"],
        "ga_fitness_requests": plan.ga.audit["fitness_requests"],
        "candidate_count": len(clients), "reference_groups": len(plan.reference_archive.groups),
        "archive_preloaded": len(identity.get("preloaded_archive_groups", [])),
        "witness_status": plan.reference_witness.status,
        "state_sha256": _hash_json(identity),
    }, identity


def _time_baseline(spec, method, timing_config, scheduler_reserve):
    clients, _, resources, deadline, _, _, identity = _state_fixture(
        spec, timing_config.synthetic_state_seed, scheduler_reserve)
    population = tuple(BaselineClient(
        client, 100 + index, resources[client].compute_seconds,
        resources[client].upload_seconds, 1.0)
        for index, client in enumerate(clients))
    policy = create_baseline_policy(
        method, population,
        keyed_seed("phase3c-baseline", timing_config.synthetic_state_seed, spec["id"], method))
    candidates = {item.client_id: item for item in population}
    reports = {item.client_id: 1.0 + index / 100 for index, item in enumerate(population)}
    if method == "powd":
        request = policy.declare_reports(1, clients, 3)
        reports = {client: reports[client] for client in request.client_ids}
    started = time.perf_counter()
    decision = policy.prepare_selection(
        1, candidates, reports, deadline, float(spec["metadata_seconds"]))
    elapsed = time.perf_counter() - started
    return {
        "method": method, "scheduler_seconds": elapsed,
        "external_elapsed_seconds": elapsed, "components": {"baseline_selector": elapsed},
        "candidate_count": len(clients), "selected": list(decision.final_group),
        "state_sha256": _hash_json(identity),
    }, identity


def _measure_split(specs, timing_config, scheduler_reserve, split):
    records = []
    identities = {}
    for spec in specs:
        for method in (*BASELINES, *ROWS):
            function = _time_baseline if method in BASELINES else _time_row
            for repetition in range(-timing_config.warmups_per_state,
                                    timing_config.measured_repetitions):
                record, identity = function(spec, method, timing_config, scheduler_reserve)
                identities[spec["id"]] = identity
                if repetition >= 0:
                    record.update({"split": split, "state_id": spec["id"],
                                   "repetition": repetition})
                    records.append(record)
    return records, identities


def _historical_witness_audit(timing_config, output):
    source = Path(timing_config.phase3b_artifact)
    manifest = json.loads((source / "manifest.json").read_text())
    cfg = manifest["configuration"]
    prepared = load_prepared_femnist(Path(cfg["prepared_dir"]))
    partition = load_revision_partition(Path(cfg["partition_dir"]), prepared)
    population = tuple(sorted(partition.client_ids))
    environment = PublishedReplayEnvironment(
        Path(cfg["environment_path"]), population,
        mapping_seed=int(cfg["environment_mapping_seed"]))
    seed_global(int(cfg["model_seed"]))
    payload = model_payload_bytes(create_model().state_dict())
    sample_counts = partition.manifest["client_sample_counts"]
    deadline = DeadlineConfig(
        cfg["opportunity_period_seconds"], cfg["provisional_service_deadline_seconds"],
        cfg["upload_window_seconds"], cfg["provisional_scheduler_reserve_seconds"],
        cfg["client_count_limit"], cfg["report_header_bytes"])
    records = []
    for method in ROWS:
        for line in (source / method / "metrics.jsonl").read_text().splitlines():
            saved = json.loads(line)
            candidates = set(saved["candidate_ids"])
            resources = {
                client: ResourceReservation(
                    client, client in candidates,
                    environment.computation_seconds(
                        client, train_examples=int(sample_counts[client]),
                        batch_size=cfg["batch_size"], local_epochs=cfg["local_epochs"],
                        reference_batch_seconds=cfg["full_update_reference_batch_seconds"]),
                    environment.upload_seconds(client, payload),
                ) for client in population
            }
            reference_doc = saved["plan"]["reference"]
            metadata_seconds = float(saved["metadata"]["modeled_seconds"])
            groups = tuple(ReferenceGroup(
                tuple(group), ("reconstructed_from_phase3b",),
                evaluate_deadline_group(tuple(group), resources, deadline,
                                        metadata_seconds=metadata_seconds))
                for group in reference_doc["groups"])
            archive = ReferenceArchive(
                population, groups,
                tuple(group[0] for group in reference_doc["groups"] if len(group) == 1),
                int(cfg["reference_archive_seed"]) + int(saved["round"]), (),
                metadata_seconds, deadline.scheduler_reserve_seconds)
            probabilities = np.asarray(reference_doc["probabilities"], dtype=np.float64)
            service = np.asarray(reference_doc["predicted_service"], dtype=np.float64)
            reference = CapacityReferenceResult(
                archive, probabilities, service, 0.0, float(reference_doc["residual"]),
                0, bool(reference_doc["converged"]), 0.0, metadata_seconds,
                deadline.scheduler_reserve_seconds,
                bool(reference_doc["witness_valid_at_freeze"]))
            raw = np.asarray(reference_doc["raw_requests"], dtype=np.float64)
            arrivals_values = np.asarray(reference_doc["operational_arrivals"], dtype=np.float64)
            arrivals = OperationalArrivals(
                population, raw, arrivals_values, raw - arrivals_values, {},
                bool(reference_doc["witness_valid_at_freeze"]))
            scheduler_seconds = float(saved["plan"]["scheduler_seconds"])
            simulated = float(saved["simulated_start_seconds"])
            dispatch_status = {
                client: environment.current_status(client, simulated + metadata_seconds + scheduler_seconds)
                for client in population
            }
            audit = verify_reference_witness(
                reference=reference, arrivals=arrivals, resources=resources,
                deadline=deadline, metadata_seconds=metadata_seconds,
                scheduler_seconds=scheduler_seconds, dispatch_status=dispatch_status)
            records.append({
                "method": method, "round": saved["round"],
                "old_flag": bool(reference_doc["witness_valid_at_dispatch"]),
                "old_flag_semantics": "freeze_valid AND reserve_not_exceeded AND no current candidate unavailable",
                "reconstructed_status": audit.status,
                "reserve_exceeded": scheduler_seconds > deadline.scheduler_reserve_seconds + 1e-9,
                "violating_support_probability_mass": audit.violating_support_probability_mass,
                "support_probability_mass": audit.support_probability_mass,
                "scheduler_seconds": scheduler_seconds,
                "reconstruction": "complete from saved groups/probabilities/arrivals plus pinned environment/resources",
            })
    counts = {}
    for method in ROWS:
        subset = [record for record in records if record["method"] == method]
        counts[method] = {
            "rounds": len(subset), "old_invalid_flags": sum(not item["old_flag"] for item in subset),
            "reserve_excesses": sum(item["reserve_exceeded"] for item in subset),
            "reference_witness_valid": sum(item["reconstructed_status"] == "reference_witness_valid" for item in subset),
            "reference_witness_invalid": sum(item["reconstructed_status"] == "reference_witness_invalid" for item in subset),
            "unable_to_verify": sum(item["reconstructed_status"] == "unable_to_verify" for item in subset),
        }
    document = {"source_artifact": str(source), "records": records, "counts": counts,
                "offline_timing_note": "post-hoc verification adds no time to preserved runs"}
    write_json(output / "historical_witness_audit.json", document)
    return document


def run_timing(config_path: Path):
    started = time.perf_counter()
    config = load_phase3c_timing_config(config_path)
    root = Path(config.output_root)
    root.mkdir(parents=True, exist_ok=False)
    timing_dir = root / "timing"; timing_dir.mkdir()
    write_json(root / "source_snapshot.json", {
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "configuration": config.__dict__, "configuration_sha256": config_sha256(config),
        "configuration_file": str(config_path),
        "configuration_file_sha256": sha256_file(config_path),
        "software_versions": software_versions(),
    })
    historical = _historical_witness_audit(config, root)
    calibration, calibration_identities = _measure_split(
        config.calibration_states, config, config.generous_scheduler_reserve_seconds,
        "calibration")
    maximum = max(record["scheduler_seconds"] for record in calibration)
    reserve = math.ceil(
        (config.reserve_multiplier * maximum) / config.reserve_rounding_seconds - 1e-12
    ) * config.reserve_rounding_seconds
    heldout, heldout_identities = _measure_split(
        config.heldout_states, config, config.generous_scheduler_reserve_seconds,
        "heldout")
    heldout_pass = all(record["scheduler_seconds"] <= reserve + 1e-12 for record in heldout)
    service_budget_meaningful = 5.0 - reserve > 1.5
    document = {
        "rule": "ceil((1.25 * max_complete_calibration_seconds) / 0.005) * 0.005",
        "maximum_complete_calibration_scheduler_seconds": maximum,
        "reserve_multiplier": config.reserve_multiplier,
        "rounding_seconds": config.reserve_rounding_seconds,
        "calibrated_scheduler_reserve_seconds": reserve,
        "dispatch_allowance_seconds": config.dispatch_allowance_seconds,
        "calibration_records": calibration, "heldout_records": heldout,
        "calibration_state_identities": calibration_identities,
        "heldout_state_identities": heldout_identities,
        "heldout_validation_passed": heldout_pass,
        "heldout_maximum_seconds": max(record["scheduler_seconds"] for record in heldout),
        "meaningful_service_budget_rule": "D - B_sched > W",
        "meaningful_service_budget_passed": service_budget_meaningful,
        "timing_host_seconds": time.perf_counter() - started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(timing_dir / "calibration.json", document)
    write_json(timing_dir / "raw_records.json", {
        "calibration": calibration, "heldout": heldout})
    if time.perf_counter() - started > config.external_safety_seconds:
        raise TimeoutError("Phase 3C timing exceeded its predeclared sub-budget")
    return root, document, historical


def _class_diagnostic_factory(validation_data, majority_class):
    def evaluate(state):
        model = create_model().cpu(); model.load_state_dict(state, strict=True); model.eval()
        confusion = np.zeros((62, 62), dtype=np.int64)
        with torch.no_grad():
            for dataset in validation_data.values():
                for inputs, targets in DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0):
                    predictions = model(inputs).argmax(dim=1)
                    for actual, predicted in zip(targets.tolist(), predictions.tolist()):
                        confusion[int(actual), int(predicted)] += 1
        predicted = confusion.sum(axis=0)
        support = confusion.sum(axis=1)
        per_class = []
        for label in range(62):
            row = confusion[label].copy(); row[label] = 0
            top = np.argsort(-row)[:3]
            per_class.append({
                "class": label, "support": int(support[label]),
                "correct": int(confusion[label, label]),
                "accuracy": float(confusion[label, label] / support[label]) if support[label] else None,
                "top_confusions": [[int(index), int(row[index])] for index in top if row[index] > 0],
            })
        total = int(support.sum())
        return {
            "predicted_class_histogram": predicted.tolist(),
            "distinct_predicted_classes": int(np.count_nonzero(predicted)),
            "per_class": per_class, "training_majority_class": int(majority_class),
            "constant_training_majority_validation_accuracy": (
                float(support[majority_class] / total) if total else None),
            "validation_examples": total,
        }
    return evaluate


def _learning_plots(output, summaries):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for summary in summaries:
        rounds = np.arange(len(summary["validation_trajectory"]))
        axes[0].plot(rounds, [100 * row["sample_weighted_accuracy"] for row in summary["validation_trajectory"]],
                     marker="o", label=summary["method"])
        axes[1].plot(rounds, [row["loss"] for row in summary["validation_trajectory"]],
                     marker="o", label=summary["method"])
    axes[0].set(xlabel="Opportunity", ylabel="Weighted validation accuracy (%)")
    axes[1].set(xlabel="Opportunity", ylabel="Validation loss")
    for axis in axes: axis.legend()
    fig.tight_layout(); fig.savefig(output / "validation_trajectories.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for index, summary in enumerate(summaries):
        diagnostic = summary["validation_class_diagnostic_trajectory"][-1]
        axes[index].bar(np.arange(62), diagnostic["predicted_class_histogram"])
        axes[index].set(title=summary["method"], xlabel="Predicted class", ylabel="Validation predictions")
    fig.tight_layout(); fig.savefig(output / "final_predicted_class_histograms.png", dpi=180); plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4))
    for summary in summaries:
        axis.plot(range(len(summary["validation_class_diagnostic_trajectory"])),
                  [item["distinct_predicted_classes"] for item in summary["validation_class_diagnostic_trajectory"]],
                  marker="o", label=summary["method"])
    axis.set(xlabel="Opportunity", ylabel="Distinct predicted classes"); axis.legend()
    fig.tight_layout(); fig.savefig(output / "predicted_class_breadth.png", dpi=180); plt.close(fig)


def run_learning(config_path: Path, root: Path, timing: Mapping[str, Any], overall_started: float):
    started = time.perf_counter()
    config = load_phase3c_learning_config(config_path)
    reserve = float(timing["calibrated_scheduler_reserve_seconds"])
    if not timing["heldout_validation_passed"] or not timing["meaningful_service_budget_passed"]:
        raise RuntimeError("timing validation/service-budget gate failed; learning check is forbidden")
    config = replace(config, provisional_scheduler_reserve_seconds=reserve)
    output = Path(config.output_root); output.mkdir(parents=True, exist_ok=False)
    write_json(output / "resolved_config.json", config.__dict__)
    torch.set_num_threads(config.intraop_threads); torch.set_num_interop_threads(config.interop_threads)
    prepared = load_prepared_femnist(Path(config.prepared_dir))
    partition = load_revision_partition(Path(config.partition_dir), prepared)
    population = tuple(sorted(partition.client_ids))
    train_data = {client: _partition_dataset(prepared, partition, client) for client in population}
    validation_data = {writer: prepared.dataset(writer, "validation") for writer in prepared.writer_ids}
    train_counts = np.zeros(62, dtype=np.int64)
    for dataset in train_data.values(): train_counts += np.bincount(dataset.labels, minlength=62)
    majority_class = int(np.argmax(train_counts))
    class_diagnostic = _class_diagnostic_factory(validation_data, majority_class)
    environment = PublishedReplayEnvironment(
        Path(config.environment_path), population, mapping_seed=config.environment_mapping_seed)
    dropout = ControlledTierDropout.create(
        population, delta=config.controlled_dropout_delta,
        assignment_seed=config.dropout_assignment_seed, outcome_seed=config.dropout_outcome_seed)
    seed_global(config.model_seed); initial_model = create_model().cpu()
    initial_state = clone_state(initial_model.state_dict()); initial_hash = model_state_sha256(initial_model)
    payload = model_payload_bytes(initial_state)
    deadline = DeadlineConfig(
        config.opportunity_period_seconds, config.provisional_service_deadline_seconds,
        config.upload_window_seconds, reserve, config.client_count_limit,
        config.report_header_bytes)
    cfg_hash = config_sha256(config)
    def calibration_collect():
        report = collect_gradient_probe(
            model=initial_model, prepared=prepared, partition=partition,
            client_id=config.reference_client_id, probe_seed=config.probe_seed,
            maximum_examples=config.max_probe_examples, configuration_sha256=cfg_hash)
        return report.host_probe_seconds, report.model_state_sha256, report.dimension, report.tensor_payload_bytes
    calibration = calibrate_probe(config.reference_client_id, calibration_collect)
    report_payload = calibration.tensor_payload_bytes + config.report_header_bytes
    write_json(output / "manifest.json", {
        "phase": "calibration_paired_longer_development_check",
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "configuration": config.__dict__, "configuration_sha256": cfg_hash,
        "timing_artifact": config.timing_artifact,
        "timing_artifact_sha256": sha256_file(Path(config.timing_artifact)),
        "prepared_manifest_sha256": prepared.manifest_sha256,
        "partition_manifest_sha256": partition.manifest_sha256,
        "environment": environment.identity, "environment_mapping": environment.mapping_record(),
        "dropout": dropout.mapping_record(), "client_ids": list(population),
        "initial_model_sha256": initial_hash, "full_update_payload_bytes": payload,
        "probe_calibration": asdict(calibration), "training_majority_class": majority_class,
        "training_class_counts": train_counts.tolist(), "test_evaluation": "disabled and not loaded",
    })
    pairing = {
        "verified": True, "initial_model_sha256": initial_hash,
        "dropout_uniform_digest": _hash_json([[r, c, dropout.uniform(r, c)]
            for r in range(1, config.rounds + 1) for c in population]),
        "local_shuffle_digest": _hash_json([[r, c, keyed_seed(
            "revision-phase3b-local-shuffle", config.local_shuffle_seed, r, c)]
            for r in range(1, config.rounds + 1) for c in population]),
        "prospective_outcomes_exposed": False,
    }
    write_json(output / "pairing_audit.json", pairing)
    budget_file = output / "budget_projection.json"
    def first_callback(round_seconds, elapsed):
        projected = elapsed + round_seconds * (config.rounds * 2 - 1) * 1.5
        remaining_total = 900 - (time.perf_counter() - overall_started)
        document = {"first_opportunity_seconds": round_seconds, "projection_margin": 1.5,
                    "projected_learning_seconds": projected,
                    "learning_subbudget_seconds": config.maximum_execution_seconds,
                    "remaining_total_budget_seconds": remaining_total,
                    "continue": projected <= min(config.maximum_execution_seconds, remaining_total)}
        write_json(budget_file, document)
        if not document["continue"]: raise TimeoutError("Phase 3C learning projection exceeds budget")
    summaries = []
    for method in config.method_order:
        method_output = output / method; method_output.mkdir()
        write_json(method_output / "run.json", {"method": method, "label": LABELS[method],
                   "policy_seed": config.method_policy_seeds[method],
                   "initial_model_sha256": initial_hash, "scheduler_reserve_seconds": reserve})
        if method == "random":
            summary = _run_baseline(
                method=method, config=config, output=method_output, prepared=prepared,
                partition=partition, population=population, train_data=train_data,
                validation_data=validation_data, environment=environment, dropout=dropout,
                initial_state=initial_state, deadline=deadline, payload=payload,
                first_op_callback=first_callback, validation_diagnostic=class_diagnostic)
        else:
            summary = _run_row(
                method=method, config=config, output=method_output, prepared=prepared,
                partition=partition, population=population, train_data=train_data,
                validation_data=validation_data, environment=environment, dropout=dropout,
                initial_state=initial_state, deadline=deadline, payload=payload,
                calibration=calibration, report_payload=report_payload,
                validation_diagnostic=class_diagnostic)
        summaries.append(summary)
    if time.perf_counter() - started > config.maximum_execution_seconds:
        raise TimeoutError("Phase 3C learning exceeded its sub-budget")
    if time.perf_counter() - overall_started > 900:
        raise TimeoutError("Phase 3C total exceeded 15 minutes")
    _learning_plots(output, summaries)
    write_json(output / "aggregates.json", {
        "methods": summaries, "scheduler_reserve_seconds": reserve,
        "learning_host_seconds": time.perf_counter() - started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen Revision Phase 3C")
    parser.add_argument("--timing-config", type=Path, required=True)
    parser.add_argument("--learning-config", type=Path, required=True)
    parser.add_argument("--resume-root", type=Path,
                        help="Resume only the not-yet-started learning check from a preserved timing artifact")
    args = parser.parse_args()
    if args.resume_root is None:
        overall = time.perf_counter()
        root, timing, _ = run_timing(args.timing_config.resolve())
    else:
        root = args.resume_root.resolve()
        timing = json.loads((root / "timing" / "calibration.json").read_text())
        overall = time.perf_counter() - float(timing["timing_host_seconds"])
    learning = run_learning(args.learning_config.resolve(), root, timing, overall)
    write_json(root / "completion.json", {
        "timing_seconds": timing["timing_host_seconds"],
        "total_seconds": time.perf_counter() - overall,
        "learning_output": str(learning),
        "resumed_after_prelearning_config_validation_failure": args.resume_root is not None,
    })
    print(json.dumps({"output_root": str(root), "learning_output": str(learning)}, indent=2))


if __name__ == "__main__":
    main()
