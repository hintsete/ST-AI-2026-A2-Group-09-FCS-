"""Bounded Shakespeare readiness checks for the revision scheduler."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import resource
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterator, Mapping

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from . import training_runtime as phase3a
from . import evaluation_methods as phase3b
from .environment import PublishedReplayEnvironment
from .federation import clone_state, evaluate_clients as shared_evaluate, train_client as shared_train
from .gradient_coverage import model_state_sha256
from .reproducibility import seed_global, sha256_file, write_json
from .evaluation_config import Phase3BConfig, config_sha256, software_versions, source_identity
from .deadlines import DeadlineConfig, ProbeCalibration, calibrate_probe
from .dropout import ControlledTierDropout
from .evaluation_methods import BASELINES, GREEDY_CREDITS, LABELS, ROWS, _run_baseline, _run_row, method_seed
from .extended_baselines import EXTENDED_POLICIES
from .shakespeare_data import (
    RevisionShakespeareData,
    ShakespearePartition,
    collect_shakespeare_gradient_probe,
    load_shakespeare_partition,
    prepare_shakespeare_partition,
)
from .rounds import model_payload_bytes
from .shakespeare import ShakespeareCNN, calibrate_shakespeare, majority_character_baseline


def _fresh(root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root.resolve() / f"revision-shakespeare-readiness-{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("unsupported Shakespeare readiness configuration")
    if config["methods"] != ["random", "fedcs", "oort", "powd", "fedfair3", "row_a", "row_b", "row_c", "row_d"]:
        raise ValueError("readiness check requires the nine frozen methods")
    if config["pilot_opportunities"] != 24 or config["pilot_alpha"] != 0.5 or config["controlled_dropout_delta"] != 0.3:
        raise ValueError("pilot scope changed")
    if config["maximum_total_experimental_seconds"] != 900 or config["maximum_peak_rss_mib"] != 4096:
        raise ValueError("bounded execution limits changed")
    return config


def _factory(class_count: int):
    return lambda: ShakespeareCNN(class_count)


@contextlib.contextmanager
def _text_workload(class_count: int) -> Iterator[None]:
    """Inject only workload primitives; selection and accounting remain untouched."""
    factory = _factory(class_count)
    old = {
        "p3a_create": phase3a.create_model,
        "p3b_create": phase3b.create_model,
        "p3b_train": phase3b.train_client,
        "p3b_eval": phase3b.evaluate_clients,
        "p3b_probe": phase3b.collect_gradient_probe,
    }

    def train(*args, **kwargs):
        kwargs["model_factory"] = factory
        return shared_train(*args, **kwargs)

    def evaluate(*args, **kwargs):
        kwargs["model_factory"] = factory
        return shared_evaluate(*args, **kwargs)

    phase3a.create_model = factory
    phase3b.create_model = factory
    phase3b.train_client = train
    phase3b.evaluate_clients = evaluate
    phase3b.collect_gradient_probe = collect_shakespeare_gradient_probe
    try:
        yield
    finally:
        phase3a.create_model = old["p3a_create"]
        phase3b.create_model = old["p3b_create"]
        phase3b.train_client = old["p3b_train"]
        phase3b.evaluate_clients = old["p3b_eval"]
        phase3b.collect_gradient_probe = old["p3b_probe"]


def _forward_calibration(data: RevisionShakespeareData, batch_size: int, learning_rate: float) -> dict[str, Any]:
    del learning_rate
    client = data.prepared.writer_ids[0]
    inputs, targets = (tensor[:batch_size] for tensor in data.prepared.dataset(client, "train").tensors)
    torch.manual_seed(58110)
    model = ShakespeareCNN(data.class_count).eval()
    values = []
    with torch.no_grad():
        for step in range(20):
            started = time.perf_counter()
            nn.functional.cross_entropy(model(inputs), targets)
            elapsed = time.perf_counter() - started
            if step >= 4:
                values.append(elapsed)
    return {
        "reference_batch_seconds": median(values), "raw_timing_seconds": values,
        "warmup_batches": 4, "batch_size": batch_size, "reference_client": client,
        "semantics": "forward-only current-full-loss reference-host batch time mapped by device ratio",
    }


def _phase_config(raw: dict[str, Any], *, rounds: int, seeds: Mapping[str, int],
                  full_batch_seconds: float, forward_seconds: float,
                  method_order: list[str]) -> Phase3BConfig:
    shared_row_seed = int(seeds["row_shared"])
    policy = {
        "random": int(seeds.get("random", shared_row_seed + 1)),
        "fedcs": int(seeds.get("fedcs", shared_row_seed + 2)),
        "oort": int(seeds.get("oort", shared_row_seed + 3)),
        "powd": int(seeds.get("powd", shared_row_seed + 4)),
        "fedfair3": int(seeds.get("fedfair3", shared_row_seed + 5)),
        "row_a": shared_row_seed, "row_b": shared_row_seed,
        "row_c": shared_row_seed, "row_d": shared_row_seed,
    }
    policy.update({method: shared_row_seed for method in method_order if method in GREEDY_CREDITS})
    policy.update({method: method_seed(method, seeds) for method in method_order if method in EXTENDED_POLICIES})
    return Phase3BConfig(
        schema_version=1, prepared_dir=raw["prepared_dir"], partition_dir=raw["partition_alpha05_dir"],
        environment_path=raw["environment_path"], output_root=raw["output_root"], alpha=0.5,
        rounds=rounds, method_order=method_order, model_seed=int(seeds["model"]),
        environment_mapping_seed=int(seeds["environment"]),
        dropout_assignment_seed=int(seeds["dropout_assignment"]),
        dropout_outcome_seed=int(seeds["dropout_outcome"]), local_shuffle_seed=int(seeds["local_shuffle"]),
        probe_seed=int(seeds["probe"]), method_policy_seeds=policy,
        reference_archive_seed=int(seeds["reference"]),
        controlled_dropout_delta=float(raw["controlled_dropout_delta"]),
        reference_client_id="shakespeare_revision_client_000",
        max_probe_examples=int(raw["max_probe_examples"]),
        opportunity_period_seconds=float(raw["opportunity_period_seconds"]),
        provisional_service_deadline_seconds=float(raw["service_deadline_seconds"]),
        upload_window_seconds=float(raw["upload_window_seconds"]),
        provisional_scheduler_reserve_seconds=float(raw["scheduler_reserve_seconds"]),
        client_count_limit=int(raw["client_count_limit"]), report_header_bytes=int(raw["report_header_bytes"]),
        report_serialization_convention=raw["report_serialization_convention"],
        full_update_reference_batch_seconds=float(full_batch_seconds),
        forward_report_reference_batch_seconds=float(forward_seconds),
        learning_rate=float(raw["learning_rate"]), batch_size=int(raw["batch_size"]),
        local_epochs=int(raw["local_epochs"]), request_rate=float(raw["request_rate"]),
        coverage_weight=float(raw["coverage_weight"]), estimator_p0=float(raw["estimator_p0"]),
        estimator_alpha=float(raw["estimator_alpha"]), ga_population_size=int(raw["ga_population_size"]),
        ga_generations=int(raw["ga_generations"]), ga_tournament_size=int(raw["ga_tournament_size"]),
        ga_crossover_probability=float(raw["ga_crossover_probability"]), ga_elites=int(raw["ga_elites"]),
        ga_max_fitness_requests=int(raw["ga_max_fitness_requests"]), archive_cap=int(raw["archive_cap"]),
        intraop_threads=int(raw["intraop_threads"]), interop_threads=int(raw["interop_threads"]),
        dataloader_workers=int(raw["dataloader_workers"]),
        maximum_execution_seconds=float(raw["maximum_total_experimental_seconds"]),
        maximum_peak_rss_mib=float(raw["maximum_peak_rss_mib"]),
        exact_group_inspection_limit=int(raw["exact_group_inspection_limit"]),
    )


def _class_diagnostic(data: RevisionShakespeareData, validation: Mapping[str, Any], state) -> dict[str, Any]:
    model = ShakespeareCNN(data.class_count)
    model.load_state_dict(state, strict=True)
    model.eval()
    predictions = []
    with torch.no_grad():
        for dataset in validation.values():
            for inputs, _ in DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0):
                predictions.extend(model(inputs).argmax(dim=1).tolist())
    counts = np.bincount(predictions, minlength=data.class_count)
    return {
        "predicted_token_breadth": int(np.count_nonzero(counts)),
        "most_frequent_predicted_token_share": float(counts.max() / counts.sum()),
        "predicted_token_counts": counts.tolist(),
    }


def _target_reach(trajectory: list[dict[str, Any]], target: float, sustain: int) -> int | None:
    values = [row["sample_weighted_accuracy"] for row in trajectory[1:]]
    for index in range(len(values) - sustain + 1):
        if all(value >= target for value in values[index:index + sustain]):
            return index + 1
    return None


def _augment(output: Path, summary: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    summary = dict(summary)
    final_target = "validation_target_accuracy" in raw
    target = raw["validation_target_accuracy"] if final_target else raw["historical_diagnostic_validation_target"]
    sustain = raw["validation_target_sustain"] if final_target else raw["historical_diagnostic_target_sustain"]
    summary["validation_target"] = {
        "accuracy": target,
        "sustain": sustain,
        "status": "frozen final endpoint" if final_target else "historical recipe diagnostic only; not frozen for a final study",
        "first_restricted_opportunity": _target_reach(
            summary["validation_trajectory"], target, sustain),
    }
    # Backward-compatible label retained for the preserved readiness artifact.
    if not final_target:
        summary["historical_diagnostic_target"] = summary["validation_target"]
    summary["candidate_diagnostics"] = {
        "counts": [record["candidate_count"] for record in records],
        "mean": float(np.mean([record["candidate_count"] for record in records])),
        "rounds_with_multiple_feasible_groups": sum(
            int(record["competition"].get("competing_maximal_feasible_groups", False))
            for record in records),
    }
    summary["reserve_check"] = {
        "scheduler_reserve_seconds": raw["scheduler_reserve_seconds"],
        "exceeded_rounds": summary["scheduler_reserve_exceeded"],
        "supported_in_this_bounded_run": summary["scheduler_reserve_exceeded"] == 0,
    }
    if summary["method"] in ROWS or summary["method"] in GREEDY_CREDITS:
        summary["witness_check"] = {
            "invalidations": summary["witness_invalidations"],
            "unable_to_verify": summary["witness_unable_to_verify"],
        }
        ledger = json.loads((output / "accounting.json").read_text())
        clients = ledger["participation"]["clients"]
        raw_requests = sum(float(value["accumulated_requests"]) for value in clients.values())
        contributions = sum(float(value["accepted_contributions"]) for value in clients.values())
        raw_balances = sum(float(value["signed_balance"]) for value in clients.values())
        operational_requests = sum(float(value) for value in ledger["cumulative_operational_requests"].values())
        operational_balances = sum(float(value) for value in ledger["operational_signed_balances"].values())
        withheld = raw_requests - operational_requests
        summary["accounting_identity_check"] = {
            "raw_balance_error": raw_balances - (raw_requests - contributions),
            "operational_balance_error": operational_balances - (operational_requests - contributions),
            "withheld_error": summary["withheld_demand_total"] - withheld,
            "passed": all(abs(value) <= 1e-9 for value in (
                raw_balances - (raw_requests - contributions),
                operational_balances - (operational_requests - contributions),
                summary["withheld_demand_total"] - withheld)),
        }
    else:
        summary["witness_check"] = "not applicable to baseline adapter"
        summary["accounting_identity_check"] = "not applicable; baseline keeps shadow accepted counts only"
    write_json(output / "summary.json", summary)
    return summary


def _run_method(*, method: str, config: Phase3BConfig, raw: dict[str, Any], root: Path,
                data: RevisionShakespeareData, partition: ShakespearePartition,
                calibration: Any, report_payload: int, output_override: Path | None = None,
                final_state_callback: Any = None, aco_config: Any = None,
                post_dispatch_timing: Any = None) -> dict[str, Any]:
    population = tuple(sorted(partition.client_ids))
    train = {client: data.synthetic_dataset(partition.sources_for(client)) for client in population}
    validation = {role: data.prepared.dataset(role, "validation") for role in data.prepared.writer_ids}
    environment = PublishedReplayEnvironment(Path(config.environment_path), population, mapping_seed=config.environment_mapping_seed)
    if environment.document.get("provider_kind") != "published_replay":
        raise RuntimeError("Shakespeare readiness requires published processed replay")
    dropout = ControlledTierDropout.create(
        population, delta=config.controlled_dropout_delta,
        assignment_seed=config.dropout_assignment_seed, outcome_seed=config.dropout_outcome_seed)
    seed_global(config.model_seed)
    model = ShakespeareCNN(data.class_count).cpu()
    initial = clone_state(model.state_dict())
    payload = model_payload_bytes(initial)
    deadline = DeadlineConfig(
        config.opportunity_period_seconds, config.provisional_service_deadline_seconds,
        config.upload_window_seconds, config.provisional_scheduler_reserve_seconds,
        config.client_count_limit, config.report_header_bytes)
    output = output_override if output_override is not None else root / method
    if output_override is None:
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        raise RuntimeError("precreated resumable run directory is missing")
    write_json(output / "run.json", {
        "method": method, "label": LABELS[method], "test_evaluation": "disabled and not loaded",
        "configuration": asdict(config), "configuration_sha256": config_sha256(config),
        "initial_model_sha256": model_state_sha256(model), "full_update_payload_bytes": payload,
        "partition_manifest_sha256": partition.manifest_sha256,
        "environment_mapping": environment.mapping_record(), "dropout_tiers": dropout.mapping_record(),
        "imported_fcs_path": str(Path(__file__).resolve().parent),
    })
    diagnostic = lambda state: _class_diagnostic(data, validation, state)
    if method in BASELINES or method in EXTENDED_POLICIES:
        summary = _run_baseline(
            method=method, config=config, output=output, prepared=data, partition=partition,
            population=population, train_data=train, validation_data=validation,
            environment=environment, dropout=dropout, initial_state=initial, deadline=deadline,
            payload=payload, first_op_callback=lambda *_: None, validation_diagnostic=diagnostic,
            final_state_callback=final_state_callback, calibration=calibration,
            post_dispatch_timing=post_dispatch_timing)
    else:
        summary = _run_row(
            method=method, config=config, output=output, prepared=data, partition=partition,
            population=population, train_data=train, validation_data=validation,
            environment=environment, dropout=dropout, initial_state=initial, deadline=deadline,
            payload=payload, calibration=calibration, report_payload=report_payload,
            validation_diagnostic=diagnostic, final_state_callback=final_state_callback,
            aco_config=aco_config, post_dispatch_timing=post_dispatch_timing)
    return _augment(output, summary, raw)


def run(config_path: Path, *, resume_root: Path | None = None) -> Path:
    started = time.perf_counter()
    raw = _read_config(config_path)
    torch.set_num_threads(int(raw["intraop_threads"]))
    torch.set_num_interop_threads(int(raw["interop_threads"]))
    data = RevisionShakespeareData(Path(raw["prepared_dir"]))
    partitions = {
        "0.1": prepare_shakespeare_partition(
            data, Path(raw["partition_alpha01_dir"]), alpha=0.1,
            partition_seed=int(raw["partition_seeds"]["0.1"]),
            minimum_examples=int(raw["partition_minimum_examples"]),
            maximum_attempts=int(raw["partition_maximum_attempts"])),
        "0.5": prepare_shakespeare_partition(
            data, Path(raw["partition_alpha05_dir"]), alpha=0.5,
            partition_seed=int(raw["partition_seeds"]["0.5"]),
            minimum_examples=int(raw["partition_minimum_examples"]),
            maximum_attempts=int(raw["partition_maximum_attempts"])),
    }
    partition = partitions["0.5"]
    if resume_root is None:
        full = calibrate_shakespeare(data.prepared, batch_size=int(raw["batch_size"]), learning_rate=float(raw["learning_rate"]))
        forward = _forward_calibration(data, int(raw["batch_size"]), float(raw["learning_rate"]))
        calibration_model = ShakespeareCNN(data.class_count)
        reference = partition.client_ids[0]
        probe_hash = "shakespeare-readiness-calibration-v1"

        def collect():
            report = collect_shakespeare_gradient_probe(
                model=calibration_model, prepared=data, partition=partition, client_id=reference,
                probe_seed=int(raw["smoke_seeds"]["probe"]), maximum_examples=int(raw["max_probe_examples"]),
                configuration_sha256=probe_hash)
            return report.host_probe_seconds, report.model_state_sha256, report.dimension, report.tensor_payload_bytes
        probe = calibrate_probe(reference, collect)
        report_payload = probe.tensor_payload_bytes + int(raw["report_header_bytes"])
        root = _fresh(Path(raw["output_root"]))
        write_json(root / "manifest.json", {
        "phase": "shakespeare_data_bounded_readiness", "development_only": True,
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "configuration_file": str(config_path), "configuration_file_sha256": sha256_file(config_path),
        "software_versions": software_versions(), "prepared_manifest_sha256": data.manifest_sha256,
        "partition_manifests": {key: value.manifest_sha256 for key, value in partitions.items()},
        "partition_seeds_frozen_before_training": raw["partition_seeds"],
        "full_update_calibration": full, "forward_report_calibration": forward,
        "probe_calibration": asdict(probe), "full_update_payload_bytes": full["payload_bytes"],
        "probe_payload_bytes": report_payload, "majority_character_reference": majority_character_baseline(data.prepared),
        "limits": {"seconds": raw["maximum_total_experimental_seconds"], "peak_rss_mib": raw["maximum_peak_rss_mib"]},
        "test_evaluation": "disabled and not loaded",
        })
        status = {"stage": "smoke", "completed": [], "errors": []}
        write_json(root / "status.json", status)
    else:
        root = resume_root.resolve()
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["configuration_file_sha256"] != sha256_file(config_path):
            raise RuntimeError("resume configuration differs from preserved artifact")
        full = manifest["full_update_calibration"]
        forward = manifest["forward_report_calibration"]
        probe = ProbeCalibration(**manifest["probe_calibration"])
        status = json.loads((root / "status.json").read_text())
        status["stage"] = "resuming_smoke"
        write_json(root / "status.json", status)
    report_payload = probe.tensor_payload_bytes + int(raw["report_header_bytes"])
    smoke_root = root / "smoke"
    smoke_root.mkdir(exist_ok=True)
    smoke_config = _phase_config(
        raw, rounds=int(raw["smoke_opportunities"]), seeds=raw["smoke_seeds"],
        full_batch_seconds=full["reference_batch_seconds"],
        forward_seconds=forward["reference_batch_seconds"], method_order=list(raw["methods"]))
    smoke_summaries = []
    with _text_workload(data.class_count):
        for method in raw["methods"]:
            try:
                method_root = smoke_root / method
                if (method_root / "summary.json").exists():
                    summary = _augment(
                        method_root, json.loads((method_root / "summary.json").read_text()), raw)
                else:
                    summary = _run_method(
                        method=method, config=smoke_config, raw=raw, root=smoke_root,
                        data=data, partition=partition, calibration=probe, report_payload=report_payload)
                smoke_summaries.append(summary)
                if f"smoke/{method}" not in status["completed"]:
                    status["completed"].append(f"smoke/{method}")
                write_json(root / "status.json", status)
            except Exception as error:
                status["errors"].append({"run": f"smoke/{method}", "type": type(error).__name__, "message": str(error)})
                status["stage"] = "stopped_after_smoke_error"
                write_json(root / "status.json", status)
                raise
    smoke_elapsed = time.perf_counter() - started + sum(item["total_host_seconds"] for item in smoke_summaries)
    by_method = {item["method"]: item["total_host_seconds"] for item in smoke_summaries}
    projected_pilot = raw["runtime_projection_margin"] * sum(
        by_method[method] / raw["smoke_opportunities"] * raw["pilot_opportunities"] * 2
        for method in ("random", "row_d"))
    projection = {
        "elapsed_through_smoke_seconds": smoke_elapsed,
        "method_smoke_seconds": by_method,
        "projected_remaining_pilot_seconds_with_margin": projected_pilot,
        "projected_total_seconds": smoke_elapsed + projected_pilot,
        "budget_seconds": raw["maximum_total_experimental_seconds"],
        "continue": smoke_elapsed + projected_pilot <= raw["maximum_total_experimental_seconds"],
    }
    write_json(root / "runtime_projection.json", projection)
    if not projection["continue"]:
        status["stage"] = "manual_pilot_required_projection_exceeds_budget"
        write_json(root / "status.json", status)
        return root
    status["stage"] = "pilot"
    write_json(root / "status.json", status)
    pilots = []
    with _text_workload(data.class_count):
        for block in raw["pilot_seed_blocks"]:
            block_root = root / "pilot" / f"replicate-{block['replicate']}"
            block_root.mkdir(parents=True)
            config = _phase_config(
                raw, rounds=int(raw["pilot_opportunities"]), seeds=block,
                full_batch_seconds=full["reference_batch_seconds"],
                forward_seconds=forward["reference_batch_seconds"], method_order=["random", "row_d"])
            for method in ("random", "row_d"):
                completed_key = f"pilot/{block['replicate']}/{method}"
                method_root = block_root / method
                if completed_key in status["completed"] and (method_root / "summary.json").exists():
                    summary = json.loads((method_root / "summary.json").read_text())
                    summary["replicate"] = block["replicate"]
                    pilots.append(summary)
                    continue
                if time.perf_counter() - started > raw["maximum_total_experimental_seconds"]:
                    raise TimeoutError("Shakespeare readiness exceeded 900 seconds")
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 > raw["maximum_peak_rss_mib"]:
                    raise MemoryError("Shakespeare readiness exceeded 4096 MiB peak RSS")
                summary = _run_method(
                    method=method, config=config, raw=raw, root=block_root,
                    data=data, partition=partition, calibration=probe, report_payload=report_payload)
                summary["replicate"] = block["replicate"]
                pilots.append(summary)
                status["completed"].append(completed_key)
                write_json(root / "status.json", status)
    status["stage"] = "complete"
    status["total_host_seconds"] = time.perf_counter() - started
    status["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    write_json(root / "status.json", status)
    write_json(root / "results.json", {
        "smoke": smoke_summaries, "pilot": pilots, "runtime_projection": projection,
        "readiness_classification": "Ready for a separately frozen manual evaluation",
        "claim_limit": "bounded development evidence only; no scheduler advantage claim",
    })
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-root", type=Path)
    args = parser.parse_args()
    root = run(args.config.resolve(), resume_root=args.resume_root)
    print(json.dumps({"output_dir": str(root)}, indent=2))


if __name__ == "__main__":
    main()
