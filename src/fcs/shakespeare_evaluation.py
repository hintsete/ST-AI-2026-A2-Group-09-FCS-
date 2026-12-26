"""Frozen, resumable manual runner for the Shakespeare revision evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import yaml

import fcs
from .environment import PublishedReplayEnvironment
from .federation import evaluate_clients
from .reproducibility import sha256_file, write_json
from .evaluation_config import software_versions, source_identity
from .deadlines import PostDispatchTiming, ProbeCalibration
from .femnist_evaluation import _analysis as _shared_analysis, _digest, _experiment_fields, _rankdata, _study_methods, build_plan
from .evaluation_methods import BASELINES
from .extended_baselines import EXTENDED_POLICIES
from .shakespeare_data import RevisionShakespeareData, load_shakespeare_partition
from .shakespeare_runtime import _phase_config, _run_method, _text_workload
from .shakespeare import ShakespeareCNN


METHODS = ("random", "fedcs", "oort", "powd", "fedfair3",
           "row_a", "row_b", "row_c", "row_d")
CONFIG_KEYS = {
    "schema_version", "study_id", "development_selection_disclosed", "readiness_manifest_sha256",
    "prepared_dir", "partitions", "environment_path", "output_root", "smoke_output_root",
    "alphas", "dropout_means", "methods", "horizon_opportunities",
    "opportunity_period_seconds", "service_deadline_seconds", "upload_window_seconds",
    "scheduler_reserve_seconds", "dispatch_allowance_seconds", "client_count_limit",
    "report_header_bytes", "report_serialization_convention",
    "full_update_reference_batch_seconds", "forward_report_reference_batch_seconds",
    "probe_reference_seconds", "full_update_payload_bytes", "probe_payload_bytes",
    "learning_rate", "batch_size", "local_epochs", "server_momentum", "request_rate",
    "coverage_weight", "estimator_p0", "estimator_alpha", "reference_client_id",
    "max_probe_examples", "ga_population_size", "ga_generations", "ga_tournament_size",
    "ga_crossover_probability", "ga_elites", "ga_max_fitness_requests", "archive_cap",
    "exact_group_inspection_limit", "intraop_threads", "interop_threads",
    "dataloader_workers", "validation_target_accuracy", "validation_target_sustain",
    "bootstrap_resamples", "tie_tolerance", "final_test_evaluation", "seed_search_scope",
    "seed_blocks", "smoke",
}


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != CONFIG_KEYS:
        raise ValueError("Shakespeare final configuration differs from the frozen schema")
    if value["schema_version"] != 1 or tuple(value["methods"]) != METHODS:
        raise ValueError("unsupported schema or method order")
    if value["development_selection_disclosed"] is not True:
        raise ValueError("inspected development evidence must be disclosed")
    if value["alphas"] != [0.1, 0.5] or value["dropout_means"] != [0.1, 0.3, 0.5]:
        raise ValueError("the six conditions are frozen")
    if value["horizon_opportunities"] != 48 or len(value["seed_blocks"]) != 20:
        raise ValueError("final evaluation requires 48 opportunities and 20 paired blocks")
    if value["validation_target_accuracy"] != 0.25 or value["validation_target_sustain"] != 3:
        raise ValueError("Shakespeare target endpoint changed")
    if value["final_test_evaluation"] is not True or value["server_momentum"] != 0.0:
        raise ValueError("final test or ordinary FedAvg contract changed")
    if (value["scheduler_reserve_seconds"], value["service_deadline_seconds"],
            value["upload_window_seconds"], value["client_count_limit"]) != (0.740, 5.0, 1.5, 3):
        raise ValueError("physical settings differ from the frozen contract")
    if (value["full_update_payload_bytes"], value["probe_payload_bytes"]) != (165896, 34056):
        raise ValueError("text payload identity changed")
    if (value["intraop_threads"], value["interop_threads"], value["dataloader_workers"]) != (2, 1, 0):
        raise ValueError("CPU execution settings changed")
    if value["smoke"]["opportunities"] != 2 or value["smoke"]["final_test_evaluation"] is not False:
        raise ValueError("smoke must remain two opportunities with test disabled")
    if [int(block["replicate"]) for block in value["seed_blocks"]] != list(range(1, 21)):
        raise ValueError("replicate IDs must be 1..20")
    final_roots = [seed for block in value["seed_blocks"] for key, seed in block.items() if key != "replicate"]
    smoke_roots = [seed for key, seed in value["smoke"]["seeds"].items() if key != "replicate"]
    if len(final_roots) != len(set(final_roots)) or set(final_roots) & set(smoke_roots):
        raise ValueError("final roots repeat or overlap smoke roots")
    return value


def _source_hashes() -> dict[str, str]:
    names = (
        "federation.py", "gradient_coverage.py", "target_accounting.py",
        "baselines.py", "extended_baselines.py", "capacity_reference.py", "deadlines.py",
        "direct_ga.py", "dropout.py", "training_runtime.py",
        "evaluation_methods.py", "direct_scheduler.py", "shakespeare_data.py",
        "shakespeare_runtime.py", "shakespeare_evaluation.py", "shakespeare.py", "femnist_evaluation.py",
    )
    root = Path(__file__).resolve().parent
    return {name: sha256_file(root / name) for name in names}


def _data_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    data = RevisionShakespeareData(Path(config["prepared_dir"]))
    return {
        "prepared_manifest_sha256": data.manifest_sha256,
        "prepared_payload_sha256": sha256_file(Path(config["prepared_dir"]) / "examples.npz"),
        "partition_manifest_sha256": {
            alpha: load_shakespeare_partition(Path(path), data).manifest_sha256
            for alpha, path in config["partitions"].items()},
        "environment_sha256": sha256_file(Path(config["environment_path"])),
        "readiness_manifest_sha256": config["readiness_manifest_sha256"],
    }


def _plan_identity(config: Mapping[str, Any], plan: list[dict[str, Any]], smoke: bool) -> dict[str, Any]:
    return {
        "study_id": config["study_id"], "smoke": smoke,
        **_experiment_fields(plan),
        "configuration_sha256": _digest(config), "plan_sha256": _digest(plan),
        "source_sha256": _source_hashes(), "data_identity": _data_identity(config),
        "expected_runs": len(plan), "expected_method_opportunities": sum(run["rounds"] for run in plan),
    }


def audit_replay_support(config: Mapping[str, Any]) -> dict[str, Any]:
    data = RevisionShakespeareData(Path(config["prepared_dir"]))
    partition = load_shakespeare_partition(Path(config["partitions"]["0.5"]), data)
    population = tuple(sorted(partition.client_ids))
    rows = []
    for block in config["seed_blocks"]:
        environment = PublishedReplayEnvironment(
            Path(config["environment_path"]), population, mapping_seed=int(block["environment"]))
        counts, exhausted = [], []
        for opportunity in range(48):
            status = [environment.current_status(client, opportunity * config["opportunity_period_seconds"])
                      for client in population]
            counts.append(sum(value == "eligible" for value in status))
            exhausted.append(sum(value == "trace_exhausted" for value in status))
        rows.append({
            "replicate": int(block["replicate"]), "nonempty_opportunities": sum(value > 0 for value in counts),
            "multi_eligible_opportunities": sum(value >= 2 for value in counts),
            "eligible_client_opportunities": sum(counts),
            "last_12_eligible_client_opportunities": sum(counts[-12:]),
            "final_exhausted_clients": exhausted[-1],
        })
    useful = all(row["nonempty_opportunities"] >= 36 and row["last_12_eligible_client_opportunities"] > 0
                 for row in rows)
    return {
        "source": "published processed replay metadata only; no training and no trace wrapping",
        "horizon": 48, "prospective_rule": "at least 36/48 nonempty and positive eligible support in final 12",
        "all_mappings_useful_at_48": useful, "rows": rows,
    }


def initialize_root(root: Path, config_path: Path, config: Mapping[str, Any],
                    plan: list[dict[str, Any]], smoke: bool, resume: bool) -> None:
    identity = _plan_identity(config, plan, smoke)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text())
        if current["plan_identity"] != identity:
            raise RuntimeError("existing Shakespeare output root is incompatible and preserved")
        if not resume:
            raise RuntimeError("output root exists; inspect it and pass --resume")
        return
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("nonempty output root lacks a compatible manifest and is preserved")
    root.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {
        "plan_identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "configuration_file": str(config_path.resolve()),
        "configuration_file_sha256": sha256_file(config_path), "configuration": dict(config),
        "protocol_file": "docs/paper_evidence/EVALUATION_AND_STATISTICS.md",
        "protocol_sha256": sha256_file(Path("docs/paper_evidence/EVALUATION_AND_STATISTICS.md")),
        "dropout_audit_file": "docs/paper_evidence/DATA_MODELS_AND_RESOURCES.md",
        "dropout_audit_sha256": sha256_file(Path("docs/paper_evidence/DATA_MODELS_AND_RESOURCES.md")),
        "imported_package_path": str(Path(fcs.__file__).resolve()),
        "software_versions": software_versions(),
        "test_evaluation": "disabled for smoke" if smoke else "once at final checkpoint per completed run",
    })
    write_json(root / "plan.json", {"identity": identity, "runs": plan,
                                     "replay_support": audit_replay_support(config)})


def _probe_calibration(config: Mapping[str, Any]) -> ProbeCalibration:
    return ProbeCalibration(
        client_id=config["reference_client_id"], warmup_count=2,
        raw_timing_seconds=(float(config["probe_reference_seconds"]),),
        median_host_seconds=float(config["probe_reference_seconds"]),
        model_state_sha256="frozen-readiness-calibration-see-root-manifest",
        representation_dimension=int(config["probe_payload_bytes"] // 4),
        tensor_payload_bytes=int(config["probe_payload_bytes"]),
    )


def _run_one(config: Mapping[str, Any], spec: Mapping[str, Any], output: Path) -> dict[str, Any]:
    data = RevisionShakespeareData(Path(config["prepared_dir"]))
    partition = load_shakespeare_partition(Path(spec["partition_dir"]), data)
    run_raw = dict(config)
    stress = spec.get("deadline_pressure")
    if stress:
        run_raw.update({key: stress[key] for key in ("service_deadline_seconds", "upload_window_seconds")})
    run_raw.update({
        "controlled_dropout_delta": float(spec["dropout_mean"]),
        "partition_alpha05_dir": str(spec["partition_dir"]),
        "maximum_total_experimental_seconds": 1.0e12,
        "maximum_peak_rss_mib": 1.0e12,
    })
    cfg = _phase_config(
        run_raw, rounds=int(spec["rounds"]), seeds=spec["seeds"],
        full_batch_seconds=float(config["full_update_reference_batch_seconds"]),
        forward_seconds=float(config["forward_report_reference_batch_seconds"]),
        method_order=list(_study_methods(greedy_ablation=spec.get("greedy_ablation"),
                                        extended_baselines=spec.get("extended_baselines"),
                                        deadline_pressure=bool(stress))))
    # The generic helper consumes this condition-specific setting.
    object.__setattr__(cfg, "controlled_dropout_delta", float(spec["dropout_mean"]))
    calibration = _probe_calibration(config)

    def finalize(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        checkpoint = output / "checkpoint-final.pt"
        torch.save({"model_state": state, "run_id": spec["run_id"]}, checkpoint)
        result: dict[str, Any] = {"final_checkpoint_sha256": sha256_file(checkpoint)}
        if spec["test_evaluation"]:
            test = {role: data.prepared.dataset(role, "test") for role in data.prepared.writer_ids}
            metrics = evaluate_clients(
                state, test, device=torch.device("cpu"), batch_size=cfg.batch_size,
                dataloader_num_workers=0, model_factory=lambda: ShakespeareCNN(data.class_count))
            result["final_test"] = metrics.__dict__
        else:
            result["final_test"] = None
        return result

    with _text_workload(data.class_count):
        summary = _run_method(
            method=spec["method"], config=cfg, raw=dict(config), root=output.parent,
            data=data, partition=partition, calibration=calibration,
            report_payload=int(config["probe_payload_bytes"]), output_override=output,
            final_state_callback=finalize,
            post_dispatch_timing=PostDispatchTiming(**stress["timing"]) if stress else None)
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    accepted_clients = [client for client, count in summary["accepted_counts"].items() if count]
    summary["unique_accepted_training_examples"] = int(sum(
        partition.manifest["client_sample_counts"][client] for client in accepted_clients))
    reach = summary["validation_target"]["first_restricted_opportunity"]
    summary["sustained_25pct_validation_reach_opportunity"] = reach
    summary["restricted_opportunities_to_target"] = reach if reach is not None else int(spec["rounds"]) + 1
    summary["target_reached"] = reach is not None
    summary["selected_group_trajectory"] = [record["selected_ids"] for record in records]
    summary["failure_status_counts"] = dict(Counter(
        outcome["status"] for record in records for outcome in record.get("outcomes", [])))
    summary["dropout_count"] = int(summary["failure_status_counts"].get("dropout", 0))
    summary["availability_failure_count"] = int(summary["failure_status_counts"].get("availability_failed", 0))
    summary["late_return_count"] = int(summary["failure_status_counts"].get("late_return", 0))
    summary["modeled_service_seconds_total"] = float(sum(
        float(record.get("realized_completion_seconds", 0.0)) for record in records))
    summary["simulated_opportunity_seconds_total"] = float(spec["rounds"] * cfg.opportunity_period_seconds)
    if spec["method"] not in BASELINES and spec["method"] not in EXTENDED_POLICIES:
        feasible = sum(int(record["plan"]["ga"]["feasible_proposal_requests"]) for record in records)
        infeasible = sum(int(record["plan"]["ga"]["infeasible_proposal_requests"]) for record in records)
        summary["ga_feasible_offspring_yield"] = feasible / (feasible + infeasible) if feasible + infeasible else None
        gains = [float(record["plan"]["ga"].get("initial_best_population_gain_over_incumbent", 0.0))
                 for record in records]
        summary["initial_memory_fitness_gain_mean"] = float(np.mean(gains)) if gains else 0.0
        summary["true_accepted_raw_positive_shortfall_mean_all_50"] = (
            float(summary["raw_positive_shortfall_final_all_50"]) / 50.0)
    run_doc = json.loads((output / "run.json").read_text())
    run_doc.update({
        "final_run_specification": dict(spec), "frozen_configuration_sha256": _digest(config),
        "prepared_manifest_sha256": data.manifest_sha256,
        "partition_manifest_sha256": partition.manifest_sha256,
        "test_evaluation": "final checkpoint only" if spec["test_evaluation"] else "disabled; test not constructed",
        "dropout_visibility": "hidden from policy; applied after selection",
    })
    write_json(output / "run.json", run_doc)
    write_json(output / "summary.json", summary)
    return summary


def _completion_hashes(run_dir: Path) -> dict[str, str]:
    names = ("run.json", "metrics.jsonl", "summary.json", "checkpoint-final.pt")
    return {name: sha256_file(run_dir / name) for name in names}


def _verified_complete(run_dir: Path, identity: Mapping[str, Any]) -> bool:
    path = run_dir / "completion.json"
    if not path.exists():
        return False
    document = json.loads(path.read_text())
    if document.get("run_identity_sha256") != _digest(identity):
        raise RuntimeError(f"incompatible completed run preserved at {run_dir}")
    hashes = document.get("sha256", {})
    return bool(hashes) and all((run_dir / name).is_file() and sha256_file(run_dir / name) == digest
                                for name, digest in hashes.items())


def execute(config_path: Path, *, smoke: bool, resume: bool, limit: int | None = None,
            output_root: Path | None = None, greedy_ablation: bool = False,
            extended_baselines: bool = False) -> Path:
    config = load_config(config_path)
    support = audit_replay_support(config)
    if not support["all_mappings_useful_at_48"]:
        raise RuntimeError("48-opportunity replay support gate failed; final execution blocked")
    plan = build_plan(config, smoke=smoke, greedy_ablation=greedy_ablation, extended_baselines=extended_baselines)
    configured_root = Path(config["smoke_output_root"] if smoke else config["output_root"])
    if greedy_ablation:
        configured_root = configured_root.with_name(configured_root.name + "-greedy-ablation")
    if extended_baselines:
        configured_root = configured_root.with_name(configured_root.name + "-extended-baselines")
    root = (output_root if output_root is not None else configured_root).resolve()
    initialize_root(root, config_path, config, plan, smoke, resume)
    torch.set_num_threads(config["intraop_threads"])
    torch.set_num_interop_threads(config["interop_threads"])
    completed_now = 0
    for spec in plan:
        if limit is not None and completed_now >= limit:
            break
        run_dir = root / "runs" / spec["run_id"]
        identity = {"plan_identity": _plan_identity(config, plan, smoke), "run": spec}
        if run_dir.exists() and _verified_complete(run_dir, identity):
            continue
        if run_dir.exists():
            if not resume:
                raise RuntimeError(f"incomplete run preserved at {run_dir}; pass --resume")
            archive = root / "incomplete-attempts" / f"{spec['run_id']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run_dir), str(archive))
        run_dir.mkdir(parents=True)
        write_json(run_dir / "status.json", {"status": "running", "run": spec,
                                              "started_utc": datetime.now(timezone.utc).isoformat()})
        try:
            _run_one(config, spec, run_dir)
            completion = {"status": "completed", "run_identity_sha256": _digest(identity),
                          "completed_utc": datetime.now(timezone.utc).isoformat(),
                          "sha256": _completion_hashes(run_dir)}
            write_json(run_dir / "completion.json", completion)
            write_json(run_dir / "status.json", completion)
            completed_now += 1
        except Exception as error:
            write_json(run_dir / "status.json", {"status": "failed", "run": spec,
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "exception_type": type(error).__name__, "message": str(error)})
            raise
    aggregate(root)
    return root


def _exact_wilcoxon(differences: list[float], tolerance: float) -> dict[str, Any]:
    nonzero = np.asarray([value for value in differences if abs(value) > tolerance], dtype=float)
    if not len(nonzero):
        return {"p_two_sided": 1.0, "zero_pairs": len(differences), "nonzero_pairs": 0,
                "handling": "all differences within frozen tie tolerance"}
    ranks2 = np.rint(2 * _rankdata(np.abs(nonzero))).astype(int)
    observed2 = abs(int(np.sum(ranks2 * np.sign(nonzero))))
    distribution = Counter({0: 1})
    for rank in ranks2:
        distribution = Counter({}) | distribution  # keep Counter type explicit
        next_distribution: Counter[int] = Counter()
        for total, count in distribution.items():
            next_distribution[total + int(rank)] += count
            next_distribution[total - int(rank)] += count
        distribution = next_distribution
    extreme = sum(count for total, count in distribution.items() if abs(total) >= observed2)
    return {
        "p_two_sided": extreme / (2 ** len(nonzero)),
        "zero_pairs": len(differences) - len(nonzero), "nonzero_pairs": len(nonzero),
        "absolute_signed_rank_sum": observed2 / 2,
        "handling": "exact dynamic sign enumeration; zeros removed; average ranks for tied magnitudes",
    }


def _describe(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(np.mean(array)),
            "sample_sd": float(np.std(array, ddof=1)) if len(array) > 1 else None,
            "median": float(np.median(array)), "range": [float(np.min(array)), float(np.max(array))]}


def _paired_record(left: list[float], right: list[float], *, direction: str,
                   tolerance: float, resamples: int, seed: int) -> dict[str, Any]:
    differences = np.asarray(left) - np.asarray(right)
    oriented = differences if direction == "higher" else -differences
    rng = np.random.default_rng(seed)
    boot = np.asarray([float(np.mean(rng.choice(differences, len(differences), replace=True)))
                       for _ in range(resamples)])
    return {
        "pairs": len(differences), "left": _describe(left), "right": _describe(right),
        "paired_differences_left_minus_right": differences.tolist(),
        "mean_paired_difference": float(np.mean(differences)),
        "median_paired_difference": float(np.median(differences)),
        "paired_bootstrap_95_percentile_interval": [float(value) for value in np.quantile(boot, [0.025, 0.975])],
        "direction_correct_wins_ties_losses": {
            "wins": int(np.sum(oriented > tolerance)), "ties": int(np.sum(np.abs(oriented) <= tolerance)),
            "losses": int(np.sum(oriented < -tolerance))},
        "wilcoxon": _exact_wilcoxon(differences.tolist(), tolerance),
    }


def _analysis(completed: list[dict[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    index = {(row["run"]["alpha"], row["run"]["dropout_mean"], row["run"]["replicate"], row["run"]["method"]): row["summary"]
             for row in completed}
    families: dict[str, list[dict[str, Any]]] = {"learning": [], "fairness_deadline": [], "ablation": []}

    def add(family: str, alpha: float, delta: float, left: str, right: str, endpoint: str,
            getter: Callable[[Mapping[str, Any]], Any], direction: str) -> None:
        pairs = [(index.get((alpha, delta, replicate, left)), index.get((alpha, delta, replicate, right)))
                 for replicate in range(1, 21)]
        record = {"condition": {"alpha": alpha, "dropout_mean": delta},
                  "contrast": f"{left}-{right}", "endpoint": endpoint, "preferred_direction": direction}
        if not all(a is not None and b is not None and getter(a) is not None and getter(b) is not None for a, b in pairs):
            record.update({"status": "unavailable_in_partial_aggregation", "pairs": sum(
                a is not None and b is not None and getter(a) is not None and getter(b) is not None for a, b in pairs)})
        else:
            left_values = [float(getter(a)) for a, _ in pairs]
            right_values = [float(getter(b)) for _, b in pairs]
            seed = int(hashlib.sha256(f"{family}|{alpha}|{delta}|{left}|{right}|{endpoint}".encode()).hexdigest()[:16], 16)
            record.update({"status": "complete", **_paired_record(
                left_values, right_values, direction=direction, tolerance=float(config["tie_tolerance"]),
                resamples=int(config["bootstrap_resamples"]), seed=seed)})
        families[family].append(record)

    for alpha in config["alphas"]:
        for delta in config["dropout_means"]:
            for baseline in BASELINES:
                add("learning", alpha, delta, "row_d", baseline, "final_weighted_test_accuracy",
                    lambda summary: None if summary.get("final_test") is None else summary["final_test"]["sample_weighted_accuracy"], "higher")
                add("learning", alpha, delta, "row_d", baseline, "restricted_opportunities_to_sustained_25pct",
                    lambda summary: summary.get("restricted_opportunities_to_target"), "lower")
                add("fairness_deadline", alpha, delta, "row_d", baseline, "jain_accepted_count_all_50",
                    lambda summary: summary.get("jain_accepted_count_all_50"), "higher")
                add("fairness_deadline", alpha, delta, "row_d", baseline, "nonempty_round_overrun_rate",
                    lambda summary: summary.get("nonempty_round_overrun_rate"), "lower")
            for left, right, endpoint, getter, direction in (
                ("row_b", "row_a", "true_accepted_raw_positive_shortfall_mean_all_50",
                 lambda summary: summary.get("true_accepted_raw_positive_shortfall_mean_all_50"), "lower"),
                ("row_c", "row_b", "ga_feasible_offspring_yield",
                 lambda summary: summary.get("ga_feasible_offspring_yield"), "higher"),
                ("row_d", "row_c", "initial_memory_fitness_gain_mean",
                 lambda summary: summary.get("initial_memory_fitness_gain_mean"), "higher"),
            ):
                add("ablation", alpha, delta, left, right, endpoint, getter, direction)
                add("ablation", alpha, delta, left, right, "final_validation_accuracy",
                    lambda summary: summary["final_validation"]["sample_weighted_accuracy"], "higher")
    planned = {"learning": 60, "fairness_deadline": 60, "ablation": 36}
    for family, records in families.items():
        available = sorted(
            [record for record in records if record["status"] == "complete"],
            key=lambda record: record["wilcoxon"]["p_two_sided"])
        running = 0.0
        for position, record in enumerate(available):
            adjusted = min(1.0, (planned[family] - position) * record["wilcoxon"]["p_two_sided"])
            running = max(running, adjusted)
            record["holm_adjusted_p"] = running
    return {"families": families, "planned_hypotheses": planned,
            "available_hypotheses": {name: sum(record["status"] == "complete" for record in records)
                                      for name, records in families.items()},
            "dataset_scope": "Shakespeare only; no pooling with FEMNIST seed replicates"}


def aggregate(root: Path) -> Path:
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    plan_document = json.loads((root / "plan.json").read_text())
    complete, incomplete = [], []
    for spec in plan_document["runs"]:
        run_dir = root / "runs" / spec["run_id"]
        identity = {"plan_identity": plan_document["identity"], "run": spec}
        if run_dir.exists() and _verified_complete(run_dir, identity):
            complete.append({"run": spec, "summary": json.loads((run_dir / "summary.json").read_text())})
        else:
            status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {"status": "pending"}
            incomplete.append({"run": spec, "status": status})
    config = manifest["configuration"]
    smoke = manifest["plan_identity"]["smoke"]
    paired_analysis = None
    if manifest["plan_identity"].get("experiment"):
        paired_analysis = _shared_analysis(complete, config, plan_document["runs"], descriptive_only=smoke)
    elif not smoke:
        paired_analysis = _analysis(complete, config)
    result = {
        "plan_identity": manifest["plan_identity"], "complete": len(complete),
        "expected": len(plan_document["runs"]), "partial": bool(incomplete),
        "completed_runs": complete, "incomplete_runs": incomplete,
        "paired_analysis": paired_analysis,
    }
    path = root / "aggregation.json"
    write_json(path, result)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--aggregate", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-root", type=Path, help="save smoke or full runs in this directory")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--greedy-ablation", action="store_true", help="run the five shared-objective ablation arms")
    study.add_argument("--extended-baselines", action="store_true", help="compare the additional baseline adapters")
    args = parser.parse_args()
    if args.output_root is not None and not (args.smoke or args.execute):
        parser.error("--output-root requires --smoke or --execute")
    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.aggregate:
        print(json.dumps({"aggregation": str(aggregate(args.aggregate))}, indent=2)); return
    smoke = bool(args.smoke)
    plan = build_plan(config, smoke=smoke, greedy_ablation=args.greedy_ablation,
                      extended_baselines=args.extended_baselines)
    if args.plan:
        print(json.dumps({"identity": _plan_identity(config, plan, smoke), "runs": plan,
                          "replay_support": audit_replay_support(config)}, indent=2)); return
    root = execute(config_path, smoke=smoke, resume=args.resume, limit=args.limit,
                   output_root=args.output_root, greedy_ablation=args.greedy_ablation,
                   extended_baselines=args.extended_baselines)
    print(json.dumps({"output_root": str(root), "aggregation": str(root / "aggregation.json")}, indent=2))


if __name__ == "__main__":
    main()
