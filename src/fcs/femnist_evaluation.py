"""Frozen, resumable runner for the 50-client revision evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml

import fcs
from .data import load_prepared_femnist
from .environment import PublishedReplayEnvironment
from .federation import clone_state, evaluate_clients
from .gradient_coverage import collect_gradient_probe, model_state_sha256
from .model import create_model
from .reproducibility import seed_global, sha256_file, write_json
from .evaluation_config import Phase3CLearningConfig, software_versions, source_identity
from .partitioning import load_revision_partition
from .deadlines import DeadlineConfig, PostDispatchTiming, ProbeCalibration, calibrate_probe
from .dropout import ControlledTierDropout
from .training_runtime import _partition_dataset
from .evaluation_methods import (
    BASELINES, EXTENDED_BASELINE_METHODS, GREEDY_ABLATION_METHODS, LABELS, _run_baseline, _run_row, method_seed,
)
from .extended_baselines import EXTENDED_POLICIES
from .calibration import _class_diagnostic_factory
from .rounds import model_payload_bytes


METHODS = ("random", "fedcs", "oort", "powd", "fedfair3",
           "row_a", "row_b", "row_c", "row_d")
DEADLINE_STUDY_METHODS = ("random", "powd", "greedy_accepted", "row_d")
CONFIG_KEYS = {
    "schema_version", "study_id", "prepared_dir", "partitions", "environment_path",
    "output_root", "smoke_output_root", "alphas", "dropout_means", "methods",
    "horizon_opportunities", "opportunity_period_seconds", "service_deadline_seconds",
    "upload_window_seconds", "scheduler_reserve_seconds", "dispatch_allowance_seconds",
    "client_count_limit", "report_header_bytes", "report_serialization_convention",
    "full_update_reference_batch_seconds", "forward_report_reference_batch_seconds",
    "learning_rate", "batch_size", "local_epochs", "request_rate", "coverage_weight",
    "estimator_p0", "estimator_alpha", "reference_client_id", "max_probe_examples",
    "ga_population_size", "ga_generations", "ga_tournament_size",
    "ga_crossover_probability", "ga_elites", "ga_max_fitness_requests", "archive_cap",
    "exact_group_inspection_limit", "intraop_threads", "interop_threads",
    "dataloader_workers", "validation_target_accuracy", "validation_target_sustain",
    "bootstrap_resamples", "tie_tolerance", "final_test_evaluation", "seed_blocks", "smoke",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict) or set(value) != CONFIG_KEYS:
        raise ValueError("final configuration fields do not match the frozen schema")
    if value["schema_version"] != 1 or tuple(value["methods"]) != METHODS:
        raise ValueError("unsupported schema or method order")
    if value["alphas"] != [0.1, 0.5] or value["dropout_means"] != [0.1, 0.3, 0.5]:
        raise ValueError("the six conditions are frozen")
    if value["horizon_opportunities"] != 48 or len(value["seed_blocks"]) != 20:
        raise ValueError("final evaluation requires 48 opportunities and twenty seed blocks")
    if value["final_test_evaluation"] is not True:
        raise ValueError("final test evaluation must be enabled for completed final runs")
    if value["smoke"]["final_test_evaluation"] is not False or value["smoke"]["opportunities"] != 2:
        raise ValueError("smoke must be two opportunities with test disabled")
    if value["scheduler_reserve_seconds"] != 0.740:
        raise ValueError("scheduler reserve is frozen at 0.740 seconds")
    if value["service_deadline_seconds"] != 5.0 or value["upload_window_seconds"] != 1.5:
        raise ValueError("D and W differ from the frozen contract")
    if value["intraop_threads"] != 2 or value["interop_threads"] != 1 or value["dataloader_workers"] != 0:
        raise ValueError("CPU execution settings differ from the frozen contract")
    reps = [int(item["replicate"]) for item in value["seed_blocks"]]
    if reps != list(range(1, 21)):
        raise ValueError("replicate identifiers must be 1..20")
    final_seeds = [seed for block in value["seed_blocks"] for key, seed in block.items() if key != "replicate"]
    smoke_seeds = [seed for key, seed in value["smoke"]["seeds"].items() if key != "replicate"]
    if set(final_seeds) & set(smoke_seeds):
        raise ValueError("smoke and final seed domains overlap")
    return value


def _study_methods(*, greedy_ablation=False, extended_baselines=False, deadline_pressure=False):
    if deadline_pressure:
        return DEADLINE_STUDY_METHODS
    if extended_baselines:
        return EXTENDED_BASELINE_METHODS
    return GREEDY_ABLATION_METHODS if greedy_ablation else METHODS


def _experiment_fields(plan):
    for experiment in ("greedy_ablation", "extended_baselines"):
        if plan and plan[0].get(experiment):
            return {"experiment": experiment}
    return {}


def build_plan(config: Mapping[str, Any], *, smoke: bool = False,
               greedy_ablation: bool = False, extended_baselines: bool = False) -> list[dict[str, Any]]:
    if greedy_ablation and extended_baselines:
        raise ValueError("select one comparison study per run")
    methods = _study_methods(greedy_ablation=greedy_ablation, extended_baselines=extended_baselines)
    if smoke:
        specs = [(float(config["smoke"]["alpha"]), float(config["smoke"]["dropout_mean"]),
                  config["smoke"]["seeds"], int(config["smoke"]["opportunities"]))]
    else:
        specs = [(float(alpha), float(delta), block, int(config["horizon_opportunities"]))
                 for alpha in config["alphas"] for delta in config["dropout_means"]
                 for block in config["seed_blocks"]]
    plan = []
    for alpha, delta, block, rounds in specs:
        replicate = int(block["replicate"])
        for method in methods:
            run_id = f"rep{replicate:02d}-a{int(alpha * 10):02d}-d{int(delta * 10):02d}-{method}"
            plan.append({
                "run_id": run_id, "replicate": replicate, "alpha": alpha,
                "dropout_mean": delta, "method": method, "rounds": rounds,
                "test_evaluation": False if smoke else True,
                "seeds": {**block, "policy": method_seed(method, block)},
                "partition_dir": config["partitions"][str(alpha)],
            })
            if greedy_ablation:
                plan[-1]["greedy_ablation"] = True
            if extended_baselines:
                plan[-1]["extended_baselines"] = True
    return plan


def _plan_identity(config: Mapping[str, Any], plan: list[dict[str, Any]], smoke: bool) -> dict[str, Any]:
    return {"study_id": config["study_id"], "smoke": smoke,
            **_experiment_fields(plan),
            "configuration_sha256": _digest(config), "plan_sha256": _digest(plan),
            "expected_runs": len(plan), "expected_method_opportunities": sum(x["rounds"] for x in plan)}


def _phase3_config(config: Mapping[str, Any], spec: Mapping[str, Any]) -> Any:
    seeds = spec["seeds"]
    limits = spec.get("deadline_pressure") or config
    methods = _study_methods(greedy_ablation=spec.get("greedy_ablation"),
                             extended_baselines=spec.get("extended_baselines"),
                             deadline_pressure=bool(spec.get("deadline_pressure")))
    policy = {method: method_seed(method, seeds) for method in methods}
    return Phase3CLearningConfig(
        schema_version=1,
        prepared_dir=config["prepared_dir"], partition_dir=spec["partition_dir"],
        environment_path=config["environment_path"], output_root="unused",
        timing_artifact="not_applicable_frozen_0.740_second_reserve", alpha=spec["alpha"],
        rounds=spec["rounds"], method_order=list(methods), model_seed=int(seeds["model"]),
        environment_mapping_seed=int(seeds["environment"]),
        dropout_assignment_seed=int(seeds["dropout_assignment"]),
        dropout_outcome_seed=int(seeds["dropout_outcome"]),
        local_shuffle_seed=int(seeds["local_shuffle"]), probe_seed=int(seeds["probe"]),
        method_policy_seeds=policy, reference_archive_seed=int(seeds["reference"]),
        controlled_dropout_delta=spec["dropout_mean"], reference_client_id=config["reference_client_id"],
        max_probe_examples=config["max_probe_examples"],
        opportunity_period_seconds=config["opportunity_period_seconds"],
        provisional_service_deadline_seconds=limits["service_deadline_seconds"],
        upload_window_seconds=limits["upload_window_seconds"],
        provisional_scheduler_reserve_seconds=config["scheduler_reserve_seconds"],
        dispatch_allowance_seconds=config["dispatch_allowance_seconds"],
        client_count_limit=config["client_count_limit"], report_header_bytes=config["report_header_bytes"],
        report_serialization_convention=config["report_serialization_convention"],
        full_update_reference_batch_seconds=config["full_update_reference_batch_seconds"],
        forward_report_reference_batch_seconds=config["forward_report_reference_batch_seconds"],
        learning_rate=config["learning_rate"], batch_size=config["batch_size"],
        local_epochs=config["local_epochs"], request_rate=config["request_rate"],
        coverage_weight=config["coverage_weight"], estimator_p0=config["estimator_p0"],
        estimator_alpha=config["estimator_alpha"], ga_population_size=config["ga_population_size"],
        ga_generations=config["ga_generations"], ga_tournament_size=config["ga_tournament_size"],
        ga_crossover_probability=config["ga_crossover_probability"], ga_elites=config["ga_elites"],
        ga_max_fitness_requests=config["ga_max_fitness_requests"], archive_cap=config["archive_cap"],
        intraop_threads=config["intraop_threads"], interop_threads=config["interop_threads"],
        dataloader_workers=config["dataloader_workers"], maximum_execution_seconds=1.0e12,
        maximum_peak_rss_mib=1.0e12, exact_group_inspection_limit=config["exact_group_inspection_limit"],
    )


def _sustained(trajectory: list[dict[str, Any]], target: float, count: int) -> int | None:
    values = [float(row["sample_weighted_accuracy"]) for row in trajectory[1:]]
    for index in range(count - 1, len(values)):
        if all(value >= target for value in values[index - count + 1:index + 1]):
            return index + 1
    return None


def _run_one(config: Mapping[str, Any], spec: Mapping[str, Any], output: Path) -> dict[str, Any]:
    cfg = _phase3_config(config, spec)
    prepared = load_prepared_femnist(Path(cfg.prepared_dir))
    partition = load_revision_partition(Path(cfg.partition_dir), prepared)
    population = tuple(sorted(partition.client_ids))
    if len(population) != 50:
        raise RuntimeError("final protocol requires all 50 configured revision clients")
    train_data = {client: _partition_dataset(prepared, partition, client) for client in population}
    validation_data = {writer: prepared.dataset(writer, "validation") for writer in prepared.writer_ids}
    environment = PublishedReplayEnvironment(Path(cfg.environment_path), population,
                                             mapping_seed=cfg.environment_mapping_seed)
    dropout = ControlledTierDropout.create(population, delta=cfg.controlled_dropout_delta,
                                           assignment_seed=cfg.dropout_assignment_seed,
                                           outcome_seed=cfg.dropout_outcome_seed)
    seed_global(cfg.model_seed)
    initial_model = create_model().cpu()
    initial_state = clone_state(initial_model.state_dict())
    initial_hash = model_state_sha256(initial_model)
    payload = model_payload_bytes(initial_state)
    deadline = DeadlineConfig(cfg.opportunity_period_seconds,
                              cfg.provisional_service_deadline_seconds,
                              cfg.upload_window_seconds,
                              cfg.provisional_scheduler_reserve_seconds,
                              cfg.client_count_limit, cfg.report_header_bytes)
    stress = spec.get("deadline_pressure")
    if stress or spec.get("greedy_ablation") or spec.get("extended_baselines"):
        # Use the published FEMNIST probe time for every arm, as the text runner does.
        classifier = initial_model.classifier[-1]
        calibration = ProbeCalibration(
            client_id=cfg.reference_client_id, warmup_count=0, raw_timing_seconds=(),
            median_host_seconds=0.0021208990,
            model_state_sha256="published-femnist-probe-calibration",
            representation_dimension=sum(parameter.numel() for parameter in classifier.parameters()),
            tensor_payload_bytes=model_payload_bytes(classifier.state_dict()),
            semantics="published FEMNIST reference-host probe time shared across study arms",
        )
    else:
        calibration = calibrate_probe(cfg.reference_client_id, lambda: _collect_calibration(
            initial_model, prepared, partition, cfg, _digest(config)))
    report_payload = calibration.tensor_payload_bytes + cfg.report_header_bytes
    majority = max(range(62), key=lambda label: sum(
        int(partition.manifest["client_class_counts"][client].get(str(label), 0))
        for client in population))
    diagnostic = _class_diagnostic_factory(validation_data, majority)

    write_json(output / "run.json", {
        **spec, "label": LABELS[spec["method"]], "configuration": dict(config),
        "configuration_sha256": _digest(config), "prepared_manifest_sha256": prepared.manifest_sha256,
        "partition_manifest_sha256": partition.manifest_sha256, "environment": environment.identity,
        "environment_mapping": environment.mapping_record(), "dropout_tiers": dropout.mapping_record(),
        "initial_model_sha256": initial_hash, "full_update_payload_bytes": payload,
        "probe_calibration": asdict(calibration), "imported_package_path": str(Path(fcs.__file__).resolve()),
        "test_evaluation": "final checkpoint only" if spec["test_evaluation"] else "disabled; no test datasets constructed",
    })

    def finalize(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        checkpoint = output / "checkpoint-final.pt"
        torch.save({"model_state": state, "run_id": spec["run_id"]}, checkpoint)
        result: dict[str, Any] = {"final_checkpoint_sha256": sha256_file(checkpoint)}
        if spec["test_evaluation"]:
            test_data = {writer: prepared.dataset(writer, "test") for writer in prepared.writer_ids}
            test = evaluate_clients(state, test_data, device=torch.device("cpu"),
                                    batch_size=cfg.batch_size, dataloader_num_workers=0)
            result["final_test"] = test.__dict__
        else:
            result["final_test"] = None
        return result

    method = spec["method"]
    kwargs = dict(config=cfg, output=output, prepared=prepared, partition=partition,
                  population=population, train_data=train_data, validation_data=validation_data,
                  environment=environment, dropout=dropout, initial_state=initial_state,
                  deadline=deadline, payload=payload, validation_diagnostic=diagnostic,
                  final_state_callback=finalize,
                  post_dispatch_timing=PostDispatchTiming(**stress["timing"]) if stress else None)
    is_baseline = method in BASELINES or method in EXTENDED_POLICIES
    if is_baseline:
        summary = _run_baseline(method=method, first_op_callback=lambda *_: None, calibration=calibration, **kwargs)
    else:
        summary = _run_row(method=method, calibration=calibration,
                           report_payload=report_payload, **kwargs)
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    accepted_clients = [client for client, count in summary["accepted_counts"].items() if count]
    summary["unique_accepted_training_examples"] = int(sum(
        partition.manifest["client_sample_counts"][client] for client in accepted_clients))
    reach = _sustained(summary["validation_trajectory"], config["validation_target_accuracy"],
                       config["validation_target_sustain"])
    summary["sustained_10pct_validation_reach_opportunity"] = reach
    summary["restricted_rounds_to_target"] = reach if reach is not None else spec["rounds"] + 1
    summary["target_reached"] = reach is not None
    summary["modeled_service_seconds_total"] = float(sum(
        float(record.get("realized_completion_seconds", 0.0)) for record in records))
    summary["simulated_opportunity_seconds_total"] = float(
        spec["rounds"] * cfg.opportunity_period_seconds)
    summary["selected_group_trajectory"] = [record["selected_ids"] for record in records]
    summary["failure_status_counts"] = {}
    for record in records:
        for outcome in record.get("outcomes", []):
            status = outcome["status"]
            summary["failure_status_counts"][status] = summary["failure_status_counts"].get(status, 0) + 1
    if not is_baseline:
        last = records[-1]["accounting"]["raw_participation"]["clients"] if records else {}
        summary["true_accepted_raw_positive_shortfall_mean_all_50"] = float(np.mean([
            max(float(last[client]["post_round_state"]["accumulated_requests"])
                - summary["accepted_counts"][client], 0.0)
            for client in population])) if last else 0.0
        feasible = sum(int(record["plan"]["ga"]["feasible_proposal_requests"]) for record in records)
        infeasible = sum(int(record["plan"]["ga"]["infeasible_proposal_requests"]) for record in records)
        summary["ga_feasible_offspring_numerator"] = feasible
        summary["ga_feasible_offspring_denominator"] = feasible + infeasible
        summary["ga_feasible_offspring_yield"] = feasible / (feasible + infeasible) if feasible + infeasible else None
        gains = [float(record["plan"]["ga"].get(
            "initial_best_population_gain_over_incumbent", 0.0)) for record in records]
        summary["initial_memory_fitness_gain_mean"] = float(np.mean(gains)) if gains else 0.0
    write_json(output / "summary.json", summary)
    return summary


def _collect_calibration(model, prepared, partition, cfg, config_hash):
    report = collect_gradient_probe(model=model, prepared=prepared, partition=partition,
        client_id=cfg.reference_client_id, probe_seed=cfg.probe_seed,
        maximum_examples=cfg.max_probe_examples, configuration_sha256=config_hash)
    return report.host_probe_seconds, report.model_state_sha256, report.dimension, report.tensor_payload_bytes


def _completion_hashes(run_dir: Path) -> dict[str, str]:
    names = ["run.json", "metrics.jsonl", "summary.json", "checkpoint-final.pt"]
    return {name: sha256_file(run_dir / name) for name in names}


def _verified_complete(run_dir: Path, identity: Mapping[str, Any]) -> bool:
    path = run_dir / "completion.json"
    if not path.exists():
        return False
    doc = json.loads(path.read_text())
    if doc.get("run_identity_sha256") != _digest(identity):
        raise RuntimeError(f"incompatible completed run preserved at {run_dir}")
    hashes = doc.get("sha256", {})
    return bool(hashes) and all((run_dir / name).is_file() and sha256_file(run_dir / name) == digest
                                for name, digest in hashes.items())


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def _exact_wilcoxon(differences: list[float], tolerance: float) -> dict[str, Any]:
    nonzero = np.asarray([value for value in differences if abs(value) > tolerance], dtype=float)
    if not len(nonzero):
        return {"p_two_sided": 1.0, "zero_pairs": len(differences), "nonzero_pairs": 0,
                "handling": "all differences within tie tolerance"}
    # Doubling the ranks keeps average ranks integral, including tied magnitudes.
    ranks = (2 * _rankdata(np.abs(nonzero))).astype(int).tolist()
    observed = abs(sum(rank if difference > 0 else -rank
                       for rank, difference in zip(ranks, nonzero, strict=True)))
    distribution = Counter({0: 1})
    for rank in ranks:
        next_distribution: Counter[int] = Counter()
        for total, count in distribution.items():
            next_distribution[total + rank] += count
            next_distribution[total - rank] += count
        distribution = next_distribution
    extreme = sum(count for total, count in distribution.items() if abs(total) >= observed)
    return {"p_two_sided": extreme / (2 ** len(nonzero)),
            "zero_pairs": len(differences) - len(nonzero), "nonzero_pairs": len(nonzero),
            "absolute_signed_rank_sum": observed / 2,
            "handling": "exact signed-rank distribution; average ranks for tied magnitudes"}


def _paired_stats(left: list[float], right: list[float], *, tolerance: float,
                  resamples: int, seed: int, lower_is_better: bool = False) -> dict[str, Any]:
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    oriented = -differences if lower_is_better else differences
    rng = np.random.default_rng(seed)
    boot = np.asarray([float(np.mean(rng.choice(differences, size=len(differences), replace=True)))
                       for _ in range(resamples)]) if len(differences) else np.asarray([])
    return {
        "pairs": len(differences), "differences": differences.tolist(),
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "bootstrap_95_percentile_interval": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "wins_ties_losses": {
            "wins": int(np.sum(oriented > tolerance)),
            "ties": int(np.sum(np.abs(differences) <= tolerance)),
            "losses": int(np.sum(oriented < -tolerance)),
        },
        "wilcoxon": _exact_wilcoxon(differences.tolist(), tolerance),
    }


def _holm(records: list[dict[str, Any]], planned_count: int) -> None:
    ordered = sorted(enumerate(records), key=lambda pair: pair[1]["wilcoxon"]["p_two_sided"])
    running = 0.0
    for position, (index, record) in enumerate(ordered):
        adjusted = min(1.0, (planned_count - position) * record["wilcoxon"]["p_two_sided"])
        running = max(running, adjusted)
        records[index]["holm_adjusted_p"] = running


def _analysis(completed: list[dict[str, Any]], config: Mapping[str, Any],
              plan: list[dict[str, Any]], *, descriptive_only: bool = False) -> dict[str, Any]:
    planned_replicates: dict[tuple[float, float], set[int]] = defaultdict(set)
    for spec in plan:
        planned_replicates[spec["alpha"], spec["dropout_mean"]].add(spec["replicate"])

    indexed = {(row["run"]["alpha"], row["run"]["dropout_mean"],
                row["run"]["replicate"], row["run"]["method"]): row["summary"]
               for row in completed}
    experiment = _experiment_fields(plan).get("experiment")
    families: dict[str, list[dict[str, Any]]] = (
        {experiment: []} if experiment else {"learning": [], "fairness_deadline": [], "ablation": []}
    )

    def add(family, alpha, delta, left, right, endpoint, getter, direction):
        replicate_ids = sorted(planned_replicates[alpha, delta])
        values_left, values_right, missing = [], [], []
        for replicate in replicate_ids:
            left_value = getter(indexed.get((alpha, delta, replicate, left), {}))
            right_value = getter(indexed.get((alpha, delta, replicate, right), {}))
            if left_value is None or right_value is None:
                missing.append(replicate)
            else:
                values_left.append(float(left_value))
                values_right.append(float(right_value))
        record = {
            "condition": {"alpha": alpha, "dropout_mean": delta}, "contrast": f"{left}-{right}",
            "endpoint": endpoint, "preferred_direction": direction,
            "status": "unavailable" if missing else "complete", "pairs": len(values_left),
            "planned_replicate_ids": replicate_ids, "missing_replicate_ids": missing,
        }
        if not missing:
            if experiment:
                record.update(left_mean=float(np.mean(values_left)), right_mean=float(np.mean(values_right)))
            if descriptive_only:
                record["mean_difference"] = float(np.mean(np.asarray(values_left) - values_right))
            else:
                seed_key = f"{family}|{alpha}|{delta}|{left}|{right}|{endpoint}"
                record.update(_paired_stats(
                    values_left, values_right, tolerance=float(config["tie_tolerance"]),
                    resamples=int(config["bootstrap_resamples"]),
                    seed=int(hashlib.sha256(seed_key.encode()).hexdigest()[:16], 16),
                    lower_is_better=bool(experiment and direction == "lower"),
                ))
        families[family].append(record)

    comparisons = (("row_c", "greedy_accepted"), ("greedy_accepted", "greedy_invitation"),
                   ("row_c", "row_b"), ("row_d", "row_c"))
    if experiment == "extended_baselines":
        comparisons = tuple((method, baseline) for method in ("row_d", "greedy_accepted")
                            for baseline in EXTENDED_BASELINE_METHODS[:-2])
    for alpha, delta in sorted(planned_replicates):
        if experiment:
            for left, right in comparisons:
                for endpoint in ("jain_accepted_count_all_50", "jain_accepted_per_eligible_opportunity", "accepted"):
                    add(experiment, alpha, delta, left, right, endpoint,
                        lambda s, endpoint=endpoint: s.get(endpoint), "higher")
                add(experiment, alpha, delta, left, right, "scheduler_seconds",
                    lambda s: s.get("scheduler_seconds"), "lower")
                add(experiment, alpha, delta, left, right, "final_validation_accuracy",
                    lambda s: (s.get("final_validation") or {}).get("sample_weighted_accuracy"), "higher")
                if not descriptive_only:
                    add(experiment, alpha, delta, left, right, "final_weighted_test_accuracy",
                        lambda s: (s.get("final_test") or {}).get("sample_weighted_accuracy"), "higher")
            if experiment == "greedy_ablation":
                add(experiment, alpha, delta, "row_c", "row_b", "ga_feasible_offspring_yield",
                    lambda s: s.get("ga_feasible_offspring_yield"), "higher")
            continue
        for baseline in BASELINES:
            add("learning", alpha, delta, "row_d", baseline, "final_weighted_test_accuracy",
                lambda s: (s.get("final_test") or {}).get("sample_weighted_accuracy"), "higher")
            add("learning", alpha, delta, "row_d", baseline, "restricted_rounds_to_sustained_10pct",
                lambda s: s.get("restricted_rounds_to_target"), "lower")
            add("fairness_deadline", alpha, delta, "row_d", baseline, "jain_accepted_count_all_50",
                lambda s: s.get("jain_accepted_count_all_50"), "higher")
            add("fairness_deadline", alpha, delta, "row_d", baseline, "nonempty_round_overrun_rate",
                lambda s: s.get("nonempty_round_overrun_rate"), "lower")
        for left, right, endpoint, getter, direction in (
            ("row_b", "row_a", "true_accepted_raw_positive_shortfall_mean_all_50",
             lambda s: s.get("true_accepted_raw_positive_shortfall_mean_all_50"), "lower"),
            ("row_c", "row_b", "ga_feasible_offspring_yield",
             lambda s: s.get("ga_feasible_offspring_yield"), "higher"),
            ("row_d", "row_c", "initial_memory_fitness_gain_mean",
             lambda s: s.get("initial_memory_fitness_gain_mean"), "higher"),
        ):
            add("ablation", alpha, delta, left, right, endpoint, getter, direction)
            add("ablation", alpha, delta, left, right, "final_validation_accuracy",
                lambda s: (s.get("final_validation") or {}).get("sample_weighted_accuracy"), "higher")
    if descriptive_only:
        return {"families": families, "descriptive_only": True}
    planned = ({experiment: len(families[experiment])} if experiment
               else {"learning": 60, "fairness_deadline": 60, "ablation": 36})
    available = {}
    for name, records in families.items():
        complete = [record for record in records if record["status"] == "complete"]
        _holm(complete, planned[name])
        available[name] = len(complete)
    return {"families": families, "planned_hypotheses": planned,
            "available_hypotheses": available,
            "multiplicity_note": "Holm families are applied across all six conditions; absent pairs remain explicitly unavailable."}


def initialize_root(root: Path, config_path: Path, config: Mapping[str, Any],
                    plan: list[dict[str, Any]], smoke: bool, resume: bool) -> None:
    identity = _plan_identity(config, plan, smoke)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text())
        if current["plan_identity"] != identity:
            raise RuntimeError("existing output root is incompatible and was preserved")
        if not resume:
            raise RuntimeError("output root exists; pass --resume after inspecting it")
        return
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("nonempty output root lacks a compatible manifest; preserving it")
    root.mkdir(parents=True, exist_ok=True)
    source_files = (
        "federation.py", "gradient_coverage.py", "target_accounting.py",
        "baselines.py", "extended_baselines.py", "capacity_reference.py", "evaluation_config.py",
        "deadlines.py", "femnist_evaluation.py", "direct_ga.py",
        "dropout.py", "training_runtime.py", "evaluation_methods.py",
        "calibration.py", "direct_scheduler.py",
    )
    write_json(manifest_path, {
        "plan_identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_identity(Path(__file__).resolve().parents[2]),
        "source_sha256": {name: sha256_file(Path(__file__).resolve().parent / name) for name in source_files},
        "configuration_file": str(config_path.resolve()), "configuration_file_sha256": sha256_file(config_path),
        "configuration": dict(config),
        "protocol_file": "docs/paper_evidence/EVALUATION_AND_STATISTICS.md",
        "protocol_sha256": sha256_file(Path("docs/paper_evidence/EVALUATION_AND_STATISTICS.md")),
        "imported_package_path": str(Path(fcs.__file__).resolve()), "software_versions": software_versions(),
        "test_evaluation": "disabled for smoke" if smoke else "once at final checkpoint per completed run",
    })
    write_json(root / "plan.json", {"identity": identity, "runs": plan})


def execute(config_path: Path, *, smoke: bool, resume: bool, limit: int | None = None,
            output_root: Path | None = None, greedy_ablation: bool = False,
            extended_baselines: bool = False) -> Path:
    config = load_config(config_path)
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
        except Exception as exc:
            write_json(run_dir / "status.json", {"status": "failed", "run": spec,
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "exception_type": type(exc).__name__, "message": str(exc)})
            raise
    aggregate(root)
    return root


def aggregate(root: Path, *, output: Path | None = None) -> Path:
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    plan_doc = json.loads((root / "plan.json").read_text())
    rows, incomplete = [], []
    for spec in plan_doc["runs"]:
        run_dir = root / "runs" / spec["run_id"]
        identity = {"plan_identity": plan_doc["identity"], "run": spec}
        if run_dir.exists() and _verified_complete(run_dir, identity):
            summary = json.loads((run_dir / "summary.json").read_text())
            rows.append({"run": spec, "summary": summary})
        else:
            status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {"status": "pending"}
            incomplete.append({"run": spec, "status": status})
    config = manifest.get("configuration")
    if config is None and rows:
        run_document = json.loads(
            (root / "runs" / rows[0]["run"]["run_id"] / "run.json").read_text())
        config = run_document.get("configuration")
    smoke = manifest["plan_identity"]["smoke"]
    experiment = manifest["plan_identity"].get("experiment")
    result = {"plan_identity": manifest["plan_identity"], "complete": len(rows),
              "expected": len(plan_doc["runs"]), "partial": bool(incomplete),
              "completed_runs": rows, "incomplete_runs": incomplete,
              "paired_analysis": (_analysis(rows, config, plan_doc["runs"], descriptive_only=smoke)
                                  if config and (experiment or not smoke) else None)}
    if output is not None:
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
        return output
    path = root / "aggregation.json"
    write_json(path, result)
    return path


def audit_replay_support(config: Mapping[str, Any]) -> dict[str, Any]:
    prepared = load_prepared_femnist(Path(config["prepared_dir"]))
    partition = load_revision_partition(Path(config["partitions"]["0.5"]), prepared)
    population = tuple(sorted(partition.client_ids))
    horizons = (24, 48, 72, 96, 120)
    rows = []
    for block in config["seed_blocks"]:
        env = PublishedReplayEnvironment(Path(config["environment_path"]), population,
                                         mapping_seed=int(block["environment"]))
        for horizon in horizons:
            counts, exhausted = [], []
            for opportunity in range(horizon):
                status = [env.current_status(client, opportunity * config["opportunity_period_seconds"])
                          for client in population]
                counts.append(sum(item == "eligible" for item in status))
                exhausted.append(sum(item == "trace_exhausted" for item in status))
            rows.append({"replicate": block["replicate"], "horizon": horizon,
                         "nonempty_opportunities": sum(value > 0 for value in counts),
                         "multi_eligible_opportunities": sum(value >= 2 for value in counts),
                         "eligible_client_opportunities": sum(counts),
                         "last_12_eligible_client_opportunities": sum(counts[-12:]),
                         "final_exhausted_clients": exhausted[-1]})
    return {"source": "existing replay metadata only; no training", "rows": rows,
            "chosen_horizon": 48,
            "decision": "48 adds useful nonempty opportunities for every frozen mapping; by 96-120 most mappings mostly add empty/exhausted opportunities"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--aggregate", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-root", type=Path, help="save smoke or full runs in this directory")
    parser.add_argument("--aggregation-output", type=Path, help="save --aggregate to a new JSON file")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--greedy-ablation", action="store_true", help="run the five shared-objective ablation arms")
    study.add_argument("--extended-baselines", action="store_true", help="compare the additional baseline adapters")
    args = parser.parse_args()
    if args.output_root is not None and not (args.smoke or args.execute):
        parser.error("--output-root requires --smoke or --execute")
    if args.aggregation_output is not None and args.aggregate is None:
        parser.error("--aggregation-output requires --aggregate")
    config = load_config(args.config.resolve())
    if args.aggregate:
        print(json.dumps({"aggregation": str(aggregate(args.aggregate, output=args.aggregation_output))}, indent=2)); return
    smoke = bool(args.smoke)
    plan = build_plan(config, smoke=smoke, greedy_ablation=args.greedy_ablation,
                      extended_baselines=args.extended_baselines)
    if args.plan or args.dry_run:
        payload = {"identity": _plan_identity(config, plan, smoke), "runs": plan,
                   "replay_support": audit_replay_support(config)}
        print(json.dumps(payload, indent=2)); return
    root = execute(args.config.resolve(), smoke=smoke, resume=args.resume, limit=args.limit,
                   output_root=args.output_root, greedy_ablation=args.greedy_ablation,
                   extended_baselines=args.extended_baselines)
    print(json.dumps({"output_root": str(root), "aggregation": str(root / "aggregation.json")}, indent=2))


if __name__ == "__main__":
    main()
