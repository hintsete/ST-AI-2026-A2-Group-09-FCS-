"""Paired deadline pressure and eligibility-adjusted participation study."""

from __future__ import annotations

import argparse
import json
import uuid
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import torch
import yaml

from . import femnist_evaluation, shakespeare_evaluation
from .deadlines import PostDispatchTiming
from .evaluation_config import software_versions
from .evaluation_methods import eligibility_fairness, method_seed
from .femnist_evaluation import DEADLINE_STUDY_METHODS, _completion_hashes, _digest, _verified_complete
from .learning_pilot import _freeze
from .reproducibility import keyed_seed, sha256_file, write_json

MODES = ("nominal", "reservation_error")
ENDPOINTS = (
    "mean_group_size", "empty_round_rate", "fallback_rate", "mean_rechecked_deadline_slack_seconds",
    "mean_realized_deadline_slack_seconds", "realized_upload_window_overrun_rate",
    "realized_deadline_overrun_rate", "modeled_invited_deadline_miss_rate", "late_return_rate", "total_accepted_updates",
    "jain_accepted_count", "jain_accepted_per_eligible_opportunity",
)


def _scenario_id(deadline, window, mode):
    return f"d{deadline:g}-w{window:g}-{mode}"


def build_plan(study, base, *, smoke):
    if study["schema_version"] != 1 or str(study["alpha"]) not in base["partitions"]:
        raise ValueError("unsupported pressure protocol or missing prepared partition")
    if study["dropout_mean"] not in base["dropout_means"]:
        raise ValueError("dropout condition must be part of the base protocol")
    deadlines = study["service_deadlines_seconds"]
    windows = study["upload_windows_seconds"]
    if (5.0 not in deadlines or 1.5 not in windows
            or len(set(deadlines)) != len(deadlines) or len(set(windows)) != len(windows)
            or any(not base["scheduler_reserve_seconds"] < value <= base["opportunity_period_seconds"]
                   for value in deadlines)
            or any(not 0 < value for value in windows)):
        raise ValueError("invalid deadline sweep or missing historical anchor")
    cases = (
        [(c["service_deadline_seconds"], c["upload_window_seconds"], c["mode"]) for c in study["smoke_cases"]]
        if smoke else list(product(deadlines, windows, MODES))
    )
    if (len(set(cases)) != len(cases) or (5.0, 1.5, "nominal") not in cases
            or any(d not in deadlines or w not in windows or mode not in MODES for d, w, mode in cases)
            or any((d, w, "nominal") not in cases for d, w, mode in cases if mode == "reservation_error")):
        raise ValueError("scenarios must be unique and include the historical anchor and matched nominal cases")
    blocks = [base["smoke"]["seeds"]] if smoke else base["seed_blocks"]
    rounds = base["smoke"]["opportunities"] if smoke else base["horizon_opportunities"]
    plan = []
    for block in blocks:
        replicate = block["replicate"]
        timing_seed = keyed_seed("deadline-pressure", block["dropout_outcome"])
        for deadline, window, mode in cases:
            scenario = _scenario_id(deadline, window, mode)
            timing = PostDispatchTiming(
                timing_seed,
                tuple(study["compute_error_factors"]) if mode == "reservation_error" else (1.0, 1.0),
                tuple(study["upload_error_factors"]) if mode == "reservation_error" else (1.0, 1.0),
            )
            for method in DEADLINE_STUDY_METHODS:
                plan.append({
                    "run_id": f"{scenario}-rep{replicate:02d}-{method}", "replicate": replicate,
                    "alpha": study["alpha"], "dropout_mean": study["dropout_mean"],
                    "method": method, "rounds": rounds, "test_evaluation": False,
                    "seeds": {**block, "policy": method_seed(method, block)},
                    "partition_dir": base["partitions"][str(study["alpha"])],
                    "deadline_pressure": {
                        "scenario": scenario, "mode": mode, "service_deadline_seconds": deadline,
                        "upload_window_seconds": window,
                        "timing": {"seed": timing.seed, "compute_factor": timing.compute_factor,
                                   "upload_factor": timing.upload_factor},
                    },
                })
    return plan


def _read_rounds(run_dir):
    with (run_dir / "metrics.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def fairness_from_logs(rounds, accepted_counts):
    """Recover raw and eligibility-adjusted participation from historical round logs."""
    eligible = dict.fromkeys(accepted_counts, 0)
    observed = dict.fromkeys(accepted_counts, 0)
    for row in rounds:
        available, accepted = set(row["nominal_available_ids"]), set(row["accepted_ids"])
        if (len(available) != len(row["nominal_available_ids"]) or len(accepted) != len(row["accepted_ids"])
                or not accepted <= available or not available <= eligible.keys()):
            raise ValueError("invalid client IDs in the round eligibility or acceptance logs")
        for client in available:
            eligible[client] += 1
        for client in accepted:
            observed[client] += 1
    if observed != accepted_counts:
        raise ValueError("logged accepted updates disagree with the saved run summary")
    return eligibility_fairness(observed, eligible)


def _summarize(run_dir, spec):
    rounds = _read_rounds(run_dir)
    if len(rounds) != spec["rounds"]:
        raise ValueError("incomplete deadline-pressure log")
    summary = json.loads((run_dir / "summary.json").read_text())
    timings = [row["deadline_pressure"] for row in rounds]
    fairness = fairness_from_logs(rounds, summary["accepted_counts"])
    invited = sum(len(row["selected_ids"]) for row in rounds)
    late = sum(outcome["late_return"] for row in rounds for outcome in row["outcomes"])
    misses = sum(outcome["deadline_miss"] for row in rounds for outcome in row["outcomes"])
    empty = sum(not row["selected_ids"] for row in rounds)
    fallback = sum(timing["used_fallback"] for timing in timings)
    upload_overruns = sum("upload_window" in timing["realized"]["reasons"] for timing in timings)
    deadline_overruns = sum(bool(timing["realized"]["group"]) and "service_deadline" in timing["realized"]["reasons"]
                            for timing in timings)
    nonempty = len(rounds) - empty

    def slack(stage):
        values = [timing[stage]["deadline_slack_seconds"] for timing in timings
                  if timing[stage]["deadline_slack_seconds"] is not None]
        return (mean(values), min(values)) if values else (None, None)

    planned_mean, planned_min = slack("planned")
    rechecked_mean, rechecked_min = slack("rechecked")
    realized_mean, realized_min = slack("realized")
    return {
        "run": spec, "initial_model_sha256": summary["initial_model_sha256"],
        "nominal_eligibility_sha256": _digest([sorted(row["nominal_available_ids"]) for row in rounds]),
        "rounds": len(rounds), "invited_updates": invited, "group_sizes": [len(row["selected_ids"]) for row in rounds],
        "mean_group_size": invited / len(rounds), "empty_rounds": empty, "empty_round_rate": empty / len(rounds),
        "fallback_rounds": fallback, "fallback_rate": fallback / len(rounds),
        "mean_planned_deadline_slack_seconds": planned_mean, "min_planned_deadline_slack_seconds": planned_min,
        "mean_rechecked_deadline_slack_seconds": rechecked_mean, "min_rechecked_deadline_slack_seconds": rechecked_min,
        "mean_realized_deadline_slack_seconds": realized_mean, "min_realized_deadline_slack_seconds": realized_min,
        "realized_upload_window_overrun_rounds": upload_overruns,
        "realized_upload_window_overrun_rate": upload_overruns / nonempty if nonempty else None,
        "realized_deadline_overrun_rounds": deadline_overruns,
        "realized_deadline_overrun_rate": deadline_overruns / nonempty if nonempty else None,
        "modeled_invited_deadline_misses": misses, "modeled_invited_deadline_miss_rate": misses / invited if invited else None,
        "late_returns": late, "late_return_rate": late / invited if invited else None,
        "accepted_training_examples": sum(row["accepted_training_examples"] for row in rounds), **fairness,
    }


def _compare(summaries):
    by_scenario = defaultdict(dict)
    for summary in summaries:
        spec = summary["run"]
        condition = spec["deadline_pressure"]
        by_scenario[condition["scenario"], spec["method"]][spec["replicate"]] = summary
    comparisons = []
    historical = _scenario_id(5.0, 1.5, "nominal")
    for (scenario, method), rows in sorted(by_scenario.items()):
        condition = next(iter(rows.values()))["run"]["deadline_pressure"]
        reference = (_scenario_id(condition["service_deadline_seconds"], condition["upload_window_seconds"], "nominal")
                     if condition["mode"] == "reservation_error" else historical)
        if scenario == reference:
            continue
        matches = by_scenario.get((reference, method), {})
        ids = sorted(rows.keys() & matches.keys())
        endpoints = {}
        for metric in ENDPOINTS:
            differences = [rows[key][metric] - matches[key][metric] for key in ids
                           if rows[key][metric] is not None and matches[key][metric] is not None]
            endpoints[metric] = {"defined_pairs": len(differences),
                                 "mean_difference": mean(differences) if differences else None}
        comparisons.append({"method": method, "scenario": scenario, "reference": reference,
                            "paired_block_ids": ids, "endpoints": endpoints})
    return comparisons


def run(study_path, name, root, *, smoke, resume):
    study = yaml.safe_load(study_path.read_text())
    runner = femnist_evaluation if name == "femnist" else shakespeare_evaluation
    base_path = Path(study["workloads"][name])
    base = runner.load_config(base_path)
    plan = build_plan(study, base, smoke=smoke)
    if (root / "plan.json").exists() and not resume:
        raise FileExistsError(f"study already exists at {root}; use another root or use --resume")
    root.mkdir(parents=True, exist_ok=True)
    hashed_sources = ("deadline_study.py", "deadlines.py", "direct_scheduler.py", "direct_ga.py",
                      "evaluation_methods.py", "baselines.py", "femnist_evaluation.py",
                      "shakespeare_evaluation.py", "shakespeare_runtime.py", "dropout.py", "environment.py",
                      "capacity_reference.py", "target_accounting.py", "federation.py",
                      "model.py", "shakespeare.py", "gradient_coverage.py")
    identity = {
        "workload": name, "experiment": "deadline_pressure", "smoke": smoke,
        "plan_sha256": _digest(plan), "base_configuration_sha256": sha256_file(base_path),
        "pressure_configuration_sha256": sha256_file(study_path),
        "environment_sha256": sha256_file(Path(base["environment_path"])),
        "partition_manifest_sha256": sha256_file(Path(base["partitions"][str(study["alpha"])]) / "manifest.json"),
        "source_sha256": {source: sha256_file(Path(__file__).with_name(source)) for source in hashed_sources},
        "software_versions": software_versions(),
    }
    _freeze(root / "manifest.json", {"identity": identity, "base_configuration": base, "pressure_configuration": study})
    _freeze(root / "plan.json", {"identity": identity, "runs": plan})
    torch.set_num_threads(base["intraop_threads"])
    torch.set_num_interop_threads(base["interop_threads"])
    summaries = []
    paired_eligibility = {}
    for spec in plan:
        run_dir = root / "runs" / spec["run_id"]
        run_identity = {"plan_identity": identity, "run": spec}
        if not _verified_complete(run_dir, run_identity):
            if run_dir.exists():
                if not resume:
                    raise FileExistsError(f"incomplete run at {run_dir}; use --resume")
                preserved = root / "incomplete-attempts" / f"{run_dir.name}-{uuid.uuid4().hex}"
                preserved.parent.mkdir(parents=True, exist_ok=True)
                run_dir.rename(preserved)
            run_dir.mkdir(parents=True, exist_ok=False)
            runner._run_one(base, spec, run_dir)
            write_json(run_dir / "completion.json", {"run_identity_sha256": _digest(run_identity),
                                                    "sha256": _completion_hashes(run_dir)})
        summary = _summarize(run_dir, spec)
        block = spec["replicate"]
        paired = (summary["nominal_eligibility_sha256"], summary["initial_model_sha256"])
        if paired_eligibility.setdefault(block, paired) != paired:
            raise RuntimeError(f"paired runs disagree on round-start eligibility or initial model in block {block}")
        summaries.append(summary)
    output = root / "aggregation.json"
    write_json(output, {
        "plan_identity": identity, "complete": len(summaries), "expected": len(plan),
        "completed_runs": summaries, "paired_analysis": {"descriptive_only": True, "comparisons": _compare(summaries)},
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/deadline_pressure.yaml"))
    parser.add_argument("--dataset", choices=("femnist", "shakespeare"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--eligibility-from", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.eligibility_from is not None:
        summary = json.loads((args.eligibility_from / "summary.json").read_text())
        report = fairness_from_logs(_read_rounds(args.eligibility_from), summary["accepted_counts"])
        root.mkdir(parents=True, exist_ok=True)
        output = root / "eligibility_fairness.json"
        _freeze(output, {"source_run": str(args.eligibility_from.resolve()), **report})
    else:
        if args.dataset is None:
            parser.error("--dataset is required for --smoke or --execute")
        output = run(args.config, args.dataset, root, smoke=args.smoke, resume=args.resume)
    print(json.dumps({"report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
