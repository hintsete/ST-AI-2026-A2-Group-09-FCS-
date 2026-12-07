"""Paired statistics and text reports for the assignment benchmark."""

from collections import Counter
from itertools import groupby
import json
from statistics import mean, median, stdev

import numpy as np

from .reproducibility import write_json


def signed_rank(differences):
    """Exact two-sided sign permutation of Wilcoxon midranks, with zeros removed."""
    ordered = sorted((abs(value), value > 0) for value in differences if value != 0)
    next_rank = 1
    observed = total = 0
    distribution = Counter({0: 1})
    for _, group in groupby(ordered, key=lambda item: item[0]):
        ties = list(group)
        doubled_rank = 2 * next_rank + len(ties) - 1
        next_rank += len(ties)
        for _, positive in ties:
            observed += doubled_rank * positive
            total += doubled_rank
            updated = distribution.copy()
            for rank_sum, count in distribution.items():
                updated[rank_sum + doubled_rank] += count
            distribution = updated
    tail = sum(count for rank_sum, count in distribution.items()
               if abs(2 * rank_sum - total) >= abs(2 * observed - total))
    return {"w_plus": observed / 2, "nonzero_pairs": len(ordered), "p": tail / 2**len(ordered)}


def comparisons(samples, reference, *, digits=12):
    primary = samples[reference]
    records = []
    for method, values in samples.items():
        if method != reference:
            differences = [round(a - b, digits) for a, b in zip(primary, values, strict=True)]
            records.append({"reference": reference, "comparator": method, "pairs": len(differences),
                            "mean_difference": mean(differences), "median_difference": median(differences),
                            "negative_pairs": sum(value < 0 for value in differences),
                            "positive_pairs": sum(value > 0 for value in differences),
                            **signed_rank(differences)})
    running = 0.0
    for index, row in enumerate(sorted(records, key=lambda row: row["p"])):
        running = max(running, min(1.0, row["p"] * (len(records) - index)))
        row["holm_p"] = running
    return records


def _summary(samples):
    return {"mean": mean(samples), "std": stdev(samples), "min": min(samples), "max": max(samples)}


def load_completed_benchmark(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    pricing = json.loads((root / "pricing.json").read_text(encoding="utf-8"))["instances"]
    seeds, methods = manifest["seeds"], manifest["methods"]
    completed = [row for row in manifest["runs"] if row["status"] == "complete"]
    indexed = {(row["seed"], row["method"]): row for row in completed}
    expected = {(seed, method) for seed in seeds for method in methods}
    if (not expected or len(completed) != len(expected) or indexed.keys() != expected
            or [row["seed"] for row in pricing] != seeds):
        raise ValueError("The benchmark requires one complete run per seed and method and a matching pricing audit")
    return manifest, {name: [indexed[seed, name] for seed in seeds] for name in methods}, pricing


def target_times(runs, horizon_seconds):
    """Return target hits and restricted hours, where a miss receives the horizon."""
    reached, restricted_hours = [], []
    for run in runs:
        hit = run["first_hit"]
        seconds = horizon_seconds
        if hit is not None and hit["scheduled_elapsed_seconds"] <= horizon_seconds:
            reached.append(hit)
            seconds = hit["scheduled_elapsed_seconds"]
        restricted_hours.append(seconds / 3600)
    return reached, restricted_hours


def build_report(root):
    manifest, learning, pricing = load_completed_benchmark(root)
    workload = manifest.get("workload", "femnist")
    dataset_name = {"femnist": "FEMNIST", "shakespeare": "Shakespeare"}[workload]
    seeds = manifest["seeds"]
    rounds = manifest["rounds"]
    period = manifest["base_config"]["round_period_seconds"]
    followup = rounds * period
    accuracy = {name: [row["final_accuracy"] for row in rows] for name, rows in learning.items()}
    convergence = {name: target_times(runs, followup) for name, runs in learning.items()}
    restricted_time_hours = {name: times for name, (_, times) in convergence.items()}
    score = {name: [row["methods"][name]["best_score"] for row in pricing] for name in pricing[0]["methods"]}
    gaps = {name: [row["methods"][name]["gap_percent"] for row in pricing] for name in score}
    learning_stats = {}
    for name, runs in learning.items():
        reached, _ = convergence[name]
        learning_stats[name] = {
            "final_accuracy": _summary(accuracy[name]),
            "final_loss": _summary([run["final_loss"] for run in runs]),
            "accepted": _summary([run["accepted"] for run in runs]),
            "reached": len(reached), "trials": len(runs),
            "median_scheduled_seconds_if_reached": median(row["scheduled_elapsed_seconds"] for row in reached) if reached else None,
            "median_active_seconds_if_reached": median(row["active_seconds"] for row in reached) if reached else None,
            "scheduler_seconds": _summary([run["scheduler_seconds"] for run in runs]),
            "restricted_time_hours": _summary(restricted_time_hours[name]),
        }
        if workload == "shakespeare":
            learning_stats[name]["final_perplexity"] = _summary([float(np.exp(run["final_loss"])) for run in runs])
    reference = "capacity_utility" if "capacity_utility" in learning else "archive_ga"
    participation = {}
    if all("participation" in row for runs in learning.values() for row in runs):
        for name, runs in learning.items():
            rows = [run["participation"] for run in runs]
            n_forecast = sum(row["forecast_observations"] for row in rows)
            participation[name] = {
                **{key: sum(row[key] for row in rows) for key in (
                    "eligible", "individually_feasible", "invited", "exact_candidate_rounds",
                )},
                "accepted": sum(run["accepted"] for run in runs),
                "attempt_brier_score": (
                    sum(row["attempt_brier_score"] * row["forecast_observations"] for row in rows
                        if row["attempt_brier_score"] is not None) / n_forecast if n_forecast else None
                ),
                "forecast_observations": n_forecast,
                "initial_accuracy_mean": mean(run["trajectory"][0]["accuracy"] for run in runs),
            }
            for key in ("raw_requests", "worst_raw_shortfall", "writers_with_accepted_update",
                        "operational_requests", "worst_operational_shortfall"):
                values = [row[key] for row in rows if row.get(key) is not None]
                participation[name][f"mean_{key}"] = mean(values) if values else None
    results = {
        "mode": manifest["mode"], "seeds": seeds, "target_accuracy": manifest["target_accuracy"],
        "workload": workload, "workload_calibration": manifest.get("workload_calibration"),
        "majority_character_baseline": manifest.get("majority_character_baseline"),
        "condition": manifest.get("condition", "published_replay"),
        "target_sustain_rounds": manifest.get("target_sustain_rounds", 1),
        "learning": learning_stats, "pricing_fitness": {name: _summary(values) for name, values in score.items()},
        "exact_gap_percent": {name: _summary(values) for name, values in gaps.items()},
        "participation": participation,
        "wilcoxon_final_accuracy": comparisons(accuracy, reference),
        "wilcoxon_restricted_time_hours": comparisons(restricted_time_hours, reference),
        "wilcoxon_pricing_fitness": comparisons(score, "ga"),
        "replay_ga": {key: sum(run[key] for run in learning["archive_ga"]) for key in (
            "ga_rounds", "ga_improved_rounds", "ga_retained_objective_improvement",
        )},
    }
    write_json(root / "analysis.json", results)
    lines = [
        f"# {dataset_name} assignment benchmark", "",
        f"Mode **{manifest['mode']}**. {len(seeds)} independent paired seeds, {rounds} rounds per run. "
        f"Validation target **{manifest['target_accuracy']:.1%}** across "
        f"{manifest.get('target_sustain_rounds', 1)} consecutive validations.", "",
        f"Condition **{results['condition']}**. Scheduled time combines replay timing, modeled service, "
        "and measured scheduler overhead.", "",
        f"## Genuine {dataset_name} training", "",
    ]
    if workload == "shakespeare":
        calibration = manifest["workload_calibration"]
        lines.extend([
            f"The next-character model uses {calibration['class_count']} output tokens. "
            f"Measured reference compute was {calibration['reference_batch_seconds'] * 1000:.3f} ms per "
            f"{calibration['batch_size']}-example optimizer batch. Each upload models a "
            f"{calibration['payload_bytes']:,}-byte tensor payload.", "",
        ])
        if results["majority_character_baseline"] is not None:
            majority = results["majority_character_baseline"]["validation_accuracy"]
            lines.extend([f"Predicting the most frequent character in the training data achieves {majority:.3%} "
                          "validation accuracy.", ""])
    lines.extend([
        "| Method | Reached target | Mean final accuracy | Mean restricted hours | Median scheduled hours among hits | Median active seconds among hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, row in learning_stats.items():
        scheduled = row["median_scheduled_seconds_if_reached"]
        active = row["median_active_seconds_if_reached"]
        clock = "—" if scheduled is None else f"{scheduled/3600:.3f} | {active:.3f}"
        if scheduled is None:
            clock = "— | —"
        lines.append(f"| {name} | {row['reached']}/{row['trials']} | {row['final_accuracy']['mean']:.3%} | "
                     f"{row['restricted_time_hours']['mean']:.3f} | {clock} |")
    lines.extend(["", "Timing medians describe the runs that reached the target. Misses are retained in the run records.",
                  f"Restricted time caps follow-up at {followup/3600:g} scheduled hours. A miss contributes the cap.",
                  f"GA improved its starting archive objective in {results['replay_ga']['ga_improved_rounds']} "
                  f"of {results['replay_ga']['ga_rounds']} genuine replay rounds."])
    if workload == "shakespeare":
        lines.extend(["", "### Final character prediction", "",
                      "Perplexity is the exponential of each seed's sample-weighted validation loss, averaged across seeds.", "",
                      "| Method | Mean cross-entropy | Mean perplexity |",
                      "| --- | ---: | ---: |"])
        for name, row in learning_stats.items():
            lines.append(f"| {name} | {row['final_loss']['mean']:.4f} | {row['final_perplexity']['mean']:.3f} |")
    if participation:
        lines.extend(["", "## Participation", "",
                      "| Method | Eligible | Individually feasible | Invited | Accepted | Attempt Brier |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name, row in participation.items():
            brier = row["attempt_brier_score"]
            fields = " | ".join(str(row[key]) for key in ("eligible", "individually_feasible", "invited", "accepted"))
            score_text = "—" if brier is None else f"{brier:.4f}"
            lines.append(f"| {name} | {fields} | {score_text} |")
        operational = {name: row for name, row in participation.items() if row["mean_operational_requests"] is not None}
        if operational:
            lines.extend(["", "### Operational targets", "",
                          "| Method | Raw demand per seed | Operational demand per seed | Withheld per seed | Mean worst operational shortfall | Exact rounds |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"])
            for name, row in operational.items():
                raw, target = row["mean_raw_requests"], row["mean_operational_requests"]
                lines.append(f"| {name} | {raw:.3f} | {target:.3f} | {raw - target:.3f} | "
                             f"{row['mean_worst_operational_shortfall']:.3f} | {row['exact_candidate_rounds']} |")
    lines.extend(["", "## Exact pricing benchmark", "",
                  "| Method | Mean best fitness | Sample SD | Best across seeds | Mean exact gap |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, stats in results["pricing_fitness"].items():
        lines.append(f"| {name} | {stats['mean']:.5f} | {stats['std']:.5f} | {stats['max']:.5f} | {results['exact_gap_percent'][name]['mean']:.2f}% |")
    for title, rows in (("Restricted time to target (hours)", results["wilcoxon_restricted_time_hours"]),
                        ("Final validation accuracy", results["wilcoxon_final_accuracy"]),
                        ("Pricing fitness", results["wilcoxon_pricing_fitness"])):
        lines.extend(["", f"## {title} paired Wilcoxon tests", "",
                      "Differences subtract the comparator from the reference.", "",
                      "| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        for row in rows:
            lines.append(
                f"| {row['reference']} | {row['comparator']} | {row['negative_pairs']} / {row['positive_pairs']} | "
                f"{row['mean_difference']:.6g} | {row['median_difference']:.6g} | {row['holm_p']:.5g} |"
            )
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
