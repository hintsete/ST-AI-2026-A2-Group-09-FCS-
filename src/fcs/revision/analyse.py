"""Tables, paired tests and figures from finished runs.

Only complete blocks (every planned method present) enter a comparison, and runs
made with different code, data or settings are refused.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..femnist_evaluation_statistics import exact_wilcoxon
from ..reproducibility import keyed_seed
from .metrics import OPERATOR_SUMMARY_FIELDS
from .policies import GENERATION_METHODS, LABELS
from .run import Study, load_study, plan

ENDPOINTS = {  # endpoint: higher is better
    "jain_accepted": True, "jain_eligibility_normalised": True, "test_accuracy": True, "test_loss": False,
    "accepted": True, "deadline_miss_rate": False, "acceptance_rate": True,
}
TESTED = ("jain_accepted", "jain_eligibility_normalised", "test_accuracy", "deadline_miss_rate")
REPORTED = (*ENDPOINTS, "scheduler_seconds_median", "clients_with_an_accepted_update", "never_eligible_clients")
TELEMETRY_REPORTED = (
    "invited", "deadline_misses", "dropout", "dropout_rate", "scheduler_runtime_ms_median",
    "selected_count_mean", "accepted_count_mean", "gradient_report_upload_seconds_total",
    "gradient_report_attempted_bytes_total", "gradient_report_valid_bytes_total", "queue_backlog_total_mean",
    "queue_backlog_total_final", "queue_backlog_max", "objective_value_mean", "repair_count_total",
    "repair_removals_total", "fitness_requests_total", "objective_evaluations_total",
)


def load_runs(study: Study) -> list[dict[str, Any]]:
    rows, shared = [], {}
    for spec in plan(study):
        folder = Path(study.output_root) / "runs" / spec["run_id"]
        if not (folder / "summary.json").exists():
            continue
        who = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
        common = {k: who[k] for k in ("settings", "code_sha256", "trace_sha256")}
        if shared.setdefault("all", common) != common:
            raise RuntimeError(f"{spec['run_id']} used different code, settings or traces from the other runs")
        task = (who["data_sha256"], who["learning_rate"])
        if shared.setdefault(spec["task"], task) != task:
            raise RuntimeError(f"{spec['run_id']} used different prepared data or another learning rate")
        if who["learning_rate"] != float(study.tasks[spec["task"]]["learning_rate"]):
            raise RuntimeError(f"{spec['run_id']} does not use the learning rate in the config")
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        rows.append({**summary, "folder": folder})
    return rows


def complete_blocks(study: Study, rows: list[dict]) -> tuple[dict[tuple, dict[int, dict[str, dict]]], int]:
    grouped: dict[tuple, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        grouped[(row["task"], row["pressure"], row["alpha"])][row["partition"]][row["method"]] = row
    skipped, kept = 0, {}
    for condition, blocks in grouped.items():
        good = {}
        for partition, methods in blocks.items():
            if set(methods) != set(study.methods):
                skipped += 1
                continue
            if len({m["partition_sha256"] for m in methods.values()}) != 1:
                raise RuntimeError(f"methods of {condition} partition {partition} used different data splits")
            good[partition] = methods
        if good:
            kept[condition] = dict(sorted(good.items()))
    return kept, skipped


def holm(p_values: Sequence[float]) -> list[float]:
    order = np.argsort(p_values, kind="stable")
    adjusted, running = [0.0] * len(p_values), 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


def paired(left: Sequence[float], right: Sequence[float], seed: int, resamples: int = 10000) -> dict[str, Any]:
    difference = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(difference), size=(resamples, len(difference)))
    low, high = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
    return {"pairs": len(difference), "mean_difference": float(difference.mean()), "ci_low": float(low),
            "ci_high": float(high), "p": exact_wilcoxon(difference.tolist(), 1e-12)["p_two_sided"]}


def comparisons(study: Study, blocks: dict, references: Sequence[str]) -> list[dict[str, Any]]:
    """Reference minus every other method; one Holm family per reference and endpoint."""
    records = []
    for reference in references:
        for endpoint in TESTED:
            family = []
            for condition, block in blocks.items():
                for method in study.methods:
                    if method == reference:
                        continue
                    pairs = [(b[reference][endpoint], b[method][endpoint]) for b in block.values()
                             if b[reference][endpoint] is not None and b[method][endpoint] is not None]
                    if not pairs:
                        continue
                    seed = keyed_seed("revision-bootstrap", reference, endpoint, *condition, method)
                    result = paired(*zip(*pairs), seed)
                    sign = 1 if ENDPOINTS[endpoint] else -1
                    family.append({"task": condition[0], "pressure": condition[1], "alpha": condition[2],
                                   "reference": reference, "method": method, "endpoint": endpoint, **result,
                                   "favours": "neither" if result["mean_difference"] == 0 else
                                   reference if sign * result["mean_difference"] > 0 else method})
            for record, value in zip(family, holm([r["p"] for r in family])):
                record["holm_p"], record["family_size"] = value, len(family)
            records += family
    return records


def describe(study: Study, blocks: dict) -> list[dict[str, Any]]:
    table = []
    has_telemetry = any("scheduler_runtime_ms_median" in run for condition in blocks.values()
                        for methods in condition.values() for run in methods.values())
    endpoints = (*REPORTED, *TELEMETRY_REPORTED) if has_telemetry else REPORTED
    if any("crossover_operations_total" in run for condition in blocks.values()
           for methods in condition.values() for run in methods.values()):
        endpoints = (*endpoints, "scheduler_runtime_ms_total", *OPERATOR_SUMMARY_FIELDS)
    for (task, pressure, alpha), block in blocks.items():
        for method in study.methods:
            row = {"task": task, "pressure": pressure, "alpha": alpha, "method": method,
                   "label": LABELS[method], "partitions": len(block)}
            for endpoint in endpoints:
                values = [value for b in block.values() if (value := b[method].get(endpoint)) is not None]
                row[f"{endpoint}_mean"] = float(np.mean(values)) if values else None
                row[f"{endpoint}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            table.append(row)
    return table


def ga_versus_greedy(blocks: dict) -> list[dict[str, Any]]:
    result = []
    for (task, pressure, alpha), block in blocks.items():
        runs = [b["ga"] for b in block.values() if "ga" in b]
        rounds = sum(r["ga_rounds"] for r in runs)
        if rounds:
            result.append({"task": task, "pressure": pressure, "alpha": alpha, "rounds": rounds,
                           "improved_rounds": sum(r["ga_improved_rounds"] for r in runs),
                           "improved_share": sum(r["ga_improved_rounds"] for r in runs) / rounds,
                           "mean_relative_gain": float(np.mean([r["ga_mean_relative_gain"] for r in runs]))})
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def _style(position: int) -> dict[str, Any]:
    # Eleven lines: colour plus dash keeps them apart in grey-scale print.
    colours = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00")
    return {"color": colours[position % 6], "linestyle": ("-", "--", ":")[position // 6 % 3], "linewidth": 1.4}


def generation_reports(study: Study, blocks: dict, output: Path) -> None:
    """Compare the generation sweep and aggregate its scored population snapshots."""
    if not set(study.methods) <= GENERATION_METHODS.keys() or "b0_uniform_g20" not in study.methods:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparison, convergence = [], []
    for (task, pressure, alpha), block in blocks.items():
        condition = {"task": task, "pressure": pressure, "alpha": alpha}
        values = {}
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for position, method in enumerate(study.methods):
            runs = [partition[method] for partition in block.values()]
            by_generation = defaultdict(list)
            gains = []
            for run in runs:
                for line in (run["folder"] / "rounds.jsonl").read_text(encoding="utf-8").splitlines():
                    search = json.loads(line)["search"]
                    trace = search["generation_trace"]
                    if trace:
                        gains.append(search["gain_over_greedy"])
                    for row in trace:
                        by_generation[row["generation"]].append(row)
            curve = []
            for generation, samples in sorted(by_generation.items()):
                averages = {key: _mean(sample[key] for sample in samples)
                            for key in samples[0] if key != "generation"}
                curve.append({**condition, "method": method, "generation": generation,
                              "round_samples": len(samples), **averages})
            convergence.extend(curve)
            for axis, key in zip(axes, ("best_objective", "best_gain_over_greedy"), strict=True):
                axis.plot([p["generation"] for p in curve],
                          [p[key] if p[key] is not None else np.nan for p in curve],
                          marker=".", label=LABELS[method], **_style(position))
            values[method] = {
                **{key: _mean(run[key] for run in runs) for key in (
                    "scheduler_runtime_ms_total", "scheduler_runtime_ms_median", "objective_evaluations_total",
                    "objective_value_mean", "jain_eligibility_normalised", "test_accuracy", "deadline_miss_rate",
                    "accepted", "invited", "repair_count_total"
                )},
                "final_validation_accuracy": _mean(run["final_val"]["accuracy"] for run in runs),
                "objective_gain_over_greedy": _mean(gains),
            }

        axes[0].set(xlabel="Generation (0 = initialization)", ylabel="Mean best objective")
        axes[1].set(xlabel="Generation (0 = initialization)", ylabel="Mean best objective gain over Greedy")
        axes[1].legend(fontsize=7)
        suffix = f"{task}_{pressure}_a{alpha:g}"
        _save_generation_figure(plt, fig, output / f"ga_convergence_{suffix}")

        fig, axis = plt.subplots(figsize=(8.5, 4.5))
        labels = [LABELS[method] for method in study.methods]
        axis.barh(labels, [v["scheduler_runtime_ms_median"] for v in values.values()])
        axis.invert_yaxis()
        axis.set_xlabel("Median scheduler runtime per round (ms), averaged over partitions")
        _save_generation_figure(plt, fig, output / f"ga_scheduler_runtime_{suffix}")

        for method, current in values.items():
            family, _ = GENERATION_METHODS[method]
            references = dict.fromkeys(("b0_uniform_g20", f"{family}_g20"))
            for reference in references:
                if reference not in values:
                    continue
                baseline = values[reference]
                time_ms = current["scheduler_runtime_ms_total"]
                baseline_evaluations = baseline["objective_evaluations_total"]
                comparison.append({
                    **condition, "method": method, "reference": reference, "partitions": len(block), **current,
                    "runtime_speedup": baseline["scheduler_runtime_ms_total"] / time_ms if time_ms else None,
                    "objective_evaluation_reduction_percent":
                        100 * (1 - current["objective_evaluations_total"] / baseline_evaluations)
                        if baseline_evaluations else None,
                    "fairness_change_pp": _change_pp(current, baseline, "jain_eligibility_normalised"),
                    "test_accuracy_change_pp": _change_pp(current, baseline, "test_accuracy"),
                    "final_validation_accuracy_change_pp": _change_pp(current, baseline, "final_validation_accuracy"),
                    "deadline_miss_change_pp": _change_pp(current, baseline, "deadline_miss_rate"),
                })
    write_csv(output / "ga_generation_comparison.csv", comparison)
    write_csv(output / "ga_convergence.csv", convergence)


def _mean(values) -> float | None:
    known = [value for value in values if value is not None]
    return float(np.mean(known)) if known else None


def _change_pp(current: dict, baseline: dict, key: str) -> float | None:
    a, b = current[key], baseline[key]
    return 100 * (a - b) if a is not None and b is not None else None


def _save_generation_figure(plt, figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(f"{path}.pdf")
    figure.savefig(f"{path}.png", dpi=160)
    plt.close(figure)


def figures(study: Study, blocks: dict, output: Path, benchmark: Path | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for (task, pressure, alpha), block in blocks.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for position, method in enumerate(study.methods):
            curves = {"accuracy": [], "loss": []}
            for b in block.values():
                lines = (b[method]["folder"] / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
                values = [json.loads(line)["val"] for line in lines]
                for key in curves:
                    curves[key].append([b[method]["initial_val"][key], *(v[key] for v in values)])
            for axis, key in zip(axes, curves):
                mean = np.mean(curves[key], axis=0)
                axis.plot(range(len(mean)), mean, label=LABELS[method], **_style(position))
        axes[0].set(xlabel="Round", ylabel="Validation accuracy")
        axes[1].set(xlabel="Round", ylabel="Validation loss")
        axes[1].legend(fontsize=7)
        fig.suptitle(f"{task}, Dirichlet {alpha:g}, {pressure} deadline: mean of {len(block)} partitions")
        fig.tight_layout()
        fig.savefig(output / f"learning_{task}_{pressure}_a{alpha:g}.pdf")
        fig.savefig(output / f"learning_{task}_{pressure}_a{alpha:g}.png", dpi=160)
        plt.close(fig)
    if benchmark:
        with benchmark.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        fig, axis = plt.subplots(figsize=(6.5, 4.5))
        for position, method in enumerate(dict.fromkeys(m for m in LABELS if m in {r["method"] for r in rows})):
            sizes = sorted({int(r["clients"]) for r in rows})
            samples = [[1000 * float(r["seconds"]) for r in rows
                        if r["method"] == method and int(r["clients"]) == n] for n in sizes]
            axis.plot(sizes, [np.median(s) for s in samples], marker="o", markersize=3,
                      label=LABELS[method], **_style(position))
        axis.set(xlabel="Number of clients", ylabel="Scheduler time per round (ms, median)", yscale="log")
        axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / "scheduler_runtime.pdf")
        fig.savefig(output / "scheduler_runtime.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", default="ga,greedy")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output-root")
    arguments = parser.parse_args()
    study = load_study(arguments.config)
    if arguments.output_root:
        study = Study(**{**study.__dict__, "output_root": arguments.output_root})
    rows = load_runs(study)
    blocks, skipped = complete_blocks(study, rows)
    arguments.output.mkdir(parents=True, exist_ok=True)
    references = [r for r in arguments.references.split(",") if r in study.methods]
    write_csv(arguments.output / "methods.csv", describe(study, blocks))
    write_csv(arguments.output / "paired_tests.csv", comparisons(study, blocks, references))
    write_csv(arguments.output / "ga_versus_greedy.csv", ga_versus_greedy(blocks))
    figures(study, blocks, arguments.output, arguments.benchmark)
    generation_reports(study, blocks, arguments.output)
    planned = len(plan(study))
    status = {"planned_runs": planned, "finished_runs": len(rows), "incomplete_blocks_left_out": skipped,
              "partitions_per_condition": {"/".join(map(str, k)): len(v) for k, v in blocks.items()},
              "blocks_run_on_mixed_devices": sum(
                  len({m["device_name"] for m in b.values()}) > 1 for c in blocks.values() for b in c.values()),
              "diverged_runs": [r["run_id"] for r in plan(study) if (
                  Path(study.output_root) / "runs" / r["run_id"] / "diverged.json").exists()],
              "complete": len(rows) == planned}
    (arguments.output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
