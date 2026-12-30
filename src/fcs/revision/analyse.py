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
from .policies import LABELS
from .run import Study, load_study, plan
from .search import LOCAL_SEARCH_COUNTS

ENDPOINTS = {  # endpoint: higher is better
    "jain_accepted": True, "jain_eligibility_normalised": True, "test_accuracy": True, "test_loss": False,
    "accepted": True, "deadline_miss_rate": False, "acceptance_rate": True,
}
TESTED = ("jain_accepted", "jain_eligibility_normalised", "test_accuracy", "deadline_miss_rate")
TRACK5_SECONDARY = {
    "validation_accuracy_final": True, "accepted_count_mean": True, "scheduler_runtime_ms_median": False,
    "gradient_report_bytes_total": False, "objective_evaluations_total": False,
}
REPORTED = (*ENDPOINTS, "scheduler_seconds_median", "clients_with_an_accepted_update", "never_eligible_clients")
TELEMETRY_REPORTED = (
    "invited", "deadline_misses", "dropout", "dropout_rate", "scheduler_runtime_ms_median",
    "selected_count_mean", "accepted_count_mean", "gradient_report_upload_seconds_total",
    "gradient_report_attempted_bytes_total", "gradient_report_valid_bytes_total", "queue_backlog_total_mean",
    "queue_backlog_total_final", "queue_backlog_max", "objective_value_mean", "repair_count_total",
    "repair_removals_total", "fitness_requests_total", "objective_evaluations_total",
    "gradient_report_bytes_total", "cached_report_count_total", "scheduler_runtime_ms_total",
    "validation_accuracy_final",
)
SEARCH_COMPARISON_METRICS = (
    "scheduler_runtime_ms_median", "scheduler_runtime_ms_total", "jain_eligibility_normalised",
    "test_accuracy", "deadline_miss_rate", "accepted", "invited", "objective_evaluations_total",
    "initial_greedy_objective_mean", "objective_value_mean", "objective_gain_over_greedy_mean",
    *(f"{key}_total" for key in LOCAL_SEARCH_COUNTS),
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
            runs = list(methods.values())
            for key in ("seeds", "initial_model_sha256", "deadline", "eligible_counts"):
                if all(key in run for run in runs) and any(run[key] != runs[0][key] for run in runs[1:]):
                    raise RuntimeError(f"methods of {condition} partition {partition} differ in {key}")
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
    sd = float(difference.std(ddof=1)) if len(difference) > 1 else 0.0
    return {"pairs": len(difference), "mean_difference": float(difference.mean()), "ci_low": float(low),
            "ci_high": float(high), "paired_cohens_dz": float(difference.mean()) / sd if sd > 0 else None,
            "p": exact_wilcoxon(difference.tolist(), 1e-12)["p_two_sided"]}


def comparisons(study: Study, blocks: dict, references: Sequence[str],
                endpoints: Sequence[str] = TESTED) -> list[dict[str, Any]]:
    """Reference minus every other method; one Holm family per reference and endpoint."""
    records = []
    for reference in references:
        for endpoint in endpoints:
            family = []
            for condition, block in blocks.items():
                for method in study.methods:
                    if method == reference:
                        continue
                    pairs = list(partition_differences(block, reference, method, endpoint).values())
                    if not pairs:
                        continue
                    seed = keyed_seed("revision-bootstrap", reference, endpoint, *condition, method)
                    result = paired(*zip(*pairs), seed)
                    sign = 1 if (ENDPOINTS | TRACK5_SECONDARY)[endpoint] else -1
                    family.append({"task": condition[0], "pressure": condition[1], "alpha": condition[2],
                                   "reference": reference, "method": method, "endpoint": endpoint, **result,
                                   "favours": "neither" if result["mean_difference"] == 0 else
                                   reference if sign * result["mean_difference"] > 0 else method})
            for record, value in zip(family, holm([r["p"] for r in family])):
                record["holm_p"], record["family_size"] = value, len(family)
            records += family
    return records


def partition_differences(block: dict, reference: str, method: str, endpoint: str) -> dict:
    values = {}
    for partition, methods in block.items():
        left, right = methods[reference], methods[method]
        a, b = left.get(endpoint), right.get(endpoint)
        if a is None or b is None:
            continue
        if endpoint == "scheduler_runtime_ms_median" and left.get("device_name") != right.get("device_name"):
            continue
        values[partition] = (a, b)
    return values


def describe(study: Study, blocks: dict) -> list[dict[str, Any]]:
    table = []
    has_telemetry = any("scheduler_runtime_ms_median" in run for condition in blocks.values()
                        for methods in condition.values() for run in methods.values())
    endpoints = (*REPORTED, *TELEMETRY_REPORTED) if has_telemetry else REPORTED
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


def _tex(text: str) -> str:
    return text.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def write_ieee_table(path: Path, caption: str, columns: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    if not rows:
        return
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}", r"\small",
             r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline",
             " & ".join(columns) + r" \\", r"\hline"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def paper_tables(output: Path, method_rows: list[dict], contrasts: list[dict], blocks: dict,
                 references: Sequence[str]) -> None:
    """Export publication tables and the independent partition differences behind them."""
    fields = [
        ("jain_eligibility_normalised", "Norm. Jain", 1, 3), ("jain_accepted", "Raw Jain", 1, 3),
        ("validation_accuracy_final", r"Val. (\%)", 100, 2), ("test_accuracy", r"Test (\%)", 100, 2),
        ("deadline_miss_rate", r"Miss (\%)", 100, 2),
        ("accepted_count_mean", "Accepted/round", 1, 2), ("scheduler_runtime_ms_median", "Sched. ms", 1, 2),
        ("gradient_report_bytes_total", "Report MB", 1e-6, 2),
        ("objective_evaluations_total", "Obj. evals", 1, 0),
    ]
    for task, pressure, alpha in blocks:
        group = [row for row in method_rows if (row["task"], row["pressure"], row["alpha"]) == (task, pressure, alpha)]
        body = []
        for row in group:
            cells = [_tex(row["label"]), str(row["partitions"])]
            for key, _, scale, digits in fields:
                value = row.get(f"{key}_mean")
                cells.append("--" if value is None else f"{value * scale:.{digits}f}")
            body.append(cells)
        condition = f"{_tex(task)}, {pressure} deadline, $\\alpha={alpha:g}$"
        filename = f"{task}_{pressure}_a{alpha:g}"
        write_ieee_table(output / f"ieee_methods_{filename}.tex",
                         f"{condition}. Means over matched partitions.",
                         ["Method", "$n$", *(field[1] for field in fields)], body)
        body = []
        for row in contrasts:
            if (row["task"], row["pressure"], row["alpha"]) != (task, pressure, alpha) or (
                    row["endpoint"] != "jain_eligibility_normalised"):
                continue
            effect = row["paired_cohens_dz"]
            body.append([_tex(f"{row['reference']} vs {row['method']} / {row['endpoint']}"), str(row["pairs"]),
                         f"{row['mean_difference']:.4f}", f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]",
                         "--" if effect is None else f"{effect:.3f}", f"{row['holm_p']:.4g}"])
        write_ieee_table(output / f"ieee_paired_{filename}.tex",
                         f"{condition}. Paired eligibility-normalised Jain differences (reference minus variant).",
                         ["Contrast", "$n$", "Mean diff.", r"95\% CI", "$d_z$", "Holm $p$"], body)

    differences, subgroups = [], []
    for (task, pressure, alpha), block in blocks.items():
        condition = dict(task=task, pressure=pressure, alpha=alpha)
        for reference in references:
            for method in next(iter(block.values())):
                if method == reference:
                    continue
                for endpoint in (*TESTED, *TRACK5_SECONDARY):
                    for partition, (a, b) in partition_differences(block, reference, method, endpoint).items():
                        differences.append({**condition, "partition": partition, "reference": reference,
                                            "method": method, "endpoint": endpoint, "difference": a - b})
        for partition, runs in block.items():
            for method, run in runs.items():
                for family, groups in run.get("service_groups", {}).items():
                    for group, counts in groups.items():
                        subgroups.append({**condition, "partition": partition, "method": method,
                                          "family": family, "group": group, **counts})
    write_csv(output / "paired_partition_differences.csv", differences)
    write_csv(output / "service_groups.csv", subgroups)


def _style(position: int) -> dict[str, Any]:
    # Eleven lines: colour plus dash keeps them apart in grey-scale print.
    colours = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00")
    return {"color": colours[position % 6], "linestyle": ("-", "--", ":")[position // 6 % 3], "linewidth": 1.4}


def search_comparison(study: Study, blocks: dict, output: Path) -> None:
    """Side-by-side diagnostics for matched search arms."""
    if not blocks:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = []
    for (task, pressure, alpha), block in blocks.items():
        fig, (tradeoff, gain) = plt.subplots(1, 2, figsize=(12, 4.8))
        for index, method in enumerate(study.methods):
            runs = [methods[method] for methods in block.values()]
            row = {"task": task, "pressure": pressure, "alpha": alpha, "method": method,
                   "label": LABELS[method], "partitions": len(runs)}
            for metric in SEARCH_COMPARISON_METRICS:
                values = [run[metric] for run in runs if run.get(metric) is not None]
                row[metric] = float(np.mean(values)) if values else None
            table.append(row)
            color = _style(index)["color"]
            if row["scheduler_runtime_ms_median"] is not None and row["jain_eligibility_normalised"] is not None:
                tradeoff.scatter(row["scheduler_runtime_ms_median"], row["jain_eligibility_normalised"],
                                 color=color, label=LABELS[method])
            if row["objective_gain_over_greedy_mean"] is not None:
                gain.barh(index, row["objective_gain_over_greedy_mean"], color=color)
        tradeoff.set(xlabel="Median scheduler runtime per round (ms)", ylabel="Eligibility-normalised Jain")
        if tradeoff.has_data():
            tradeoff.legend(fontsize=7)
        gain.set_yticks(range(len(study.methods)), [LABELS[method] for method in study.methods])
        gain.invert_yaxis()
        gain.set_xlabel("Mean objective gain over the same-round Greedy cohort")
        fig.tight_layout()
        path = output / f"search_tradeoffs_{task}_{pressure}_a{alpha:g}"
        fig.savefig(f"{path}.pdf")
        fig.savefig(f"{path}.png", dpi=160)
        plt.close(fig)
    write_csv(output / "search_comparison.csv", table)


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
    parser.add_argument("--search-comparison", action="store_true",
                        help="compare scheduler runtime, fairness and within-round gains over Greedy")
    parser.add_argument("--ieee", action="store_true", help="write LaTeX tables and partition-level differences")
    arguments = parser.parse_args()
    study = load_study(arguments.config)
    if arguments.output_root:
        study = Study(**{**study.__dict__, "output_root": arguments.output_root})
    rows = load_runs(study)
    blocks, skipped = complete_blocks(study, rows)
    arguments.output.mkdir(parents=True, exist_ok=True)
    references = [r for r in arguments.references.split(",") if r in study.methods]
    method_rows = describe(study, blocks)
    contrasts = comparisons(study, blocks, references, (*TESTED, *TRACK5_SECONDARY) if arguments.ieee else TESTED)
    write_csv(arguments.output / "methods.csv", method_rows)
    write_csv(arguments.output / "paired_tests.csv", contrasts)
    if arguments.ieee:
        paper_tables(arguments.output, method_rows, contrasts, blocks, references)
    write_csv(arguments.output / "ga_versus_greedy.csv", ga_versus_greedy(blocks))
    figures(study, blocks, arguments.output, arguments.benchmark)
    if arguments.search_comparison:
        search_comparison(study, blocks, arguments.output)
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
