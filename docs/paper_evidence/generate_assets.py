"""Format frozen aggregates into paper tables and vector figures.

This script never loads a model, evaluates data, or recomputes hypothesis tests.
It reads recorded summaries and paired-analysis fields, computes only requested
descriptive mean/sample-SD summaries, and renders those existing observations.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
STUDIES = {
    "femnist": ROOT / "outputs/revision-final-evaluation/revision-final-femnist-combined-20block-v1/aggregation.json",
    "shakespeare": ROOT / "outputs/revision-shakespeare-final-evaluation/revision-shakespeare-final-50client-v1/aggregation.json",
}
METHODS = ("random", "fedcs", "oort", "powd", "fedfair3", "row_a", "row_b", "row_c", "row_d")
LABEL = {"random": "Random", "fedcs": "FedCS", "oort": "Oort", "powd": "Pow-d",
         "fedfair3": "FedFair3 adapter", "row_a": "Row A", "row_b": "Row B",
         "row_c": "Row C", "row_d": "Row D"}
COLORS = {m: c for m, c in zip(METHODS, ("#4c78a8", "#f58518", "#54a24b", "#e45756",
                                         "#72b7b2", "#b279a2", "#ff9da6", "#9d755d", "#111111"))}


def jq_extract(path: Path, expression: str, target: Path) -> None:
    with target.open("w", encoding="utf-8") as stream:
        subprocess.run(["jq", expression, str(path)], check=True, stdout=stream)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def fmt(mean: float, sd: float, scale: float = 1.0, digits: int = 3) -> str:
    return f"{mean * scale:.{digits}f} ± {sd * scale:.{digits}f}"


def load_study(name: str, path: Path, temp: Path) -> tuple[list[dict], dict]:
    reach = "sustained_10pct_validation_reach_opportunity" if name == "femnist" else "sustained_25pct_validation_reach_opportunity"
    restricted = "restricted_rounds_to_target" if name == "femnist" else "restricted_opportunities_to_target"
    expression = f'''[.completed_runs[] | {{run:{{replicate:.run.replicate,alpha:.run.alpha,dropout_mean:.run.dropout_mean,method:.run.method}},summary:{{final_test:.summary.final_test,accepted:.summary.accepted,examples:.summary.examples,invitations:.summary.invitations,failed_attempts:.summary.failed_attempts,failure_status_counts:.summary.failure_status_counts,jain:.summary.jain_accepted_count_all_50,distinct:.summary.distinct_accepted_contributors,reach:.summary.{reach},restricted:.summary.{restricted},deadline:.summary.deadline_miss_rate,overrun:.summary.nonempty_round_overrun_rate,scheduler:.summary.scheduler_seconds}}}}]'''
    summaries = temp / f"{name}_summaries.json"
    paired = temp / f"{name}_paired.json"
    trajectories = temp / f"{name}_trajectories.json"
    if not summaries.exists(): jq_extract(path, expression, summaries)
    if not paired.exists(): jq_extract(path, ".paired_analysis", paired)
    if not trajectories.exists():
        jq_extract(path, '[.completed_runs[] | select(.run.alpha==0.5 and .run.dropout_mean==0.3) | {run:{replicate:.run.replicate,alpha:.run.alpha,dropout_mean:.run.dropout_mean,method:.run.method},validation:.summary.validation_trajectory}]', trajectories)
    records = json.loads(summaries.read_text())
    trajectory_map = {(x["run"]["replicate"], x["run"]["method"]): x["validation"]
                      for x in json.loads(trajectories.read_text())}
    for record in records:
        key = (record["run"]["replicate"], record["run"]["method"])
        if record["run"]["alpha"] == .5 and record["run"]["dropout_mean"] == .3:
            record["summary"]["validation"] = trajectory_map[key]
    return records, json.loads(paired.read_text())


def descriptive_rows(name: str, records: list[dict]) -> list[dict]:
    rows = []
    for alpha in (0.1, 0.5):
        for dropout in (0.1, 0.3, 0.5):
            for method in METHODS:
                selected = [x["summary"] for x in records if x["run"] == {
                    "replicate": x["run"]["replicate"], "alpha": alpha,
                    "dropout_mean": dropout, "method": method}]
                if len(selected) != 20:
                    raise RuntimeError(f"{name} {alpha}/{dropout}/{method}: expected 20 records")
                def stat(fn): return mean_sd([float(fn(s)) for s in selected])
                weighted = stat(lambda s: s["final_test"]["sample_weighted_accuracy"])
                macro = stat(lambda s: s["final_test"]["macro_client_accuracy"])
                jain = stat(lambda s: s["jain"])
                accepted = stat(lambda s: s["accepted"])
                examples = stat(lambda s: s["examples"])
                coverage = stat(lambda s: s["distinct"] / 50)
                failure = stat(lambda s: s["failed_attempts"] / s["invitations"] if s["invitations"] else 0)
                dropout_rate = stat(lambda s: s["failure_status_counts"].get("dropout", 0) / s["invitations"] if s["invitations"] else 0)
                availability = stat(lambda s: s["failure_status_counts"].get("availability_failed", 0) / s["invitations"] if s["invitations"] else 0)
                late = stat(lambda s: s["failure_status_counts"].get("late_return", 0) / s["invitations"] if s["invitations"] else 0)
                deadline = stat(lambda s: s["deadline"] or 0)
                overrun = stat(lambda s: s["overrun"] or 0)
                scheduler = stat(lambda s: s["scheduler"])
                restricted = stat(lambda s: s["restricted"])
                reached = [s["reach"] for s in selected if s["reach"] is not None]
                rows.append({"dataset": name, "alpha": alpha, "dropout": dropout,
                             "method": method, "method_label": LABEL[method],
                             "n": 20, "weighted_mean": weighted[0], "weighted_sd": weighted[1],
                             "macro_mean": macro[0], "macro_sd": macro[1],
                             "jain_mean": jain[0], "jain_sd": jain[1],
                             "accepted_mean": accepted[0], "accepted_sd": accepted[1],
                             "examples_mean": examples[0], "examples_sd": examples[1],
                             "coverage_mean": coverage[0], "coverage_sd": coverage[1],
                             "failure_mean": failure[0], "failure_sd": failure[1],
                             "dropout_mean_rate": dropout_rate[0], "dropout_sd": dropout_rate[1],
                             "availability_mean": availability[0], "availability_sd": availability[1],
                             "late_mean": late[0], "late_sd": late[1],
                             "deadline_mean": deadline[0], "deadline_sd": deadline[1],
                             "overrun_mean": overrun[0], "overrun_sd": overrun[1],
                             "scheduler_mean": scheduler[0], "scheduler_sd": scheduler[1],
                             "reach_count": len(reached),
                             "conditional_reach_mean": statistics.mean(reached) if reached else None,
                             "restricted_mean": restricted[0], "restricted_sd": restricted[1]})
    return rows


def paired_rows(name: str, paired: dict) -> list[dict]:
    output = []
    for family, records in paired["families"].items():
        for record in records:
            status = record.get("status", "complete")
            differences = record.get("differences", record.get("paired_differences_left_minus_right", []))
            direction = record["preferred_direction"]
            tolerance = 1e-12
            wins = sum((x > tolerance if direction == "higher" else x < -tolerance) for x in differences)
            losses = sum((x < -tolerance if direction == "higher" else x > tolerance) for x in differences)
            ties = len(differences) - wins - losses
            ci = record.get("bootstrap_95_percentile_interval", record.get("paired_bootstrap_95_percentile_interval"))
            output.append({"dataset": name, "family": family, "alpha": record["condition"]["alpha"],
                           "dropout": record["condition"]["dropout_mean"], "contrast": record["contrast"],
                           "endpoint": record["endpoint"], "preferred_direction": direction,
                           "pairs": record["pairs"], "status": status,
                           "mean_difference": record.get("mean_difference", record.get("mean_paired_difference")),
                           "ci_low": None if ci is None else ci[0], "ci_high": None if ci is None else ci[1],
                           "wins": wins, "ties": ties, "losses": losses,
                           "raw_p": record.get("wilcoxon", {}).get("p_two_sided"),
                           "holm_p": record.get("holm_adjusted_p")})
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def normalize_generated_text() -> None:
    """Keep mechanically generated CSV/SVG files friendly to Git whitespace checks."""
    for path in (*TABLES.glob("*.csv"), *FIGURES.glob("*.svg")):
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def write_descriptive_md(path: Path, dataset: str, rows: list[dict]) -> None:
    lines = [f"# {dataset.title()} all-method results", "",
             "All cells are mean ± sample SD over 20 paired blocks; accuracy/rates are percentages. "
             "`Reach` is the sustained-target reach count; `Restricted` uses 49 for nonreach.", ""]
    for alpha in (0.1, 0.5):
        for dropout in (0.1, 0.3, 0.5):
            lines += [f"## alpha={alpha}, dropout={dropout}", "",
                      "|Method|Weighted test %|Macro test %|Jain|Accepted|Examples|Coverage %|Failure %|Deadline %|Overrun %|Scheduler s|Reach|Restricted|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in rows:
                if r["alpha"] == alpha and r["dropout"] == dropout:
                    lines.append("|" + "|".join((r["method_label"],
                        fmt(r["weighted_mean"], r["weighted_sd"], 100), fmt(r["macro_mean"], r["macro_sd"], 100),
                        fmt(r["jain_mean"], r["jain_sd"]), fmt(r["accepted_mean"], r["accepted_sd"]),
                        fmt(r["examples_mean"], r["examples_sd"]), fmt(r["coverage_mean"], r["coverage_sd"], 100),
                        fmt(r["failure_mean"], r["failure_sd"], 100), fmt(r["deadline_mean"], r["deadline_sd"], 100),
                        fmt(r["overrun_mean"], r["overrun_sd"], 100), fmt(r["scheduler_mean"], r["scheduler_sd"]),
                        f'{r["reach_count"]}/20', fmt(r["restricted_mean"], r["restricted_sd"]))) + "|")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_paired_md(path: Path, dataset: str, rows: list[dict]) -> None:
    lines = [f"# {dataset.title()} frozen paired comparisons", "",
             "Effects are left minus right. W/T/L is recalculated from stored paired differences in the frozen preferred direction; no test is recomputed.", "",
             "|Family|a/d|Contrast|Endpoint|Effect [95% CI]|W/T/L|Raw p|Holm p|",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        scale = 100 if "accuracy" in r["endpoint"] else 1
        unit = " pp" if "accuracy" in r["endpoint"] else ""
        if r["status"] != "complete" or r["mean_difference"] is None:
            effect = "unavailable"
        else:
            effect = f'{r["mean_difference"]*scale:+.6g} [{r["ci_low"]*scale:+.6g},{r["ci_high"]*scale:+.6g}]{unit}'
        lines.append(f'|{r["family"]}|{r["alpha"]}/{r["dropout"]}|{r["contrast"]}|{r["endpoint"]}|{effect}|{r["wins"]}/{r["ties"]}/{r["losses"]}|{r["raw_p"]:.8g}|{r["holm_p"]:.8g}|')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def condition_label(r: dict) -> str:
    return f'α={r["alpha"]}, δ={r["dropout"]}'


def figures(all_rows: dict[str, list[dict]], records: dict[str, list[dict]], paired: dict[str, list[dict]]) -> None:
    plt.rcParams.update({"font.size": 8, "svg.fonttype": "none"})
    # Fairness by condition.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, dataset in zip(axes, ("femnist", "shakespeare")):
        rows = all_rows[dataset]; conditions = [(a, d) for a in (.1, .5) for d in (.1, .3, .5)]
        for method in ("random", "fedcs", "oort", "powd", "fedfair3", "row_d"):
            ys = [next(r["jain_mean"] for r in rows if r["alpha"] == a and r["dropout"] == d and r["method"] == method) for a, d in conditions]
            ax.plot(range(6), ys, marker="o", label=LABEL[method], color=COLORS[method])
        ax.set_title(dataset.title()); ax.set_xticks(range(6), [f"{a}/{d}" for a,d in conditions], rotation=35)
        ax.set_xlabel("Dirichlet alpha / dropout mean"); ax.grid(alpha=.25)
    axes[0].set_ylabel("Accepted-count Jain index")
    axes[1].legend(ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "fairness_by_condition.svg"); plt.close(fig)

    # Accuracy/fairness without a composite score.
    for dataset in ("femnist", "shakespeare"):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=False, sharey=False)
        for ax, (alpha, dropout) in zip(axes.flat, [(a,d) for a in (.1,.5) for d in (.1,.3,.5)]):
            subset = [r for r in all_rows[dataset] if r["alpha"] == alpha and r["dropout"] == dropout]
            for r in subset:
                ax.scatter(100*r["weighted_mean"], r["jain_mean"], color=COLORS[r["method"]], s=28)
                ax.annotate(r["method_label"].replace(" adapter", ""), (100*r["weighted_mean"], r["jain_mean"]), fontsize=6, xytext=(2,2), textcoords="offset points")
            ax.set_title(f"α={alpha}, dropout={dropout}"); ax.grid(alpha=.2)
        for ax in axes[-1,:]: ax.set_xlabel("Final weighted test accuracy (%)")
        for ax in axes[:,0]: ax.set_ylabel("Accepted-count Jain")
        fig.suptitle(f"{dataset.title()}: accuracy–fairness tradeoff (no composite score)")
        fig.tight_layout(); fig.savefig(FIGURES / f"accuracy_fairness_tradeoff_{dataset}.svg"); plt.close(fig)

    # Scheduler overhead, log scale.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, dataset in zip(axes, ("femnist", "shakespeare")):
        means = [statistics.mean([r["scheduler_mean"] for r in all_rows[dataset] if r["method"] == m]) for m in METHODS]
        ax.bar(range(9), means, color=[COLORS[m] for m in METHODS]); ax.set_yscale("log")
        ax.set_xticks(range(9), [LABEL[m].replace(" adapter", "") for m in METHODS], rotation=45, ha="right")
        ax.set_title(dataset.title()); ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Scheduler seconds per 48-opportunity run (log scale)")
    fig.tight_layout(); fig.savefig(FIGURES / "scheduler_overhead.svg"); plt.close(fig)

    # Validation trajectories for one preexisting representative condition; SD is descriptive, not a CI.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, dataset in zip(axes, ("femnist", "shakespeare")):
        subset = [x for x in records[dataset] if x["run"]["alpha"] == .5 and x["run"]["dropout_mean"] == .3]
        for method in ("random", "powd", "fedfair3", "row_d"):
            trajectories = [[100*v["sample_weighted_accuracy"] for v in x["summary"]["validation"]] for x in subset if x["run"]["method"] == method]
            xs = list(range(len(trajectories[0]))); means = [statistics.mean(v[i] for v in trajectories) for i in xs]
            sds = [statistics.stdev(v[i] for v in trajectories) for i in xs]
            ax.plot(xs, means, label=LABEL[method], color=COLORS[method]); ax.fill_between(xs, [m-s for m,s in zip(means,sds)], [m+s for m,s in zip(means,sds)], color=COLORS[method], alpha=.08)
        ax.set_title(f"{dataset.title()}, α=.5, dropout=.3"); ax.set_xlabel("Opportunity (0 is initial)"); ax.grid(alpha=.2)
    axes[0].set_ylabel("Weighted validation accuracy (%)"); axes[1].legend(frameon=False, fontsize=7)
    fig.text(.5, .01, "Bands are pointwise across-block sample SD, not confidence intervals.", ha="center", fontsize=7)
    fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(FIGURES / "validation_trajectories.svg"); plt.close(fig)

    # Ablation mechanism effects.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    endpoints = (("row_b-row_a", "true_accepted_raw_positive_shortfall_mean_all_50", "B−A accepted shortfall"),
                 ("row_c-row_b", "ga_feasible_offspring_yield", "C−B feasible-offspring yield"),
                 ("row_d-row_c", "initial_memory_fitness_gain_mean", "D−C memory fitness gain"))
    for ax, (contrast, endpoint, title) in zip(axes, endpoints):
        for dataset, marker in (("femnist", "o"), ("shakespeare", "s")):
            rows = [r for r in paired[dataset] if r["contrast"] == contrast and r["endpoint"] == endpoint]
            rows.sort(key=lambda r: (r["alpha"], r["dropout"]))
            ax.plot(range(6), [r["mean_difference"] for r in rows], marker=marker, label=dataset.title())
        ax.axhline(0, color="#777", lw=.7); ax.set_title(title); ax.set_xticks(range(6), [".1/.1",".1/.3",".1/.5",".5/.1",".5/.3",".5/.5"], rotation=35); ax.grid(alpha=.2)
    axes[0].set_ylabel("Recorded left−right mean effect"); axes[-1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "ablation_mechanisms.svg"); plt.close(fig)


def main() -> None:
    TABLES.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    all_rows, all_records, all_paired = {}, {}, {}
    cache = os.environ.get("PAPER_EVIDENCE_CACHE")
    context = tempfile.TemporaryDirectory(prefix="paper-evidence-") if not cache else None
    try:
        temp = Path(cache) if cache else Path(context.name)
        temp.mkdir(parents=True, exist_ok=True)
        for name, path in STUDIES.items():
            records, paired = load_study(name, path, temp)
            rows = descriptive_rows(name, records); prows = paired_rows(name, paired)
            all_rows[name], all_records[name], all_paired[name] = rows, records, prows
            write_csv(TABLES / f"all_methods_{name}.csv", rows)
            write_csv(TABLES / f"paired_comparisons_{name}.csv", prows)
            write_descriptive_md(TABLES / f"all_methods_{name}.md", name, rows)
            write_paired_md(TABLES / f"paired_comparisons_{name}.md", name, prows)
        figures(all_rows, all_records, all_paired)
        normalize_generated_text()
    finally:
        if context is not None:
            context.cleanup()


if __name__ == "__main__":
    main()
