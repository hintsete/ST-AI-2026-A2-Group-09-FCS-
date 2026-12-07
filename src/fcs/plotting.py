"""Render figures from a completed benchmark without retraining."""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .assignment_report import load_completed_benchmark, target_times

# Labels, colors, and line patterns remain consistent across workloads.
SCHEDULERS = {
    "random_fedavg": ("Random + FedAvg", "#0072B2", "-"),
    "fedcs_greedy": ("FedCS greedy", "#D55E00", "--"),
    "archive_no_ga": ("Archive without GA", "#009E73", "-."),
    "archive_ga": ("Archive with GA", "#A84988", ":"),
    "capacity_utility": ("Capacity utility", "#333333", "-"),
    "capacity_fixed_probability": ("Fixed probability", "#9C6B00", "--"),
    "capacity_invitation_history": ("Invitation history", "#537E91", "-."),
}
PRICING_SOLVERS = {
    "ga": ("Full GA", "#333333", "-"),
    "random_search": ("Random search", "#0072B2", "--"),
    "density_greedy": ("Density greedy", "#D55E00", "-"),
    "no_mutation": ("GA without mutation", "#009E73", "-."),
    "no_crossover": ("GA without crossover", "#A84988", ":"),
    "no_elitism": ("GA without elitism", "#9C6B00", "--"),
}
FORMATS = ("svg", "pdf", "png")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#6C7480",
    "axes.linewidth": 0.7,
    "axes.axisbelow": True,
    "grid.color": "#DCE1E7",
    "grid.linewidth": 0.65,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "fcs-benchmark",
}


def _figure(title, subtitle, *, height=4.8):
    figure = Figure(figsize=(7.6, height), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    figure.suptitle(title, x=0.015, ha="left", fontsize=15, fontweight="bold")
    axes.set_title(subtitle, loc="left", fontsize=9, color="#49515A", pad=12)
    return figure, axes


def _legend(axes):
    axes.legend(
        loc="upper left", bbox_to_anchor=(0, -0.15), ncols=3, borderaxespad=0,
        handlelength=2.5, columnspacing=1.35,
    )


def _curves(axes, checkpoints, values_by_method, styles, *, ceiling=None):
    for method, samples in values_by_method.items():
        label, color, linestyle = styles[method]
        center = samples.mean(axis=0)
        spread = samples.std(axis=0, ddof=1) if len(samples) > 1 else np.zeros_like(center)
        upper = center + spread
        if ceiling is not None:
            upper = np.minimum(ceiling, upper)
        axes.fill_between(checkpoints, np.maximum(0, center - spread), upper,
                          step="post", color=color, alpha=0.10, linewidth=0)
        axes.step(checkpoints, center, where="post", color=color, linestyle=linestyle,
                  linewidth=1.8, label=label)
    if len(checkpoints) > 1:
        axes.set_xlim(checkpoints[0], checkpoints[-1])
    axes.set_ylim(bottom=0)
    axes.grid(axis="y")


def _boxes(axes, data, styles):
    ticks = [styles[method][0] for method in data]
    boxes = axes.boxplot(
        list(data.values()), orientation="horizontal", tick_labels=ticks, patch_artist=True,
        widths=0.56, whis=1.5, showfliers=True, medianprops={"color": "#252B31", "linewidth": 1.25},
        flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "#626D78",
                    "markersize": 3.3},
    )
    for patch, method in zip(boxes["boxes"], data, strict=True):
        color = styles[method][1]
        patch.set_facecolor(mpl.colors.to_rgba(color, 0.22))
        patch.set_edgecolor(color)
    axes.invert_yaxis()
    axes.grid(axis="x")


def _validation_samples(learning, checkpoints):
    """Read the last available validation at each scheduled checkpoint."""
    aligned = {}
    for method, runs in learning.items():
        samples = []
        for run in runs:
            trajectory = run["trajectory"]
            times = [row["scheduled_elapsed_seconds"] for row in trajectory]
            positions = np.searchsorted(times, checkpoints, side="right") - 1
            if positions[0] < 0:
                raise ValueError("A run has no validation at the first scheduled checkpoint")
            accuracy = np.asarray([row["accuracy"] for row in trajectory])
            samples.append(100 * accuracy[positions])
        aligned[method] = np.asarray(samples)
    return aligned


def _pricing_samples(pricing, base):
    budget = pricing[0]["methods"]["ga"]["fitness_requests"]
    population = base["ga_population_size"]
    requests = np.arange(population, budget + 1)
    by_method = {}
    for method in PRICING_SOLVERS:
        if method == "density_greedy":
            continue
        samples = []
        for instance in pricing:
            record = instance["methods"][method]
            if method == "random_search":
                values = np.asarray(record["best_score_by_request"])[requests - 1]
            else:
                history = np.maximum.accumulate(record["best_score_by_generation"])
                elites = 0 if method == "no_elitism" else base["ga_elites"]
                # A GA score is observable at the end of each logged generation.
                if len(history) == 1:
                    values = np.full(len(requests), history[0])
                else:
                    generations = np.minimum((requests - population) // (population - elites), len(history) - 1)
                    values = history[generations]
                values[-1] = record["best_score"]
            optimum = instance["exact_score"]
            samples.append(np.maximum(0, 100 * (optimum - values) / optimum))
        by_method[method] = np.asarray(samples)
    return requests, by_method


def _wall_clock(axes, learning, horizon):
    for position, (method, runs) in enumerate(learning.items()):
        successful, restricted_hours = target_times(runs, horizon)
        restricted_mean = mean(restricted_hours)
        axes.scatter(restricted_mean, position, color=SCHEDULERS[method][1], s=37, zorder=3)
        axes.text(
            1.015, position, f"{restricted_mean:.2f} h · {len(successful)}/{len(runs)} reached", fontsize=9,
            transform=axes.get_yaxis_transform(), va="center",
        )
    axes.set_yticks(range(len(learning)), [SCHEDULERS[method][0] for method in learning])
    axes.invert_yaxis()
    axes.set_xlim(0, horizon / 3600 * 1.03)
    axes.axvline(horizon / 3600, color="#818A93", linestyle=":", linewidth=1)
    axes.set_xlabel("Mean restricted scheduled time (hours)")
    axes.grid(axis="x")


def _save(figure, directory, name, formats):
    for extension in formats:
        path = directory / f"{name}.{extension}"
        if extension == "svg":
            buffer = StringIO()
            figure.savefig(buffer, format="svg", metadata={"Date": None})
            # The SVG backend adds trailing spaces inside multiline path attributes.
            svg = "\n".join(line.rstrip() for line in buffer.getvalue().splitlines())
            path.write_text(svg + "\n", encoding="utf-8")
        else:
            metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {}
            figure.savefig(path, dpi=300, metadata=metadata)
        yield path


def plot_benchmark(root: Path, output_dir: Path | None = None, formats=("svg", "pdf")) -> list[Path]:
    manifest, learning, pricing = load_completed_benchmark(root)
    directory = output_dir if output_dir is not None else root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    workload = {"femnist": "FEMNIST", "shakespeare": "Shakespeare"}[manifest.get("workload", "femnist")]
    condition = "Completion stress" if manifest.get("condition") == "stress" else "Published replay"
    seed_count = len(manifest["seeds"])
    panel = f"{condition} · {seed_count} paired seeds"
    target = 100 * manifest["target_accuracy"]
    sustain = manifest.get("target_sustain_rounds", 1)
    period = manifest["base_config"]["round_period_seconds"]
    checkpoints = np.arange(manifest["rounds"] + 1) * period
    # Older result manifests may begin at round one without an initial validation.
    if any(r["trajectory"][0]["scheduled_elapsed_seconds"] > 0 for runs in learning.values() for r in runs):
        checkpoints = checkpoints[1:]
    output = []
    with mpl.rc_context(STYLE):
        figure, axes = _figure(f"{workload} validation convergence", f"{panel} · Shaded bands show ±1 sample SD")
        _curves(axes, checkpoints / 3600, _validation_samples(learning, checkpoints), SCHEDULERS, ceiling=100)
        axes.axhline(target, color="#818A93", linestyle=":", linewidth=1.1,
                     label=f"{target:g}% target")
        axes.set_ylim(top=min(100, axes.get_ylim()[1]))
        axes.set_xlabel("Scheduled elapsed time (hours)")
        axes.set_ylabel("Validation accuracy (%)")
        _legend(axes)
        output.extend(_save(figure, directory, "validation-convergence", formats))

        figure, axes = _figure(f"{workload} final validation accuracy", f"{panel} · Boxplot whiskers extend to 1.5× IQR")
        accuracy = {method: [100 * run["final_accuracy"] for run in runs] for method, runs in learning.items()}
        _boxes(axes, accuracy, SCHEDULERS)
        axes.set_xlabel("Validation accuracy (%)")
        output.extend(_save(figure, directory, "accuracy-boxplot", formats))

        figure, axes = _figure(f"{workload} wall-clock convergence",
                               f"{panel} · {target:g}% accuracy for {sustain} consecutive validations")
        _wall_clock(axes, learning, manifest["rounds"] * period)
        output.extend(_save(figure, directory, "wall-clock-convergence", formats))

        figure, axes = _figure(f"Pricing convergence · {workload} seeds",
                               f"{seed_count} synthetic fixtures · Shaded bands show ±1 sample SD")
        requests, gap_history = _pricing_samples(pricing, manifest["base_config"])
        _curves(axes, requests, gap_history, PRICING_SOLVERS)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        axes.set_xlabel("Fitness requests")
        axes.set_ylabel("Gap to exact optimum (%)")
        _legend(axes)
        output.extend(_save(figure, directory, "pricing-convergence", formats))

        figure, axes = _figure(f"Pricing optimality gap · {workload} seeds",
                               f"{seed_count} synthetic fixtures · Log scale above 0.1%, linear near zero")
        gaps = {method: [case["methods"][method]["gap_percent"] for case in pricing] for method in PRICING_SOLVERS}
        _boxes(axes, gaps, PRICING_SOLVERS)
        axes.set_xscale("symlog", linthresh=0.1)
        axes.set_xlim(left=0)
        axes.set_xlabel("Gap to exact optimum (%)")
        output.extend(_save(figure, directory, "pricing-gap-boxplot", formats))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed benchmark containing manifest.json and pricing.json")
    parser.add_argument("--output-dir", type=Path, help="Write figures here instead of RUN/figures")
    parser.add_argument("--format", action="append", choices=FORMATS,
                        help="Format to render, repeatable. Defaults to SVG and PDF.")
    args = parser.parse_args()
    try:
        files = plot_benchmark(args.run, args.output_dir, tuple(args.format or ("svg", "pdf")))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"Generated {len(files)} figures in {files[0].parent}")


if __name__ == "__main__":
    main()
