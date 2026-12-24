"""Real-data pilot: ``python -m fcs.revision.pilot {check,run,report,bundle}``.

Three stages per dataset, all on a partition the main study never uses:
1. learning rate, with Random selection only, so that no compared method is favoured;
2. all methods once at that rate: running time, deadline misses, LongFed's threshold;
3. greedy and GA at higher request rates (0.1, the published value, is in stage 2).

Only validation data is read here. Test results are neither shown nor used.
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .environment import verify_traces
from .run import ENVIRONMENT, Study, check_expected_data, choose_device, code_sha256, execute, load_study, plan, setting_conflicts
from .tasks import TASKS, load_task

LEARNING_RATES = (0.01, 0.03, 0.1, 0.3)
REQUEST_RATES = (0.3, 0.5)
CONFIGS = Path("experimental-revision/configs")


def stage_study(base: Study, task: str, stage: str, learning_rate: float, request_rate: float) -> Study:
    choice = {"lr": dict(methods=["random"], alphas=[0.1, 0.5]), "methods": {},
              "rate": dict(methods=["greedy", "ga"])}[stage]
    return replace(base, tasks={task: {**base.tasks[task], "learning_rate": learning_rate}},
                   request_rate=request_rate, **choice,
                   output_root=f"{base.output_root}/{stage}-lr{learning_rate:g}-q{request_rate:g}")


def finished(study: Study, horizon: int | None = None) -> list[tuple[dict, list[dict]]] | None:
    """(summary, rounds) of every run, None while any is missing. Diverged runs have no rounds.

    ``horizon`` keeps only the first rounds. No method knows the planned length, so
    this equals a shorter run.
    """
    result = []
    for spec in plan(study):
        folder = Path(study.output_root) / "runs" / spec["run_id"]
        if (folder / "diverged.json").exists():
            result.append((spec, []))
        elif (folder / "summary.json").exists():
            result.append((json.loads((folder / "summary.json").read_text(encoding="utf-8")),
                           [json.loads(v) for v in (folder / "rounds.jsonl").read_text(encoding="utf-8").splitlines()][:horizon]))
        else:
            return None
    return result


def validation(rounds: list[dict], count: int) -> dict[str, float]:
    last = [r["val"] for r in rounds[-count:]]
    return {k: float(np.mean([v[k] for v in last])) for k in ("accuracy", "loss", "predicted_classes")}


def learning_rate_table(base: Study, task: str, horizon: int | None = None) -> dict[float, float | None] | None:
    """Mean validation accuracy over both alphas and the last rounds; None marks divergence."""
    table = {}
    for rate in LEARNING_RATES:
        runs = finished(stage_study(base, task, "lr", rate, base.request_rate), horizon)
        if runs is None:
            return None
        table[rate] = (float(np.mean([validation(r, base.test_last_rounds)["accuracy"] for _, r in runs]))
                       if all(r for _, r in runs) else None)
    return table


def choose_learning_rate(table: dict[float, float | None]) -> float:
    """Highest validation accuracy; the smaller rate wins an exact tie."""
    valid = {rate: value for rate, value in table.items() if value is not None}
    if not valid:
        raise RuntimeError("training diverged at every learning rate")
    return min(valid, key=lambda rate: (-valid[rate], rate))


def run_pilot(base: Study, task: str, device: torch.device, max_hours: float | None) -> bool:
    started = time.perf_counter()

    def complete(study: Study) -> bool:
        left = None if max_hours is None else max_hours - (time.perf_counter() - started) / 3600
        if left is None or left > 0:
            execute(study, plan(study), device, left, record_divergence=True)
        return finished(study) is not None

    if not all([complete(stage_study(base, task, "lr", r, base.request_rate)) for r in LEARNING_RATES]):
        return False
    rate = choose_learning_rate(learning_rate_table(base, task))
    print(f"{task}: learning rate {rate:g}", flush=True)
    return (complete(stage_study(base, task, "methods", rate, base.request_rate))
            and all([complete(stage_study(base, task, "rate", rate, q)) for q in REQUEST_RATES]))


def report(base: Study, horizon: int | None = None) -> str:
    lines = ["# Pilot report", "", "Validation data only, one partition. Not a result for the paper.", ""]
    if horizon:
        lines += [f"Accuracy is read at round {horizon}. Fairness, misses and times cover all {base.rounds} rounds.", ""]
    hours, ready = {name: 0.0 for name in ("main_short", "main", "deadlines")}, True
    for task in base.tasks:
        lines += [f"## {task}", ""]
        table = learning_rate_table(base, task)
        if table is None:
            lines += ["Learning-rate stage unfinished.", ""]
            ready = False
            continue
        best = choose_learning_rate(table)
        ran = choose_learning_rate(learning_rate_table(base, task))  # the rate the later stages used
        if ran != best:
            lines += [f"WARNING: at this round {best:g} is best, but the stages below ran with {ran:g}.", ""]
        lines += ["| Learning rate | Validation accuracy |", "|---|---|"]
        lines += [f"| {k:g}{' **(chosen)**' if k == best else ''} | {'diverged' if v is None else f'{v:.2%}'} |"
                  for k, v in table.items()]
        if best in (LEARNING_RATES[0], LEARNING_RATES[-1]):
            lines += ["", "WARNING: the best rate is at the edge of the grid; extend the grid before the main study."]
        runs = finished(stage_study(base, task, "methods", ran, base.request_rate), horizon)
        if runs is None or not all(r for _, r in runs):
            lines += ["", "Method stage unfinished or diverged.", ""]
            ready = False
            continue
        lines += ["", "| Method | Val. accuracy | Classes predicted | Accepted | Miss rate | Jain | Jain, eligible "
                  "| Scheduler ms | Minutes |", "|---|---|---|---|---|---|---|---|---|"]
        for s, r in runs:
            v = validation(r, base.test_last_rounds)
            lines.append(f"| {s['method']} | {v['accuracy']:.2%} | {v['predicted_classes']:.0f} | {s['accepted']} "
                         f"| {s['deadline_miss_rate'] or 0:.1%} | {s['jain_accepted'] or 0:.3f} "
                         f"| {s['jain_eligibility_normalised'] or 0:.3f} | {1000 * s['scheduler_seconds_median']:.1f} "
                         f"| {s['host_seconds'] / 60:.1f} |")
        accuracy = float(np.median([validation(r, base.test_last_rounds)["accuracy"] for _, r in runs]))
        largest = runs[0][0]["largest_val_class"]
        verdict = "learns" if accuracy > 2 * largest else "WARNING: the model barely learns"
        lines += ["", f"{verdict}: median accuracy {accuracy:.2%}; always guessing the largest class gives {largest:.2%}."]
        share = float(np.mean([s["took_everyone_share"] or 0 for s, _ in runs]))
        lines += ["", f"{'WARNING: ' if share > 0.25 else ''}in {share:.0%} of rounds a method took every candidate, "
                  f"so the choice of method could not matter there (mean {runs[0][0]['mean_candidates']:.1f} candidates, "
                  f"at most {base.clients_per_round} per round)."]
        similar = next(s["longfed_similarity"] for s, _ in runs if s["method"] == "longfed")
        lines += ["", "LongFed threshold, mean over rounds (a client needs a similar client for the fairness term to act):", ""]
        lines += [f"- {k.replace('_', ' ')}: {v:.3f}" for k, v in (similar or {}).items()]
        lines += ["", "| Request rate | Method | Jain | Jain, eligible | Val. accuracy | GA improved greedy |",
                  "|---|---|---|---|---|---|"]
        for q in (base.request_rate, *REQUEST_RATES):
            stage = "methods" if q == base.request_rate else "rate"
            found = finished(stage_study(base, task, stage, ran, q), horizon)
            if found is None or not all(r for _, r in found):
                lines.append(f"| {q:g} | unfinished | | | | |")
                ready = False
                continue
            for s, r in found:
                if s["method"] in ("greedy", "ga"):
                    share = f"{s['ga_improved_rounds']}/{s['ga_rounds']}" if s["ga_rounds"] else ""
                    lines.append(f"| {q:g} | {s['method']} | {s['jain_accepted'] or 0:.3f} "
                                 f"| {s['jain_eligibility_normalised'] or 0:.3f} "
                                 f"| {validation(r, base.test_last_rounds)['accuracy']:.2%} | {share} |")
        spent = float(np.mean([s["host_seconds"] for s, _ in runs])) / 3600
        for name in hours:
            planned = load_study(CONFIGS / f"{name}.yaml")
            hours[name] += (spent * planned.rounds / base.rounds) * sum(r["task"] == task for r in plan(planned))
        used = sum(s["host_seconds"] for folder in Path(base.output_root).glob("*/runs/" + task + "-*")
                   if (folder / "summary.json").exists()
                   for s in [json.loads((folder / "summary.json").read_text(encoding="utf-8"))]) / 3600
        lines += ["", f"GPU time: {used:.2f} hours for this dataset's pilot runs on {runs[0][0]['device_name']}; "
                  f"{60 * spent:.1f} minutes per run on average over the 11 methods.", ""]
    lines += ["Projected hours on ONE such GPU: " + ", ".join(f"{k} {v:.1f}" for k, v in hours.items())
              + ". Two GPUs side by side need about half as many session hours. main_short is scaled by its number of "
              "rounds; early rounds are busier, so add about 20%."
              if ready else "The pilot is not finished: run the same notebook again with this output attached."]
    return "\n".join(lines) + "\n"


def check(base: Study, device: torch.device) -> list[str]:
    """Everything that can be verified before spending GPU time."""
    problems = []
    print("traces ok:", verify_traces(ENVIRONMENT.parent)["environment.json"][:12])
    print("code:", code_sha256()[:12], "| torch", torch.__version__, "| numpy", np.__version__)
    for task, shape in (("cifar10", (3, 32, 32)), ("femnist", (1, 28, 28))):
        model = TASKS[task].factory().to(device)  # fails here if this PyTorch build does not support the GPU
        labels = torch.arange(32, device=device) % TASKS[task].classes
        torch.nn.functional.cross_entropy(model(torch.ones(32, *shape, device=device)), labels).backward()
        torch.optim.SGD(model.parameters(), lr=0.1).step()
    print("device ok:", torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    if device.type != "cuda":
        problems.append("no GPU: turn on the accelerator")
    for task, entry in base.tasks.items():
        try:
            data = load_task(task, Path(entry["data"]), torch.device("cpu"))
            check_expected_data(base, task, data.content_sha256)
            print(f"{task} ok:", {k: len(v) for k, v in data.y.items()}, data.content_sha256[:12])
            if int(data.labels.max()) >= TASKS[task].classes:
                problems.append(f"{task}: unexpected label")
            manifest = json.loads((Path(entry["data"]) / "manifest.json").read_text(encoding="utf-8"))
            if "writers" in manifest and len(manifest["writers"]) != base.clients:
                problems.append(f"{task}: prepared for {len(manifest['writers'])} writers, not {base.clients}")
        except (OSError, RuntimeError) as error:
            problems.append(f"{task}: {error}")
    studies = {name: load_study(CONFIGS / f"{name}.yaml") for name in ("main", "deadlines")}
    problems += [f"main and deadlines disagree on {c}" for c in setting_conflicts(*studies.values())]
    short = load_study(CONFIGS / "main_short.yaml")  # differs from the full plan in its length only
    problems += [f"main_short and main disagree on {c}" for c in setting_conflicts(replace(short, rounds=studies["main"].rounds),
                                                                                    studies["main"])]
    if not base.ready:
        problems.append("this study is locked (ready: false) until the pilot has fixed its settings")
    if base.study_id == "pilot" and set(base.partitions) & {p for s in (*studies.values(), short) for p in s.partitions}:
        problems.append("the pilot uses a main-study partition")
    return problems


def bundle(output: Path) -> None:
    """Zip the current working copy (committed or not) for a private Kaggle dataset."""
    files = [*Path("src/fcs").rglob("*.py"), *CONFIGS.glob("*.yaml"), *Path("experimental-revision").glob("*.md"),
             *(p for p in ENVIRONMENT.parent.iterdir() if p.is_file())]
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            content = path.read_bytes()
            if path.suffix != ".npz":
                content = content.replace(b"\r\n", b"\n")
            archive.writestr(f"fcs-code/{path.as_posix()}", content)
    print(f"{output}: {len(files)} files, code {code_sha256()[:12]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("check", "run", "report", "bundle"))
    parser.add_argument("--task", help="only this dataset")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path, default=CONFIGS / "pilot.yaml")
    parser.add_argument("--output", type=Path, default=Path("experimental-revision/kaggle/fcs-main-code.zip"))
    parser.add_argument("--at-round", type=int, help="report: read accuracy at this round")
    arguments = parser.parse_args()
    base = load_study(arguments.config)
    if arguments.action == "bundle":
        bundle(arguments.output)
    elif arguments.action == "report":
        text = report(base, arguments.at_round)
        Path(base.output_root).mkdir(parents=True, exist_ok=True)
        (Path(base.output_root) / (f"report-round{arguments.at_round}.md" if arguments.at_round else "report.md")).write_text(text, encoding="utf-8")
        print(text)
    elif arguments.action == "check":
        problems = check(base, choose_device(arguments.device))
        raise SystemExit("NOT READY\n- " + "\n- ".join(problems) if problems else None)
    else:
        device = choose_device(arguments.device)
        for task in ([arguments.task] if arguments.task else base.tasks):
            done = run_pilot(base, task, device, arguments.max_hours)
            print(f"{task}: {'pilot complete' if done else 'unfinished; run again to continue'}", flush=True)


if __name__ == "__main__":
    main()
