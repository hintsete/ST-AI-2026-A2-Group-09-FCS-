"""Follow-up study: repeat check against the main study, and its planned comparisons.

    python -m fcs.revision.ablation check      # do repeated main-study runs give the same results?
    python -m fcs.revision.ablation analyse --output <folder>

The comparisons were fixed before any run: five contrasts on two datasets, one
Holm family of ten tests per measure. A pair is used when both runs finished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ..reproducibility import keyed_seed
from .analyse import ENDPOINTS, TESTED, holm, load_runs, paired, write_csv
from .policies import LABELS
from .run import Study, load_study, plan, setting_conflicts

CONFIGS = Path("experimental-revision/configs")
REFERENCE = CONFIGS / "ablation_reference.json"
REPEATED = ("greedy", "ga")
CONTRASTS = (  # name, with the part, without it
    ("accepted credit", "row_b", "row_a"),
    ("repair", "row_c", "row_b"),
    ("archive", "ga", "row_c"),
    ("genetic search against greedy per second", "ga", "greedy_cost"),
    ("upload cost inside greedy", "greedy_cost", "greedy"),
)


def fingerprint(folder: Path) -> dict:
    """Hash of who was selected and accepted in every round, plus the main results."""
    rounds = [json.loads(line) for line in (folder / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    schedule = json.dumps([[r["selected"], r["accepted"]] for r in rounds])
    return {"schedule_sha256": hashlib.sha256(schedule.encode()).hexdigest(),
            "test_accuracy": summary["test_accuracy"], "jain_accepted": summary["jain_accepted"]}


def differences(study: Study, reference: dict) -> list[str]:
    """Problems found when repeated runs are compared with the stored main-study runs."""
    found = []
    for run_id, expected in reference.items():
        folder = Path(study.output_root) / "runs" / run_id
        if not (folder / "summary.json").exists():
            found.append(f"{run_id}: no finished repeat")
            continue
        seen = fingerprint(folder)
        found += [f"{run_id}: {key} is {seen[key]}, main study has {expected[key]}"
                  for key in expected if seen[key] != expected[key]]
    return found


def collect(study: Study, main: Study, reference: dict) -> tuple[list[dict], str]:
    """New runs plus greedy and GA, taken from the main study only if the repeats matched."""
    if setting_conflicts(study, main):
        raise RuntimeError(f"settings differ from the main study: {setting_conflicts(study, main)}")
    rows = load_runs(study)
    # Diverged runs also count as done: they have a folder, but no summary.
    repeated = [r for r in plan(study) if r["method"] in REPEATED]
    if all((Path(study.output_root) / "runs" / r["run_id"]).exists() for r in repeated):
        return rows, "greedy and GA repeated in this study"
    problems = differences(study, reference)
    if problems:
        raise RuntimeError("main-study greedy and GA cannot be reused:\n" + "\n".join(problems))
    old = load_runs(replace(main, methods=list(REPEATED), alphas=study.alphas))
    keep = [r for r in rows if r["method"] not in REPEATED]
    identities = [json.loads((r["folder"] / "identity.json").read_text(encoding="utf-8")) for r in (*keep, *old)]
    if len({json.dumps([i["settings"], i["trace_sha256"]], sort_keys=True) for i in identities}) != 1 or \
            len({(i["run"]["task"], i["data_sha256"]) for i in identities}) != len({r["task"] for r in (*keep, *old)}):
        raise RuntimeError("settings, traces or data differ from the main study")
    return [*keep, *old], "greedy and GA reused from the main study; the repeated runs matched exactly"


def contrasts(rows: list[dict]) -> list[dict]:
    by_key = {(r["task"], r["alpha"], r["partition"], r["method"]): r for r in rows}
    conditions = sorted({(r["task"], r["alpha"]) for r in rows})
    records = []
    for endpoint in TESTED:
        family = []
        for name, left, right in CONTRASTS:
            for task, alpha in conditions:
                pairs = []
                for partition in sorted({k[2] for k in by_key}):
                    a, b = (by_key.get((task, alpha, partition, m)) for m in (left, right))
                    if a and b and a[endpoint] is not None and b[endpoint] is not None:
                        if a["partition_sha256"] != b["partition_sha256"]:
                            raise RuntimeError(f"{task} partition {partition}: different data splits")
                        pairs.append((a[endpoint], b[endpoint]))
                if pairs:
                    result = paired(*zip(*pairs), keyed_seed("ablation-bootstrap", endpoint, name, task, alpha))
                    family.append({"part": name, "with": LABELS[left], "without": LABELS[right], "task": task,
                                   "alpha": alpha, "endpoint": endpoint, **result})
        for record, p in zip(family, holm([r["p"] for r in family])):
            sign = 1 if ENDPOINTS[endpoint] else -1
            record["holm_p"] = p
            record["verdict"] = "no significant difference" if p >= 0.05 else (
                "helps" if sign * record["mean_difference"] > 0 else "hurts")
        records += family
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("check", "analyse"))
    parser.add_argument("--config", type=Path, default=CONFIGS / "ablation.yaml")
    parser.add_argument("--main-config", type=Path, default=CONFIGS / "main.yaml")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    study = load_study(arguments.config)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if arguments.action == "check":
        problems = differences(study, reference)
        print("\n".join(problems) or f"All {len(reference)} repeated runs match the main study exactly.")
        return 1 if problems else 0
    if arguments.output is None:
        parser.error("analyse needs --output")
    rows, source = collect(study, load_study(arguments.main_config), reference)
    records = contrasts(rows)
    arguments.output.mkdir(parents=True, exist_ok=True)
    write_csv(arguments.output / "contrasts.csv", records)
    planned = {(t, p, m) for t in study.tasks for p in study.partitions for m in study.methods}
    missing = sorted(planned - {(r["task"], r["partition"], r["method"]) for r in rows})
    status = {"source": source, "runs": len(rows), "missing_or_diverged": missing, "complete": not missing}
    (arguments.output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(source)
    for r in records:
        print(f"{r['endpoint']:28} {r['part']:42} {r['task']:8} n={r['pairs']:2} "
              f"{r['mean_difference']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['holm_p']:.4f} {r['verdict']}")
    if missing:
        print("missing or diverged:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
