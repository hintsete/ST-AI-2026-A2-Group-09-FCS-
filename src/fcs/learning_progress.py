"""Save a matched validation checkpoint from a running learning pilot."""

import argparse
import json
import time
from pathlib import Path


def _checkpoint(path, target):
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            # The writer can still be appending this record.
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            rows.append(row)
            if row["round"] >= target:
                break
    return rows


def snapshot(run_root, specs, target):
    methods = {}
    for spec in specs:
        rows = _checkpoint(run_root / "runs" / spec["run_id"] / "metrics.jsonl", target)
        last = rows[-1] if rows else None
        comparable = last is not None and last["round"] == target
        methods[spec["method"]] = {
            "latest_round_through_checkpoint": last["round"] if last else None,
            "latest_validation_accuracy": last["validation"]["sample_weighted_accuracy"] if last else None,
            "validation_accuracy_at_checkpoint": last["validation"]["sample_weighted_accuracy"] if comparable else None,
            "accepted_updates_through_checkpoint": (
                sum(len(row["accepted_ids"]) for row in rows) if comparable and "accepted_ids" in last else None
            ),
            "accepted_training_examples_through_checkpoint": (
                sum(row["accepted_training_examples"] for row in rows)
                if comparable and "accepted_training_examples" in last else None
            ),
            "training_examples_seen_through_checkpoint": (
                sum(row["examples_seen"] for row in rows) if comparable and "examples_seen" in last else None
            ),
        }
    return {
        "source_run": str(run_root),
        "scope": "descriptive_single_block",
        "test_evaluation": False,
        "partition_id": specs[0]["partition_id"],
        "partition_manifest_sha256": specs[0]["partition_manifest_sha256"],
        "repeat": specs[0]["repeat"],
        "seeds": specs[0]["seeds"],
        "checkpoint_round": target,
        "all_methods_reached_checkpoint": all(
            item["validation_accuracy_at_checkpoint"] is not None for item in methods.values()
        ),
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--round", type=int, default=24)
    parser.add_argument("--wait-minutes", type=int, default=0)
    args = parser.parse_args()
    root = args.run_root.resolve()
    plan = json.loads((root / "plan.json").read_text())
    first = plan["runs"][0]
    specs = [
        spec for spec in plan["runs"]
        if (spec["partition_id"], spec["repeat"]) == (first["partition_id"], first["repeat"])
    ]
    if not 1 <= args.round <= min(spec["rounds"] for spec in specs) or args.wait_minutes < 0:
        parser.error("checkpoint round must be within the saved horizon and wait minutes must be nonnegative")

    output = root / f"interim-round-{args.round}.json"
    deadline = time.monotonic() + args.wait_minutes * 60
    previous = None
    while True:
        result = snapshot(root, specs, args.round)
        if result != previous:
            temporary = output.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(output)
            print(f"Saved {output}", flush=True)
            for method, item in result["methods"].items():
                accuracy = item["latest_validation_accuracy"]
                status = f"round {item['latest_round_through_checkpoint']}, validation {accuracy:.2%}" if (
                    accuracy is not None
                ) else "waiting for metrics"
                print(f"  {method}  {status}", flush=True)
            previous = result
        remaining = deadline - time.monotonic()
        if result["all_methods_reached_checkpoint"] or remaining <= 0:
            break
        time.sleep(min(remaining, 30))


if __name__ == "__main__":
    main()
