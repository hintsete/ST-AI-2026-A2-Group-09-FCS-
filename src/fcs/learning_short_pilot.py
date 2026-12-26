"""Run the four Shakespeare learning controls on one saved study block."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset

from .learning_pilot import METHODS, _majority_validation, _run_block
from .reproducibility import sha256_file, write_json
from .shakespeare import ShakespeareCNN
from .shakespeare_data import RevisionShakespeareData, load_shakespeare_partition


def load_block(source, rounds):
    protocol = json.loads((source / "protocol.json").read_text())
    plan_path = source / "plan.json"
    plan = json.loads(plan_path.read_text())
    if (protocol["mode"], protocol["workload"]) != ("study", "shakespeare"):
        raise ValueError("source must be a prepared full Shakespeare pilot with a saved run plan")
    config = protocol["configuration"]
    for name, expected in protocol["source_sha256"].items():
        if sha256_file(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"{name} differs from the saved pilot protocol")
    if sha256_file(Path(config["environment_path"])) != protocol["environment_sha256"]:
        raise ValueError("resource replay differs from the saved pilot protocol")

    first = plan["runs"][0]
    block = {
        spec["method"]: spec for spec in plan["runs"]
        if (spec["partition_id"], spec["repeat"]) == (first["partition_id"], first["repeat"])
    }
    if set(block) != set(METHODS) or any(
        spec["seeds"] != first["seeds"] or spec["partition_manifest_sha256"] != first["partition_manifest_sha256"]
        for spec in block.values()
    ):
        raise ValueError("the first saved block does not contain the four matched learning controls")
    if not 1 <= rounds <= min(spec["rounds"] for spec in block.values()):
        raise ValueError("rounds must be within the saved replay horizon")
    specs = [dict(block[method], rounds=rounds) for method in METHODS]
    return config, plan["calibration"], specs


def run(source, output, rounds):
    config, calibration, specs = load_block(source, rounds)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    prepared = RevisionShakespeareData(source / "cohort", include_test=False)
    first = specs[0]
    manifest = source / "partitions" / first["partition_id"] / "manifest.json"
    if sha256_file(manifest) != first["partition_manifest_sha256"]:
        raise ValueError("partition manifest differs from the saved run plan")
    partition = load_shakespeare_partition(manifest.parent, prepared)

    def model_factory():
        return ShakespeareCNN(prepared.class_count)

    natural = prepared.prepared
    pooled = ConcatDataset([natural.dataset(key, "train") for key in natural.writer_ids])
    validation = {key: natural.dataset(key, "validation") for key in natural.writer_ids}
    training_labels = torch.cat([dataset.tensors[1] for dataset in pooled.datasets])
    majority = _majority_validation(training_labels, {key: data.tensors[1] for key, data in validation.items()})
    context = (config, "shakespeare", prepared, model_factory, pooled, training_labels, validation, majority, calibration)

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", {
        "runs": specs, "calibration": calibration, "source_plan": str(source / "plan.json"),
        "source_plan_sha256": sha256_file(source / "plan.json"), "test_evaluation": False,
    })
    aggregation = output / "aggregation.json"
    temporary = output / ".aggregation.json.tmp"
    summaries = []

    def save():
        write_json(temporary, {
            "mode": "descriptive_single_block", "workload": "shakespeare", "rounds": rounds,
            "partition_id": first["partition_id"], "complete": len(summaries), "expected": len(specs),
            "planned_methods": list(METHODS), "test_evaluation": False, "completed_runs": summaries,
        })
        temporary.replace(aggregation)

    save()
    for spec in specs:
        method = spec["method"]
        print(f"Running {method} for {rounds} rounds", flush=True)
        summary, = _run_block(output, [spec], partition, context, resume=False)
        summaries.append(summary)
        save()
        print(json.dumps({"method": method, "validation_accuracy": summary["final_validation_accuracy"],
                          "aggregation": str(aggregation)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=96)
    args = parser.parse_args()
    try:
        run(args.source_run.resolve(), args.output_root.resolve(), args.rounds)
    except KeyboardInterrupt:
        parser.exit(130, f"Stopped. Saved logs are under {args.output_root}.\n")


if __name__ == "__main__":
    main()
