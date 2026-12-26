"""Compare partial participation and schedulers on a saved Shakespeare pilot block."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import numpy as np
import torch
import yaml

from .deadlines import calibrate_probe
from .dropout import ControlledTierDropout
from .environment import PublishedReplayEnvironment
from .evaluation_methods import _run_row, eligibility_fairness
from .federation import clone_state, evaluate_clients, train_client, weighted_average
from .gradient_coverage import model_state_sha256
from .learning_pilot import _deadline
from .learning_short_pilot import load_block
from .reproducibility import keyed_seed, seed_global, sha256_file, write_json
from .shakespeare import ShakespeareCNN
from .shakespeare_data import RevisionShakespeareData, collect_shakespeare_gradient_probe, load_shakespeare_partition
from .shakespeare_runtime import _phase_config, _text_workload


def _read(path):
    return json.loads(path.read_text())


def _rows(path, rounds):
    return [row for line in path.read_text().splitlines() if 0 < (row := json.loads(line))["round"] <= rounds]


def _scores(accuracy, rows, population):
    if [row["round"] for row in rows] != list(range(1, len(accuracy))):
        raise ValueError("validation accuracy and service logs must cover the same rounds")
    accepted = Counter(client for row in rows for client in row["accepted_ids"])
    eligible = Counter(client for row in rows for client in row.get("nominal_available_ids", population))
    fairness = eligibility_fairness({client: accepted[client] for client in population},
                                    {client: eligible[client] for client in population})
    round_times = [row["round_host_seconds"] for row in rows if "round_host_seconds" in row]
    return {
        "final_validation_accuracy": accuracy[-1],
        "validation_accuracy_auc": (sum(accuracy[1:-1]) + (accuracy[0] + accuracy[-1]) / 2) / len(rows),
        "accuracy_by_round": accuracy,
        "accepted_training_examples": sum(row["accepted_training_examples"] for row in rows),
        "deadline_misses": sum(outcome["deadline_miss"] for row in rows for outcome in row.get("outcomes", ())),
        "empty_accepted_rounds": sum(not row["accepted_ids"] for row in rows),
        "median_round_host_seconds": median(round_times) if round_times else None,
        **fairness,
    }


def _saved_arm(saved, spec, rounds, initial_hash, population):
    directory = saved / "runs" / spec["run_id"]
    path = directory / "metrics.jsonl"
    summary_path = directory / "summary.json"
    proof = _read(directory / "completion.json")
    if proof["metrics_sha256"] != sha256_file(path) or proof["summary_sha256"] != sha256_file(summary_path):
        raise ValueError(f"saved arm failed integrity checks: {directory}")
    summary = _read(summary_path)
    original = summary["run"]
    if (original != dict(spec, rounds=original["rounds"]) or original["rounds"] < rounds
            or summary["initial_model_sha256"] != initial_hash or summary["test_evaluation"]):
        raise ValueError(f"saved arm does not match this block: {directory}")
    return _scores(summary["accuracy_by_round"][:rounds + 1], _rows(path, rounds), population)


def _random_k(output, config, seeds, rounds, initial, factory, train, validation):
    population = tuple(sorted(train))
    state = initial
    device = torch.device("cpu")
    accuracy = []
    rows = []
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for step in range(rounds + 1):
            selected = []
            if step:
                # Same seeded uniform shuffle as the replay Random policy, over the full population.
                order = list(population)
                np.random.default_rng(keyed_seed("revision-phase3a-random", seeds["random"], step)).shuffle(order)
                selected = sorted(order[:config["client_count_limit"]])
                updates = [
                    train_client(client, train[client], state, device=device, model_factory=factory,
                                 batch_size=config["batch_size"], local_epochs=config["local_epochs"],
                                 learning_rate=config["learning_rate"],
                                 shuffle_seed=keyed_seed("revision-phase3b-local-shuffle", seeds["shuffle"], step, client))
                    for client in selected
                ]
                state = weighted_average(updates)
            metrics = asdict(evaluate_clients(state, validation, device=device, batch_size=config["batch_size"],
                                              model_factory=factory))
            accuracy.append(metrics["sample_weighted_accuracy"])
            row = {"round": step, "accepted_ids": selected, "nominal_available_ids": population,
                   "accepted_training_examples": sum(len(train[client]) for client in selected), "validation": metrics}
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if step:
                rows.append(row)
    return _scores(accuracy, rows, population)


def run(saved, output, rounds, settings):
    saved_plan = _read(saved / "plan.json")
    source_plan = Path(saved_plan["source_plan"])
    if sha256_file(source_plan) != saved_plan["source_plan_sha256"]:
        raise ValueError("the original plan differs from the one used in the short pilot")
    source = source_plan.parent
    config, timing, specs = load_block(source, rounds)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    first = specs[0]
    seeds = first["seeds"]
    data = RevisionShakespeareData(source / "cohort", include_test=False)
    partition = load_shakespeare_partition(source / "partitions" / first["partition_id"], data)
    if partition.manifest_sha256 != first["partition_manifest_sha256"]:
        raise ValueError("partition changed since the saved pilot")
    population = tuple(sorted(partition.client_ids))
    train = {client: data.synthetic_dataset(partition.sources_for(client)) for client in population}
    validation = {role: data.prepared.dataset(role, "validation") for role in data.prepared.writer_ids}

    def factory():
        return ShakespeareCNN(data.class_count)

    seed_global(seeds["model"])
    model = factory().cpu()
    initial = clone_state(model.state_dict())
    initial_hash = model_state_sha256(model)
    methods = {spec["method"]: _saved_arm(saved, spec, rounds, initial_hash, population)
               for spec in specs if spec["method"] in ("full_fedavg", "random_replay")}

    raw = yaml.safe_load(settings.read_text())
    raw.update(config)
    raw.update(prepared_dir=str(source / "cohort"), partition_alpha05_dir=str(partition.root),
               output_root=str(output), controlled_dropout_delta=config["dropout_mean"],
               exact_group_inspection_limit=0, maximum_total_experimental_seconds=3600,
               maximum_peak_rss_mib=4096)
    row_methods = ["greedy_accepted", "row_c"]
    phase = _phase_config(
        raw, rounds=rounds, seeds={**seeds, "local_shuffle": seeds["shuffle"], **{
            key: keyed_seed(seeds["model"], "learning-followup", key) for key in ("row_shared", "probe", "reference")
        }}, full_batch_seconds=timing["reference_batch_seconds"],
        forward_seconds=raw["forward_report_reference_batch_seconds"], method_order=row_methods,
    )
    reference = population[0]
    phase = replace(phase, alpha=first["alpha"], reference_client_id=reference)

    def collect():
        report = collect_shakespeare_gradient_probe(
            model=model, prepared=data, partition=partition, client_id=reference, probe_seed=phase.probe_seed,
            maximum_examples=phase.max_probe_examples, configuration_sha256=sha256_file(settings),
        )
        return report.host_probe_seconds, report.model_state_sha256, report.dimension, report.tensor_payload_bytes

    probe = calibrate_probe(reference, collect)
    environment = PublishedReplayEnvironment(Path(config["environment_path"]), population,
                                             mapping_seed=seeds["environment"])
    dropout = ControlledTierDropout.create(population, delta=config["dropout_mean"],
                                          assignment_seed=seeds["dropout_assignment"], outcome_seed=seeds["dropout_outcome"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", {
        "matched_block": first, "prior_results": str(saved), "initial_model_sha256": initial_hash,
        "scheduler_settings": asdict(phase), "probe_calibration": asdict(probe),
        "environment": environment.mapping_record(), "dropout": dropout.mapping_record(),
        "scheduler_reference_config_sha256": sha256_file(settings), "test_evaluation": False,
    })
    contrasts = (("random_k", "full_fedavg"), ("random_replay", "random_k"),
                 ("greedy_accepted", "random_replay"), ("row_c", "random_replay"),
                 ("row_c", "greedy_accepted"))
    endpoints = ("final_validation_accuracy", "validation_accuracy_auc", "total_accepted_updates",
                 "accepted_training_examples", "jain_accepted_count", "jain_accepted_per_eligible_opportunity")

    def save():
        differences = {
            f"{left}_minus_{right}": {metric: methods[left][metric] - methods[right][metric]
                                       for metric in endpoints if None not in (methods[left][metric], methods[right][metric])}
            for left, right in contrasts if left in methods and right in methods
        }
        temporary = output / ".aggregation.json.tmp"
        write_json(temporary, {"mode": "descriptive_single_block", "rounds": rounds, "test_evaluation": False,
                               "complete": len(methods), "expected": 5, "methods": methods, "contrasts": differences})
        temporary.replace(output / "aggregation.json")
        print(f"Saved {output / 'aggregation.json'} ({len(methods)}/5 methods)", flush=True)

    save()
    directory = output / "random_k"
    directory.mkdir()
    print(f"Running Random K={config['client_count_limit']} without replay for {rounds} rounds", flush=True)
    methods["random_k"] = _random_k(directory, config, seeds, rounds, initial, factory, train, validation)
    write_json(directory / "summary.json", methods["random_k"])
    save()

    for method in row_methods:
        directory = output / method
        directory.mkdir()
        print(f"Running {method} under replay for {rounds} rounds", flush=True)
        with _text_workload(data.class_count):
            summary = _run_row(method=method, config=phase, output=directory, prepared=data, partition=partition,
                               population=population, train_data=train, validation_data=validation,
                               environment=environment, dropout=dropout, initial_state=initial,
                               deadline=_deadline(config), payload=timing["model_payload_bytes"],
                               calibration=probe, report_payload=probe.tensor_payload_bytes)
        if summary["initial_model_sha256"] != initial_hash:
            raise RuntimeError(f"{method} started from a different model")
        accuracy = [item["sample_weighted_accuracy"] for item in summary["validation_trajectory"]]
        methods[method] = _scores(accuracy, _rows(directory / "metrics.jsonl", rounds), population)
        if methods[method]["eligible_opportunity_counts"] != methods["random_replay"]["eligible_opportunity_counts"]:
            raise RuntimeError(f"{method} did not match Random's round-start eligibility")
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True, help="completed learning_short_pilot output")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--scheduler-config", type=Path, default=Path("configs/shakespeare_evaluation.yaml"))
    args = parser.parse_args()
    try:
        run(args.source_run.resolve(), args.output_root.resolve(), args.rounds, args.scheduler_config)
    except KeyboardInterrupt:
        parser.exit(130, f"Stopped. Saved logs are under {args.output_root}.\n")


if __name__ == "__main__":
    main()
