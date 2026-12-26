"""Validation-only learning diagnostics on independent training partitions."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

from .data import load_prepared_femnist, prepare_femnist
from .deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group
from .dropout import ControlledTierDropout
from .environment import PublishedReplayEnvironment
from .evaluation_config import PartitionConfig, software_versions
from .evaluation_methods import _auc, _resources, _run_baseline
from .federation import clone_state, evaluate_clients, train_client, weighted_average
from .femnist_evaluation import _digest, _holm, _paired_stats
from .gradient_coverage import model_state_sha256
from .model import create_model
from .partitioning import prepare_revision_partition
from .reproducibility import keyed_seed, seed_global, sha256_file, write_json
from .rounds import model_payload_bytes
from .shakespeare import ShakespeareCNN, prepare_shakespeare
from .shakespeare_data import RevisionShakespeareData, prepare_shakespeare_partition
from .shakespeare_runtime import _text_workload
from .training_runtime import _partition_dataset

METHODS = ("training_majority", "pooled", "full_fedavg", "random_replay")
CONTRASTS = (("pooled", "training_majority"), ("full_fedavg", "pooled"), ("random_replay", "full_fedavg"))
ENDPOINTS = ("final_validation_accuracy", "validation_accuracy_auc")
SMOKE_ROUNDS = 2
SMOKE_PARTITIONS = 2


def load_config(path):
    config = yaml.safe_load(path.read_text())
    if config["schema_version"] != 1 or config["alphas"] != [0.1, 0.5] or config["partitions_per_alpha"] != 20:
        raise ValueError("expected the 20-partition pilot protocol with alpha 0.1 and 0.5")
    if not 2 <= config["client_count"] <= 500 or not 1 <= config["client_count_limit"] <= config["client_count"]:
        raise ValueError("client count or invitation limit is out of range")
    sizes = ("min_examples", "max_partition_attempts", "repeats_per_partition", "batch_size", "local_epochs",
             "bootstrap_resamples")
    if any(type(config[key]) is not int or config[key] < 1 for key in sizes):
        raise ValueError("partition, training, and bootstrap counts must be positive integers")
    horizons = config["horizon_choices"]
    if not horizons or horizons != sorted(set(horizons), reverse=True) or min(horizons) <= 48:
        raise ValueError("pilot horizons must be unique decreasing values above 48 opportunities")
    return config


def _workload(name, settings, root, smoke):
    path = Path(settings["smoke_prepared_dir"]) if smoke else root / "cohort"
    if name == "femnist":
        if not smoke:
            prepare_femnist(path, local_parquet=Path(settings["raw_parquet"]),
                            source_revision=settings["source_revision"], expected_raw_sha256=settings["raw_sha256"],
                            writer_count=settings["natural_cohort_size"])
        prepared = load_prepared_femnist(path)
        return prepared, create_model, 62
    if not smoke and not path.exists():
        prepare_shakespeare(Path(settings["raw_dir"]), path, cohort_size=settings["natural_cohort_size"])
    prepared = RevisionShakespeareData(path, include_test=False)
    if not smoke and len(prepared.prepared.writer_ids) != settings["natural_cohort_size"]:
        raise ValueError("existing Shakespeare cohort disagrees with the configured size")
    return prepared, lambda: ShakespeareCNN(prepared.class_count), prepared.class_count


def _partition(prepared, name, folder, alpha, seed, config):
    counts = (config["client_count"], config["min_examples"], config["max_partition_attempts"])
    if name == "femnist":
        return prepare_revision_partition(prepared, PartitionConfig(
            1, str(prepared.root), str(folder), alpha, *counts, seed,
        ))
    return prepare_shakespeare_partition(
        prepared, folder, alpha=alpha, partition_seed=seed, client_count=counts[0],
        minimum_examples=counts[1], maximum_attempts=counts[2],
    )


def _freeze(path, document):
    if path.exists():
        if _digest(json.loads(path.read_text())) != _digest(document):
            raise RuntimeError(f"existing artifact disagrees with the frozen study at {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")


def _prepare_partitions(config, name, root, prepared, smoke):
    partitions = []
    seen = defaultdict(set)
    mode = "smoke" if smoke else "study"
    alphas = [0.1] if smoke else config["alphas"]
    count = SMOKE_PARTITIONS if smoke else config["partitions_per_alpha"]
    for alpha in alphas:
        for index in range(1, count + 1):
            seed = keyed_seed(config["root_seed"], name, mode, "partition", alpha, index)
            partition_id = f"a{alpha:g}-p{index:02d}"
            folder = root / "partitions" / partition_id
            partition = _partition(prepared, name, folder, alpha, seed, config)
            content_hash = partition.manifest["partition_content_sha256"]
            if content_hash in seen[alpha]:
                raise RuntimeError(f"duplicate allocation for alpha {alpha}")
            seen[alpha].add(content_hash)
            identity = {
                "alpha": alpha, "partition_id": partition_id, "partition_seed": seed,
                "partition_manifest_sha256": partition.manifest_sha256, "partition_content_sha256": content_hash,
                "manifest_path": str(folder / "manifest.json"),
                "training_examples": partition.manifest["source_training_example_count"],
                "client_count": len(partition.client_ids),
            }
            partitions.append((identity, partition))
    _freeze(root / "partitions.json", {"partitions": [identity for identity, _ in partitions]})
    return partitions


def _calibrate(root, factory, pooled, config):
    path = root / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())
    seed_global(keyed_seed(config["root_seed"], "learning-pilot-calibration"))
    model = factory().cpu().train()
    inputs, targets = next(iter(DataLoader(pooled, batch_size=config["batch_size"], shuffle=False)))
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    measurements = []
    for index in range(7):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(inputs), targets).backward()
        optimizer.step()
        if index >= 2:
            measurements.append(time.perf_counter() - started)
    calibration = {"reference_batch_seconds": median(measurements), "timings_seconds": measurements,
                   "batch_examples": len(targets), "model_payload_bytes": model_payload_bytes(model.state_dict())}
    _freeze(path, calibration)
    return calibration


def _seeds(config, name, smoke, identity, repeat):
    key = (config["root_seed"], name, "smoke" if smoke else "study", identity["partition_seed"], repeat)
    return {label: keyed_seed(*key, label)
            for label in ("model", "environment", "dropout_assignment", "dropout_outcome", "shuffle", "random")}


def _deadline(config):
    return DeadlineConfig(config["opportunity_period_seconds"], config["service_deadline_seconds"],
                          config["upload_window_seconds"], config["scheduler_reserve_seconds"],
                          config["client_count_limit"])


def _random_config(config, seeds, rounds, calibration):
    return SimpleNamespace(
        rounds=rounds, batch_size=config["batch_size"], learning_rate=config["learning_rate"],
        local_epochs=config["local_epochs"], opportunity_period_seconds=config["opportunity_period_seconds"],
        client_count_limit=config["client_count_limit"],
        full_update_reference_batch_seconds=calibration["reference_batch_seconds"],
        method_policy_seeds={"random": seeds["random"]}, local_shuffle_seed=seeds["shuffle"],
        report_header_bytes=0, exact_group_inspection_limit=0,
    )


def _audit_replay(config, name, smoke, partitions, calibration):
    horizons = [SMOKE_ROUNDS] if smoke else config["horizon_choices"]
    repeats = 1 if smoke else config["repeats_per_partition"]
    rows = []
    for identity, partition in partitions:
        population = tuple(sorted(partition.client_ids))
        for repeat in range(1, repeats + 1):
            seeds = _seeds(config, name, smoke, identity, repeat)
            env = PublishedReplayEnvironment(Path(config["environment_path"]), population,
                                             mapping_seed=seeds["environment"])
            resources = _resources(_random_config(config, seeds, max(horizons), calibration), env,
                                   population, partition.manifest["client_sample_counts"],
                                   calibration["model_payload_bytes"])
            deadline = _deadline(config)
            reservations = {key: ResourceReservation(key, True, item.compute_seconds, item.upload_seconds)
                            for key, item in resources.items()}
            individually_feasible = [
                key for key in population if evaluate_deadline_group(
                    (key,), reservations, deadline, metadata_seconds=0.0
                ).feasible
            ]
            counts = []
            exhausted = []
            for index in range(max(horizons)):
                start = index * config["opportunity_period_seconds"]
                dispatch = start + deadline.scheduler_reserve_seconds
                counts.append(sum(env.current_status(key, start) == "eligible"
                                  and env.current_status(key, dispatch) == "eligible"
                                  for key in individually_feasible))
                exhausted.append(sum(env.current_status(key, start) == "trace_exhausted" for key in population))
            rows.append({
                "partition_id": identity["partition_id"], "repeat": repeat, "environment_seed": seeds["environment"],
                "eligible_and_individually_feasible": counts, "trace_exhausted": exhausted,
            })
    if smoke:
        selected = SMOKE_ROUNDS
    else:
        # Apply the paper's 75% nonempty support rule and check the last 12 opportunities.
        selected = next((horizon for horizon in horizons if all(
            4 * sum(count > 0 for count in row["eligible_and_individually_feasible"][:horizon]) >= 3 * horizon
            and any(row["eligible_and_individually_feasible"][horizon - 12:horizon])
            for row in rows
        )), None)
    return {"selected_rounds": selected, "candidate_horizons": horizons,
            "rule": "at least 75% supported opportunities and positive final-12 support in every block",
            "blocks": rows}


def _majority_validation(training_labels, validation_labels):
    label = int(training_labels.bincount().argmax())
    correct = sum(int((targets == label).sum()) for targets in validation_labels.values())
    return label, correct / sum(len(targets) for targets in validation_labels.values())


def _exposure(accepted, class_counts, epochs):
    counter = Counter()
    for client in accepted:
        counter.update({label: count * epochs for label, count in class_counts[client].items()})
    return dict(sorted(counter.items(), key=lambda item: int(item[0])))


def _controls(method, run_dir, initial, config, seeds, rounds, factory, pooled, train_data, validation,
              majority, class_counts, training_labels):
    state = initial
    device = torch.device("cpu")
    selected = sorted(train_data)
    batch_size, epochs = config["batch_size"], config["local_epochs"]
    pooled_counts = {str(i): int(n) * epochs for i, n in enumerate(training_labels.bincount()) if n}
    majority_label, majority_accuracy = majority
    trajectory = []
    with (run_dir / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for step in range(rounds + 1):
            examples = 0
            accepted_ids = []
            labels = {}
            if step and method == "pooled":
                result = train_client("pooled", pooled, state, device=device, model_factory=factory,
                                      batch_size=batch_size, local_epochs=epochs,
                                      learning_rate=config["learning_rate"],
                                      shuffle_seed=keyed_seed(seeds["shuffle"], step, "pooled"))
                state = result.state
                examples, labels = len(pooled) * epochs, pooled_counts
            elif step and method == "full_fedavg":
                updates = [train_client(
                    key, train_data[key], state, device=device, model_factory=factory,
                    batch_size=batch_size, local_epochs=epochs, learning_rate=config["learning_rate"],
                    shuffle_seed=keyed_seed("revision-phase3b-local-shuffle", seeds["shuffle"], step, key),
                ) for key in selected]
                state = weighted_average(updates)
                accepted_ids = selected
                examples = sum(update.num_examples for update in updates) * epochs
                labels = _exposure(accepted_ids, class_counts, epochs)
            if method == "training_majority":
                metrics = {"sample_weighted_accuracy": majority_accuracy, "training_majority_label": majority_label}
            else:
                metrics = asdict(evaluate_clients(state, validation, device=device, batch_size=batch_size,
                                                  model_factory=factory))
            trajectory.append(metrics)
            record = {"round": step, "validation": metrics, "examples_seen": examples, "label_exposure": labels}
            if method == "full_fedavg":
                record.update(accepted_ids=accepted_ids, accepted_updates=len(accepted_ids),
                              accepted_training_examples=examples // epochs)
            stream.write(json.dumps(record) + "\n")
    return trajectory


def _random_rounds(run_dir, trajectory, class_counts, epochs):
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        ids = row["accepted_ids"]
        yield {"round": row["round"], "validation": trajectory[row["round"]], "accepted_ids": ids,
               "accepted_updates": len(ids), "accepted_training_examples": row["accepted_training_examples"],
               "examples_seen": row["accepted_training_examples"] * epochs,
               "label_exposure": _exposure(ids, class_counts, epochs)}


def _finish_run(run_dir, spec, trajectory, rounds, initial_hash):
    rows = list(rounds)
    label_exposure = Counter()
    for row in rows:
        label_exposure.update(row["label_exposure"])
    summary = {
        "run": spec, "initial_model_sha256": initial_hash, "test_evaluation": False,
        "final_validation_accuracy": trajectory[-1]["sample_weighted_accuracy"],
        "validation_accuracy_auc": _auc(trajectory),
        "accuracy_by_round": [record["sample_weighted_accuracy"] for record in trajectory],
        "examples_seen": sum(row["examples_seen"] for row in rows),
        "accepted_updates": (sum(row["accepted_updates"] for row in rows) if "accepted_updates" in rows[-1] else None),
        "accepted_training_examples": (sum(row["accepted_training_examples"] for row in rows)
                                       if "accepted_training_examples" in rows[-1] else None),
        "labels_seen": len(label_exposure), "label_exposure": dict(label_exposure),
        "rounds": rows,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "completion.json", {
        "run_sha256": _digest(spec), "summary_sha256": sha256_file(run_dir / "summary.json"),
        "metrics_sha256": sha256_file(run_dir / "metrics.jsonl"),
    })
    return summary


def _run_block(root, specs, partition, context, resume):
    config, name, prepared, factory, pooled, training_labels, validation, majority, calibration = context
    seeds, rounds = specs[0]["seeds"], specs[0]["rounds"]
    seed_global(seeds["model"])
    model = factory().cpu()
    initial = clone_state(model.state_dict())
    initial_hash = model_state_sha256(model)
    population = tuple(sorted(partition.client_ids))
    if name == "femnist":
        train = {key: _partition_dataset(prepared, partition, key) for key in population}
    else:
        train = {key: prepared.synthetic_dataset(partition.sources_for(key)) for key in population}
    class_counts = partition.manifest["client_class_counts"]
    summaries = []
    for spec in specs:
        method = spec["method"]
        run_dir = root / "runs" / spec["run_id"]
        completed = run_dir / "completion.json"
        if completed.is_file():
            proof = json.loads(completed.read_text())
            if (proof["run_sha256"] != _digest(spec)
                    or proof["summary_sha256"] != sha256_file(run_dir / "summary.json")
                    or proof["metrics_sha256"] != sha256_file(run_dir / "metrics.jsonl")):
                raise RuntimeError(f"saved run failed reproducibility checks at {run_dir}")
            summaries.append(json.loads((run_dir / "summary.json").read_text()))
            continue
        if run_dir.exists() and resume:
            preserved = root / "incomplete-attempts" / f"{run_dir.name}-{uuid.uuid4().hex}"
            preserved.parent.mkdir(exist_ok=True)
            run_dir.rename(preserved)
        run_dir.mkdir(parents=True, exist_ok=False)
        if method == "random_replay":
            env = PublishedReplayEnvironment(Path(config["environment_path"]), population,
                                             mapping_seed=seeds["environment"])
            dropout = ControlledTierDropout.create(population, delta=config["dropout_mean"],
                                                  assignment_seed=seeds["dropout_assignment"],
                                                  outcome_seed=seeds["dropout_outcome"])
            write_json(run_dir / "replay.json", {"environment": env.mapping_record(), "dropout": dropout.mapping_record()})
            kwargs = dict(
                method="random", config=_random_config(config, seeds, rounds, calibration), output=run_dir,
                prepared=prepared, partition=partition, population=population, train_data=train,
                validation_data=validation, environment=env, dropout=dropout, initial_state=initial,
                deadline=_deadline(config), payload=calibration["model_payload_bytes"], first_op_callback=lambda *_: None,
            )
            if name == "shakespeare":
                with _text_workload(prepared.class_count):
                    raw = _run_baseline(**kwargs)
            else:
                raw = _run_baseline(**kwargs)
            trajectory = raw["validation_trajectory"]
            records = _random_rounds(run_dir, trajectory, class_counts, config["local_epochs"])
        else:
            trajectory = _controls(method, run_dir, initial, config, seeds, rounds, factory, pooled,
                                   train, validation, majority, class_counts, training_labels)
            records = (json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines())
        summaries.append(_finish_run(run_dir, spec, trajectory, records, initial_hash))
    return summaries


def _analyze(config, partitions, summaries, smoke):
    metrics = {(r["run"]["partition_id"], r["run"]["repeat"], r["run"]["method"]): r for r in summaries}
    repeats = range(1, 2 if smoke else config["repeats_per_partition"] + 1)
    results = []
    for alpha in sorted({row["alpha"] for row, _ in partitions}):
        identifiers = [row["partition_id"] for row, _ in partitions if row["alpha"] == alpha]
        for left, right in CONTRASTS:
            for endpoint in ENDPOINTS:
                left_means, right_means, missing = [], [], []
                for partition_id in identifiers:
                    paired = [(metrics.get((partition_id, repeat, left)), metrics.get((partition_id, repeat, right)))
                              for repeat in repeats]
                    if any(a is None or b is None for a, b in paired):
                        missing.append(partition_id)
                        continue
                    left_means.append(float(np.mean([a[endpoint] for a, _ in paired])))
                    right_means.append(float(np.mean([b[endpoint] for _, b in paired])))
                result = {
                    "alpha": alpha, "contrast": f"{left}-{right}", "endpoint": endpoint,
                    "independent_unit": "training partition", "pairs": len(left_means),
                    "partition_ids": identifiers, "missing_partition_ids": missing,
                }
                if not missing:
                    if smoke:
                        result["mean_difference"] = float(np.mean(np.asarray(left_means) - right_means))
                    else:
                        result.update(_paired_stats(left_means, right_means, tolerance=config["tie_tolerance"],
                                                    resamples=config["bootstrap_resamples"],
                                                    seed=keyed_seed(config["root_seed"], alpha, left, right, endpoint)))
                results.append(result)
    if not smoke:
        _holm([record for record in results if "wilcoxon" in record], len(results))
    return {"descriptive_only": smoke, "contrasts": results}


def run(config_path, name, root, *, smoke, prepare_only, resume):
    config = load_config(config_path)
    mode = "smoke" if smoke else "study"
    if (root / "plan.json").exists() and not resume and not prepare_only:
        raise FileExistsError(f"{root} already contains a run plan; choose a new root or use --resume")
    root.mkdir(parents=True, exist_ok=True)
    _freeze(root / "protocol.json", {
        "mode": mode, "workload": name, "configuration": config, "configuration_sha256": sha256_file(config_path),
        "environment_sha256": sha256_file(Path(config["environment_path"])), "source_sha256": {
            filename: sha256_file(Path(__file__).with_name(filename)) for filename in (
                "learning_pilot.py", "data.py", "shakespeare.py", "partitioning.py", "shakespeare_data.py",
                "dropout.py", "environment.py", "evaluation_methods.py", "femnist_evaluation.py", "federation.py",
                "baselines.py", "deadlines.py", "gradient_coverage.py", "model.py", "training_runtime.py",
                "shakespeare_runtime.py",
            )
        }, "software_versions": software_versions(), "planned_contrasts": CONTRASTS,
        "endpoints": ENDPOINTS, "independent_unit": "training partition, with repeats averaged within each pair",
        "multiplicity": "one Holm family across alpha, contrasts, and endpoints per workload",
        "stopping_rule": "fixed replay-supported horizon chosen before scoring validation",
        "test_evaluation": False,
    })
    prepared, factory, class_count = _workload(name, config["workloads"][name], root, smoke)
    partitions = _prepare_partitions(config, name, root, prepared, smoke)
    if prepare_only:
        return root / "partitions.json"

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    natural = prepared if name == "femnist" else prepared.prepared
    pooled = ConcatDataset([natural.dataset(key, "train") for key in natural.writer_ids])
    validation = {key: natural.dataset(key, "validation") for key in natural.writer_ids}
    calibration = _calibrate(root, factory, pooled, config)
    audit = _audit_replay(config, name, smoke, partitions, calibration)
    _freeze(root / "replay_support.json", audit)
    rounds = audit["selected_rounds"]
    if rounds is None:
        raise RuntimeError(f"configured horizons lack replay support; see {root / 'replay_support.json'}")

    blocks = []
    for identity, partition in partitions:
        for repeat in range(1, (1 if smoke else config["repeats_per_partition"]) + 1):
            seeds = _seeds(config, name, smoke, identity, repeat)
            specs = [{
                **identity, "repeat": repeat, "seeds": seeds, "rounds": rounds, "method": method,
                "run_id": f"{identity['partition_id']}-r{repeat:02d}-{method}",
            } for method in METHODS]
            blocks.append((specs, partition))
    plan = [spec for specs, _ in blocks for spec in specs]
    _freeze(root / "plan.json", {"runs": plan, "calibration": calibration, "test_evaluation": False})

    if name == "femnist":
        training_labels = torch.cat([torch.from_numpy(dataset.labels).long() for dataset in pooled.datasets])
        validation_labels = {key: torch.from_numpy(dataset.labels).long() for key, dataset in validation.items()}
    else:
        training_labels = torch.cat([dataset.tensors[1] for dataset in pooled.datasets])
        validation_labels = {key: dataset.tensors[1] for key, dataset in validation.items()}
    majority = _majority_validation(training_labels, validation_labels)
    context = (config, name, prepared, factory, pooled, training_labels, validation, majority, calibration)
    summaries = [summary for specs, partition in blocks for summary in _run_block(root, specs, partition, context, resume)]
    result = {
        "complete": len(summaries), "expected": len(plan), "mode": mode, "workload": name, "rounds": rounds,
        "test_evaluation": False, "client_count": config["client_count"], "client_count_limit": config["client_count_limit"],
        "class_count": class_count, "partition_count_by_alpha": dict(Counter(str(identity["alpha"])
                                                                            for identity, _ in partitions)),
        "completed_runs": summaries, "paired_analysis": _analyze(config, partitions, summaries, smoke),
    }
    output = root / "aggregation.json"
    write_json(output, result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/learning_pilot.yaml"))
    parser.add_argument("--dataset", choices=("femnist", "shakespeare"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--prepare-only", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    path = run(args.config, args.dataset, args.output_root.resolve(), smoke=args.smoke,
               prepare_only=args.prepare_only, resume=args.resume)
    print(json.dumps({"partitions" if args.prepare_only else "aggregation": str(path)}, indent=2))


if __name__ == "__main__":
    main()
