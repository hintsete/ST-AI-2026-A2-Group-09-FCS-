"""Frozen, sequential runner for the twelve-run exploratory ACO--GA pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

import fcs
from .data import load_prepared_femnist
from .environment import PublishedReplayEnvironment
from .federation import clone_state
from .gradient_coverage import model_state_sha256
from .model import create_model
from .reproducibility import seed_global, sha256_file, write_json
from .aco_ga import ACOGAConfig
from .partitioning import load_revision_partition
from .deadlines import DeadlineConfig, ProbeCalibration
from .femnist_evaluation import _phase3_config
from .dropout import ControlledTierDropout
from .training_runtime import _partition_dataset
from .evaluation_methods import _run_row
from .shakespeare_data import RevisionShakespeareData, load_shakespeare_partition
from .shakespeare_evaluation import _phase_config as _shakespeare_config
from .shakespeare_evaluation import _probe_calibration
from .shakespeare_runtime import _run_method, _text_workload
from .rounds import model_payload_bytes


ARMS = ("ORIGINAL_GA", "CONSTRUCTIVE_NO_PHEROMONE", "ACO_GA")
CONFIG_KEYS = {
    "schema_version", "study_id", "development_only", "datasets", "arms",
    "opportunities", "alpha", "controlled_dropout_mean", "maximum_execution_seconds",
    "maximum_peak_rss_mib", "output_root", "femnist_base_config",
    "shakespeare_base_config", "femnist_prepared_dir", "femnist_partition_dir",
    "shakespeare_prepared_dir", "shakespeare_partition_dir", "environment_path",
    "femnist_probe_calibration",
    "population_size", "elites", "generations", "fitness_request_cap",
    "scheduler_reserve_seconds", "offspring_schedule", "pheromone", "seed_blocks",
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict) or set(value) != CONFIG_KEYS:
        raise ValueError("ACO--GA pilot configuration fields differ from frozen schema")
    if (value["schema_version"], value["development_only"], tuple(value["datasets"]),
        tuple(value["arms"]), value["opportunities"], value["alpha"],
        value["controlled_dropout_mean"]) != (1, True, ("femnist", "shakespeare"), ARMS, 48, .5, .3):
        raise ValueError("pilot design changed")
    if (value["population_size"], value["elites"], value["generations"],
        value["fitness_request_cap"], value["scheduler_reserve_seconds"]) != (24, 2, 20, 1500, .740):
        raise ValueError("search or scheduler cap changed")
    if value["offspring_schedule"] != {"ga": 11, "constructive": 11}:
        raise ValueError("offspring schedule changed")
    if len(value["seed_blocks"]) != 2 or value["maximum_execution_seconds"] != 900 or value["maximum_peak_rss_mib"] != 4096:
        raise ValueError("pilot blocks or resource limits changed")
    roots = [seed for block in value["seed_blocks"] for key, seed in block.items() if key != "replicate"]
    if len(roots) != len(set(roots)):
        raise ValueError("seed roots repeat")
    repository = path.resolve().parents[1]
    for key in ("output_root", "femnist_base_config", "shakespeare_base_config",
                "femnist_prepared_dir", "femnist_partition_dir", "shakespeare_prepared_dir",
                "shakespeare_partition_dir", "environment_path"):
        candidate = Path(value[key])
        value[key] = str(candidate if candidate.is_absolute() else repository / candidate)
    for key in ("femnist_base_config", "shakespeare_base_config", "femnist_prepared_dir",
                "femnist_partition_dir", "shakespeare_prepared_dir",
                "shakespeare_partition_dir", "environment_path"):
        if not Path(value[key]).exists():
            raise ValueError(f"immutable input path missing: {key}")
    return value


def build_plan(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"run_id": f"{dataset}-rep{block['replicate']:02d}-{arm.lower()}",
             "dataset": dataset, "replicate": int(block["replicate"]), "arm": arm,
             "rounds": 48, "seeds": dict(block)}
            for dataset in config["datasets"] for block in config["seed_blocks"] for arm in ARMS]


def arm_config(arm: str) -> ACOGAConfig:
    return ACOGAConfig(constructive_enabled=arm != "ORIGINAL_GA",
                       pheromone_enabled=arm == "ACO_GA")


def _base(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def _femnist(config: Mapping[str, Any], spec: Mapping[str, Any], output: Path) -> dict[str, Any]:
    base = _base(config["femnist_base_config"])
    base.update({"prepared_dir": config["femnist_prepared_dir"],
                 "environment_path": config["environment_path"]})
    row_spec = {"alpha": .5, "dropout_mean": .3, "rounds": 48,
                "partition_dir": config["femnist_partition_dir"], "seeds": spec["seeds"]}
    cfg = _phase3_config(base, row_spec)
    prepared = load_prepared_femnist(Path(cfg.prepared_dir))
    partition = load_revision_partition(Path(cfg.partition_dir), prepared)
    population = tuple(sorted(partition.client_ids))
    train = {client: _partition_dataset(prepared, partition, client) for client in population}
    validation = {writer: prepared.dataset(writer, "validation") for writer in prepared.writer_ids}
    environment = PublishedReplayEnvironment(Path(cfg.environment_path), population, mapping_seed=cfg.environment_mapping_seed)
    dropout = ControlledTierDropout.create(population, delta=.3, assignment_seed=cfg.dropout_assignment_seed,
                                            outcome_seed=cfg.dropout_outcome_seed)
    seed_global(cfg.model_seed); model = create_model().cpu(); initial = clone_state(model.state_dict())
    payload = model_payload_bytes(initial)
    deadline = DeadlineConfig(cfg.opportunity_period_seconds, cfg.provisional_service_deadline_seconds,
        cfg.upload_window_seconds, cfg.provisional_scheduler_reserve_seconds, cfg.client_count_limit, cfg.report_header_bytes)
    calibration = ProbeCalibration(**config["femnist_probe_calibration"])
    write_json(output / "run.json", {**spec, "configuration_sha256": digest(config),
        "imported_package_path": str(Path(fcs.__file__).resolve()), "source_file": str(Path(__file__).resolve()),
        "prepared_manifest_sha256": prepared.manifest_sha256, "partition_manifest_sha256": partition.manifest_sha256,
        "initial_model_sha256": model_state_sha256(model), "environment_mapping": environment.mapping_record(),
        "dropout_tiers": dropout.mapping_record(), "test_evaluation": "disabled; test not constructed"})
    summary = _run_row(method="row_d", config=cfg, output=output, prepared=prepared, partition=partition,
        population=population, train_data=train, validation_data=validation, environment=environment,
        dropout=dropout, initial_state=initial, deadline=deadline, payload=payload,
        calibration=calibration, report_payload=calibration.tensor_payload_bytes,
        aco_config=arm_config(spec["arm"]))
    return summary


def _shakespeare(config: Mapping[str, Any], spec: Mapping[str, Any], output: Path) -> dict[str, Any]:
    base = _base(config["shakespeare_base_config"])
    base.update({"prepared_dir": config["shakespeare_prepared_dir"],
                 "partition_alpha05_dir": config["shakespeare_partition_dir"],
                 "environment_path": config["environment_path"],
                 "output_root": config["output_root"],
                 "controlled_dropout_delta": .3,
                 "maximum_total_experimental_seconds": config["maximum_execution_seconds"],
                 "maximum_peak_rss_mib": config["maximum_peak_rss_mib"]})
    cfg = _shakespeare_config(base, rounds=48, seeds=spec["seeds"],
        full_batch_seconds=float(base["full_update_reference_batch_seconds"]),
        forward_seconds=float(base["forward_report_reference_batch_seconds"]), method_order=["row_d"])
    object.__setattr__(cfg, "controlled_dropout_delta", .3)
    data = RevisionShakespeareData(Path(config["shakespeare_prepared_dir"]))
    partition = load_shakespeare_partition(Path(config["shakespeare_partition_dir"]), data)
    with _text_workload(data.class_count):
        summary = _run_method(method="row_d", config=cfg, raw=base, root=output.parent,
            data=data, partition=partition, calibration=_probe_calibration(base),
            report_payload=int(base["probe_payload_bytes"]), output_override=output,
            aco_config=arm_config(spec["arm"]))
    run = json.loads((output / "run.json").read_text()); run.update({**spec,
        "configuration_sha256": digest(config), "imported_package_path": str(Path(fcs.__file__).resolve()),
        "test_evaluation": "disabled; test not constructed"}); write_json(output / "run.json", run)
    return summary


def execute(config_path: Path, *, resume: bool = False) -> Path:
    config = load_config(config_path); plan = build_plan(config); root = Path(config["output_root"])
    identity = {"config_sha256": sha256_file(config_path), "plan_sha256": digest(plan),
                "source_sha256": {name: sha256_file(Path(__file__).parent / name) for name in
                    ("aco_ga.py", "aco_pilot.py", "direct_scheduler.py", "direct_ga.py")}}
    if root.exists() and not resume: raise RuntimeError("pilot root exists; preserve it and use --resume")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["identity"] != identity:
        raise RuntimeError("existing pilot root has incompatible identity")
    if not manifest.exists():
        imported = []
        for completion_path in sorted((root / "runs").glob("*/completion.json")):
            document = json.loads(completion_path.read_text())
            run_dir = completion_path.parent
            hashes = document.get("hashes", {})
            if document.get("status") != "completed" or not hashes or not all(
                    (run_dir / name).is_file() and sha256_file(run_dir / name) == value
                    for name, value in hashes.items()):
                raise RuntimeError(f"preexisting imported completion is invalid: {run_dir}")
            imported.append({"run_id": run_dir.name, "completion_sha256": sha256_file(completion_path),
                             "provenance": "copied byte-for-byte from preserved pre-adapter-failure root"})
        write_json(manifest, {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config, "imported_package_path": str(Path(fcs.__file__).resolve()),
            "protocol_sha256": sha256_file(Path(__file__).resolve().parents[2] / "docs/paper_evidence/OPTIONAL_ACO_PILOT.md"),
            "test_evaluation": "disabled for every run", "preexisting_verified_runs": imported}); write_json(root / "plan.json", {"runs": plan})
    torch.set_num_threads(2); torch.set_num_interop_threads(1); started = time.perf_counter()
    completed = []
    for spec in plan:
        output = root / "runs" / spec["run_id"]
        if (output / "completion.json").exists(): completed.append(spec["run_id"]); continue
        if output.exists():
            if not resume: raise RuntimeError(f"incomplete run preserved: {output}")
            archive = root / "incomplete-attempts" / f"{spec['run_id']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            archive.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(output), str(archive))
        if time.perf_counter()-started > config["maximum_execution_seconds"]: raise TimeoutError("pilot exceeded 900 seconds")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024 > config["maximum_peak_rss_mib"]: raise MemoryError("pilot exceeded 4096 MiB")
        output.mkdir(parents=True); write_json(output/"status.json", {"status":"running", "spec":spec})
        summary = _femnist(config, spec, output) if spec["dataset"] == "femnist" else _shakespeare(config, spec, output)
        summary.update({"arm": spec["arm"], "dataset": spec["dataset"], "replicate": spec["replicate"]})
        write_json(output/"summary.json", summary)
        hashes = {name: sha256_file(output/name) for name in ("run.json", "metrics.jsonl", "summary.json", "accounting.json")}
        write_json(output/"completion.json", {"status":"completed", "hashes":hashes}); completed.append(spec["run_id"])
    write_json(root/"aggregation.json", {"expected":12, "completed":len(completed), "run_ids":completed,
        "interpretation":"descriptive two-block post-study pilot; no significance claim"})
    return root


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True); group.add_argument("--plan", action="store_true"); group.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true"); args = parser.parse_args(); config = load_config(args.config.resolve())
    if args.plan: print(json.dumps({"configuration_sha256": sha256_file(args.config.resolve()), "runs": build_plan(config)}, indent=2)); return
    print(execute(args.config.resolve(), resume=args.resume))


if __name__ == "__main__": main()
