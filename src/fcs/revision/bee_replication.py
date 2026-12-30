"""Isolated eight-run development replication. --plan is strictly read-only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ..reproducibility import keyed_seed, sha256_file
from . import bee_pilot as bp
from . import queue_audit as qa
from . import run
from .bee_search import ABC_DOMAIN, BeeConfig, BeePolicy
from .environment import verify_traces
from .policies import create_policy
from .reference_timing import clone_with_globals, instrument_policy, validate_timings
from .tasks import Partition, dirichlet_partition

DEFAULT = Path("experimental-revision/configs/bee_replication.yaml")
DOMAINS = ("traces", "upload", "dropout_tiers", "dropout", "model", "shuffle", "probe", "policy", "reference")
COMPLETION_FILES = ("manifest.json", "resolved_config.yaml", "pairing.json", "rounds.jsonl",
                    "summary.json", "report.md", "client_summary.csv", "tier_summary.csv")


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {value}")))


def write(path, value):
    """Atomic own-artifact update; never used on historical files."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".writing-", delete=False) as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        temp = stream.name
    os.replace(temp, path)


def seed_record(master, partition):
    return {"seeds": {d: keyed_seed("revision-block", master, d, partition) for d in DOMAINS},
            "partition_seeds": {t: keyed_seed("revision-block", master, "partition", partition, t)
                                for t in ("cifar10", "femnist")}}


def grid(settings):
    blocks = settings["blocks"]
    if len(blocks) != 2 or [b["block"] for b in blocks] != [1, 2]:
        raise ValueError("exactly two ordered development blocks required")
    partitions = [b["partition"] for b in blocks]
    if len(set(partitions)) != 2 or 29001 in partitions:
        raise ValueError("duplicate or historical development partition")
    expected_order = [dict(cifar10=["ga", "greedy_abc"], femnist=["greedy_abc", "ga"]),
                      dict(cifar10=["greedy_abc", "ga"], femnist=["ga", "greedy_abc"])]
    result = []
    roots = [v for b in blocks for key in ("seeds", "partition_seeds") for v in b[key].values()]
    if len(roots) != len(set(roots)):
        raise ValueError("fresh seed domains collide")
    for block, order in zip(blocks, expected_order):
        if block["order"] != order or {k: block[k] for k in ("seeds", "partition_seeds")} != seed_record(settings["master_seed"], block["partition"]):
            raise ValueError("execution order or explicit seed assignments disagree with frozen recipe")
        for task in ("cifar10", "femnist"):
            for method in block["order"][task]:
                result.append(dict(task=task, block=block["block"], arm=method, method=method, pressure="moderate",
                    alpha=.1, partition=block["partition"],
                    run_id=f"{task}-moderate-a0.1-b{block['block']}-p{block['partition']}-{method}"))
    if len({r["run_id"] for r in result}) != 8:
        raise ValueError("eight distinct identities required")
    return result


def check_prior(settings):
    """Verify unchanged source and prototype parameters, never regenerate prior state."""
    root = Path(settings["historical_pilot"])
    manifest = read(root / "manifest.json")
    if read(root / "status.json") != {"new_runs_completed": 4, "reused_controls": 2, "state": "complete"}:
        raise ValueError("previous development pilot is not complete")
    prior = yaml.safe_load((root / "resolved_config.yaml").read_text())
    for task, value in settings["historical_partition_hashes"].items():
        if value != manifest["compatibility"]["controls"][task]["pairing"]["partition_sha256"]:
            raise ValueError("historical exclusion hash differs from saved pairing")
    if prior["audit"]["bee"] != asdict(BeeConfig()) or settings["bee"] != asdict(BeeConfig()):
        raise ValueError("ABC parameters differ from completed pilot")
    for name, expected in manifest["identity"]["behavior_files"].items():
        path = run.PACKAGE / name.split("/src/fcs/", 1)[1]
        if sha256_file(path) != expected:
            raise ValueError(f"historical behavior source changed: {path}")
    source = manifest["source"]
    for key, current in (("python", sys.version), ("torch", torch.__version__), ("numpy", np.__version__)):
        if source[key] != current:
            raise ValueError(f"historical software mismatch: {key}")
    hashes = {"manifest.json": sha256_file(root / "manifest.json"), "resolved_config.yaml": sha256_file(root / "resolved_config.yaml")}
    for task in ("cifar10", "femnist"):
        folder = root / f"{task}-moderate-a0.1-p29001-greedy_abc"
        if read(folder / "status.json")["state"] != "complete":
            raise ValueError("historical ABC run incomplete")
        count = 0
        with (folder / "rounds.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                search = record["search_module"]
                if search["configuration"] != settings["bee"] or search["abc_score_requests"] > 128 or search["completed_cycles"] > 6:
                    raise ValueError("saved ABC configuration/budgets disagree")
                if search["final_fitness"] < search["greedy_fitness"] - 1e-12:
                    raise ValueError("saved ABC incumbent violation")
                count += 1
        if count != 300:
            raise ValueError("historical ABC horizon incomplete")
        for name in ("manifest.json", "summary.json", "rounds.jsonl", "status.json"):
            hashes[f"{folder.name}/{name}"] = sha256_file(folder / name)
    return prior, {"verified": True, "artifact_hashes_at_preparation": hashes,
                   "source_unchanged": True, "abc_parameters_unchanged": True,
                   "historical_partition": 29001, "historical_results_pooled": False}


def reject_artifact_seed_collisions(settings):
    requested = {b["partition"] for b in settings["blocks"]}
    excluded = [Path(settings[k]).resolve() for k in ("output_root", "partition_root")]
    def collect(item):
        found = set()
        if isinstance(item, dict):
            for key, value in item.items():
                if key == "partition" and isinstance(value, int):
                    found.add(value)
                elif key == "partitions" and isinstance(value, list):
                    found.update(x for x in value if isinstance(x, int))
                elif isinstance(value, (dict, list)):
                    found.update(collect(value))
        elif isinstance(item, list):
            for value in item:
                found.update(collect(value))
        return found
    for root in (Path("experimental-revision/results"), Path("outputs")):
        for name in ("identity.json", "manifest.json", "plan.json"):
            for path in root.rglob(name):
                if any(p == path.resolve() or p in path.resolve().parents for p in excluded):
                    continue
                if requested & collect(read(path)):
                    raise ValueError(f"development partition already used in another artifact: {path}")


def partition_folder(settings, task, partition):
    return Path(settings["partition_root"]) / f"{task}-a0.1-p{partition}"


def data_id(study, task):
    folder = Path(study.tasks[task]["data"])
    manifest = read(folder / "manifest.json")
    run.check_expected_data(study, task, manifest["content_sha256"])
    file_hash = sha256_file(folder / "data.npz")
    if manifest["task"] != task or file_hash != manifest["file_sha256"]:
        raise ValueError("prepared data byte identity mismatch")
    return {"manifest_sha256": sha256_file(folder / "manifest.json"), "file_sha256": file_hash,
            "content_sha256": manifest["content_sha256"], "train_examples": manifest["sizes"]["train_y"]}


def partition_request(study, settings, task, block, data):
    return {"task": task, "block": block["block"], "partition": block["partition"],
            "seed": block["partition_seeds"][task], "clients": study.clients, "alpha": .1,
            "minimum": study.minimum_client_examples, "data": data,
            "exclude_partition_sha256": settings["historical_partition_hashes"][task],
            "generator_sha256": sha256_file(run.PACKAGE / "revision/tasks.py")}


def load_partition(folder, request):
    manifest = read(folder / "manifest.json")
    if manifest["request"] != request or sha256_file(folder / "indices.npz") != manifest["indices_file_sha256"]:
        raise ValueError("partition manifest/file identity mismatch")
    with np.load(folder / "indices.npz", allow_pickle=False) as saved:
        ids = tuple(sorted(saved.files))
        indices = {c: saved[c] for c in ids}
    if ids != tuple(f"client_{i:03d}" for i in range(request["clients"])):
        raise ValueError("partition client IDs mismatch")
    digest = hashlib.sha256()
    for c in ids:
        values = indices[c]
        if values.dtype != np.int64 or len(values) < request["minimum"] or np.any(values[:-1] > values[1:]):
            raise ValueError("partition index type/order/minimum mismatch")
        digest.update(c.encode() + values.astype("<i8").tobytes())
    if digest.hexdigest() != manifest["partition_sha256"]:
        raise ValueError("partition content hash mismatch")
    if digest.hexdigest() == request.get("exclude_partition_sha256"):
        raise ValueError("fresh partition equals historical partition 29001")
    if not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(request["data"]["train_examples"])):
        raise ValueError("partition does not cover exactly training indices")
    return Partition(ids, indices, manifest["moved_examples"], manifest["partition_sha256"])


def build_plan(config=DEFAULT):
    """Read metadata, hashes and existing indices only; never call a generator/model."""
    settings = yaml.safe_load(Path(config).read_text())
    specs = grid(settings)
    reject_artifact_seed_collisions(settings)
    base = run.load_study(Path(settings["base_config"]))
    if sha256_file(Path(settings["base_config"])) != settings["base_config_sha256"]:
        raise ValueError("base configuration changed")
    study = run.Study(**{**asdict(base), "study_id": "ga-abc-replication-eight-v1", "output_root": settings["output_root"],
        "tasks": {k: {**v, "alphas": [.1]} for k, v in base.tasks.items()}, "alphas": [.1],
        "methods": ["ga", "greedy_abc"], "partitions": [b["partition"] for b in settings["blocks"]], "pressures": ["moderate"]}).validate()
    if study.master_seed != settings["master_seed"]:
        raise ValueError("master seed differs from original domain convention")
    prior, compatibility = check_prior(settings)
    old = run.Study(**prior["study"])
    if study.settings() != old.settings() or study.tasks != old.tasks or settings["device"] != prior["audit"]["device"]:
        raise ValueError("shared learning/resource settings changed")
    data = {t: data_id(study, t) for t in study.tasks}
    partition_ids, missing = {}, []
    for block in settings["blocks"]:
        for task in study.tasks:
            folder = partition_folder(settings, task, block["partition"])
            request = partition_request(study, settings, task, block, data[task])
            if not folder.exists():
                missing.append(str(folder))
            else:
                partition = load_partition(folder, request)
                partition_ids[str(folder)] = {"manifest_sha256": sha256_file(folder / "manifest.json"),
                    "partition_sha256": partition.sha256, "indices_sha256": sha256_file(folder / "indices.npz")}
    for task in study.tasks:
        hashes = [partition_ids[str(partition_folder(settings, task, b["partition"]))]["partition_sha256"]
                  for b in settings["blocks"] if str(partition_folder(settings, task, b["partition"])) in partition_ids]
        if len(hashes) != len(set(hashes)):
            raise ValueError("two development blocks contain the same training partition")
    source = qa.source_identity()
    for name in ("bee_search.py", "bee_pilot.py", "reference_timing.py", "bee_replication.py"):
        path = run.PACKAGE / "revision" / name
        source["behavior_files_sha256"][str(path)] = sha256_file(path)
    identity = {"config_sha256": sha256_file(Path(config)), "protocol_sha256": sha256_file(Path(settings["protocol"])),
                "source_files": source["behavior_files_sha256"], "data": data,
                "traces": verify_traces(run.ENVIRONMENT.parent), "partitions": partition_ids,
                "study": asdict(study), "specs": specs, "prior": compatibility}
    return settings, study, {"source": source, "identity": identity, "identity_sha256": bp.digest(identity),
        "specs": specs, "compatibility": compatibility, "missing_partitions": missing,
        "no_test_evaluation": True, "test_split_constructed": False,
        "software": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "device": settings["device"]}}


def prepare_partitions(settings, study, manifest):
    """Manual-only action: unchanged generator, training labels only, no model/probes."""
    for block in settings["blocks"]:
        for task in study.tasks:
            folder = partition_folder(settings, task, block["partition"])
            request = partition_request(study, settings, task, block, manifest["identity"]["data"][task])
            if folder.exists():
                load_partition(folder, request)
                continue
            with np.load(Path(study.tasks[task]["data"]) / "data.npz", allow_pickle=False) as saved:
                labels = saved["train_y"]
            partition = dirichlet_partition(labels, clients=study.clients, alpha=.1,
                seed=request["seed"], minimum=study.minimum_client_examples)
            folder.parent.mkdir(parents=True, exist_ok=True)
            temp = Path(tempfile.mkdtemp(prefix=".partition-", dir=folder.parent))
            np.savez(temp / "indices.npz", **partition.indices)
            write(temp / "manifest.json", {"request": request, "indices_file_sha256": sha256_file(temp / "indices.npz"),
                "partition_sha256": partition.sha256, "moved_examples": partition.moved_examples})
            load_partition(temp, request)
            if folder.exists():
                raise FileExistsError("partition target appeared concurrently; preserving temporary evidence")
            os.rename(temp, folder)
            print(f"Prepared training-only partition {folder} {partition.sha256}")


def distributions(values):
    values = list(values)
    if not values:
        return {k: None for k in ("total", "mean", "median", "p90", "p95", "maximum")}
    if not np.all(np.isfinite(values)) or min(values) < 0:
        raise RuntimeError("nonfinite/negative duration")
    return {"total": float(np.sum(values)), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "p90": float(np.quantile(values, .9)), "p95": float(np.quantile(values, .95)), "maximum": float(max(values))}


def factory(name, population, seed, **kwargs):
    if name == "ga":
        policy = create_policy(name, population, seed, **kwargs)
    elif name == "greedy_abc":
        policy = bp.factory(name, population, seed, **kwargs)
    else:
        raise ValueError("replication permits only original GA and existing ABC")
    return instrument_policy(policy)


def prepared_block(study, spec, data, partition):
    """Run the original builder, replacing only regeneration with verified saved indices."""
    def supplied(labels, *, clients, alpha, seed, minimum):
        expected = seed_record(study.master_seed, spec["partition"])["partition_seeds"][spec["task"]]
        if clients != study.clients or alpha != .1 or seed != expected or minimum != study.minimum_client_examples:
            raise ValueError("runtime partition recipe changed")
        if len(labels) != sum(map(len, partition.indices.values())):
            raise ValueError("runtime training population changed")
        return partition
    builder = clone_with_globals(run.build_block, {"dirichlet_partition": supplied})
    return builder(study, spec, data.spec, data.labels)


class ReplicationObserver(qa.QueueObserver):
    def __init__(self, folder, settings, root, manifest):
        super().__init__(folder, settings)
        self.root, self.manifest = Path(root), manifest

    def start(self, study, spec, block, policy, initial_state=None):
        super().start(study, spec, block, policy, initial_state)
        self.policy = policy
        expected = self.manifest["identity"]["partitions"][str(partition_folder(self.settings, spec["task"], spec["partition"]))]
        if block.partition.sha256 != expected["partition_sha256"]:
            raise RuntimeError("runtime partition differs from manually prepared partition")
        pair = read(self.folder / "pairing.json")
        pair["environment_mapping_sha256"] = bp.digest(block.environment.mapping_record())
        write(self.folder / "pairing.json", pair)
        path = self.root / "pairing" / f"{spec['task']}-b{spec['block']}.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if read(path) != pair:
                raise RuntimeError("paired initialization/exogenous identities differ")
        else:
            write(path, pair)

    def export_clients(self):
        rows, tiers = super().export_clients()
        identity = {k: self.spec[k] for k in ("run_id", "task", "block", "arm", "method", "alpha", "partition", "pressure")}
        for table, filename in ((rows, "client_summary.csv"), (tiers, "tier_summary.csv")):
            for row in table:
                row.update(identity)
            qa.write_csv(self.folder / filename, table)
        return rows, tiers

    def round_end(self, **kwargs):
        diagnostic_started = time.perf_counter()
        policy, record, evidence = kwargs["policy"], kwargs["round_record"], kwargs["decision"].evidence
        timing = dict(policy._reference_timing)
        validate_timings(timing, self.settings["timing_tolerance_seconds"])
        is_abc = self.spec["arm"] == "greedy_abc"
        if is_abc and (evidence["abc_score_requests"] > 128 or evidence["completed_cycles"] > 6
                       or evidence["final_fitness"] < evidence["greedy_fitness"] - self.settings["epsilon"]):
            raise RuntimeError("ABC budget/incumbent invariant failed")
        accepted = {c for c in kwargs["trained"]}
        outcomes = kwargs["outcomes"]
        draws = {o.client_id: self.block.dropout.uniform(record["round"], o.client_id) for o in outcomes}
        if any((draws[o.client_id] < self.block.dropout.probability(o.client_id)) != o.dropout for o in outcomes):
            raise RuntimeError("keyed dropout flag mismatch")
        record.update({k: self.spec[k] for k in ("task", "block", "arm", "partition", "run_id")})
        independent = [c for c in kwargs["online"] if
            self.block.clients[c].upload_seconds <= self.block.deadline.upload_window_seconds + 1e-12 and
            self.block.deadline.scheduler_reserve_seconds + self.block.clients[c].compute_seconds + self.block.clients[c].upload_seconds
            <= self.block.deadline.service_deadline_seconds + 1e-12]
        record.update(
            partition_sha256=self.block.partition.sha256,
            online_count=len(kwargs["online"]), independently_feasible_count=len(independent),
            reports_received_count=sum(m.receipt_status == "valid_report_received" for m in kwargs["metadata"].client_results.values())
                if kwargs["metadata"] else 0,
            candidate_count=len(kwargs["candidates"]), invited_count=len(outcomes), accepted_count=len(accepted),
            accepted_credit=[int(c in accepted) for c in policy.ids], accepted_credit_client_order=list(policy.ids),
            keyed_dropout_uniform_after_feedback=draws,
            fallback_occurred=False, fallback_reason="original runner directly dispatches feasible group; no additional measured-time fallback",
            scheduler_reserve_exceeded=record["scheduler_host_seconds"] > self.block.deadline.scheduler_reserve_seconds,
            reference_timing=timing, search_module=dict(evidence),
            search_timing={"ga_search_seconds": policy._ga_search_seconds,
                           "greedy_initialization_seconds": evidence.get("greedy_seconds"),
                           "abc_search_seconds": evidence.get("abc_seconds")},
            ga_counters={k: evidence.get(k) for k in ("fitness_requests", "raw_feasible_requests", "usable_requests", "distinct_groups", "generations")}
                if not is_abc else None,
            greedy_starting_group=evidence.get("greedy_group"),
            greedy_starting_fitness=evidence.get("greedy_fitness", evidence.get("incumbent_fitness")),
            final_search_group=list(kwargs["decision"].final_group), final_search_fitness=evidence.get("final_fitness"),
            total_search_score_requests_including_helpers=evidence.get("total_score_requests") if is_abc else None,
            search_cache_misses_including_helpers=evidence.get("total_cache_misses") if is_abc else None,
            abc_counters={k: evidence[k] for k in ("abc_score_requests", "total_score_requests", "total_cache_misses",
                "completed_cycles", "completed_proposals", "attempted_proposals", "termination")} if is_abc else None,
            host_elapsed_seconds=time.perf_counter() - self.started)
        extension = time.perf_counter() - diagnostic_started
        record["observer_extension_seconds"] = extension
        self.overhead += extension
        super().round_end(**kwargs)
        q = self.rows[-1]["queue"]
        if (abs(q["raw_total"] - q["operational_total"] - q["withheld_total"]) > self.settings["epsilon"] * len(policy.ids)
                or abs(q["withheld_total"] - q["candidate_withheld"] - q["noncandidate_withheld"]) > self.settings["epsilon"] * len(policy.ids)):
            raise RuntimeError("raw/operational/withheld accounting mismatch")
        if len(self.rows) % 25 == 0:
            print(f"{self.spec['task']} | b{self.spec['block']} | {self.spec['arm']} | {len(self.rows)}/300 | "
                  f"{time.perf_counter()-self.started:.1f}s | invited/accepted={len(outcomes)}/{len(accepted)} | "
                  f"scheduler={record['scheduler_host_seconds']:.6f}s", flush=True)

    def finish(self, native):
        reporting_started = time.perf_counter()
        if native["test_rounds_averaged"] != 0 or native["final_test"] is not None:
            raise RuntimeError("test evaluation must remain disabled")
        super().finish(native)
        summary = bp.export_summary(read(self.folder / "summary.json"))
        summary["scheduler_timing_seconds"] = distributions(r["scheduler_host_seconds"] for r in self.rows)
        summary["reference_timing_seconds"] = {k: distributions(r["reference_timing"][k] for r in self.rows)
            for k in ("reference_construction_seconds", "reference_solver_seconds", "reference_other_seconds", "reference_total_seconds", "reference_seconds")}
        summary["search_timing_seconds"] = {k: distributions(r["search_timing"][k] for r in self.rows)
            if all(r["search_timing"][k] is not None for r in self.rows) else None
            for k in ("ga_search_seconds", "greedy_initialization_seconds", "abc_search_seconds")}
        summary["deadline_flag_rate"] = {"numerator": native["deadline_misses"], "denominator": native["invited"],
                                         "rate": qa.ratio(native["deadline_misses"], native["invited"])}
        summary["nonempty_round_overrun_rate"] = {"numerator": native["rounds_with_a_miss"], "denominator": native["nonempty_rounds"],
                                                  "rate": qa.ratio(native["rounds_with_a_miss"], native["nonempty_rounds"])}
        summary["exclusive_failures"] = {k: sum(o["status"] == k for r in self.rows for o in r["outcomes"])
            for k in ("dropout", "availability_failed", "late_return")}
        summary["overlapping_failure_flags"] = {k: sum(o[k] for r in self.rows for o in r["outcomes"])
            for k in ("dropout", "availability_failed", "deadline_miss", "late_return")}
        summary["fallback_count"] = sum(r["fallback_occurred"] for r in self.rows)
        summary["validation_auc"] = None
        summary["validation_auc_definition"] = "not defined in this production recipe; no new AUC constructed"
        summary["final_reporting_seconds"] = time.perf_counter() - reporting_started
        summary["final_reporting_scope"] = "final observer exports/statistics preparation; excludes final serialization and parent artifact sealing"
        summary["provenance"] = {"plan_identity_sha256": self.manifest["identity_sha256"], "kind": "fresh development block", "historical_results_pooled": False}
        write(self.folder / "summary.json", summary)
        (self.folder / "report.md").write_text(qa.report(summary))


def child(settings, study, manifest, spec, folder):
    observer = None
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        device = run.choose_device(settings["device"])
        observer = ReplicationObserver(folder, settings, study.output_root, manifest)
        data = qa.load_train_val(study, spec, device)
        block_settings = next(b for b in settings["blocks"] if b["block"] == spec["block"])
        request = partition_request(study, settings, spec["task"], block_settings, manifest["identity"]["data"][spec["task"]])
        partition = load_partition(partition_folder(settings, spec["task"], spec["partition"]), request)
        block = prepared_block(study, spec, data, partition)
        observer.check_limits()
        run.run_one(study, spec, data, block=block, observer=observer, evaluate_test=False, policy_factory=factory)
        write(Path(folder) / "status.json", {"state": "finalizing", "rounds_complete": study.rounds,
            "invariants_passed": True})
    except BaseException as error:
        if observer:
            observer.stream.close()
            timing = getattr(getattr(observer, "policy", None), "_reference_timing", None)
            if timing:
                write(Path(folder) / "reference_failure_or_last_timing.json", timing)
        write(Path(folder) / "status.json", {"state": "failed", "error": repr(error),
            "rounds_complete": len(observer.rows) if observer else 0})
        raise


def process_token(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(record):
    if record.get("host") != platform.node():
        return True  # foreign host cannot be declared stale safely
    return record.get("process_token") is not None and process_token(record["pid"]) == record["process_token"]


def attempt_status(folder):
    try:
        return read(folder / "status.json")
    except (OSError, ValueError):
        return {"state": "incomplete", "rounds_complete": None}


def states(root, manifest):
    result = {}
    for spec in manifest["specs"]:
        attempts = sorted((root / "runs" / spec["run_id"]).glob("attempt-[0-9][0-9][0-9]"))
        complete = [p for p in attempts if attempt_status(p)["state"] == "completed"]
        if len(complete) > 1:
            raise RuntimeError("duplicate completed attempts for one paired run")
        if complete:
            folder, state = complete[0], "completed"
        elif not attempts:
            result[spec["run_id"]] = {"state": "pending", "folder": None, "round": None}
            continue
        else:
            folder = attempts[-1]
            status = attempt_status(folder)
            process = read(folder / "process.json") if (folder / "process.json").exists() else None
            if process and alive(process):
                state = "running"
            else:
                state = "failed" if status["state"] == "failed" else "incomplete"
        result[spec["run_id"]] = {"state": state, "folder": str(folder), "round": attempt_status(folder).get("rounds_complete")}
    return result


def verified_summary(folder, manifest, spec):
    folder = Path(folder)
    status = read(folder / "status.json")
    if status["state"] != "completed" or status.get("rounds_complete") != 300 or status.get("invariants_passed") is not True:
        raise ValueError("completion record missing/invalid")
    if set(status.get("artifact_hashes", {})) != set(COMPLETION_FILES):
        raise ValueError("completion record lacks artifact hashes")
    for name, expected in status["artifact_hashes"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"completed artifact modified: {folder / name}")
    identity = read(folder / "manifest.json")
    if identity["plan_identity_sha256"] != manifest["identity_sha256"] or identity["run"] != spec or identity.get("no_test_evaluation") is not True:
        raise ValueError("completed run has incompatible identity")
    summary = read(folder / "summary.json")
    if (summary["run"] != spec or summary["test_evaluations"] != 0 or not summary["invariants_passed"]
            or not summary["complete"] or summary["rounds"] != 300
            or summary["native_summary"]["test_rounds_averaged"] != 0 or summary["native_summary"]["final_test"] is not None):
        raise ValueError("completed summary identity/invariants/test evaluation invalid")
    return summary


def paired_difference(ga, abc):
    """ABC minus GA; ratios/reductions have explicit units and nullable denominators."""
    a, b = ga["native_summary"], abc["native_summary"]
    scheduler_a, scheduler_b = ga["scheduler_timing_seconds"]["total"], abc["scheduler_timing_seconds"]["total"]
    host_a, host_b = ga.get("end_to_end_host_seconds"), abc.get("end_to_end_host_seconds")
    return {"accepted_update_difference": b["accepted"] - a["accepted"],
            "accepted_example_difference": b["accepted_examples"] - a["accepted_examples"],
            "accepted_update_retention_ratio": qa.ratio(b["accepted"], a["accepted"]),
            "accepted_example_retention_ratio": qa.ratio(b["accepted_examples"], a["accepted_examples"]),
            "scheduler_time_difference_seconds": scheduler_b - scheduler_a,
            "scheduler_time_reduction_fraction": qa.ratio(scheduler_a - scheduler_b, scheduler_a),
            "host_time_difference_seconds": None if host_a is None or host_b is None else host_b - host_a,
            "host_time_reduction_fraction": None if host_a is None or host_b is None else qa.ratio(host_a - host_b, host_a),
            "validation_accuracy_difference_percentage_points": 100 * (b["final_val"]["accuracy"] - a["final_val"]["accuracy"]),
            "jain_accepted_difference_index_units": None if a["jain_accepted"] is None or b["jain_accepted"] is None else b["jain_accepted"] - a["jain_accepted"],
            "jain_eligibility_difference_index_units": None if a["jain_eligibility_normalised"] is None or b["jain_eligibility_normalised"] is None else b["jain_eligibility_normalised"] - a["jain_eligibility_normalised"]}


def verify_rounds(folder, summary, tolerance=1e-9):
    with (Path(folder) / "rounds.jsonl").open() as stream:
        rows = [json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x))) for line in stream]
    if len(rows) != 300 or [r["round"] for r in rows] != list(range(1, 301)):
        raise RuntimeError("completed horizon/round sequence invalid")
    invited = accepted = examples = misses = 0
    last_queue = None
    per_client = {}
    for r in rows:
        validate_timings(r["reference_timing"], tolerance)
        if not isinstance(r["fallback_occurred"], bool) or "test" in r:
            raise RuntimeError("fallback type or test-data logging violation")
        if r["run_id"] != summary["run"]["run_id"]:
            raise RuntimeError("round identity mismatch")
        q = r["queue"]
        order = q["client_order"]
        if last_queue is not None and (last_queue[0] != order or not np.array_equal(last_queue[1], q["before"])):
            raise RuntimeError("queue state was reset or reordered between rounds")
        last_queue = (order, q["after"])
        credit = np.array([int(c in r["accepted"]) for c in order])
        if r["accepted_credit"] != credit.tolist() or r["accepted_credit_client_order"] != order:
            raise RuntimeError("accepted credit mismatch")
        if not np.allclose(q["after"], np.maximum(0, np.array(q["before"]) + q["arrivals"] - credit), rtol=0, atol=1e-12):
            raise RuntimeError("accepted-only queue identity failed")
        if abs(q["raw_total"] - q["operational_total"] - q["withheld_total"]) > 300e-12:
            raise RuntimeError("arrival identity failed")
        if (len(r["selected"]) != len(r["outcomes"])
                or set(r["selected"]) != {o["client_id"] for o in r["outcomes"]}
                or set(r["accepted"]) != {o["client_id"] for o in r["outcomes"] if o["accepted"]}
                or any(o["status"] not in ("success", "dropout", "availability_failed", "late_return") for o in r["outcomes"])):
            raise RuntimeError("outcome reconciliation failed")
        for c in order:
            tally = per_client.setdefault(c, {"invited": 0, "accepted": 0, "online": 0, "feasible": 0, "candidates": 0})
            for field, key in (("invited", "selected"), ("accepted", "accepted"), ("online", "online_ids"),
                               ("feasible", "independently_feasible_ids"), ("candidates", "candidate_ids")):
                tally[field] += c in r[key]
        if r["abc_counters"] is not None:
            a, search = r["abc_counters"], r["search_module"]
            if a["abc_score_requests"] > 128 or a["completed_cycles"] > 6 or search["final_fitness"] < search["greedy_fitness"] - 1e-12:
                raise RuntimeError("ABC budget/incumbent failed")
        invited += len(r["selected"])
        accepted += len(r["accepted"])
        examples += r["accepted_examples"]
        misses += r["deadline_misses"]
    native = summary["native_summary"]
    if (invited, accepted, examples, misses) != tuple(native[k] for k in ("invited", "accepted", "accepted_examples", "deadline_misses")):
        raise RuntimeError("round totals disagree with summary")
    with (Path(folder) / "client_summary.csv").open() as stream:
        clients = list(csv.DictReader(stream))
    with (Path(folder) / "tier_summary.csv").open() as stream:
        tiers = list(csv.DictReader(stream))
    for field, total in (("invited", invited), ("accepted", accepted), ("accepted_examples", examples)):
        if sum(int(c[field]) for c in clients) != total or sum(int(t[field]) for t in tiers) != total:
            raise RuntimeError("client/tier totals disagree")
    if any(c["run_id"] != native["run_id"] for c in clients):
        raise RuntimeError("client CSV identity mismatch")
    if set(per_client) != {c["client"] for c in clients} or any(
        int(c[field]) != per_client[c["client"]][field] for c in clients for field in per_client[c["client"]]):
        raise RuntimeError("per-client opportunity/invitation/accepted counts disagree with rounds")
    if any(native["accepted_counts"][c] != values["accepted"] or native["eligible_counts"][c] != values["feasible"]
           for c, values in per_client.items()):
        raise RuntimeError("native accepted/eligibility vectors disagree with round accounting")
    return rows


def verify_pair(a_folder, b_folder, a_rows, b_rows):
    if read(Path(a_folder) / "pairing.json") != read(Path(b_folder) / "pairing.json"):
        raise RuntimeError("paired run identities do not match")
    for a, b in zip(a_rows, b_rows):
        if a["online_ids"] != b["online_ids"] or a["independently_feasible_ids"] != b["independently_feasible_ids"]:
            raise RuntimeError("paired exogenous opportunity mismatch")
        for c in set(a["selected"]) & set(b["selected"]):
            if a["keyed_dropout_uniform_after_feedback"][c] != b["keyed_dropout_uniform_after_feedback"][c]:
                raise RuntimeError("common invitation has different keyed dropout draw")


def aggregate(root, manifest):
    status = states(root, manifest)
    summaries, rounds, rows = {}, {}, []
    for spec in manifest["specs"]:
        state = status[spec["run_id"]]
        row = {**spec, **state}
        if state["state"] == "completed":
            value = verified_summary(state["folder"], manifest, spec)
            rounds[spec["run_id"]] = verify_rounds(state["folder"], value)
            summaries[spec["run_id"]] = value
            native = value["native_summary"]
            row["metrics"] = {k: native[k] for k in ("jain_accepted", "jain_eligibility_normalised", "invited", "accepted",
                "accepted_examples", "clients_with_an_accepted_update", "acceptance_rate", "final_val", "reserve_exceeded_rounds")}
            row["scheduler_seconds"] = value["scheduler_timing_seconds"]
            row["reference_seconds"] = value["reference_timing_seconds"]
            row["host_seconds"] = value["end_to_end_host_seconds"]
        rows.append(row)
    pairs = []
    for block in (1, 2):
        for task in ("cifar10", "femnist"):
            specs = {s["arm"]: s for s in manifest["specs"] if s["block"] == block and s["task"] == task}
            ga, abc = (specs[k]["run_id"] for k in ("ga", "greedy_abc"))
            if ga in summaries and abc in summaries:
                verify_pair(status[ga]["folder"], status[abc]["folder"], rounds[ga], rounds[abc])
                pairs.append({"task": task, "block": block, "partition": specs["ga"]["partition"],
                              "difference_direction": "ABC minus GA", **paired_difference(summaries[ga], summaries[abc])})
    result = {"counts": {s: sum(v["state"] == s for v in status.values()) for s in (
        "completed", "failed", "incomplete", "running", "pending")}, "runs": rows, "paired_blocks": pairs,
        "interpretation": "Two descriptive fresh blocks per dataset. No p-values, confidence/equivalence/noninferiority/SOTA claims; no pooling across datasets or with partition 29001."}
    write(root / "comparison.json", result)
    text = ["# Eight-run development replication", "", result["interpretation"], "", "## Run observations", "",
            "| Task | Block | Arm | State | Accepted | Examples | Jain | Eligibility Jain | Validation % | Scheduler s | Host s |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "N/A" if value is None else f"{value:.6g}"
    for row in rows:
        m = row.get("metrics", {})
        values = [m.get("accepted"), m.get("accepted_examples"), m.get("jain_accepted"), m.get("jain_eligibility_normalised"),
                  100 * m["final_val"]["accuracy"] if m else None, row.get("scheduler_seconds", {}).get("total"), row.get("host_seconds")]
        text.append(f"| {row['task']} | {row['block']} | {row['arm']} | {row['state']} | " + " | ".join(fmt(v) for v in values) + " |")
    text += ["", "## Paired descriptive differences", "", "```json", json.dumps(pairs, indent=2), "```", "",
             "## Explanations not established", "", "GA/archive versus Greedy+ABC changes a search bundle. Same-state objective retention does not guarantee fairness or learning gains. Timing includes observational overhead; fixed simulated reserve is unchanged.",
             "", "## Missing evidence", "", "Missing/failed/incomplete runs remain visible. No new validation AUC is invented; GA helper score counts and Greedy-only time are unavailable. No historical results are pooled."]
    (root / "comparison.md").write_text("\n".join(text) + "\n")
    return result


def freeze_root(settings, study, manifest):
    if manifest["missing_partitions"]:
        raise FileNotFoundError("Manual --prepare-partitions required: " + ", ".join(manifest["missing_partitions"]))
    root = Path(study.output_root)
    root.mkdir(parents=True, exist_ok=False)
    write(root / "manifest.json", manifest)
    write(root / "plan.json", manifest["specs"])
    shutil.copyfile(settings["protocol"], root / "protocol.md")
    (root / "resolved_config.yaml").write_text(yaml.safe_dump({"settings": settings, "study": asdict(study)}))
    write(root / "budget.json", {"charged_seconds": 0.0, "limit_seconds": settings["wall_seconds_total"]})
    write(root / "status.json", {"state": "prepared", "completed": 0, "pending": 8,
        "running": 0, "failed": 0, "incomplete": 0, "training_started": False})
    return root


def validate_resume(root, manifest):
    frozen = read(root / "manifest.json")
    if frozen["identity_sha256"] != manifest["identity_sha256"]:
        raise RuntimeError("resume rejects incompatible source/config/data/partitions/historical identities")
    state = states(root, manifest)
    if any(s["state"] == "running" for s in state.values()):
        raise RuntimeError("an existing attempt is still running; preserving it")
    for spec in manifest["specs"]:
        s = state[spec["run_id"]]
        if s["state"] == "completed":
            verified_summary(s["folder"], manifest, spec)
    return state


def progress(root, manifest):
    state = states(root, manifest)
    result = {k: sum(v["state"] == k for v in state.values()) for k in ("completed", "running", "failed", "incomplete", "pending")}
    result["total"] = 8
    result["current"] = [{**next(s for s in manifest["specs"] if s["run_id"] == key), "round": value["round"]}
                         for key, value in state.items() if value["state"] == "running"]
    try:
        lock = read(root / "execution.lock") if (root / "execution.lock").exists() else None
    except (OSError, ValueError):
        lock = None  # exclusive lock may still be receiving its first bytes
    previous = attempt_status(root)
    result["elapsed_current_invocation_seconds"] = max(0, time.time() - lock["started_epoch"]) if lock and alive(lock) else previous.get("elapsed_current_invocation_seconds")
    by_cell = {}
    for spec in manifest["specs"]:
        s = state[spec["run_id"]]
        if s["state"] == "completed":
            duration = attempt_status(Path(s["folder"])).get("parent_execution_seconds")
            if duration is not None:
                by_cell.setdefault((spec["task"], spec["arm"]), []).append(duration)
    remaining = [s for s in manifest["specs"] if state[s["run_id"]]["state"] != "completed"]
    result["approximate_remaining_seconds"] = sum(np.mean(by_cell[(s["task"], s["arm"])]) for s in remaining) if remaining and all((s["task"], s["arm"]) in by_cell for s in remaining) else None
    result["eta_note"] = "approximate from completed task/arm durations only; small samples and current-run remainder make it uncertain" if result["approximate_remaining_seconds"] is not None else "not enough completed task/arm timings for an ETA"
    return result


def execute(settings, study, manifest, resume=False):
    root = Path(study.output_root)
    if resume:
        state = validate_resume(root, manifest)
    else:
        freeze_root(settings, study, manifest)
        state = states(root, manifest)
    lock = root / "execution.lock"
    if lock.exists():
        if alive(read(lock)):
            raise RuntimeError("active execution lock; no process was signaled")
        os.rename(lock, root / f"stale-lock-{time.time_ns()}.json")
    token = {"pid": os.getpid(), "host": platform.node(), "process_token": process_token(os.getpid()),
             "started_epoch": time.time(), "identity_sha256": manifest["identity_sha256"]}
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(token, stream)
    initial_budget = read(root / "budget.json")["charged_seconds"]
    started, active_process = time.perf_counter(), None
    try:
        for spec in manifest["specs"]:
            if state[spec["run_id"]]["state"] == "completed":
                continue
            used = initial_budget + time.perf_counter() - started
            allowance = min(settings["wall_seconds_per_run"], settings["wall_seconds_total"] - used)
            if allowance <= 0:
                raise RuntimeError("fixed cumulative whole-job runtime budget exhausted")
            # Persist a conservative debit before dispatch; an unclean parent exit cannot reset the budget.
            write(root / "budget.json", {"charged_seconds": used + allowance, "limit_seconds": settings["wall_seconds_total"],
                                         "reservation": spec["run_id"]})
            run_root = root / "runs" / spec["run_id"]
            run_root.mkdir(parents=True, exist_ok=True)
            number = 1 + len(list(run_root.glob("attempt-[0-9][0-9][0-9]")))
            folder = run_root / f"attempt-{number:03d}"
            folder.mkdir(exist_ok=False)
            write(folder / "manifest.json", {"run": spec, "plan_identity_sha256": manifest["identity_sha256"],
                "software": manifest["software"], "package_path": str(run.PACKAGE), "no_test_evaluation": True,
                "attempt": number, "restart_semantics": "fresh deterministic replay of this same run from round one; earlier attempts retained"})
            shutil.copyfile(root / "resolved_config.yaml", folder / "resolved_config.yaml")
            write(folder / "status.json", {"state": "starting", "rounds_complete": 0})
            active_process = mp.get_context("spawn").Process(target=child, args=(settings, study, manifest, spec, str(folder)))
            began = time.perf_counter()
            active_process.start()
            write(folder / "process.json", {"pid": active_process.pid, "host": platform.node(),
                "process_token": process_token(active_process.pid)})
            reason = None
            while active_process.is_alive():
                active_process.join(timeout=.2)
                if time.perf_counter() - began > allowance:
                    reason = "fixed per-run or cumulative whole-job wall limit"
                elif qa.current_rss_mib(active_process.pid) > settings["memory_mib_per_run"]:
                    reason = "RSS memory limit"
                if reason:
                    active_process.terminate()
                    active_process.join(timeout=5)
                    if active_process.is_alive():
                        active_process.kill()
                        active_process.join()
                    write(folder / "status.json", {**attempt_status(folder), "state": "incomplete", "reason": reason})
                    break
            elapsed = time.perf_counter() - began
            write(root / "budget.json", {"charged_seconds": initial_budget + time.perf_counter() - started,
                                         "limit_seconds": settings["wall_seconds_total"]})
            status = attempt_status(folder)
            if reason or active_process.exitcode != 0 or status["state"] != "finalizing":
                write(folder / "status.json", {**status, "parent_execution_seconds": elapsed})
                raise RuntimeError(reason or f"child exit {active_process.exitcode}; completion state {status['state']}")
            summary = read(folder / "summary.json")
            summary["end_to_end_host_seconds"] = elapsed
            summary["end_to_end_host_scope"] = "parent launch through child exit, including initialization, training, validation and child reporting; excludes parent final sealing"
            write(folder / "summary.json", summary)
            (folder / "report.md").write_text(qa.report(summary))
            write(folder / "status.json", {**status, "state": "completed", "parent_execution_seconds": elapsed,
                "artifact_hashes": {n: sha256_file(folder / n) for n in COMPLETION_FILES}})
            verified_summary(folder, manifest, spec)
            current = progress(root, manifest)
            write(root / "status.json", {"state": "running", **current})
            print(f"Completed {current['completed']}/8 | {spec['task']} b{spec['block']} {spec['arm']} | elapsed {time.perf_counter()-started:.1f}s", flush=True)
        result = aggregate(root, manifest)
        write(root / "budget.json", {"charged_seconds": initial_budget + time.perf_counter() - started,
                                     "limit_seconds": settings["wall_seconds_total"]})
        write(root / "status.json", {"state": "completed", **result["counts"], "elapsed_current_invocation_seconds": time.perf_counter() - started})
    except BaseException as error:
        if active_process and active_process.is_alive():
            active_process.terminate()
            active_process.join(timeout=5)
            if active_process.is_alive():
                active_process.kill()
                active_process.join()
        write(root / "budget.json", {"charged_seconds": initial_budget + time.perf_counter() - started,
                                     "limit_seconds": settings["wall_seconds_total"]})
        current = progress(root, manifest)
        write(root / "status.json", {"state": "stopped", **current, "error": repr(error),
                                     "elapsed_current_invocation_seconds": time.perf_counter() - started})
        raise
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "prepare-partitions", "run", "resume", "status", "aggregate"):
        action.add_argument("--" + flag, action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.status or args.aggregate:
        settings = yaml.safe_load(args.config.read_text())
        root = Path(settings["output_root"])
        if args.status and not (root / "manifest.json").exists():
            print(json.dumps({"completed": 0, "running": 0, "failed": 0, "incomplete": 0, "pending": 8,
                              "state": "not_started", "output_root": str(root)}, indent=2))
            return
        manifest = read(root / "manifest.json")
        print(json.dumps(progress(root, manifest) if args.status else aggregate(root, manifest), indent=2))
        return
    settings, study, manifest = build_plan(args.config)
    if args.plan:
        print(json.dumps({"eight_run_plan": manifest["specs"], "blocks": settings["blocks"],
            "unchanged_methods_verified": manifest["compatibility"]["verified"],
            "missing_manually_prepared_partitions": manifest["missing_partitions"],
            "identity_sha256": manifest["identity_sha256"], "output_root_created": False,
            "no_test_evaluation": True}, indent=2))
    elif args.prepare_partitions:
        prepare_partitions(settings, study, manifest)
    else:
        if manifest["missing_partitions"]:
            raise FileNotFoundError("Run manual --prepare-partitions before execution/resume")
        execute(settings, study, manifest, resume=args.resume)


if __name__ == "__main__":
    main()
