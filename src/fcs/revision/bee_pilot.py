"""Prepare/read a four-new-run Greedy/ABC pilot with immutable reused AUSR controls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import platform
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ..reproducibility import keyed_seed, sha256_file, write_json
from . import queue_audit as qa
from . import run
from .bee_search import ABC_DOMAIN, BeeConfig, BeePolicy
from .environment import tiered_dropout, verify_traces
from .tasks import dirichlet_partition

DEFAULT = Path("experimental-revision/configs/bee_pilot.yaml")
ARTIFACTS = ("manifest.json", "resolved_config.yaml", "pairing.json", "status.json", "summary.json",
             "report.md", "rounds.jsonl", "client_summary.csv", "tier_summary.csv")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def compatible_source(path, expected):
    """Allow ONLY the optional factory injection in run_one; all else byte-identical."""
    raw = Path(path).read_bytes()
    if Path(path).name == "run.py" and sha256_file(Path(path)) != expected:
        for before, after in (
            (b", policy_factory=None)", b")"),
            (b"policy = (policy_factory or create_policy)(", b"policy = create_policy(")):
            if raw.count(before) != 1:
                return False
            raw = raw.replace(before, after)
    return hashlib.sha256(raw).hexdigest() == expected


def check_controls(study, settings):
    root = Path(settings["controls"])
    resolved = yaml.safe_load((root / "resolved_config.yaml").read_text())
    old = run.Study(**resolved["study"])
    if study.settings() != old.settings() or study.tasks != old.tasks:
        raise ValueError("training/resource/seed settings do not match completed controls")
    if settings["device"] != resolved["audit"]["device"]:
        raise ValueError("device differs from controls")
    traces = verify_traces(run.ENVIRONMENT.parent)
    result = {"compatible": True, "controls": {}, "trace_hashes": traces,
              "basis": "byte hashes plus deterministic seed/data recipes; runtime pairing checked before dispatch",
              "artifact_hash_policy": "hashes computed at this preparation and locked for execution; no claim of historical output checksums",
              "source_exception": "only optional run_one policy_factory injection, normalized to recorded bytes",
              "unavailable": ["per-component reference/greedy/search times in reused controls",
                              "all native GA score calls including helper and cache-hit calls",
                              "contemporaneous paired host-load measurement"]}
    for task in study.tasks:
        folder = root / f"{task}-moderate-a0.1-p29001-ga"
        manifest, summary, pairing, status = (read(folder / f) for f in (
            "manifest.json", "summary.json", "pairing.json", "status.json"))
        if status != {"invariants_passed": True, "rounds_complete": 300, "state": "complete"}:
            raise ValueError(f"{task}: incomplete control")
        spec = manifest["run"]
        if spec != dict(task=task, pressure="moderate", alpha=.1, partition=29001, method="ga", run_id=folder.name):
            raise ValueError(f"{task}: wrong control run identity")
        if not summary["complete"] or not summary["invariants_passed"] or summary["rounds"] != 300:
            raise ValueError(f"{task}: invalid control summary")
        if summary["run"] != spec or summary["native_summary"]["run_id"] != spec["run_id"]:
            raise ValueError("control identity does not reconcile")
        if (not manifest["no_test_evaluation"] or manifest["test_split_constructed"]
                or summary["test_evaluations"] != 0):
            raise ValueError("control did not exclude test evaluation")
        for name, expected in manifest["source"]["behavior_files_sha256"].items():
            relative = name.split("/src/fcs/", 1)[1]
            if not compatible_source(run.PACKAGE / relative, expected):
                raise ValueError(f"control source incompatibility: {relative}")
        for name, current in (("python", sys.version), ("torch", torch.__version__), ("numpy", np.__version__)):
            if manifest["source"][name] != current:
                raise ValueError(f"control software mismatch: {name}")
        if manifest["device"] != settings["device"]:
            raise ValueError("control execution device mismatch")
        expected_seeds = {d: keyed_seed("revision-block", study.master_seed, d, 29001) for d in pairing["seeds"]}
        if pairing["seeds"] != expected_seeds or len(pairing["client_ids"]) != 300:
            raise ValueError("control seed domains/client count mismatch")
        source = Path(study.tasks[task]["data"])
        data = read(source / "manifest.json")
        recorded_data = manifest["data"][task]
        if (sha256_file(source / "manifest.json") != recorded_data["manifest_sha256"]
                or sha256_file(source / "data.npz") != recorded_data["recorded_file_sha256"]
                or data["content_sha256"] != recorded_data["recorded_content_sha256"]):
            raise ValueError("prepared data do not match control inputs")
        # Training labels only. No models, probes, validation or test arrays constructed.
        with np.load(source / "data.npz", allow_pickle=False) as stored:
            labels = stored["train_y"]
        partition = dirichlet_partition(labels, clients=study.clients, alpha=.1,
            seed=keyed_seed("revision-block", study.master_seed, "partition", 29001, task),
            minimum=study.minimum_client_examples)
        if partition.sha256 != pairing["partition_sha256"] or list(partition.client_ids) != pairing["client_ids"]:
            raise ValueError("control training partition mismatch")
        tiers = tiered_dropout(partition.client_ids, delta=.3,
            assignment_seed=expected_seeds["dropout_tiers"], outcome_seed=expected_seeds["dropout"])
        with (folder / "client_summary.csv").open() as stream:
            clients = list(csv.DictReader(stream))
        if ({c["client"] for c in clients} != set(partition.client_ids)
                or any(c["tier"] != tiers.tiers[c["client"]]
                       or float(c["dropout_probability"]) != tiers.probability(c["client"]) for c in clients)):
            raise ValueError("control dropout assignment mismatch")
        accepted = invited = number = 0
        with (folder / "rounds.jsonl").open() as stream:
            for number, line in enumerate(stream, 1):
                record = json.loads(line)
                if record["round"] != number:
                    raise ValueError("control round sequence mismatch")
                accepted += len(record["accepted"])
                invited += len(record["selected"])
        if number != 300 or accepted != summary["native_summary"]["accepted"] or invited != summary["native_summary"]["invited"]:
            raise ValueError("control round totals mismatch")
        result["controls"][task] = {"path": str(folder), "run": spec, "pairing": pairing,
            "artifact_hashes": {f: sha256_file(folder / f) for f in ARTIFACTS},
            "data": recorded_data, "device": manifest["device"], "source_head": manifest["source"]["head"],
            "source_code_sha256": manifest["source"]["production_code_sha256"],
            "native_source_verified": True, "rounds_verified": 300,
            "pairing_verified_by_recipe": ["model architecture/initialization", "availability/upload mappings",
                "keyed dropout outcomes", "training shuffles", "fresh probe indices", "capacity-reference roots"],
            "runtime_pairing_check": "exact pairing.json equality including actual initial model hash"}
    return result


def build_plan(config=DEFAULT):
    settings = yaml.safe_load(Path(config).read_text())
    base = run.load_study(Path(settings["base_config"]))
    study = run.Study(**{**asdict(base), "study_id": "greedy-abc-p29001-v1", "output_root": settings["output_root"],
        "tasks": {k: {**v, "alphas": [.1]} for k, v in base.tasks.items()},
        "methods": ["greedy", "greedy_abc"], "partitions": [29001], "alphas": [.1], "pressures": ["moderate"]}).validate()
    if settings["bee"] != asdict(BeeConfig()):
        raise ValueError("prototype ABC settings differ from the frozen configuration")
    if sha256_file(Path(settings["base_config"])) != settings["base_config_sha256"]:
        raise ValueError("base study configuration changed")
    compatibility = check_controls(study, settings)
    source = qa.source_identity()
    for name in ("bee_search.py", "bee_pilot.py"):
        path = Path(__file__).with_name(name)
        source["behavior_files_sha256"][str(path)] = sha256_file(path)
    identity = {"behavior_files": source["behavior_files_sha256"], "config_sha256": sha256_file(Path(config)),
                "protocol_sha256": sha256_file(Path(settings["protocol"])),
                "controls": compatibility["controls"], "study": asdict(study), "trace_hashes": compatibility["trace_hashes"]}
    return settings, study, {"source": source, "identity": identity, "identity_sha256": digest(identity),
        "compatibility": compatibility, "runs": run.plan(study), "abc_rng_domain": ABC_DOMAIN,
        "no_test_evaluation": True, "test_split_constructed": False,
        "software": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "machine": platform.platform()}}


def export_summary(summary):
    """Reporting-only normalization. Reused source files remain byte-for-byte intact."""
    result = dict(summary)
    has_queue = summary.get("queue_rounds", 0) > 0
    result["queue_fields_available"] = has_queue
    result["nonempty_queue_candidate_rounds"] = summary.get("nonempty_candidate_rounds") if has_queue else None
    result["nonempty_candidate_rounds"] = summary["rounds"] - summary["empty_candidate_rounds"]
    if not has_queue:
        for key in ("arrivals", "objective", "mean_queue_candidates_observation_weighted",
                    "shadow_available_rounds", "shadow_unknown_rounds", "shadow_different_rounds"):
            result[key] = None
    return result


def factory(name, population, seed, *, clients_per_round, request_rate, coverage_weight, reference_seed, options):
    if name not in ("greedy", "greedy_abc") or options:
        raise ValueError("this pilot permits only matched Greedy and fixed Greedy+ABC")
    return BeePolicy(population, seed, enabled=name == "greedy_abc", request_rate=request_rate,
                     coverage_weight=coverage_weight, reference_seed=reference_seed)


class SearchObserver(qa.QueueObserver):
    def __init__(self, *args, expected_pairing, **kwargs):
        super().__init__(*args, **kwargs)
        self.expected_pairing = expected_pairing

    def start(self, *args, **kwargs):
        super().start(*args, **kwargs)
        if read(self.folder / "pairing.json") != self.expected_pairing:
            raise RuntimeError("new run does not match the reused control pairing")

    def export_clients(self):
        rows, tiers = super().export_clients()
        identity = {k: self.spec[k] for k in ("run_id", "task", "method", "alpha", "partition", "pressure")}
        for records, name in ((rows, "client_summary.csv"), (tiers, "tier_summary.csv")):
            for row in records:
                row.update(identity)
            qa.write_csv(self.folder / name, records)
        return rows, tiers

    def round_end(self, **kwargs):
        record, evidence = kwargs["round_record"], kwargs["decision"].evidence
        record["search_module"] = evidence
        record["scheduler_reserve_exceeded"] = record["scheduler_host_seconds"] > self.block.deadline.scheduler_reserve_seconds
        record["dispatch_fallback"] = "none in original shared runner"
        super().round_end(**kwargs)
        if len(self.rows) % 25 == 0:
            print(f"{self.spec['task']} | {self.spec['method']} | {len(self.rows)}/300 | "
                  f"{time.perf_counter()-self.started:.1f}s | {len(record['selected'])}/{len(record['accepted'])} | "
                  f"scheduler={record['scheduler_host_seconds']:.6f}s | "
                  f"ABC requests={evidence['abc_score_requests']} | {evidence['termination']}", flush=True)

    def finish(self, native):
        super().finish(native)
        summary = export_summary(read(self.folder / "summary.json"))
        summary["provenance"] = {"kind": "new genuine development run", "source_manifest": "manifest.json"}
        summary["search_module"] = {k: sum(r["search_module"][k] for r in self.rows) for k in (
            "reference_seconds", "greedy_seconds", "abc_seconds", "abc_score_requests", "total_score_requests", "total_cache_misses")}
        summary["search_module"]["terminations"] = {k: sum(r["search_module"]["termination"] == k for r in self.rows)
            for k in sorted({r["search_module"]["termination"] for r in self.rows})}
        summary["search_module"].update(
            objective_improved_rounds=sum(r["search_module"]["improvement_over_greedy"] > 1e-12 for r in self.rows),
            changed_group_rounds=sum(r["search_module"]["initial_to_final_changed"] for r in self.rows),
            improvement_over_greedy=qa.describe(r["search_module"]["improvement_over_greedy"] for r in self.rows),
            completed_proposals={p: sum(r["search_module"]["completed_proposals"][p] for r in self.rows)
                                 for p in ("employed", "onlooker", "scout")})
        write_json(self.folder / "summary.json", summary)
        (self.folder / "report.md").write_text(qa.report(summary))


def prepare_root(config, settings, study, manifest):
    root = Path(study.output_root)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(settings["protocol"], root / "protocol.md")
    (root / "resolved_config.yaml").write_text(yaml.safe_dump({"study": asdict(study), "audit": settings}))
    write_json(root / "plan.json", {"new_runs": manifest["runs"], "reused_controls": manifest["compatibility"]["controls"]})
    write_json(root / "compatibility_report.json", manifest["compatibility"])
    write_json(root / "manifest.json", manifest)
    write_json(root / "status.json", {"state": "prepared", "new_runs_completed": 0, "training_started": False})
    return root


def run_child(study, spec, settings, folder, manifest):
    observer = None
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        device = run.choose_device(settings["device"])
        write_json(Path(folder) / "manifest.json", {**manifest, "run": spec, "device": str(device),
            "device_name": "cpu", "execution_source": qa.source_identity()})
        observer = SearchObserver(folder, settings, expected_pairing=manifest["compatibility"]["controls"][spec["task"]]["pairing"])
        data = qa.load_train_val(study, spec, device)
        observer.check_limits()
        run.run_one(study, spec, data, observer=observer, evaluate_test=False, policy_factory=factory)
    except BaseException as error:
        write_json(Path(folder) / "status.json", {"state": "failed", "error": repr(error),
            "rounds_complete": len(observer.rows) if observer else 0})
        if observer:
            observer.stream.close()
        raise


def comparison(root, manifest):
    rows = []
    for task, control in manifest["compatibility"]["controls"].items():
        for arm in ("ga", "greedy", "greedy_abc"):
            folder = Path(control["path"]) if arm == "ga" else root / f"{task}-moderate-a0.1-p29001-{arm}"
            value = export_summary(read(folder / "summary.json"))
            native = value["native_summary"]
            rows.append({"task": task, "arm": arm, "provenance": "reused control" if arm == "ga" else "new run",
                "source_path": str(folder), "jain_accepted": native["jain_accepted"],
                "jain_eligibility_normalised": native["jain_eligibility_normalised"],
                "accepted": native["accepted"], "invited": native["invited"],
                "accepted_examples": native["accepted_examples"],
                "contributors": native["clients_with_an_accepted_update"],
                "validation_accuracy_fraction": native["final_val"]["accuracy"], "validation_loss": native["final_val"]["loss"],
                "native_scheduler_seconds": value["native_scheduler_seconds"], "host_seconds": value["host_seconds"],
                "high_minus_low": value["high_minus_low"],
                "component_times": value.get("search_module"), "mean_active_queue_fraction":
                    None if value["mean_zero_fraction"] is None else 1 - value["mean_zero_fraction"]})
    write_json(root / "summary.json", {"observations": rows, "interpretation": "One development partition; no significance/equivalence/superiority claim"})
    (root / "report.md").write_text(
        "# Search-simplification development pilot\n\n## Observations\n\n```json\n" + json.dumps(rows, indent=2)
        + "\n```\n\n## Explanations not established\n\n"
        "A versus B changes GA and memory together. C versus B adds ABC. Same-state incumbent retention does not establish downstream gains. "
        "Controls were recorded earlier; runtime differences include host-load and instrumentation uncertainty.\n\n"
        "## Missing evidence\n\nNo replicated inference, unseen partition or test evaluation. Control component timings and complete native score counts are unavailable.\n")
    print("[SEARCH_PILOT] final A/B/C comparison " + json.dumps(rows), flush=True)


def execute(settings, study, manifest):
    root = Path(study.output_root)
    if not root.exists():
        raise FileNotFoundError("run prepare first and review its compatibility report")
    frozen = read(root / "manifest.json")
    if frozen["identity_sha256"] != manifest["identity_sha256"]:
        raise RuntimeError("prepared source/config/data/control identities changed; preserving preparation")
    if read(root / "status.json")["state"] != "prepared":
        raise RuntimeError("existing attempt protected; automatic resume/retry is unsupported")
    for spec in manifest["runs"]:
        if (root / spec["run_id"]).exists():
            raise FileExistsError("existing run protected")
    started = time.perf_counter()
    write_json(root / "status.json", {"state": "running", "new_runs_completed": 0, "training_started": True})
    for i, spec in enumerate(manifest["runs"]):
        folder = root / spec["run_id"]
        folder.mkdir()
        shutil.copyfile(root / "resolved_config.yaml", folder / "resolved_config.yaml")
        write_json(folder / "manifest.json", {**manifest, "run": spec})
        write_json(folder / "status.json", {"state": "starting", "rounds_complete": 0})
        process = mp.get_context("spawn").Process(target=run_child, args=(study, spec, settings, str(folder), manifest))
        process.start()
        began, reason = time.perf_counter(), None
        while process.is_alive():
            process.join(timeout=.2)
            if time.perf_counter() - began > settings["wall_seconds_per_run"]:
                reason = "per-run wall-time limit"
            elif time.perf_counter() - started > settings["wall_seconds_total"]:
                reason = "whole-job wall-time limit"
            elif qa.current_rss_mib(process.pid) > settings["memory_mib_per_run"]:
                reason = "memory limit"
            if reason:
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
                try:
                    status = read(folder / "status.json")
                except (ValueError, OSError):
                    status = {"rounds_complete": "unknown; inspect flushed rounds.jsonl"}
                write_json(folder / "status.json", {**status, "state": "stopped_limit", "reason": reason})
                break
        if reason or process.exitcode != 0:
            write_json(root / "status.json", {"state": "stopped", "new_runs_completed": i,
                "stopped_run": spec, "reason": reason or f"child exit {process.exitcode}"})
            raise SystemExit("Stopped; partial artifacts preserved; no automatic retry/resume")
        if read(folder / "status.json").get("state") != "complete":
            write_json(root / "status.json", {"state": "stopped", "new_runs_completed": i,
                "stopped_run": spec, "reason": "child did not publish completed artifacts"})
            raise SystemExit("Child completion unverified; partial artifacts preserved")
        write_json(root / "status.json", {"state": "running", "new_runs_completed": i + 1})
    try:
        comparison(root, manifest)
    except BaseException as error:
        write_json(root / "status.json", {"state": "stopped", "new_runs_completed": 4,
            "reason": "final reporting failed: " + repr(error)})
        raise
    write_json(root / "status.json", {"state": "complete", "new_runs_completed": 4, "reused_controls": 2})
    print(f"[SEARCH_PILOT] artifacts={root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "execute"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    settings, study, manifest = build_plan(args.config)
    if args.action == "plan":
        frozen = Path(study.output_root) / "manifest.json"
        print(json.dumps({"runs": manifest["runs"], "compatible": manifest["compatibility"]["compatible"],
                          "identity_sha256": manifest["identity_sha256"], "output_root": study.output_root,
                          "controls": {k: v["path"] for k, v in manifest["compatibility"]["controls"].items()},
                          "no_test_evaluation": True,
                          "prepared_identity_matches": (read(frozen)["identity_sha256"] == manifest["identity_sha256"])
                          if frozen.is_file() else None}, indent=2))
    elif args.action == "prepare":
        print(prepare_root(args.config, settings, study, manifest))
    else:
        try:
            execute(settings, study, manifest)
        except KeyboardInterrupt:
            # Only children launched by this process; never signal other jobs.
            for child in mp.active_children():
                child.terminate()
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join()
            root = Path(study.output_root)
            if root.is_dir():
                write_json(root / "status.json", {"state": "interrupted", "partial_artifacts_preserved": True})
            raise


if __name__ == "__main__":
    main()
