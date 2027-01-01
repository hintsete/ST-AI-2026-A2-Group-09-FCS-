"""Manual eight-run cached-ABC replication; no execution or data preparation in --plan."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from ..reproducibility import keyed_seed, sha256_file
from . import bee_replication as rep, bee_pilot as bp, coverage_pilot as pilot, run, queue_audit as qa
from . import cache_reporting as reporting
from .coverage_information import POLICY_DOMAIN
from .reference_timing import clone_with_globals

DEFAULT = Path("experimental-revision/configs/cached_replication.yaml")
ARMS = ("abc_cached", "random", "fedcsga", "rbcsf")
ORDER = (("cifar10", "abc_cached"), ("femnist", "rbcsf"), ("cifar10", "random"),
         ("femnist", "fedcsga"), ("cifar10", "fedcsga"), ("femnist", "random"),
         ("cifar10", "rbcsf"), ("femnist", "abc_cached"))


def grid(settings):
    b, = settings["blocks"]
    if b["block"] != 1 or b["partition"] != 29005:
        raise ValueError("exactly the frozen fresh block 29005 is required")
    if {k: b[k] for k in ("seeds", "partition_seeds")} != rep.seed_record(settings["master_seed"], 29005):
        raise ValueError("frozen explicit seed domains changed")
    if settings["execution_order"] != [list(x) for x in ORDER]:
        raise ValueError("frozen task-dispersed execution order changed")
    roots = [v for k in ("seeds", "partition_seeds") for v in b[k].values()]
    if len(set(roots)) != len(roots):
        raise ValueError("seed-domain collision")
    for old in (29001, 29002, 29003, 29004):
        prior = rep.seed_record(settings["master_seed"], old)
        if set(roots) & {v for k in ("seeds", "partition_seeds") for v in prior[k].values()}:
            raise ValueError("historical development seed reused")
    return [dict(task=t, block=1, arm=a, method=a, pressure="moderate", alpha=.1, partition=29005,
        policy_domain=POLICY_DOMAIN,
        policy_seed=keyed_seed(POLICY_DOMAIN, keyed_seed(b["seeds"]["policy"], "policy"), a),
        run_id=f"{t}-moderate-a0.1-b1-p29005-{a}") for t, a in ORDER]


def collision_check(settings, config):
    """Local metadata/config/protocol scope only; never open genuine sample arrays."""
    rep.reject_artifact_seed_collisions(settings)
    b, = settings["blocks"]
    seeds = {v for k in ("seeds", "partition_seeds") for v in b[k].values()}
    excluded = [Path(settings[k]).resolve() for k in ("output_root", "partition_root")]
    own = {Path(config).resolve(), Path(settings["protocol"]).resolve()}
    paths = set()
    for root in (Path("outputs"), Path("experimental-revision/results"), Path("experimental-revision/data")):
        for name in ("manifest.json", "identity.json", "plan.json"):
            paths.update(root.rglob(name))
    paths.update(Path("experimental-revision/configs").rglob("*.yaml"))
    paths.update(Path("docs").rglob("*PROTOCOL*.md"))
    checked = 0
    import re
    for p in sorted(paths):
        resolved = p.resolve()
        if resolved in own or any(x == resolved or x in resolved.parents for x in excluded):
            continue
        text = p.read_text()
        numbers = {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])", text)}
        if seeds & numbers or re.search(r"\b(?:p)?29005\b", text):
            raise ValueError(f"reserved partition/seed appears in other local evidence: {p}")
        checked += 1
    return {"checked_files": checked, "scope": "local outputs/results/prepared-data manifest/identity/plan JSON, experiment YAML configs, docs/*PROTOCOL*.md; own preparation and own output/partition roots excluded; remote/unavailable files not checked"}


def compatibility(settings):
    root = Path(settings["completed_pilot"])
    manifest = rep.read(root / "manifest.json")
    if manifest["identity_sha256"] != bp.digest(manifest["identity"]):
        raise ValueError("historical identity digest invalid")
    if (root / "execution.lock").exists():
        raise RuntimeError("historical writer/uncertain lock present; stop")
    resolved = yaml.safe_load((root / "resolved_config.yaml").read_text())
    original = Path(settings["completed_pilot_config"])
    if sha256_file(original) != manifest["identity"]["config_sha256"] or yaml.safe_load(original.read_text()) != resolved["settings"]:
        raise ValueError("executed pilot configuration mismatch")
    for name, expected in manifest["identity"]["source_files"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"executed source differs; no silent substitution: {name}")
    if settings["bee"] != resolved["settings"]["bee"]:
        raise ValueError("ABC settings changed")
    state = rep.states(root, manifest)
    if len(state) != 12 or any(v["state"] != "completed" for v in state.values()):
        raise ValueError("executed pilot not twelve verified completions")
    seals = {}
    for s in manifest["specs"]:
        folder = Path(state[s["run_id"]]["folder"])
        rep.verified_summary(folder, manifest, s)
        seals[s["run_id"]] = sha256_file(folder / "status.json")
        if s["arm"] == "abc_cached":
            for r in map(json.loads, (folder / "rounds.jsonl").read_text().splitlines()):
                search = r["search_module"]
                if search["configuration"] != settings["bee"] or search["abc_score_requests"] > 128 or search["completed_cycles"] > 6 or search["final_fitness"] < search["greedy_fitness"] - 1e-12:
                    raise ValueError("executed cached ABC parameters/bounds/incumbent mismatch")
    audit_root = Path(settings["completed_audit"])
    seal = rep.read(audit_root / "audit_manifest.json")
    if seal["input_manifest_sha256"] != sha256_file(root / "manifest.json") or not seal["historical_files_unchanged"]:
        raise ValueError("audit not associated with completed pilot")
    for name, expected in seal["output_hashes"].items():
        if sha256_file(audit_root / name) != expected:
            raise ValueError("completed audit output modified")
    return resolved, {"executed_manifest_sha256": sha256_file(root / "manifest.json"),
        "executed_identity_sha256": manifest["identity_sha256"], "executed_source_files": manifest["identity"]["source_files"],
        "verified_completion_seals": seals, "audit_manifest_sha256": sha256_file(audit_root / "audit_manifest.json"),
        "behavior_files_unchanged": True, "behavior_commit_caution": "executed source includes then-untracked files; recorded HEAD alone is not its complete source identity"}


def build_plan(config=DEFAULT):
    config = Path(config)
    settings = yaml.safe_load(config.read_text())
    specs = grid(settings)
    collision = collision_check(settings, config)
    old, compatible = compatibility(settings)
    if sha256_file(Path(settings["base_config"])) != settings["base_config_sha256"]:
        raise ValueError("base configuration changed")
    prior = run.Study(**old["study"])
    study = replace(prior, study_id="cached-abc-four-arm-p29005-v1", output_root=settings["output_root"],
                    methods=list(ARMS), partitions=[29005]).validate()
    base = run.load_study(Path(settings["base_config"]))
    if study.settings() != base.settings() or study.master_seed != settings["master_seed"] or study.rounds != 300:
        raise ValueError("shared recipe/resource settings changed")
    if settings["device"] != "cpu" or study.method_options != prior.method_options:
        raise ValueError("device or baseline settings changed")
    data = {t: rep.data_id(study, t) for t in study.tasks}
    partitions, missing = {}, []
    for t in study.tasks:
        b = settings["blocks"][0]
        folder = rep.partition_folder(settings, t, b["partition"])
        request = rep.partition_request(study, settings, t, b, data[t])
        if folder.exists():
            p = rep.load_partition(folder, request)
            if p.sha256 in settings["excluded_partition_hashes"][t]:
                raise ValueError("partition matches historical development block; retain and stop, no redraw")
            partitions[str(folder)] = {"manifest_sha256": sha256_file(folder / "manifest.json"),
                "partition_sha256": p.sha256, "indices_sha256": sha256_file(folder / "indices.npz")}
        else:
            missing.append(str(folder))
    source = qa.source_identity()
    software = rep.read(Path(settings["completed_pilot"]) / "manifest.json")["software"]
    current_software = {"python": pilot.sys.version, "torch": rep.torch.__version__, "numpy": rep.np.__version__, "device": "cpu"}
    if software != current_software:
        raise ValueError("software differs from the executed cached pilot")
    files = dict(compatible["executed_source_files"])
    for name in ("cache_reporting.py", "cache_audit.py", "cached_replication.py"):
        p = run.PACKAGE / "revision" / name
        files[str(p)] = sha256_file(p)
    identity = {"config_sha256": sha256_file(config), "protocol_sha256": sha256_file(Path(settings["protocol"])),
        "source_files": files, "data": data, "partitions": partitions, "traces": run.verify_traces(run.ENVIRONMENT.parent),
        "study": asdict(study), "specs": specs, "compatibility": compatible}
    return settings, study, {"specs": specs, "identity": identity, "identity_sha256": bp.digest(identity),
        "source": source, "compatibility": compatible, "seed_collision_check": collision,
        "baseline": rep.read(Path(settings["completed_pilot"]) / "manifest.json")["baseline"],
        "missing_partitions": missing, "no_test_evaluation": True, "test_split_constructed": False,
        "software": current_software}


def prepare_partitions(settings, study, manifest):
    rep.prepare_partitions(settings, study, manifest)
    for t in study.tasks:
        p = rep.read(rep.partition_folder(settings, t, 29005) / "manifest.json")
        if p["partition_sha256"] in settings["excluded_partition_hashes"][t]:
            raise RuntimeError("partition duplicates old block; preserved, stop without redraw")


class Observer(pilot.Observer):
    """Post-feedback reporting additions only; inherited policy and pipeline untouched."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aggregation_versions, self.version = {}, 0

    def round_end(self, **kwargs):
        started = time.perf_counter()
        r, p = kwargs["round_record"], kwargs["policy"]
        self.aggregation_versions[r["round"]] = self.version
        accepted = tuple(kwargs["trained"])
        r["cache_reporting"] = reporting.round_details(r["round"], getattr(p, "cache_before", {}),
            tuple(sorted(kwargs["candidates"])), kwargs["decision"].final_group, accepted,
            self.aggregation_versions, self.spec["arm"] == "abc_cached")
        group = tuple(kwargs["decision"].final_group)
        candidates = kwargs["candidates"]
        reservations = {c: pilot.ResourceReservation(c, True, v.compute_seconds, v.upload_seconds)
                        for c, v in candidates.items()}
        addable = [c for c in sorted(candidates) if c not in group and pilot.evaluate_deadline_group(
            tuple(sorted((*group, c))), reservations, self.block.deadline,
            metadata_seconds=kwargs["metadata_seconds"]).feasible]
        r["static_underfilling"] = {"group_size": len(group),
            "unfilled_count_slots": self.study.clients_per_round - len(group),
            "single_addition_feasible_ids": addable,
            "positive_prior_queue_service_ids": [c for c in addable if self.snapshot["queue"][p.position[c]] * self.snapshot["acceptance"][p.position[c]] > 1e-12]
                if self.spec["arm"] == "abc_cached" else None,
            "definition": "post-feedback diagnostic using frozen decision resources and prior queue/estimates; not a refill or exact counterfactual fitness"}
        self.version += bool(accepted)
        elapsed = time.perf_counter() - started
        r["cache_reporting_diagnostic_seconds"] = elapsed
        self.overhead += elapsed
        super().round_end(**kwargs)

    def finish(self, native):
        super().finish(native)
        started = time.perf_counter()
        path = self.folder / "summary.json"
        summary = rep.read(path)
        corrected = reporting.corrected_summary(self.rows, native["accepted_counts"], self.spec["arm"] == "abc_cached")
        summary["cache_summary"].update(corrected.pop("cache_summary"))
        summary.update(corrected)
        if self.spec["arm"] != "abc_cached":
            summary["search_activity"] = None
        summary["reporting_finalization_seconds"] = time.perf_counter() - started
        summary["diagnostic_seconds"] += summary["reporting_finalization_seconds"]
        rep.write(path, summary)
        (self.folder / "report.md").write_text(qa.report(summary))
        print("[CACHE_REPORT] " + json.dumps({"run": self.spec["run_id"], **summary["cache_summary"]}, sort_keys=True), flush=True)


def child(settings, study, manifest, spec, folder):
    return clone_with_globals(pilot.child, {"Observer": Observer})(settings, study, manifest, spec, folder)


def verify_rounds(folder, summary):
    rows = pilot.verify_rounds(folder, summary)
    pair = rep.read(Path(folder) / "pairing.json")
    corrected = reporting.corrected_summary(rows, summary["native_summary"]["accepted_counts"], summary["run"]["arm"] == "abc_cached")
    for k, v in corrected["cache_summary"].items():
        if summary["cache_summary"].get(k) != v:
            raise RuntimeError(f"corrected cache summary/log mismatch: {k}")
    if summary["eligibility_context"] != corrected["eligibility_context"]:
        raise RuntimeError("eligibility cohort mismatch")
    for r in rows:
        cached = summary["run"]["arm"] == "abc_cached"
        if not cached and r["cache_reporting"] is not None:
            raise RuntimeError("baseline cache reporting must be null")
        costs = r["costs"]
        for field, count, size in (("update_reserved_payload_bytes", len(r["selected"]), pair["payload_bytes"]),
                                  ("update_received_payload_bytes", len(r["accepted"]), pair["payload_bytes"]),
                                  ("piggyback_reserved_bytes", len(r["selected"]), pair["head_payload_bytes"] if cached else 0),
                                  ("piggyback_received_bytes", len(r["accepted"]), pair["head_payload_bytes"] if cached else 0)):
            if costs[field] != count * size:
                raise RuntimeError(f"payload accounting mismatch: {field}")
        if costs["coverage_report_requested_bytes"] or costs["resource_metadata_requested_bytes"] != 16 * len(r["reports_requested"]):
            raise RuntimeError("report scope/byte charge mismatch")
        deadline = pair["deadline"]
        upload = sum(costs["selected_planned_upload_seconds"].values())
        compute = max(costs["selected_planned_compute_seconds"].values(), default=0)
        if (len(r["selected"]) > deadline["client_count_limit"]
                or upload > deadline["upload_window_seconds"] + 1e-9
                or r["report_seconds"] + deadline["scheduler_reserve_seconds"] + compute + upload > deadline["service_deadline_seconds"] + 1e-9):
            raise RuntimeError("infeasible planned dispatch")
        cursor = r["report_seconds"] + deadline["scheduler_reserve_seconds"] + max(costs["selected_planned_compute_seconds"].values(), default=0)
        for outcome in r["outcomes"]:
            cursor += costs["selected_realised_upload_seconds"][outcome["client_id"]]
            if abs(cursor - outcome["unconstrained_completion_seconds"]) > 1e-8:
                raise RuntimeError("combined-payload completion timing mismatch")
        if r["reference_timing"] is not None:
            pilot.validate_timings(r["reference_timing"])
    timing = rep.distributions(r["scheduler_host_seconds"] for r in rows)
    if timing != summary["scheduler_timing_seconds"] or abs(timing["total"] - summary["native_summary"]["scheduler_seconds_total"]) > 1e-8:
        raise RuntimeError("scheduler timing/log reconciliation failed")
    for k, value in summary["cost_totals"].items():
        if k in rows[0]["costs"] and abs(value - sum(r["costs"][k] for r in rows)) > 1e-8:
            raise RuntimeError(f"cost summary/log reconciliation failed: {k}")
    return rows


def differences(baseline, cached):
    x, y = pilot.observations(baseline), pilot.observations(cached)
    delta = {k: pilot.nullable_difference(x[k], y[k]) for k in x
             if (x[k] is None or type(x[k]) in (int, float)) and (y[k] is None or type(y[k]) in (int, float))}
    return {"direction": "cached ABC minus baseline", "units": "accuracy: percentage points; Jain/fractions: index/fraction units; counts: updates/examples/clients; times: seconds; payloads: bytes",
            "signed_differences": delta, "accepted_update_retention_ratio": qa.ratio(y["accepted"], x["accepted"]),
            "accepted_example_retention_ratio": qa.ratio(y["accepted_examples"], x["accepted_examples"]),
            "scheduler_time_ratio": qa.ratio(y["scheduler_seconds"], x["scheduler_seconds"]),
            "host_time_ratio": qa.ratio(y["host_seconds"], x["host_seconds"]) if y["host_seconds"] is not None and x["host_seconds"] is not None else None}


def aggregate(root, manifest, *, internal=False):
    root = Path(root)
    if not internal and (root / "execution.lock").exists() and rep.alive(rep.read(root / "execution.lock")):
        raise RuntimeError("active writer: use --status, not aggregation")
    if manifest["identity_sha256"] != bp.digest(manifest["identity"]) or manifest["specs"] != manifest["identity"]["specs"]:
        raise RuntimeError("aggregation manifest identity invalid")
    if rep.read(root / "plan.json") != manifest["specs"]:
        raise RuntimeError("aggregation plan differs from frozen identity")
    state = rep.states(root, manifest)
    summaries, records, entries = {}, {}, []
    for s in manifest["specs"]:
        status = state[s["run_id"]]
        e = {**s, **status}
        if status["state"] == "completed":
            v = rep.verified_summary(status["folder"], manifest, s)
            records[s["run_id"]] = verify_rounds(status["folder"], v)
            summaries[s["run_id"]] = v
            e.update(metrics=pilot.observations(v), tiers=v["tiers"], eligibility_context=v["eligibility_context"],
                cache_summary=v["cache_summary"], scheduler_timing_seconds=v["scheduler_timing_seconds"],
                reference_timing_seconds=v["reference_timing_seconds"], search_timing_seconds=v["search_timing_seconds"],
                search_activity=v["search_activity"], reserve_exceeded_rounds=v["native_summary"]["reserve_exceeded_rounds"],
                validation_auc=v["validation_auc"], validation_auc_definition=v["validation_auc_definition"],
                final_validation=v["native_summary"]["final_val"], test_evaluations=v["test_evaluations"])
        entries.append(e)
    pairs = []
    for task in ("cifar10", "femnist"):
        specs = {s["arm"]: s for s in manifest["specs"] if s["task"] == task}
        for a in ARMS[1:]:
            left, right = specs[a]["run_id"], specs["abc_cached"]["run_id"]
            pair = dict(task=task, baseline=a, arm="abc_cached", state="unavailable-until-pair-complete")
            if left in summaries and right in summaries:
                rep.verify_pair(state[left]["folder"], state[right]["folder"], records[left], records[right])
                pair.update(state="complete", pairing_verified=True, **differences(summaries[left], summaries[right]))
            pairs.append(pair)
    result = {"counts": {k: sum(v["state"] == k for v in state.values()) for k in pilot.COUNTS},
        "runs": entries, "comparisons": pairs,
        "interpretation": "one exploratory block per task; task-separated; no p-values/CI/equivalence/noninferiority/SOTA or automatic winner; historical results not pooled"}
    rep.write(root / "comparison.json", result)
    lines = ["# Cached ABC fresh development replication", "", result["interpretation"], "",
             "|Task|Arm|State|Accepted|Examples|Raw Jain|Eligibility Jain|Contributors|Validation %|Scheduler s|Host s|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in entries:
        m = e.get("metrics", {})
        keys = ("accepted", "accepted_examples", "jain_accepted", "jain_eligibility_normalised", "contributors", "validation_accuracy_percent", "scheduler_seconds", "host_seconds")
        lines.append(f"|{e['task']}|{e['arm']}|{e['state']}|" + "|".join("N/A" if m.get(k) is None else f"{m[k]:.6g}" for k in keys) + "|")
    lines += ["", "Full tier gaps, costs, age/cohort definitions, distributions, failures and signed comparisons:", "", "```json", json.dumps(result, indent=2), "```"]
    (root / "comparison.md").write_text("\n".join(lines) + "\n")
    return result


def execute(settings, study, manifest, resume=False):
    # The parent calls aggregation while holding ITS lock after all children exit.
    # Bypass only this external-reader guard for that internal, sequential call.
    def finished_aggregate(root, manifest):
        return aggregate(root, manifest, internal=True)
    return clone_with_globals(rep.execute, {"child": child, "aggregate": finished_aggregate,
        "progress": pilot.progress})(settings, study, manifest, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "prepare-partitions", "run", "resume", "status", "aggregate"):
        actions.add_argument("--" + flag, action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.status or args.aggregate:
        settings = yaml.safe_load(args.config.read_text())
        root = Path(settings["output_root"])
        if args.status and not (root / "manifest.json").exists():
            print(json.dumps(dict(completed=0, running=0, failed=0, incomplete=0, pending=8, state="not_started")))
            return
        manifest = rep.read(root / "manifest.json")
        result = pilot.progress(root, manifest) if args.status else aggregate(root, manifest)
    else:
        settings, study, manifest = build_plan(args.config)
        if args.plan:
            result = {"eight_run_plan": manifest["specs"], "seed_domains": settings["blocks"],
                "seed_collision_check": manifest["seed_collision_check"], "behavior_compatibility_verified": True,
                "identity_sha256": manifest["identity_sha256"], "missing_manually_prepared_partitions": manifest["missing_partitions"],
                "output_root_created": False, "no_test_evaluation": True}
        elif args.prepare_partitions:
            prepare_partitions(settings, study, manifest)
            return
        else:
            execute(settings, study, manifest, resume=args.resume)
            return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
