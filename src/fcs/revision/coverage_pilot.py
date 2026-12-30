"""Manual-only twelve-run coverage-cost development pilot.

Reuses the previous replication's partition, attempt, locking, hash verification,
budget and subprocess machinery. Original runners and artifacts are not edited.
"""
from __future__ import annotations

import argparse
import builtins
import csv
import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import yaml

from ..deadlines import evaluate_deadline_group, ResourceReservation
from ..reproducibility import sha256_file, keyed_seed
from . import bee_replication as rep, bee_pilot as bp, queue_audit as qa, run
from .coverage_information import ARMS, POLICY_DOMAIN, InformationPolicy, Pipeline, adjusted_clients
from .reference_timing import clone_with_globals, validate_timings

DEFAULT = Path("experimental-revision/configs/coverage_pilot.yaml")
COUNTS = ("completed", "failed", "incomplete", "running", "pending")


def grid(settings):
    blocks = settings["blocks"]
    if len(blocks) != 1 or blocks[0]["block"] != 1 or blocks[0]["partition"] != 29004:
        raise ValueError("one frozen fresh block 29004 required")
    b = blocks[0]
    if {k: b[k] for k in ("seeds", "partition_seeds")} != rep.seed_record(settings["master_seed"], b["partition"]):
        raise ValueError("explicit seed domains differ from frozen convention")
    orders = {"cifar10": ["abc_fresh", "random", "abc_cached", "fedcsga", "abc_no_coverage", "rbcsf"],
              "femnist": ["rbcsf", "abc_no_coverage", "fedcsga", "abc_cached", "random", "abc_fresh"]}
    if b["order"] != orders:
        raise ValueError("sequential order changed")
    return [dict(task=t, block=1, arm=a, method=a, pressure="moderate", alpha=.1, partition=b["partition"],
                 policy_domain=POLICY_DOMAIN, policy_seed=keyed_seed(POLICY_DOMAIN, keyed_seed(b["seeds"]["policy"], "policy"), a),
                 run_id=f"{t}-moderate-a0.1-b1-p{b['partition']}-{a}") for t in orders for a in orders[t]]


def previous_evidence(settings):
    # Checks the completed original ABC settings and all original behavior files.
    old_settings = yaml.safe_load(Path(settings["replication_config"]).read_text())
    prior, compatibility = rep.check_prior(old_settings)
    root = Path(settings["completed_replication"])
    manifest = rep.read(root / "manifest.json")
    if manifest["identity_sha256"] != bp.digest(manifest["identity"]):
        raise ValueError("replication manifest identity digest invalid")
    if (sha256_file(Path(settings["replication_config"])) != manifest["identity"]["config_sha256"]
            or yaml.safe_load((root / "resolved_config.yaml").read_text())["settings"] != old_settings):
        raise ValueError("completed replication configuration differs from inspected preparation")
    for name, expected in manifest["identity"]["source_files"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"completed-replication source changed: {name}")
    state = rep.states(root, manifest)
    if len(state) != 8 or any(s["state"] != "completed" for s in state.values()):
        raise ValueError("eight-run replication not completely verified")
    saved = []
    for s in manifest["specs"]:
        folder = Path(state[s["run_id"]]["folder"])
        rep.verified_summary(folder, manifest, s)
        if s["arm"] == "greedy_abc":
            count = 0
            with (folder / "rounds.jsonl").open() as stream:
                for line in stream:
                    search = json.loads(line)["search_module"]
                    if (search["configuration"] != settings["bee"] or search["abc_score_requests"] > 128
                            or search["completed_cycles"] > 6 or search["final_fitness"] < search["greedy_fitness"] - 1e-12):
                        raise ValueError("saved replication ABC settings/bounds/incumbent disagree")
                    count += 1
            if count != 300:
                raise ValueError("saved replication ABC horizon incomplete")
        saved.append({"run": s, "status_sha256": sha256_file(folder / "status.json")})
    return prior, {**compatibility, "replication_manifest_sha256": sha256_file(root / "manifest.json"),
                   "replication_identity_sha256": manifest["identity_sha256"], "replication_completed": saved}


def baseline_evidence(settings):
    path = Path(settings["baseline_table"])
    with path.open() as f:
        rows = [{k: r[k] for k in ("task", "alpha", "method", "partitions", "jain_accepted_mean",
                                   "jain_eligibility_normalised_mean")}
                for r in csv.DictReader(f) if r["method"] in ("rbcsf", "longfed", "fedfair3") and float(r["alpha"]) == .1]
    if len(rows) != 6 or settings["fairness_baseline"] != "rbcsf":
        raise ValueError("fairness baseline evidence/config changed")
    expected = {("cifar10", "rbcsf"): (.20521039703126476, .6589161193753876),
                ("cifar10", "longfed"): (.21317889405738455, .6064407122151314),
                ("cifar10", "fedfair3"): (.21688556455080768, .6303528824104726),
                ("femnist", "rbcsf"): (.19243556673244214, .637564712697668),
                ("femnist", "longfed"): (.20177760271229853, .5438359631106261),
                ("femnist", "fedfair3"): (.2252795780971506, .6215435707954804)}
    for r in rows:
        if (float(r["jain_accepted_mean"]), float(r["jain_eligibility_normalised_mean"])) != expected[r["task"], r["method"]]:
            raise ValueError("fairness evidence differs from frozen selection")
    historical = []
    for task, method in itertools.product(("cifar10", "femnist"), ("rbcsf", "longfed", "fedfair3")):
        p = Path("experimental-revision/results/main/runs") / f"{task}-moderate-a0.1-p001-{method}" / "identity.json"
        saved = rep.read(p)
        historical.append({"identity_file": str(p), "identity_file_sha256": sha256_file(p),
                           "recorded_code_sha256": saved["code_sha256"]})
    return {"selected": "RBCS-F local selection/resource adapter", "method_id": "rbcsf", "observations": rows,
        "reason": "no unique strongest across raw versus eligibility-normalised accepted Jain; requested RBCS-F fallback",
        "fidelity": "paper-equation bandit/selection-credit implementation, not native deployment; rate=.75K/N, V=20, exploration=.1; failed duration unobserved; shared feasible scan and accepted-only ordinary FedAvg",
        "historical_main_identity_samples": historical,
        "current_production_code_sha256": run.code_sha256(),
        "historical_source_caution": "main-study composite code fingerprints differ from the current instrumented runner; no exact historical checkout or behavior equivalence is asserted from those hashes. Main table is baseline-selection context only, not a pooled control. Current adapter is frozen and checked with existing synthetic baseline tests.",
        "files": {str(p): sha256_file(p) for p in (path, Path("experimental-revision/ADAPTATIONS.md"),
                run.PACKAGE / "revision/policies.py", Path("tests/test_revision_policies.py"))}}


def build_plan(config=DEFAULT):
    settings = yaml.safe_load(Path(config).read_text())
    specs = grid(settings)
    rep.reject_artifact_seed_collisions(settings)
    if sha256_file(Path(settings["base_config"])) != settings["base_config_sha256"]:
        raise ValueError("base configuration changed")
    base = run.load_study(Path(settings["base_config"]))
    study = replace(base, study_id="coverage-information-p29004-v1", output_root=settings["output_root"],
        tasks={t: {**v, "alphas": [.1]} for t, v in base.tasks.items()},
        methods=list(ARMS), alphas=[.1], partitions=[29004], pressures=["moderate"]).validate()
    prior, compatibility = previous_evidence(settings)
    old = run.Study(**prior["study"])
    if study.settings() != old.settings() or study.tasks != old.tasks or settings["bee"] != prior["audit"]["bee"]:
        raise ValueError("learning/resource/ABC configuration differs from completed pilot")
    if settings["master_seed"] != study.master_seed or settings["device"] != "cpu":
        raise ValueError("frozen CPU/domain convention changed")
    data = {t: rep.data_id(study, t) for t in study.tasks}
    partitions, missing = {}, []
    for t in study.tasks:
        b = settings["blocks"][0]
        folder = rep.partition_folder(settings, t, b["partition"])
        request = rep.partition_request(study, settings, t, b, data[t])
        if folder.exists():
            p = rep.load_partition(folder, request)
            if p.sha256 in settings["excluded_partition_hashes"][t]:
                raise ValueError("partition equals previous development partition")
            partitions[str(folder)] = {"manifest_sha256": sha256_file(folder / "manifest.json"),
                "partition_sha256": p.sha256, "indices_sha256": sha256_file(folder / "indices.npz")}
        else:
            missing.append(str(folder))
    source = qa.source_identity()
    for n in ("bee_search.py", "bee_pilot.py", "bee_replication.py", "reference_timing.py", "coverage_information.py", "coverage_pilot.py"):
        p = run.PACKAGE / "revision" / n
        source["behavior_files_sha256"][str(p)] = sha256_file(p)
    evidence = baseline_evidence(settings)
    identity = {"config_sha256": sha256_file(Path(config)), "protocol_sha256": sha256_file(Path(settings["protocol"])),
        "source_files": source["behavior_files_sha256"], "data": data, "partitions": partitions,
        "traces": run.verify_traces(run.ENVIRONMENT.parent), "study": asdict(study), "specs": specs,
        "prior": compatibility, "baseline": evidence}
    return settings, study, {"specs": specs, "identity": identity, "identity_sha256": bp.digest(identity),
        "source": source, "compatibility": compatibility, "baseline": evidence, "missing_partitions": missing,
        "no_test_evaluation": True, "test_split_constructed": False,
        "software": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "device": "cpu"}}


def prepare_partitions(settings, study, manifest):
    rep.prepare_partitions(settings, study, manifest)
    for t in study.tasks:
        folder = rep.partition_folder(settings, t, 29004)
        if rep.read(folder / "manifest.json")["partition_sha256"] in settings["excluded_partition_hashes"][t]:
            raise RuntimeError("fresh partition equals historical development partition; retained, no redraw")


def nullable_difference(a, b):
    return None if a is None or b is None else b - a


def observations(summary):
    n = summary["native_summary"]
    return {"jain_accepted": n["jain_accepted"], "jain_eligibility_normalised": n["jain_eligibility_normalised"],
        "accepted": n["accepted"], "accepted_examples": n["accepted_examples"],
        "contributors": n["clients_with_an_accepted_update"], "contributor_fraction_all_clients": qa.ratio(n["clients_with_an_accepted_update"], len(n["accepted_counts"])),
        "ever_feasible_clients": sum(x > 0 for x in n["eligible_counts"].values()),
        "never_feasible_clients": sum(x == 0 for x in n["eligible_counts"].values()),
        "contributor_fraction_ever_feasible": qa.ratio(n["clients_with_an_accepted_update"], sum(x > 0 for x in n["eligible_counts"].values())),
        "invited_deadline_miss_rate": n["deadline_miss_rate"], "invited_deadline_miss_numerator": n["deadline_misses"],
        "invited_deadline_miss_denominator": n["invited"], "scheduler_seconds": n["scheduler_seconds_total"],
        "host_seconds": summary.get("end_to_end_host_seconds"),
        "validation_accuracy_percent": 100 * n["final_val"]["accuracy"], "validation_loss": n["final_val"]["loss"],
        "candidate_positive_queue_fraction_round_mean": None if summary["queue_rounds"] == 0 else
            1 - summary["mean_zero_fraction"] if summary["mean_zero_fraction"] is not None else None,
        "candidate_active_queue_fraction_round_mean": summary.get("candidate_active_queue_fraction_round_mean"),
        **{f"tier_high_minus_low_{k}": v for k, v in summary["high_minus_low"].items()},
        **summary.get("cost_totals", {}), **summary.get("cache_summary", {}),
        "exclusive_failures": summary.get("exclusive_failures"), "overlapping_flags": summary.get("overlapping_failure_flags")}


class Observer(qa.QueueObserver):
    def __init__(self, folder, settings, root, manifest, context):
        super().__init__(folder, settings)
        self.root, self.manifest, self.context = Path(root), manifest, context
        self.previous_probes = 0.0
        self.previous_provenance = 0.0

    def start(self, study, spec, block, policy, initial_state=None):
        # Keep common, update-only E_i for every arm, rather than changing the
        # fairness denominator when cached payloads change dispatch feasibility.
        super().start(study, spec, self.context.base_block, policy, initial_state)
        self.policy = policy
        if "policy_seed" in spec and (policy.seed != spec["policy_seed"] or spec["policy_domain"] != POLICY_DOMAIN):
            raise RuntimeError("policy RNG seed/domain differs from plan")
        pair = rep.read(self.folder / "pairing.json")
        pair["environment_mapping_sha256"] = bp.digest(block.environment.mapping_record())
        pair["policy_rng"] = "isolated arm seed keyed from common policy root; not an exogenous matching requirement"
        rep.write(self.folder / "pairing.json", pair)
        path = self.root / "pairing" / f"{spec['task']}-b1.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists() and rep.read(path) != pair:
            raise RuntimeError("paired initialization/exogenous mismatch")
        if not path.exists():
            rep.write(path, pair)

    def before_selection(self, policy):
        self.context.round_id += 1
        self.context.probe_clients = list(self.context.probe_clients) if self.context.arm == "abc_fresh" else []
        super().before_selection(policy)

    def export_clients(self):
        rows, tiers = super().export_clients()
        for table, filename in ((rows, "client_summary.csv"), (tiers, "tier_summary.csv")):
            for row in table:
                row.update({k: self.spec[k] for k in ("run_id", "task", "block", "arm", "partition")})
            qa.write_csv(self.folder / filename, table)
        return rows, tiers

    def round_end(self, **kwargs):
        started = time.perf_counter()
        p, record = kwargs["policy"], kwargs["round_record"]
        ids, group = tuple(sorted(kwargs["candidates"])), tuple(kwargs["decision"].final_group)
        accepted = tuple(sorted(kwargs["trained"]))
        cached = self.spec["arm"] == "abc_cached"
        before = getattr(p, "cache_before", {})
        used = [c for c in ids if c in before] if cached else []
        mode = self.spec["arm"] if self.spec["arm"] in ARMS[:3] else "method-specific-control"
        evidence = dict(kwargs["decision"].evidence)
        if isinstance(p, InformationPolicy):
            if (evidence["abc_score_requests"] > 128 or evidence["completed_cycles"] > 6
                    or evidence["final_fitness"] < evidence["greedy_fitness"] - 1e-12):
                raise RuntimeError("ABC bounds/incumbent invariant failed")
            validate_timings(p._reference_timing)
        # Hidden uniforms/tiers are read only now, after policy feedback.
        draws = {c: self.block.dropout.uniform(record["round"], c) for c in group}
        if any((draws[o.client_id] < self.block.dropout.probability(o.client_id)) != o.dropout for o in kwargs["outcomes"]):
            raise RuntimeError("dropout draw mismatch")
        actual_feasible = [c for c in kwargs["online"] if evaluate_deadline_group((c,),
            {c: ResourceReservation(c, True, self.context.actual_clients[c].compute_seconds,
                                    self.context.actual_clients[c].upload_seconds)}, self.block.deadline, metadata_seconds=0).feasible]
        common_feasible = [c for c in kwargs["online"] if evaluate_deadline_group((c,),
            {c: ResourceReservation(c, True, self.block.clients[c].compute_seconds, self.block.clients[c].upload_seconds)},
            self.block.deadline, metadata_seconds=0).feasible]
        cache_counts = {}
        for name, members in (("online", kwargs["online"]), ("combined_payload_feasible", actual_feasible),
                              ("independently_feasible", common_feasible),
                              ("candidates", ids), ("selected", group)):
            known = sum(c in before for c in members)
            cache_counts[name] = {"known": known if cached else None, "denominator": len(members),
                                  "fraction": qa.ratio(known, len(members)) if cached else None}
        request = kwargs["request"]
        fresh = request.kind == "gradient_probe"
        size = self.block.head_payload if fresh else request.payload_bytes_each
        metadata = kwargs["metadata"]
        results = metadata.client_results if metadata else {}
        report_requested_bytes = len(request.client_ids) * size
        received_reports = [c for c, m in results.items() if m.receipt_status == "valid_report_received"]
        probe_charges = {c: self.context.task.probe_seconds * self.block.clients[c].computation_multiplier
                         for c in (group if cached else request.client_ids if fresh else ())}
        received = getattr(p, "last_receipt", {}) if cached else {}
        costs = dict(
            report_requested_payload_bytes=report_requested_bytes,
            report_full_received_payload_bytes=len(received_reports) * size,
            resource_metadata_requested_bytes=0 if fresh else report_requested_bytes,
            resource_metadata_note="existing fresh-gradient message also supplies resource declarations, with no separately serialized resource bytes" if fresh else "two float64 reservations per reporter; Random requests none",
            coverage_report_requested_bytes=report_requested_bytes if fresh else 0,
            probe_modeled_client_compute_seconds=sum(probe_charges.values()),
            probe_host_seconds=self.context.probe_host_seconds - self.previous_probes,
            probe_provenance_diagnostic_seconds=self.context.provenance_seconds - self.previous_provenance,
            probe_host_computed_clients=list(self.context.probe_clients),
            probe_modeled_computation_charges=probe_charges,
            update_reserved_payload_bytes=len(group) * self.block.payload,
            update_received_payload_bytes=len(accepted) * self.block.payload,
            piggyback_reserved_bytes=len(group) * self.block.head_payload if cached else 0,
            piggyback_received_bytes=len(accepted) * self.block.head_payload if cached else 0,
            actual_wire_bytes=None, actual_wire_bytes_note="partial/failed transmissions not measured by simulator; reserved and fully received payloads reported, not claimed as actual wire bytes",
            report_phase_seconds=kwargs["metadata_seconds"],
            report_planned_parallel_compute_seconds=metadata.parallel_compute_seconds if metadata else 0.0,
            report_planned_serial_upload_seconds=metadata.serial_upload_seconds if metadata else 0.0,
            per_client_report_timing={c: asdict(v) for c, v in results.items()},
            selected_planned_compute_seconds={c: self.context.actual_clients[c].compute_seconds for c in group},
            selected_planned_upload_seconds={c: self.context.actual_clients[c].upload_seconds for c in group},
            selected_realised_upload_seconds={c: self.context.actual_clients[c].upload_seconds * self.block.environment.upload_slowdown(c, record["round"]) for c in group},
            fixed_scheduler_reserve_seconds=self.block.deadline.scheduler_reserve_seconds)
        self.previous_probes = self.context.probe_host_seconds
        provenance_delta = self.context.provenance_seconds - self.previous_provenance
        self.previous_provenance = self.context.provenance_seconds
        self.overhead += provenance_delta
        unknown_selected = [c for c in group if c not in before] if cached else []
        cache_log = dict(mode=mode, universe_size=len(used) if cached else len(ids) if fresh else 0,
            denominator=len(ids) if self.spec["arm"] in ARMS[:3] else None,
            definition="known candidate-to-known candidate nonnegative cosine; unknown rows/columns zero; denominator remains all candidates" if cached else mode,
            available_before=before if cached else None, fractions=cache_counts,
            used_representation_ages_rounds=[record["round"] - before[c]["computed_round"] for c in used],
            receipt_ages_rounds=[record["round"] - before[c]["received_round"] for c in used],
            newly_received=received.get("received", []), first_time_entries=received.get("first_time", []),
            receipt_provenance=received.get("provenance", {}),
            invitations_without_cache=unknown_selected if cached else None,
            accepted_without_cache=[c for c in accepted if c not in before] if cached else None,
            actual_coverage=evidence.get("coverage"), fresh_counterfactual_coverage=None)
        record.update({k: self.spec[k] for k in ("task", "block", "arm", "partition", "run_id")})
        record.update(partition_sha256=self.block.partition.sha256, seed_domains=self.block.seeds,
            policy_algorithm_seed=p.seed, policy_algorithm_domain=POLICY_DOMAIN,
            plan_identity_sha256=self.manifest["identity_sha256"],
            source_identity_sha256=bp.digest(self.manifest["identity"]["source_files"]),
            config_sha256=self.manifest["identity"]["config_sha256"],
            online_count=len(kwargs["online"]), candidate_count=len(ids),
            independently_feasible_count=len(common_feasible),
            reports_received_count=len(received_reports), invited_count=len(group), accepted_count=len(accepted),
            combined_payload_independently_feasible_ids=actual_feasible,
            coverage_cache=cache_log, costs=costs, search_module=evidence,
            abc_counters={k: evidence[k] for k in ("abc_score_requests", "total_score_requests", "total_cache_misses",
                "completed_cycles", "completed_proposals", "attempted_proposals", "termination")} if isinstance(p, InformationPolicy) else None,
            reference_timing=getattr(p, "_reference_timing", None),
            keyed_dropout_uniform_after_feedback=draws,
            accepted_credit=[int(c in accepted) for c in self.ids], accepted_credit_client_order=list(self.ids),
            fallback_occurred=False, fallback_reason="unchanged fixed-reserve direct feasible dispatch; no second admission or measured-time fallback",
            scheduler_reserve_exceeded=record["scheduler_host_seconds"] > self.block.deadline.scheduler_reserve_seconds,
            host_elapsed_seconds=time.perf_counter() - self.started)
        if isinstance(p, InformationPolicy):
            kwargs["reports"] = p.decision_vectors  # masked math view, not received reports
        extension = time.perf_counter() - started
        self.overhead += extension
        record["observer_extension_seconds"] = extension
        super().round_end(**kwargs)
        row = self.rows[-1]
        if row["queue"] and abs(row["queue"]["objective"] - evidence["final_fitness"]) > 1e-9:
            raise RuntimeError("logged objective differs from actual decision objective")

    def finish(self, native):
        if native["test_rounds_averaged"] or native["final_test"] is not None:
            raise RuntimeError("test evaluation forbidden")
        super().finish(native)
        summary = bp.export_summary(rep.read(self.folder / "summary.json"))
        summary["scheduler_timing_seconds"] = rep.distributions(r["scheduler_host_seconds"] for r in self.rows)
        summary["reference_timing_seconds"] = {k: rep.distributions(r["reference_timing"][k] for r in self.rows)
            for k in ("reference_construction_seconds", "reference_solver_seconds", "reference_other_seconds", "reference_total_seconds")} if all(r["reference_timing"] is not None for r in self.rows) else None
        summary["search_timing_seconds"] = {k: rep.distributions(r["search_module"][k] for r in self.rows)
            if all(k in r["search_module"] for r in self.rows) else None for k in ("greedy_seconds", "abc_seconds")}
        summary["cost_totals"] = {k: sum(r["costs"][k] for r in self.rows) for k in (
            "report_requested_payload_bytes", "report_full_received_payload_bytes", "resource_metadata_requested_bytes",
            "coverage_report_requested_bytes", "probe_modeled_client_compute_seconds", "probe_host_seconds",
            "probe_provenance_diagnostic_seconds", "update_reserved_payload_bytes", "update_received_payload_bytes", "piggyback_reserved_bytes", "piggyback_received_bytes", "report_phase_seconds")}
        summary["cost_totals"]["communication_reserved_payload_bytes_total"] = sum(summary["cost_totals"][k] for k in
            ("report_requested_payload_bytes", "update_reserved_payload_bytes", "piggyback_reserved_bytes"))
        summary["cost_totals"]["communication_full_received_payload_bytes_total"] = sum(summary["cost_totals"][k] for k in
            ("report_full_received_payload_bytes", "update_received_payload_bytes", "piggyback_received_bytes"))
        cached = self.spec["arm"] == "abc_cached"
        ages = [v for r in self.rows for v in r["coverage_cache"]["used_representation_ages_rounds"]]
        summary["cache_summary"] = {"cache_final_entries": len(self.policy.cache.entries) if cached else None,
            "cache_age_rounds_mean": float(np.mean(ages)) if ages else None,
            "cache_candidate_known_fraction_observation_weighted": qa.ratio(sum(r["coverage_cache"]["fractions"]["candidates"]["known"] for r in self.rows), sum(len(r["candidate_ids"]) for r in self.rows)) if cached else None,
            "never_cached_client_invitations": sum(len(r["coverage_cache"]["invitations_without_cache"]) for r in self.rows) if cached else None,
            "never_cached_client_acceptances": sum(len(r["coverage_cache"]["accepted_without_cache"]) for r in self.rows) if cached else None}
        summary["candidate_active_queue_fraction_round_mean"] = qa.describe(r["queue"]["active_fraction"] for r in self.rows if r["queue"])["mean"]
        summary["exclusive_failures"] = {k: sum(o["status"] == k for r in self.rows for o in r["outcomes"]) for k in ("dropout", "availability_failed", "late_return")}
        summary["overlapping_failure_flags"] = {k: sum(o[k] for r in self.rows for o in r["outcomes"]) for k in ("dropout", "availability_failed", "deadline_miss", "late_return")}
        summary["validation_auc"] = None
        summary["validation_auc_definition"] = "not defined by original recipe; not constructed"
        summary["fairness_denominator"] = "common update-only E_i at round start, zero metadata; combined probe payload feasibility logged separately"
        summary["search_activity"] = search_activity(self.rows)
        rep.write(self.folder / "summary.json", summary)
        (self.folder / "report.md").write_text(qa.report(summary))


def search_activity(rows):
    searches = [r["search_module"] for r in rows if "abc_score_requests" in r.get("search_module", {})]
    return {"abc_rounds": len(searches), "request_cap_rounds": sum(s["termination"] == "score_request_cap" for s in searches),
        "request_cap_fraction": qa.ratio(sum(s["termination"] == "score_request_cap" for s in searches), len(searches)),
        "abc_requests": sum(s["abc_score_requests"] for s in searches),
        "improved_rounds": sum(s["final_fitness"] > s["greedy_fitness"] + 1e-12 for s in searches),
        "changed_group_rounds": sum(s["initial_to_final_changed"] for s in searches),
        "incumbent_retained_all_rounds": all(s["final_fitness"] >= s["greedy_fitness"] - 1e-12 for s in searches) if searches else None}


def child(settings, study, manifest, spec, folder):
    observer = None
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        data = qa.load_train_val(study, spec, torch.device("cpu"))
        b = settings["blocks"][0]
        request = rep.partition_request(study, settings, spec["task"], b, manifest["identity"]["data"][spec["task"]])
        partition = rep.load_partition(rep.partition_folder(settings, spec["task"], spec["partition"]), request)
        base = rep.prepared_block(study, spec, data, partition)
        context = Pipeline(spec["arm"], base)
        context.task = data.spec
        context.actual_clients = adjusted_clients(base, data.spec, spec["arm"])
        block = replace(base, clients=context.actual_clients)
        observer = Observer(folder, settings, study.output_root, manifest, context)
        observer.check_limits()
        context.execute(study, spec, data, block=block, observer=observer)
        rep.write(Path(folder) / "status.json", {"state": "finalizing", "rounds_complete": study.rounds, "invariants_passed": True})
    except BaseException as error:
        if observer:
            observer.stream.close()
        rep.write(Path(folder) / "status.json", {"state": "failed", "error": repr(error), "rounds_complete": len(observer.rows) if observer else 0})
        raise


def verify_rounds(folder, summary):
    with (Path(folder) / "rounds.jsonl").open() as f:
        rows = [json.loads(line, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v))) for line in f]
    if len(rows) != 300 or [r["round"] for r in rows] != list(range(1, 301)):
        raise RuntimeError("incomplete horizon")
    previous = None
    received = {}
    native = summary["native_summary"]
    tallies = {c: {"online": 0, "feasible": 0, "candidates": 0, "invited": 0, "accepted": 0}
               for c in native["accepted_counts"]}
    for r in rows:
        if r["run_id"] != summary["run"]["run_id"] or not isinstance(r["fallback_occurred"], bool) or "test" in r:
            raise RuntimeError("identity/fallback/test invalid")
        if set(r["accepted"]) != {o["client_id"] for o in r["outcomes"] if o["accepted"]} or set(r["selected"]) != {o["client_id"] for o in r["outcomes"]}:
            raise RuntimeError("outcome identity invalid")
        if len(r["outcomes"]) != len(set(r["selected"])) or any(o["status"] not in ("success", "dropout", "availability_failed", "late_return") for o in r["outcomes"]):
            raise RuntimeError("exclusive terminal outcome invalid")
        for field, key in (("online", "online_ids"), ("feasible", "independently_feasible_ids"),
                           ("candidates", "candidate_ids"), ("invited", "selected"), ("accepted", "accepted")):
            for c in r[key]:
                tallies[c][field] += 1
        q = r["queue"]
        if q:
            validate_timings(r["reference_timing"])
            if previous is not None and q["before"] != previous:
                raise RuntimeError("queue discontinuity")
            credit = [int(c in r["accepted"]) for c in q["client_order"]]
            if r["accepted_credit"] != credit or not np.allclose(q["after"], np.maximum(0, np.array(q["before"]) + q["arrivals"] - credit), rtol=0, atol=1e-12):
                raise RuntimeError("queue transition invalid")
            if abs(q["raw_total"] - q["operational_total"] - q["withheld_total"]) > 1e-9:
                raise RuntimeError("arrival accounting invalid")
            if q["reference"] is not None and (not q["reference"]["witness_supports_arrivals"] or not q["reference"]["simplex_valid"]):
                raise RuntimeError("reference witness invalid")
            previous = q["after"]
            search = r["search_module"]
            if search["abc_score_requests"] > 128 or search["completed_cycles"] > 6 or search["final_fitness"] < search["greedy_fitness"] - 1e-12:
                raise RuntimeError("ABC budget/incumbent invalid")
        if summary["run"]["arm"] == "abc_cached":
            cache = r["coverage_cache"]
            if cache["available_before"] != received or r["report_kind"] == "gradient_probe":
                raise RuntimeError("cache causality/pre-round report invalid")
            if set(cache["newly_received"]) != set(r["accepted"]):
                raise RuntimeError("cache receipt must equal accepted combined payloads")
            for c, v in cache["receipt_provenance"].items():
                if v["received_round"] != r["round"] or v["computed_round"] != r["round"]:
                    raise RuntimeError("cache provenance round invalid")
                received[c] = v
            costs = r["costs"]
            if costs["coverage_report_requested_bytes"] or costs["piggyback_received_bytes"] > costs["piggyback_reserved_bytes"]:
                raise RuntimeError("cached report/payload accounting invalid")
        if summary["run"]["arm"] == "abc_no_coverage" and (r["costs"]["probe_modeled_client_compute_seconds"] or r["costs"]["piggyback_reserved_bytes"] or r["coverage_cache"]["actual_coverage"] != 0):
            raise RuntimeError("no-coverage used probe or coverage")
    n = summary["native_summary"]
    for field, key in (("invited", "selected"), ("accepted", "accepted")):
        if n[field] != sum(len(r[key]) for r in rows):
            raise RuntimeError("native totals mismatch")
    if n["accepted_examples"] != sum(r["accepted_examples"] for r in rows):
        raise RuntimeError("example totals mismatch")
    if n["deadline_misses"] != sum(o["deadline_miss"] for r in rows for o in r["outcomes"]):
        raise RuntimeError("deadline totals mismatch")
    if n["accepted_counts"] != {c: v["accepted"] for c, v in tallies.items()} or n["eligible_counts"] != {c: v["feasible"] for c, v in tallies.items()}:
        raise RuntimeError("per-client native tallies mismatch")
    with (Path(folder) / "client_summary.csv").open() as f:
        clients = list(csv.DictReader(f))
    if {c["client"] for c in clients} != set(tallies):
        raise RuntimeError("client CSV population mismatch")
    for c in clients:
        if any(int(c[k]) != tallies[c["client"]][k] for k in tallies[c["client"]]):
            raise RuntimeError("client CSV counts mismatch")
    with (Path(folder) / "tier_summary.csv").open() as f:
        tiers = list(csv.DictReader(f))
    for tier in tiers:
        members = [c for c in clients if c["tier"] == tier["tier"]]
        for k in ("online", "feasible", "candidates", "invited", "accepted", "accepted_examples"):
            if sum(int(c[k]) for c in members) != int(tier[k]):
                raise RuntimeError("tier CSV counts mismatch")
    return rows


def aggregate(root, manifest):
    root = Path(root)
    state = rep.states(root, manifest)
    summaries, rounds, entries = {}, {}, []
    for s in manifest["specs"]:
        status = state[s["run_id"]]
        entry = {**s, **status}
        if status["state"] == "completed":
            value = rep.verified_summary(status["folder"], manifest, s)
            rounds[s["run_id"]] = verify_rounds(status["folder"], value)
            summaries[s["run_id"]] = value
            entry["metrics"] = observations(value)
            entry["reference_timing_seconds"] = value["reference_timing_seconds"]
        entries.append(entry)
    comparisons = []
    pairs = [("abc_fresh", "abc_cached"), ("abc_fresh", "abc_no_coverage"), ("abc_no_coverage", "abc_cached")]
    pairs += [(control, abc) for abc in ARMS[:3] for control in ARMS[3:]]
    for task in ("cifar10", "femnist"):
        by_arm = {s["arm"]: s for s in manifest["specs"] if s["task"] == task}
        for a, b in pairs:
            left, right = by_arm[a]["run_id"], by_arm[b]["run_id"]
            if left not in summaries or right not in summaries:
                comparisons.append(dict(task=task, left=a, right=b, state="unavailable-until-pair-complete"))
                continue
            rep.verify_pair(state[left]["folder"], state[right]["folder"], rounds[left], rounds[right])
            x, y = observations(summaries[left]), observations(summaries[right])
            delta = {k: nullable_difference(x[k], y[k]) for k in x if (x[k] is None or isinstance(x[k], (int, float))) and (y[k] is None or isinstance(y[k], (int, float)))}
            comparisons.append(dict(task=task, left=a, right=b, direction="right minus left; accuracy percentage points, times seconds, payload bytes, Jain index units", differences=delta))
    result = {"counts": {k: sum(s["state"] == k for s in state.values()) for k in COUNTS}, "runs": entries,
        "comparisons": comparisons, "interpretation": "one exploratory paired block per task; no p-values, CI, equivalence, noninferiority, pooled datasets or SOTA/winner claims"}
    rep.write(root / "comparison.json", result)
    lines = ["# Coverage-information development pilot", "", result["interpretation"], "",
        "|Task|Arm|State|Accepted|Examples|Jain|Eligibility Jain|Contributors|Validation %|Scheduler s|Host s|", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in entries:
        m = e.get("metrics", {})
        values = [m.get(k) for k in ("accepted", "accepted_examples", "jain_accepted", "jain_eligibility_normalised", "contributors", "validation_accuracy_percent", "scheduler_seconds", "host_seconds")]
        lines.append(f"|{e['task']}|{e['arm']}|{e['state']}|" + "|".join("N/A" if v is None else f"{v:.6g}" for v in values) + "|")
    lines += ["", "All costs, tier gaps, failures, cache details and signed comparisons:", "", "```json", json.dumps(result, indent=2), "```", "", "Missing quantities remain null. Neither smaller targets nor same-state fitness establishes learning improvement."]
    (root / "comparison.md").write_text("\n".join(lines) + "\n")
    return result


def progress(root, manifest):
    result = rep.progress(root, manifest)
    result["total"] = len(manifest["specs"])
    # One observation per task/arm cannot support cell-specific ETA for unfinished
    # cells. After 2 completions, use task-specific ranges, explicitly approximate.
    state = rep.states(root, manifest)
    times = {}
    for s in manifest["specs"]:
        v = state[s["run_id"]]
        if v["state"] == "completed":
            duration = rep.attempt_status(Path(v["folder"])).get("parent_execution_seconds")
            if duration is not None:
                times.setdefault(s["task"], []).append(duration)
    remaining = [s for s in manifest["specs"] if state[s["run_id"]]["state"] != "completed"]
    if remaining and all(len(times.get(s["task"], [])) >= 2 for s in remaining):
        result["approximate_remaining_seconds_range"] = [float(sum(f(times[s["task"]]) for s in remaining)) for f in (min, max)]
        result["eta_note"] = "task-specific observed range, not confidence interval; includes full current run, method variability uncertain"
    else:
        result["approximate_remaining_seconds_range"] = None
    return result


def freeze_root(settings, study, manifest):
    root = rep.freeze_root(settings, study, manifest)
    rep.write(root / "status.json", {"state": "prepared", "completed": 0, "pending": 12, "running": 0, "failed": 0, "incomplete": 0, "training_started": False})
    return root


def execute(settings, study, manifest, resume=False):
    # Reuse the proven lifecycle, locally replacing only child/reporting bindings.
    def console(*args, **kwargs):
        builtins.print(*(a.replace("/8 |", "/12 |") if isinstance(a, str) else a for a in args), **kwargs)
    body = clone_with_globals(rep.execute, dict(child=child, aggregate=aggregate, progress=progress,
                                               freeze_root=freeze_root, print=console))
    return body(settings, study, manifest, resume=resume)


def extract_replication(settings, destination):
    """Read and verify old records; only write a NEW, separate analysis folder."""
    root = Path(settings["completed_replication"])
    destination = Path(destination)
    if destination.resolve() == root.resolve() or root.resolve() in destination.resolve().parents:
        raise ValueError("extraction must be outside historical artifact")
    if destination.exists():
        raise FileExistsError("preserving previous analysis; choose a new analysis directory")
    manifest = rep.read(root / "manifest.json")
    state = rep.states(root, manifest)
    entries, rounds = [], {}
    for spec in manifest["specs"]:
        s = state[spec["run_id"]]
        item = {**spec, **s}
        if s["state"] == "completed":
            summary = rep.verified_summary(s["folder"], manifest, spec)
            rows = rep.verify_rounds(s["folder"], summary)
            rounds[spec["run_id"]] = rows
            n = summary["native_summary"]
            item.update(deadline_rate={"numerator": n["deadline_misses"], "denominator": n["invited"], "rate": qa.ratio(n["deadline_misses"], n["invited"])},
                exclusive_failures=summary["exclusive_failures"], overlapping_flags=summary["overlapping_failure_flags"],
                tiers=summary["tiers"], high_minus_low=summary["high_minus_low"],
                contributors=n["clients_with_an_accepted_update"],
                contributor_fraction_all_clients=qa.ratio(n["clients_with_an_accepted_update"], len(n["accepted_counts"])),
                contributor_fraction_ever_feasible=qa.ratio(n["clients_with_an_accepted_update"], sum(v > 0 for v in n["eligible_counts"].values())),
                activity=search_activity(rows), verified_invariants=True,
                summary_sha256=sha256_file(Path(s["folder"]) / "summary.json"))
        entries.append(item)
    checks = []
    for task, block in itertools.product(("cifar10", "femnist"), (1, 2)):
        specs = [s for s in manifest["specs"] if s["task"] == task and s["block"] == block]
        if all(s["run_id"] in rounds for s in specs):
            a, b = specs
            rep.verify_pair(state[a["run_id"]]["folder"], state[b["run_id"]]["folder"], rounds[a["run_id"]], rounds[b["run_id"]])
            checks.append(dict(task=task, block=block, pairing_verified=True))
    result = {"source_root": str(root), "manifest_sha256": sha256_file(root / "manifest.json"),
        "runs": entries, "paired_checks": checks, "unavailable": ["GA helper-inclusive score counts and Greedy-only duration", "new model-dependent counterfactuals not reconstructed"],
        "interpretation": "read-only extraction of recorded metrics; failure categories exclusive, flags may overlap; undefined rates null; no new experiment or statistical test"}
    destination.mkdir(parents=True, exist_ok=False)
    rep.write(destination / "replication_evidence.json", result)
    (destination / "replication_evidence.md").write_text("# Completed replication evidence\n\n```json\n" + json.dumps(result, indent=2) + "\n```\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "prepare-partitions", "run", "resume", "status", "aggregate", "extract-replication"):
        action.add_argument("--" + flag, action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--analysis-dir", type=Path, default=Path("outputs/coverage-analysis/replication-evidence-v1"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if args.extract_replication:
        result = extract_replication(settings, args.analysis_dir)
        print(json.dumps({"analysis_directory": str(args.analysis_dir), "runs": len(result["runs"]), "paired_checks": result["paired_checks"]}, indent=2))
        return
    root = Path(settings["output_root"])
    if args.status or args.aggregate:
        if args.status and not (root / "manifest.json").exists():
            print(json.dumps({"completed": 0, "running": 0, "failed": 0, "incomplete": 0, "pending": 12, "state": "not_started"}))
            return
        manifest = rep.read(root / "manifest.json")
        if args.aggregate and (root / "execution.lock").exists() and rep.alive(rep.read(root / "execution.lock")):
            raise RuntimeError("do not aggregate while writer is active; use --status")
        result = progress(root, manifest) if args.status else aggregate(root, manifest)
    else:
        settings, study, manifest = build_plan(args.config)
        if args.plan:
            result = {"twelve_run_plan": manifest["specs"], "seed_domains": settings["blocks"],
                "baseline": manifest["baseline"], "compatibility_verified": True,
                "missing_manually_prepared_partitions": manifest["missing_partitions"],
                "identity_sha256": manifest["identity_sha256"], "output_root_created": False, "no_test_evaluation": True}
        elif args.prepare_partitions:
            prepare_partitions(settings, study, manifest)
            return
        else:
            execute(settings, study, manifest, resume=args.resume)
            return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
