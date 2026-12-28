"""Opt-in observational audit of the current 300-client runner. No test split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

import fcs
from ..deadlines import ResourceReservation, evaluate_deadline_group
from ..reproducibility import sha256_file, write_json
from . import run
from .policies import AcceptedQueuePolicy, similarity_matrix
from .search import GroupProblem
from .tasks import TASKS, TaskData


def ratio(n, d):
    return float(n / d) if d else None


def describe(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {k: None for k in ("mean", "median", "p90", "max")}
    return dict(zip(("mean", "median", "p90", "max"),
                    map(float, (np.mean(values), np.median(values), np.quantile(values, .9), max(values)))))


def shadow_check(problem, executed, cap):
    """New problem/cache only; all subsets up to K, including infeasible ones, count."""
    count = sum(math.comb(problem.n, k) for k in range(1, min(problem.limit, problem.n) + 1))
    if count > cap:
        return {"available": False, "reason": "group_count_cap", "nonempty_groups": count}
    full = coverage = problem.score(())
    feasible = 0
    for k in range(1, min(problem.limit, problem.n) + 1):
        for group in itertools.combinations(range(problem.n), k):
            if problem.feasible(group):
                feasible += 1
                scored = problem.score(group)
                full = min(full, scored, key=lambda s: s.rank)
                coverage = min(coverage, scored, key=lambda s: (-problem.weight * s.coverage, s.duration, s.group))
    def record(s):
        return {"group": [problem.ids[i] for i in s.group], "coverage": s.coverage,
                "weighted_coverage": problem.weight * s.coverage, "queue": s.queue, "full": s.fitness}
    used = problem.score(tuple(problem.ids.index(c) for c in executed))
    return {"available": True, "nonempty_groups": count, "feasible_nonempty_groups": feasible,
            "full_best": record(full), "coverage_best": record(coverage), "executed": record(used),
            "groups_differ": full.group != coverage.group, "executed_full_gap": full.fitness - used.fitness}


class QueueObserver:
    """Analysis object. Hidden tiers are first read after selection and feedback."""

    def __init__(self, folder, settings):
        self.folder, self.settings = Path(folder), settings
        self.started = time.perf_counter()
        self.overhead = 0.0
        self.rows = []
        self.clients = {}
        self.stream = (self.folder / "rounds.jsonl").open("x", encoding="utf-8")

    def check_limits(self):
        if time.perf_counter() - self.started > self.settings["wall_seconds_per_run"]:
            raise RuntimeError("audit wall-time limit exceeded")
        # Linux ru_maxrss is KiB. The supervising process also checks current RSS.
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 > self.settings["memory_mib_per_run"]:
            raise RuntimeError("audit peak-memory limit exceeded")

    def start(self, study, spec, block, policy, initial_state=None):
        self.study, self.spec, self.block = study, spec, block
        self.ids = tuple(block.partition.client_ids)
        self.clients = {c: dict(client=c, online=0, feasible=0, candidates=0, invited=0, accepted=0,
                               accepted_examples=0, dropout=0, availability_failed=0, late_return=0,
                               deadline_miss_flags=0, availability_failed_flags=0, dropout_flags=0)
                        for c in self.ids}
        # These identities are available even if execution stops before the first outcome.
        model_hash = hashlib.sha256()
        for key, tensor in sorted((initial_state or {}).items()):
            model_hash.update(key.encode() + tensor.detach().cpu().numpy().tobytes())
        write_json(self.folder / "pairing.json", {
            "seeds": block.seeds, "partition_sha256": block.partition.sha256,
            "client_ids": list(self.ids), "deadline": asdict(block.deadline),
            "payload_bytes": block.payload, "head_payload_bytes": block.head_payload,
            "initial_model_sha256": model_hash.hexdigest() if initial_state is not None else None,
            "model_initialization": "Learner CPU initialization under model seed",
            "training_shuffle": "keyed_seed(shuffle_root, round, client)",
            "policy_rng": "independent per-policy state; existing native RNG domains unchanged"})

    def before_selection(self, policy):
        clock = time.perf_counter()
        self.snapshot = {}
        if isinstance(policy, AcceptedQueuePolicy):
            self.snapshot.update(queue=policy.queue.copy(), acceptance=policy.acceptance.copy())
            policy._queue_audit_snapshot = self.snapshot
        self.overhead += time.perf_counter() - clock

    def round_end(self, *, policy, round_record, online, candidates, reports, request, reporters,
                  metadata, decision, outcomes, trained, metadata_seconds):
        clock = time.perf_counter()
        ids, deadline = tuple(sorted(candidates)), self.block.deadline
        group = tuple(sorted(decision.final_group))
        accepted = tuple(sorted(trained))
        if set(accepted) != {o.client_id for o in outcomes if o.accepted} or len(outcomes) != len(group):
            raise RuntimeError("invitation/outcome/accepted reconciliation failed")
        if {o.client_id for o in outcomes} != set(group):
            raise RuntimeError("outcomes do not cover exactly the invited group")
        if not all(o.status in ("success", "dropout", "availability_failed", "late_return") for o in outcomes):
            raise RuntimeError("unknown production outcome")
        # Same method-independent E_i definition as eligibility_counts, evaluated per round.
        feasible = []
        for c in online:
            v = self.block.clients[c]
            reservation = {c: ResourceReservation(c, True, v.compute_seconds, v.upload_seconds)}
            if evaluate_deadline_group((c,), reservation, deadline, metadata_seconds=0).feasible:
                feasible.append(c)
        for c in self.ids:
            # This is the first access to hidden tiers/probabilities. Never sent to a policy.
            self.clients[c].update(tier=self.block.dropout.tiers[c],
                                   dropout_probability=self.block.dropout.probability(c))
        for key, members in (("online", online), ("feasible", feasible), ("candidates", ids),
                             ("invited", group), ("accepted", accepted)):
            for c in members:
                self.clients[c][key] += 1
        for c, value in trained.items():
            self.clients[c]["accepted_examples"] += value.examples
        for o in outcomes:
            if not o.accepted:
                self.clients[o.client_id][o.status] += 1
            for key, value in (("deadline_miss_flags", o.deadline_miss),
                               ("availability_failed_flags", o.availability_failed), ("dropout_flags", o.dropout)):
                self.clients[o.client_id][key] += int(value)
        received = ([c for c, m in metadata.client_results.items()
                     if m.receipt_status == "valid_report_received"]
                    if metadata is not None else [])
        record = {**round_record, "configured_clients": len(self.ids), "online_ids": list(online),
                  "independently_feasible_ids": feasible, "candidate_ids": list(ids),
                  "report_kind": request.kind, "reports_required": bool(request.client_ids),
                  "reports_requested": list(request.client_ids), "reports_received": received,
                  "reports_valid": sorted(reporters) if request.client_ids else [],
                  "report_receipt_definition": "production receipt_status=valid_report_received; decision-time validity separate",
                  "metadata_outcomes": {c: asdict(m) for c, m in metadata.client_results.items()} if metadata else {},
                  "online_non_candidates": [c for c in online if c not in candidates],
                  "candidate_not_invited": [c for c in ids if c not in group],
                  "selection_exclusions": {c: list(reasons) for c, reasons in decision.excluded.items()},
                  "noncandidate_reason": "no valid current report, unavailable at dispatch, or singleton infeasible; not all are resource rejections",
                  "outcomes": [asdict(o) for o in outcomes], "accepted_updates": len(accepted),
                  "accepted_examples": sum(r.examples for r in trained.values()),
                  "planned_compute_seconds": max((candidates[c].compute_seconds for c in group), default=0),
                  "queue": None}
        if isinstance(policy, AcceptedQueuePolicy):
            before, p = self.snapshot["queue"], self.snapshot["acceptance"]
            arrival = self.snapshot["arrivals"].copy()
            at = [policy.position[c] for c in ids]
            q = before[at]
            eps = self.settings["epsilon"]
            raw = np.zeros(len(policy.ids))
            raw[[policy.position[c] for c in online]] = policy.request_rate
            credit = np.zeros(len(policy.ids))
            credit[[policy.position[c] for c in accepted]] = 1.0
            expected = np.maximum(before + arrival - credit, 0)
            if not np.allclose(policy.queue, expected, rtol=0, atol=eps):
                raise RuntimeError("queue transition invariant failed")
            if not (np.all(np.isfinite(before)) and np.all(np.isfinite(arrival))
                    and np.all(arrival >= -eps) and np.all(arrival <= raw + eps)):
                raise RuntimeError("nonfinite or invalid operational arrival")
            ref = self.snapshot.get("reference")
            if ref is not None and not np.array_equal(raw, self.snapshot["reference_requests"]):
                raise RuntimeError("diagnostic raw requests disagree with production reference")
            witness = None if ref is None else ref.predicted_service
            valid = None if witness is None else bool(np.all(witness + eps >= arrival))
            if valid is False:
                raise RuntimeError("capacity-reference witness does not support operational arrivals")
            problem = GroupProblem(ids, similarity_matrix(np.stack([reports[c] for c in ids]))
                                   if ids else np.zeros((0, 0)), before[at], p[at],
                                   [candidates[c].compute_seconds for c in ids],
                                   [candidates[c].upload_seconds for c in ids], deadline, metadata_seconds,
                                   policy.coverage_weight)
            used = problem.score(tuple(ids.index(c) for c in group))
            capped = int(np.sum(arrival[at] < raw[at] - eps))
            simplex = None if ref is None else bool(np.all(ref.final_probabilities >= -eps)
                and np.isclose(ref.final_probabilities.sum(), 1, rtol=0, atol=eps))
            if simplex is False:
                raise RuntimeError("capacity-reference probabilities are not on the simplex")
            if ref is not None:
                reconstructed = np.zeros(len(policy.ids))
                for weight, members in zip(ref.final_probabilities, self.snapshot["reference_groups"]):
                    if not problem.feasible(tuple(ids.index(c) for c in members.client_ids)):
                        raise RuntimeError("reference contains an infeasible group")
                    for c in members.client_ids:
                        index = policy.position[c]
                        reconstructed[index] += weight * p[index]
                if not np.allclose(reconstructed, witness, rtol=0, atol=eps):
                    raise RuntimeError("reference service does not match frozen probabilities and estimates")
            record["queue"] = {
                "client_order": list(policy.ids), "before": before.tolist(), "after": policy.queue.tolist(),
                "acceptance_before": p.tolist(), "raw_requests": raw.tolist(), "arrivals": arrival.tolist(),
                "empty_candidates": not bool(ids), "zero_count": int(np.sum(q == 0)),
                "zero_fraction": ratio(np.sum(q == 0), len(q)),
                "active_count": int(np.sum(q > eps)), "active_fraction": ratio(np.sum(q > eps), len(q)),
                "sum": float(q.sum()), **describe(q),
                "all_zero": bool(np.all(q == 0)) if len(q) else None,
                "full_population_all_zero": bool(np.all(before == 0)),
                "candidate_capped_count": capped, "candidate_capped_fraction": ratio(capped, len(ids)),
                "candidate_any_capped": bool(capped) if ids else None,
                "raw_total": float(raw.sum()), "operational_total": float(arrival.sum()),
                "withheld_total": float((raw - arrival).sum()),
                "candidate_withheld": float((raw[at] - arrival[at]).sum()),
                "noncandidate_withheld": float(raw.sum() - raw[at].sum()),
                "coverage": used.coverage, "weighted_coverage": policy.coverage_weight * used.coverage,
                "queue_service": used.queue, "objective": used.fitness, "group_size": len(group),
                "queue_objective_share": ratio(used.queue, used.fitness) if group else None,
                "reference": None if ref is None else {
                    "converged": ref.converged, "iterations": ref.iterations, "gap": ref.optimality_gap,
                    "objective": ref.final_objective, "witness_supports_arrivals": valid,
                    "simplex_valid": simplex,
                    "probabilities": ref.final_probabilities.tolist(),
                    "predicted_service": witness.tolist(),
                    "groups": [list(g.client_ids) for g in self.snapshot["reference_groups"]]},
                "shadow": shadow_check(problem, group, self.settings["enumeration_cap"])}
            # Release transient references to production solver objects after analysis.
            policy._queue_audit_snapshot = None
        record["diagnostic_seconds"] = time.perf_counter() - clock
        self.overhead += record["diagnostic_seconds"]
        self.rows.append(record)
        io_clock = time.perf_counter()
        self.stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self.stream.flush()
        self.export_clients()
        write_json(self.folder / "status.json", {"state": "running", "rounds_complete": len(self.rows)})
        self.overhead += time.perf_counter() - io_clock
        if len(self.rows) % self.settings["progress_every"] == 0:
            active = record["queue"]["active_fraction"] if record["queue"] else None
            print(f"{self.spec['task']} | {self.spec['method']} | {len(self.rows)}/{self.study.rounds} | "
                  f"{time.perf_counter()-self.started:.1f}s | candidates={len(ids)} | active={active} | "
                  f"invited/accepted={len(group)}/{len(accepted)}", flush=True)

    def export_clients(self):
        rows = []
        for row in self.clients.values():
            item = dict(row)
            for name, n, d in (("invitation_per_feasible", "invited", "feasible"),
                               ("accepted_per_feasible", "accepted", "feasible"),
                               ("accepted_per_invitation", "accepted", "invited")):
                item[name], item[name + "_numerator"], item[name + "_denominator"] = (
                    ratio(item[n], item[d]), item[n], item[d])
            rows.append(item)
        write_csv(self.folder / "client_summary.csv", rows)
        tiers = []
        for tier in ("low", "medium", "high"):
            members = [r for r in rows if r.get("tier") == tier]
            if not members:
                continue
            keys = ("online", "feasible", "candidates", "invited", "accepted", "accepted_examples", "dropout",
                    "availability_failed", "late_return", "deadline_miss_flags", "availability_failed_flags", "dropout_flags")
            item = {"tier": tier, "dropout_probability": members[0]["dropout_probability"], "population": len(members),
                    **{k: sum(r[k] for r in members) for k in keys}}
            for name, n, d in (("invitation_per_feasible", "invited", "feasible"),
                               ("accepted_per_feasible", "accepted", "feasible"),
                               ("accepted_per_invitation", "accepted", "invited")):
                item[name] = ratio(item[n], item[d])
                item[name + "_numerator"], item[name + "_denominator"] = item[n], item[d]
            tiers.append(item)
        write_csv(self.folder / "tier_summary.csv", tiers)
        return rows, tiers

    def finish(self, native):
        clients, tiers = self.export_clients()
        if (sum(c["invited"] for c in clients) != native["invited"]
                or sum(c["accepted"] for c in clients) != native["accepted"]):
            raise RuntimeError("observer totals disagree with native totals")
        for c, row in self.clients.items():
            if row["feasible"] != self.block.eligible[c]:
                raise RuntimeError("per-round opportunities disagree with production eligibility_counts")
            if row["invited"] != sum(row[k] for k in ("accepted", "dropout", "availability_failed", "late_return")):
                raise RuntimeError("terminal outcome totals do not reconcile")
        queues = [r["queue"] for r in self.rows if r["queue"] is not None]
        nonempty = [q for q in queues if not q["empty_candidates"]]
        checks = [q["shadow"] for q in queues if q["shadow"]["available"]]
        tier_map = {t["tier"]: t for t in tiers}
        gaps = {k: tier_map["high"][k] - tier_map["low"][k]
                if tier_map["high"][k] is not None and tier_map["low"][k] is not None else None
                for k in ("invitation_per_feasible", "accepted_per_feasible", "accepted_per_invitation")}
        summary = {
            "run": self.spec, "complete": True, "invariants_passed": True, "rounds": len(self.rows),
            "queue_rounds": len(queues), "nonempty_candidate_rounds": len(nonempty),
            "empty_candidate_rounds": sum(not r["candidates"] for r in self.rows),
            "mean_zero_fraction": describe(q["zero_fraction"] for q in nonempty)["mean"],
            "all_zero_rounds_percent": 100 * sum(q["all_zero"] for q in nonempty) / len(nonempty) if nonempty else None,
            "mean_queue_candidates_round_weighted": describe(q["mean"] for q in nonempty)["mean"],
            "mean_queue_candidates_observation_weighted": ratio(sum(q["sum"] for q in queues),
                                                                sum(len(r["candidate_ids"]) for r in self.rows)),
            "mean_capped_fraction": describe(q["candidate_capped_fraction"] for q in nonempty)["mean"],
            "any_capped_rounds_percent": 100 * sum(q["candidate_any_capped"] for q in nonempty) / len(nonempty) if nonempty else None,
            "mean_online": describe(r["online"] for r in self.rows)["mean"],
            "mean_candidates": describe(r["candidates"] for r in self.rows)["mean"],
            "mean_accepted_updates": describe(r["accepted_updates"] for r in self.rows)["mean"],
            "objective": {k: describe(q[k] for q in queues) for k in ("weighted_coverage", "queue_service", "objective")},
            "arrivals": {k: sum(q[k] for q in queues) for k in (
                "raw_total", "operational_total", "withheld_total", "candidate_withheld", "noncandidate_withheld")},
            "shadow_available_rounds": len(checks), "shadow_unknown_rounds": len(queues) - len(checks),
            "shadow_different_rounds": sum(c["groups_differ"] for c in checks),
            "tiers": tiers, "high_minus_low": gaps,
            "per_client_tier_distributions": {t: {k: describe(r[k] for r in clients if r.get("tier") == t)
                                                    for k in ("invited", "accepted", "invitation_per_feasible",
                                                              "accepted_per_feasible", "accepted_per_invitation")}
                                              for t in ("low", "medium", "high")},
            "native_scheduler_seconds": native["scheduler_seconds_total"],
            "diagnostic_seconds": self.overhead, "host_seconds": time.perf_counter() - self.started,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "test_evaluations": native["test_rounds_averaged"], "validation_secondary": native["final_val"],
            "native_summary": native}
        write_json(self.folder / "summary.json", summary)
        (self.folder / "report.md").write_text(report(summary), encoding="utf-8")
        write_json(self.folder / "status.json", {"state": "complete", "rounds_complete": len(self.rows), "invariants_passed": True})
        print("[QUEUE_AUDIT] " + json.dumps({k: v for k, v in summary.items() if k in (
            "mean_zero_fraction", "all_zero_rounds_percent", "mean_queue_candidates_round_weighted", "mean_capped_fraction",
            "any_capped_rounds_percent", "mean_online", "mean_candidates", "mean_accepted_updates",
            "shadow_available_rounds", "shadow_different_rounds", "native_scheduler_seconds", "diagnostic_seconds",
            "host_seconds", "peak_rss_mib", "complete", "invariants_passed")}), flush=True)
        for tier in tiers:
            print(f"[QUEUE_AUDIT] p={tier['dropout_probability']:.2f} invited={tier['invited']} "
                  f"accepted={tier['accepted']} acceptance={tier['accepted_per_invitation']}", flush=True)
        print(f"[QUEUE_AUDIT] artifacts={self.folder}", flush=True)
        self.stream.close()


def write_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def report(summary):
    return ("# Observational queue/dropout diagnostic\n\n"
            "## Observations\n\n```json\n" + json.dumps({k: v for k, v in summary.items() if k != "native_summary"}, indent=2)
            + "\n```\n\n## Plausible explanations\n\n"
            "Small operational arrivals could leave queues near zero. Assigned dropout can lower accepted-per-invitation rates. "
            "Assess the recorded distributions before accepting either explanation.\n\n"
            "## Explanations not established\n\n"
            "A positive queue term does not establish a changed decision. Exact shadow differences describe the same state only. "
            "One partition does not establish superiority, starvation, causal learning effects or automatic tuning.\n\n"
            "## Missing evidence\n\n"
            "Skipped shadow rounds are unknown. No counterfactual long-run queue intervention or test evaluation is included. "
            "Candidate opportunities depend on method reports; feasible opportunities use production E_i, with no metadata. "
            "True dropout tiers were read only after feedback. Terminal outcomes are exclusive; flags can overlap. "
            "Empty candidate rounds are excluded from queue fraction/all-zero denominators.\n")


def git_output(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def source_identity():
    root = Path(git_output("rev-parse", "--show-toplevel")).resolve()
    if Path(fcs.__file__).resolve() != root / "src/fcs/__init__.py":
        raise RuntimeError("imported fcs does not resolve to this checkout")
    files = [run.PACKAGE / n for n in run.CODE_FILES] + [Path(__file__)]
    return {"branch": git_output("branch", "--show-current"), "head": git_output("rev-parse", "HEAD"),
            "dirty_paths": git_output("status", "--porcelain").splitlines(),
            "imported_package": str(Path(fcs.__file__).resolve()), "runner": str(Path(run.__file__).resolve()),
            "behavior_files_sha256": {str(p): sha256_file(p) for p in files},
            "production_code_sha256": run.code_sha256(), "python": sys.version,
            "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform()}


def prepare(config):
    settings = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    base = run.load_study(Path(settings["base_config"]))
    if (base.clients, base.clients_per_round, base.rounds, base.dropout_mean) != (300, 10, 300, .3):
        raise ValueError("base study is not the frozen 300-client study")
    if set(base.tasks) != {"cifar10", "femnist"}:
        raise ValueError("base must contain exactly CIFAR-10 and FEMNIST")
    study = run.Study(**{**asdict(base), "study_id": "queue-audit-29001-v1", "output_root": settings["output_root"],
                        "tasks": {k: {**v, "alphas": [.1]} for k, v in base.tasks.items()},
                        "alphas": [.1], "partitions": [settings["partition"]], "methods": ["random", "ga"],
                        "pressures": ["moderate"]}).validate()
    if settings["partition"] != 29001 or settings["epsilon"] != 1e-12 or settings["enumeration_cap"] != 10000:
        raise ValueError("this diagnostic has a prospectively fixed partition, epsilon and enumeration cap")
    # The base config is frozen separately: changing it requires a new audit identity.
    if sha256_file(Path(settings["base_config"])) != settings["base_config_sha256"]:
        raise ValueError("base configuration changed after preparation")
    collisions = []
    for root in (Path("experimental-revision/results"), Path("outputs")):
        for path in root.rglob("identity.json"):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                if item.get("run", {}).get("partition") == settings["partition"]:
                    collisions.append(str(path))
            except (OSError, ValueError):
                raise RuntimeError(f"cannot verify seed freshness: {path}")
    if collisions:
        raise ValueError(f"reserved partition already used: {collisions}")
    missing = []
    data_identity = {}
    for task, values in study.tasks.items():
        folder = Path(values["data"])
        for name in ("manifest.json", "data.npz"):
            if not (folder / name).is_file():
                missing.append(str(folder / name))
        if (folder / "manifest.json").is_file():
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            run.check_expected_data(study, task, manifest["content_sha256"])
            if manifest.get("task") != task or not manifest.get("file_sha256"):
                raise ValueError(f"{folder}: incomplete/wrong prepared-data identity")
            data_identity[task] = {"manifest_sha256": sha256_file(folder / "manifest.json"),
                                   "recorded_content_sha256": manifest["content_sha256"],
                                   "recorded_file_sha256": manifest["file_sha256"]}
    for name in ("environment.json", "upload_variation.npz"):
        if not (run.ENVIRONMENT.parent / name).is_file():
            missing.append(str(run.ENVIRONMENT.parent / name))
    if not any(str(run.ENVIRONMENT.parent) in p for p in missing):
        run.verify_traces(run.ENVIRONMENT.parent)
    if Path(study.output_root).exists():
        raise FileExistsError(f"preserving existing output root: {study.output_root}; resume is unsupported")
    return settings, study, {"runs": run.plan(study), "missing_inputs": missing, "data": data_identity,
                              "preparation": settings["preparation"],
                              "config_sha256": sha256_file(Path(config)), "source": source_identity(),
                              "no_test_evaluation": True, "test_split_constructed": False}


def load_train_val(study, spec, device):
    """Verify full-file bytes but never decode, tensorize or evaluate the test split."""
    folder = Path(study.tasks[spec["task"]]["data"])
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if sha256_file(folder / "data.npz") != manifest["file_sha256"]:
        raise RuntimeError("prepared file does not match manifest")
    run.check_expected_data(study, spec["task"], manifest["content_sha256"])
    with np.load(folder / "data.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in ("train_x", "train_y", "val_x", "val_y")}
    return TaskData(TASKS[spec["task"]], arrays, device, manifest["content_sha256"], splits=("train", "val"))


def child_run(study, spec, settings, folder, manifest):
    observer = None
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        device = run.choose_device(settings["device"])
        manifest = {**manifest, "run": spec, "device": str(device),
                    "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
        write_json(Path(folder) / "manifest.json", manifest)
        observer = QueueObserver(folder, settings)
        data = load_train_val(study, spec, device)
        observer.check_limits()
        run.run_one(study, spec, data, observer=observer, evaluate_test=False)
    except BaseException as error:
        write_json(Path(folder) / "status.json", {"state": "failed", "error": repr(error),
                   "rounds_complete": len(observer.rows) if observer is not None else 0})
        if observer is not None:
            observer.stream.close()
        raise


def current_rss_mib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024
    except FileNotFoundError:
        pass
    return 0.0


def compare_pairs(root, specs):
    result = {}
    for task in ("cifar10", "femnist"):
        rows = {s["method"]: json.loads((root / s["run_id"] / "summary.json").read_text())
                for s in specs if s["task"] == task}
        pairing = [json.loads((root / s["run_id"] / "pairing.json").read_text()) for s in specs if s["task"] == task]
        if pairing[0] != pairing[1]:
            raise RuntimeError("paired exogenous identities differ")
        a, b = (rows[k] for k in ("random", "ga"))
        result[task] = {"label": "one-partition descriptive AUSR minus Random; no significance/causal claim",
                        "accepted_difference": b["native_summary"]["accepted"] - a["native_summary"]["accepted"],
                        "mean_accepted_updates_difference": b["mean_accepted_updates"] - a["mean_accepted_updates"],
                        "tier_gaps": {m: rows[m]["high_minus_low"] for m in rows}}
    write_json(root / "summary.json", result)
    (root / "report.md").write_text("# Random versus AUSR descriptive comparison\n\n```json\n"
                                    + json.dumps(result, indent=2) + "\n```\n\n"
                                    "See each run's report for observations, explanations and missing evidence.\n")
    print("[QUEUE_AUDIT] paired comparison " + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "execute"))
    parser.add_argument("--config", type=Path, default=Path("experimental-revision/configs/queue_audit.yaml"))
    args = parser.parse_args()
    settings, study, manifest = prepare(args.config)
    if args.action == "plan":
        print(json.dumps({**manifest, "limits": {k: settings[k] for k in (
            "wall_seconds_per_run", "wall_seconds_total", "memory_mib_per_run")}}, indent=2))
        return
    if manifest["missing_inputs"]:
        raise FileNotFoundError("Required prepared inputs missing: " + ", ".join(manifest["missing_inputs"]))
    root = Path(study.output_root)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "manifest.json", manifest)
    (root / "resolved_config.yaml").write_text(yaml.safe_dump({"study": asdict(study), "audit": settings}))
    write_json(root / "status.json", {"state": "running", "completed_runs": 0})
    started = time.perf_counter()
    for i, spec in enumerate(manifest["runs"]):
        folder = root / spec["run_id"]
        folder.mkdir()
        write_json(folder / "manifest.json", {**manifest, "run": spec})
        (folder / "resolved_config.yaml").write_text((root / "resolved_config.yaml").read_text())
        write_json(folder / "status.json", {"state": "starting", "rounds_complete": 0})
        process = mp.get_context("spawn").Process(target=child_run, args=(study, spec, settings, str(folder), manifest))
        process.start()
        began, exceeded = time.perf_counter(), None
        while process.is_alive():
            process.join(timeout=.2)
            if time.perf_counter() - began > settings["wall_seconds_per_run"]:
                exceeded = "per-run wall-time limit"
            elif time.perf_counter() - started > settings["wall_seconds_total"]:
                exceeded = "total wall-time limit"
            elif current_rss_mib(process.pid) > settings["memory_mib_per_run"]:
                exceeded = "RSS memory limit"
            if exceeded:
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
                try:
                    previous = json.loads((folder / "status.json").read_text())
                except (ValueError, OSError):
                    previous = {"rounds_complete": "unknown; inspect flushed rounds.jsonl"}
                write_json(folder / "status.json", {**previous, "state": "stopped_limit", "reason": exceeded})
                break
        if process.exitcode != 0 or exceeded:
            write_json(root / "status.json", {"state": "stopped", "completed_runs": i, "stopped_run": spec,
                                               "reason": exceeded or f"child exit {process.exitcode}"})
            raise SystemExit("Stopped with partial artifacts preserved; no automatic restart or seed replacement.")
        write_json(root / "status.json", {"state": "running", "completed_runs": i + 1})
    compare_pairs(root, manifest["runs"])
    write_json(root / "status.json", {"state": "complete", "completed_runs": 4})


if __name__ == "__main__":
    main()
