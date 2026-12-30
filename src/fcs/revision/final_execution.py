"""Atomic final runs. Imported only by explicit execution, never bundle planning."""
from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from . import final_design as d, run, bee_replication as rep
from . import cache_reporting, cache_audit
from .coverage_information import adjusted_clients, InformationPolicy
from .final_methods import pipeline, information_mode
from .reference_timing import clone_with_globals, validate_timings
from .policies import AcceptedQueuePolicy, similarity_matrix
from .search import GroupProblem
from .queue_audit import shadow_check
from ..deadlines import ResourceReservation, evaluate_deadline_group


def configure(device):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch")
    torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable")
    # No autocast or GradScaler is introduced. Model/input arithmetic remains FP32.
    return torch.device(device)


def environment_metadata(device):
    import importlib.metadata
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    cpu_model=platform.processor()
    if not cpu_model and Path("/proc/cpuinfo").exists():
        cpu_model=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),None)
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "driver": driver,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if str(device) == "cuda" else platform.processor(),
        "platform": platform.platform(), "cpu_count": os.cpu_count(), "cpu_model":cpu_model,
        "ram_bytes":os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES") if hasattr(os,"sysconf") else None,
        "packages":{p:importlib.metadata.version(p) for p in ("numpy","torch","PyYAML","matplotlib")},
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "amp": torch.is_autocast_enabled(),
        "tf32": bool(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32),
        "deterministic_errors_enabled":torch.are_deterministic_algorithms_enabled()}


def make_block(study, spec, data, partition):
    original_key = run.keyed_seed
    def keyed(*parts):
        if parts[0] == "revision-block":
            return spec["seeds"][parts[2]]
        return original_key(*parts)
    body = clone_with_globals(run.build_block, {"dirichlet_partition": lambda *a, **kw: partition, "keyed_seed": keyed})
    return body(study, spec, data.spec, data.labels)


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class Observer:
    """Full post-decision audit, without changing queues or accessing new gradients."""
    def __init__(self, folder, context, base, identity):
        self.folder, self.context, self.base, self.identity = Path(folder), context, base, identity
        self.rows, self.snapshot, self.versions, self.version = [], {}, {}, 0
        self.started=time.perf_counter()
        self.stream = (self.folder / "rounds.jsonl").open("x")
        self.overhead, self.last_probe, self.last_provenance = 0., 0., 0.

    def check_limits(self):
        pass  # Parent budgets whole atomic runs; interruption remains incomplete.

    def start(self, study, spec, block, policy, initial_state=None):
        started=time.perf_counter()
        self.study, self.spec, self.policy = study, spec, policy
        self.ids = tuple(base_id for base_id in self.base.partition.client_ids)
        self.clients = {c: dict(client=c, tier=self.base.dropout.tiers[c],
            dropout_probability=self.base.dropout.probability(c), online=0, feasible=0, candidates=0,
            invited=0, accepted=0, accepted_examples=0) for c in self.ids}
        # Hidden tiers in this observer are never exposed to a policy.
        from .coverage_information import model_digest
        pair = {"seeds": spec["seeds"], "partition_sha256": self.base.partition.sha256,
            "initial_model_sha256": model_digest(initial_state), "environment_mapping_sha256": d.digest(self.base.environment.mapping_record()),
            "dropout_mapping": self.base.dropout.mapping_record(), "client_ids": list(self.ids),
            "deadline": asdict(self.base.deadline), "payload_bytes": self.base.payload, "head_payload_bytes": self.base.head_payload}
        d.write(self.folder / "pairing.json", pair)
        self.overhead+=time.perf_counter()-started

    def before_selection(self, policy):
        started=time.perf_counter()
        # The reused Pipeline stamps selected probes with this observer-owned
        # protocol clock, exactly as the executed pilot's observer did.
        self.context.round_id += 1
        self.snapshot = {}
        if isinstance(policy, AcceptedQueuePolicy):
            self.snapshot = {"queue": policy.queue.copy(), "acceptance": policy.acceptance.copy()}
            policy._queue_audit_snapshot = self.snapshot
        self.overhead+=time.perf_counter()-started

    def round_end(self, **kw):
        started = time.perf_counter()
        p, r = kw["policy"], kw["round_record"]
        t, candidates = r["round"], tuple(sorted(kw["candidates"]))
        selected, accepted = tuple(kw["decision"].final_group), tuple(sorted(kw["trained"]))
        cached = self.context.arm == "abc_cached"
        before = getattr(p, "cache_before", {}) if cached else {}
        costs = self.context.actual_clients
        def feasible(ids, source):
            reservations = {c: ResourceReservation(c, True, source[c].compute_seconds, source[c].upload_seconds) for c in ids}
            return evaluate_deadline_group(tuple(ids), reservations, self.base.deadline, metadata_seconds=0).feasible
        common = [c for c in kw["online"] if feasible((c,), self.base.clients)]
        combined = [c for c in kw["online"] if feasible((c,), costs)]
        for name, members in (("online", kw["online"]), ("feasible", common), ("candidates", candidates), ("invited", selected), ("accepted", accepted)):
            for c in members:
                self.clients[c][name] += 1
        for c, value in kw["trained"].items():
            self.clients[c]["accepted_examples"] += value.examples
        if set(accepted) != {o.client_id for o in kw["outcomes"] if o.accepted}:
            raise RuntimeError("accepted/outcome mismatch")
        q = None
        if isinstance(p, AcceptedQueuePolicy):
            previous, prob = self.snapshot["queue"], self.snapshot["acceptance"]
            credit_mode = "invited" if p.credit == "selection" else "accepted"
            credit = np.array([c in (selected if credit_mode == "invited" else accepted) for c in p.ids], float)
            if not np.allclose(p.queue, np.maximum(0, previous+p.arrivals-credit), atol=1e-12, rtol=0):
                raise RuntimeError("queue credit mismatch")
            raw = np.array([self.study.request_rate if c in kw["online"] else 0 for c in p.ids])
            if np.any(p.arrivals < -1e-12) or np.any(p.arrivals > raw+1e-12):
                raise RuntimeError("operational arrival outside raw requests")
            ref = self.snapshot.get("reference")
            validate_timings(p._reference_timing)
            reference = None if ref is None else {"converged": ref.converged, "iterations": ref.iterations,
                "gap": ref.optimality_gap, "probabilities": ref.final_probabilities.tolist(),
                "groups": [list(g.client_ids) for g in self.snapshot["reference_groups"]],
                "predicted_service": ref.predicted_service.tolist()}
            if ref is not None and np.any(ref.predicted_service+1e-12 < p.arrivals):
                raise RuntimeError("reference witness does not support arrivals")
            if ref is not None:
                weights=ref.final_probabilities
                reconstructed=np.zeros(len(p.ids))
                reservations={c:ResourceReservation(c,True,costs[c].compute_seconds,costs[c].upload_seconds) for c in candidates}
                if np.any(weights < -1e-12) or abs(weights.sum()-1)>1e-10:raise RuntimeError("reference simplex invalid")
                for weight,group in zip(weights,self.snapshot["reference_groups"]):
                    if not evaluate_deadline_group(group.client_ids,reservations,self.base.deadline,metadata_seconds=kw["metadata_seconds"]).feasible:
                        raise RuntimeError("reference contains infeasible group")
                    for c in group.client_ids:reconstructed[p.position[c]]+=weight*prob[p.position[c]]
                if not np.allclose(reconstructed,ref.predicted_service,atol=1e-10,rtol=0):raise RuntimeError("reference service reconstruction failed")
            e = kw["decision"].evidence
            q = {"client_order": list(p.ids), "before": previous.tolist(), "after": p.queue.tolist(),
                "acceptance_before": prob.tolist(), "arrivals": p.arrivals.tolist(), "raw_requests": raw.tolist(),
                "raw_total": float(raw.sum()), "operational_total": float(p.arrivals.sum()), "withheld_total": float((raw-p.arrivals).sum()),
                "credit_mode": credit_mode, "credit": credit.tolist(), "coverage": e["coverage"],
                "queue_service": e["queue_service"], "objective": e["final_fitness"], "reference": reference}
            at=[p.position[c] for c in candidates]
            vectors=np.stack([p.decision_vectors[c] for c in candidates]) if candidates else np.zeros((0,1))
            problem=GroupProblem(candidates,similarity_matrix(vectors),previous[at],prob[at],
                [costs[c].compute_seconds for c in candidates],[costs[c].upload_seconds for c in candidates],
                self.base.deadline,kw["metadata_seconds"],p.coverage_weight)
            used=problem.score(tuple(candidates.index(c) for c in selected))
            if abs(used.fitness-e["final_fitness"])>1e-9:raise RuntimeError("observed objective differs from actual decision inputs")
            q["shadow"]=shadow_check(problem,selected,10000)
            if abs(e["final_fitness"]-e["coverage"]-e["queue_service"]) > 1e-9 or e["abc_score_requests"] > 128 or e["final_fitness"] < e["greedy_fitness"]-1e-12:
                raise RuntimeError("ABC objective/budget/incumbent failed")
            p._queue_audit_snapshot = None
        request, metadata = kw["request"], kw["metadata"]
        report_size = self.base.head_payload if request.kind == "gradient_probe" else request.payload_bytes_each
        received = sum(v.receipt_status == "valid_report_received" for v in metadata.client_results.values()) if metadata else 0
        probe_ids = selected if cached else request.client_ids if request.kind == "gradient_probe" else ()
        receipt = getattr(p, "last_receipt", {}) if cached else {}
        coverage_cache = {"mode": self.context.arm, "available_before": before if cached else None,
            "newly_received": receipt.get("received", []), "first_time_entries": receipt.get("first_time", []),
            "receipt_provenance": receipt.get("provenance", {}), "denominator": len(candidates) if q is not None else None,
            "definition": ("zero similarity score only; cache/probes and costs retained" if self.spec["method"]=="abc_zero_coverage" else
                "nonnegative cosine, masked unknown rows/columns, all-candidate denominator" if cached else
                "current final-head gradient nonnegative cosine, all-candidate denominator" if q else None)}
        self.versions[t] = self.version
        correction = cache_reporting.round_details(t, before, candidates, selected, accepted, self.versions, cached)
        self.version += bool(accepted)
        r.update(run_id=self.spec["run_id"], task=self.spec["task"], arm=self.spec["arm"], block=self.spec["block"],
            policy_algorithm_seed=p.seed,
            simulated_round_start_seconds=(t-1)*self.study.round_seconds,
            nominal_dispatch_seconds=(t-1)*self.study.round_seconds+kw["metadata_seconds"]+self.base.deadline.scheduler_reserve_seconds,
            host_elapsed_seconds=time.perf_counter()-self.started,
            online_ids=list(kw["online"]), independently_feasible_ids=common,
            online_count=len(kw["online"]), independently_feasible_count=len(common), candidate_count=len(candidates),
            combined_payload_independently_feasible_ids=combined, candidate_ids=list(candidates),
            outcomes=[asdict(o) for o in kw["outcomes"]], accepted_examples=sum(v.examples for v in kw["trained"].values()),
            reports_requested=list(request.client_ids), report_kind=request.kind,
            queue=q, coverage_cache=coverage_cache, cache_reporting=correction,
            search_module=dict(kw["decision"].evidence), reference_timing=getattr(p, "_reference_timing", None),
            fallback_occurred=False, fallback_reason="native feasible group; fixed reserve; no second admission",
            scheduler_reserve_exceeded=r["scheduler_host_seconds"] > self.base.deadline.scheduler_reserve_seconds,
            keyed_dropout_uniform_after_feedback={c:self.base.dropout.uniform(t,c) for c in selected},
            costs={"report_requested_payload_bytes": len(request.client_ids)*report_size,
                "report_full_received_payload_bytes": received*report_size,
                "resource_metadata_requested_bytes": len(request.client_ids)*report_size if request.kind == "resource" else 0,
                "coverage_report_requested_bytes": len(request.client_ids)*report_size if request.kind == "gradient_probe" else 0,
                "report_phase_seconds": kw["metadata_seconds"],
                "report_timing": {c:asdict(v) for c,v in metadata.client_results.items()} if metadata else {},
                "probe_modeled_client_compute_seconds": sum(self.context.task.probe_seconds*self.base.clients[c].computation_multiplier for c in probe_ids),
                "probe_host_seconds": self.context.probe_host_seconds-self.last_probe,
                "probe_provenance_diagnostic_seconds": self.context.provenance_seconds-self.last_provenance,
                "update_reserved_payload_bytes": len(selected)*self.base.payload,
                "update_received_payload_bytes": len(accepted)*self.base.payload,
                "piggyback_reserved_bytes": len(selected)*self.base.head_payload if cached else 0,
                "piggyback_received_bytes": len(accepted)*self.base.head_payload if cached else 0,
                "selected_planned_compute_seconds": {c:costs[c].compute_seconds for c in selected},
                "selected_planned_upload_seconds": {c:costs[c].upload_seconds for c in selected},
                "selected_realised_upload_seconds": {c:costs[c].upload_seconds*self.base.environment.upload_slowdown(c,t) for c in selected},
                "fixed_scheduler_reserve_seconds": self.base.deadline.scheduler_reserve_seconds,
                "actual_wire_bytes": None})
        reservations={c:ResourceReservation(c,True,costs[c].compute_seconds,costs[c].upload_seconds) for c in candidates}
        if not evaluate_deadline_group(selected,reservations,self.base.deadline,metadata_seconds=kw["metadata_seconds"]).feasible:
            raise RuntimeError("infeasible final dispatch")
        cursor=kw["metadata_seconds"]+self.base.deadline.scheduler_reserve_seconds+max((costs[c].compute_seconds for c in selected),default=0.)
        for outcome in kw["outcomes"]:
            cursor+=r["costs"]["selected_realised_upload_seconds"][outcome.client_id]
            if abs(cursor-outcome.unconstrained_completion_seconds)>1e-8:raise RuntimeError("combined payload completion mismatch")
        addable=[c for c in candidates if c not in selected and evaluate_deadline_group(tuple(sorted((*selected,c))),
            reservations,self.base.deadline,metadata_seconds=kw["metadata_seconds"]).feasible]
        r["static_underfilling"]={"group_size":len(selected),"unfilled_count_slots":self.study.clients_per_round-len(selected),
            "single_addition_feasible_ids":addable,
            "positive_prior_queue_service_ids":[c for c in addable if q["before"][p.position[c]]*q["acceptance_before"][p.position[c]]>1e-12] if q else None,
            "definition":"post-decision static feasibility diagnostic only; never refill or feed back"}
        self.last_probe, self.last_provenance = self.context.probe_host_seconds, self.context.provenance_seconds
        r["diagnostic_seconds"] = time.perf_counter()-started
        self.overhead += r["diagnostic_seconds"]+r["costs"]["probe_provenance_diagnostic_seconds"]
        self.rows.append(r)
        io = time.perf_counter()
        self.stream.write(json.dumps(r, sort_keys=True, allow_nan=False)+"\n"); self.stream.flush()
        d.write(self.folder / "status.json", {"state":"running", "rounds_complete":len(self.rows)})
        self.overhead += time.perf_counter()-io
        if t % 25 == 0:
            print(f"{self.spec['run_id']} {t}/300 accepted={sum(len(x['accepted']) for x in self.rows)}", flush=True)

    def finish(self, native):
        started=time.perf_counter()
        self.stream.close()
        if len(self.rows) != self.study.rounds or native["test_rounds_averaged"] or native["final_test"] is not None:
            raise RuntimeError("incomplete training horizon or forbidden intermediate test")
        if native["accepted_counts"] != {c:v["accepted"] for c,v in self.clients.items()} or native["eligible_counts"] != {c:v["feasible"] for c,v in self.clients.items()}:
            raise RuntimeError("native counts disagree with individual records")
        correction = cache_reporting.corrected_summary(self.rows, self.ids, self.context.arm == "abc_cached")
        clients = list(self.clients.values())
        for c in clients:
            for name, numerator, denominator in (("accepted_per_feasible", "accepted", "feasible"), ("invitation_per_feasible", "invited", "feasible"), ("accepted_per_invitation", "accepted", "invited")):
                c[name] = cache_audit.ratio(c[numerator], c[denominator])
        tiers = []
        for tier in ("low", "medium", "high"):
            members = [v for v in clients if v["tier"] == tier]
            row = {"tier":tier, **{k:sum(v[k] for v in members) for k in ("online", "feasible", "candidates", "invited", "accepted", "accepted_examples")}}
            for name,numerator,denominator in (("accepted_per_feasible","accepted","feasible"),("accepted_per_invitation","accepted","invited")):
                row[name] = cache_audit.ratio(row[numerator],row[denominator])
            tiers.append(row)
        csv_write(self.folder / "client_summary.csv", clients); csv_write(self.folder / "tier_summary.csv", tiers)
        costs = {k:sum(r["costs"][k] for r in self.rows) for k,v in self.rows[0]["costs"].items() if type(v) in (float,int)}
        summary = {"run":self.spec, "native_summary":native, "training_rounds_complete":len(self.rows), "invariants_passed":True,
            "tiers":tiers, **correction, "cost_totals":costs, "diagnostic_seconds":self.overhead,
            "scheduler_timing_seconds":rep.distributions(r["scheduler_host_seconds"] for r in self.rows),
            "reference_timing_seconds":{k:rep.distributions(r["reference_timing"][k] for r in self.rows)
                for k in ("reference_construction_seconds","reference_solver_seconds","reference_other_seconds","reference_total_seconds")} if all(r["reference_timing"] for r in self.rows) else None,
            "validation_auc":None, "validation_auc_definition":"not defined in inherited recipe; not introduced",
            "exclusive_failures":{k:sum(o["status"]==k for r in self.rows for o in r["outcomes"]) for k in ("dropout","availability_failed","late_return")},
            "overlapping_failure_flags":{k:sum(o[k] for r in self.rows for o in r["outcomes"]) for k in ("dropout","availability_failed","deadline_miss","late_return")},
            "test_evaluations":0, "final_test":None}
        queues=[r["queue"] for r in self.rows if r["queue"] is not None]
        summary["arrivals"]={k:sum(q[k] for q in queues) for k in ("raw_total","operational_total","withheld_total")} if queues else None
        if queues:
            raw=np.sum([q["raw_requests"] for q in queues],axis=0)
            operational=np.sum([q["arrivals"] for q in queues],axis=0)
            counts=np.array([native["accepted_counts"][c] for c in queues[0]["client_order"]])
            summary["accepted_accounting"]={"client_order":queues[0]["client_order"],"raw_requests":raw.tolist(),
                "operational_targets":operational.tolist(),"accepted":counts.tolist(),
                "raw_signed_balance":(raw-counts).tolist(),"operational_signed_balance":(operational-counts).tolist(),
                "withheld":(raw-operational).tolist(),"note":"accepted-outcome signed ledgers, not reflected Q; invitation variant Q uses invitation credit"}
        else:summary["accepted_accounting"]=None
        summary["reference_nonconverged_rounds"]=sum(q["reference"] is not None and not q["reference"]["converged"] for q in queues) if queues else None
        summary["abc_activity"]={"improved_rounds":sum(r["search_module"]["final_fitness"]>r["search_module"]["greedy_fitness"]+1e-12 for r in self.rows),
            "score_requests":sum(r["search_module"]["abc_score_requests"] for r in self.rows)} if isinstance(self.policy,InformationPolicy) else None
        summary["search_timing_seconds"]={k:rep.distributions(r["search_module"][k] for r in self.rows)
            for k in ("greedy_seconds","abc_seconds")} if isinstance(self.policy,InformationPolicy) else None
        summary["reporting_finalization_seconds"]=time.perf_counter()-started
        summary["diagnostic_seconds"]+=summary["reporting_finalization_seconds"]
        summary["diagnostic_scope"]="observer calculations/round serialization, probe provenance and final report preparation; excludes own final JSON/status serialization; enclosed by parent host time, never added to it"
        d.write(self.folder / "summary.json",summary)


def perform(bundle, folder, spec, device, session_identity):
    """Called only in a new explicit run subprocess. No checkpoints/mixed attempts."""
    started = time.perf_counter()
    bundle, folder = Path(bundle), Path(folder)
    manifest = d.verify_bundle(bundle)
    if run.PACKAGE.resolve()!=(bundle/"src/fcs").resolve():
        raise RuntimeError("imported fcs is not the verified writable bundle; set PYTHONPATH=src")
    device = configure(device)
    metadata = environment_metadata(device)
    d.write(folder/"environment.json",metadata)
    identity = {"bundle_identity":manifest["identity"], "run":spec, "environment":metadata,
                "imported_package_path":str(run.PACKAGE.resolve()),
                "session":session_identity}
    d.write(folder/"identity.json",identity)
    config = d.read(bundle/"config.json")
    study = run.Study(**config["study"])
    study = replace(study, dropout_mean=spec["dropout"], test_last_rounds=1)
    data = run.load_task(spec["task"], Path(study.tasks[spec["task"]]["data"]), device)
    partition = load_partition(bundle,spec)
    base = make_block(study,spec,data,partition)
    context = pipeline(spec["method"],base)
    context.task = data.spec
    context.actual_clients = adjusted_clients(base,data.spec,context.arm)
    block = replace(base, clients=context.actual_clients)
    observer = Observer(folder,context,base,identity)
    try:
        context.execute(study,spec,data,block=block,observer=observer)
        # Only after the entire training/validation/logging horizon passed checks.
        d.write(folder/"test_access.json",{"attempted":1,"completed":0,"round":300,"purpose":"single final held-out evaluation"})
        final = context.learner.evaluate(context.state,"test")
        if not np.isfinite(final["accuracy"]) or not np.isfinite(final["loss"]):
            raise RuntimeError("nonfinite final-test result")
        summary = d.read(folder/"summary.json")
        summary.update(test_evaluations=1,final_test=final,child_body_host_seconds=time.perf_counter()-started)
        d.write(folder/"summary.json",summary)
        d.write(folder/"test_access.json",{"attempted":1,"completed":1,"round":300,"purpose":"single final held-out evaluation"})
        d.write(folder/"status.json",{"state":"finalizing","rounds_complete":300})
    except BaseException as e:
        observer.stream.close()
        d.write(folder/"status.json",{"state":"failed","error":repr(e),"rounds_complete":len(observer.rows)})
        raise


def load_partition(bundle,spec):
    from .tasks import Partition
    folder = Path(bundle)/"partitions"/f"{spec['task']}-a{spec['alpha']:g}-b{spec['block']:02d}"
    m = d.read(folder/"manifest.json")
    if m["task"] != spec["task"] or m["alpha"] != spec["alpha"] or m["block"]!=spec["block"] or m["partition"]!=spec["partition"] or m["seed"] != spec["seeds"]["partition"] or d.sha(folder/"indices.npz") != m["indices_sha256"]:
        raise RuntimeError("partition identity/hash mismatch")
    with np.load(folder/"indices.npz",allow_pickle=False) as z:
        ids = tuple(sorted(z.files)); indices={c:z[c] for c in ids}
    if ids!=tuple(f"client_{i:03d}" for i in range(300)):raise RuntimeError("partition must contain exactly the 300 frozen client IDs")
    import hashlib
    h = hashlib.sha256()
    for c in ids:
        a=indices[c]
        if a.dtype != np.int64 or len(a)<20 or np.any(a[:-1]>a[1:]):
            raise RuntimeError("invalid partition indices")
        h.update(c.encode()+a.astype("<i8").tobytes())
    if h.hexdigest()!=m["partition_sha256"] or not np.array_equal(np.sort(np.concatenate(list(indices.values()))),np.arange(m["train_examples"])):
        raise RuntimeError("partition content/conservation mismatch")
    return Partition(ids,indices,m["moved_examples"],m["partition_sha256"])
