"""Resumable, shardable runner: ``python -m fcs.revision.run --config FILE``.

One run is one (task, pressure, alpha, partition, method). All methods of a block
share the partition, initial model, traces, realised uploads, dropout and local
shuffles. Shards split by partition, so a block is never divided across machines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml

from ..baselines import BaselineClient, PolicyFeedback
from ..deadlines import (
    ResourceReservation, evaluate_deadline_group, evaluate_metadata_phase,
    evaluate_update_outcomes, report_upload_seconds,
)
from ..reproducibility import keyed_seed, write_json
from .environment import (
    PRESSURE_QUANTILES, VariableUploadEnvironment, deadline_from_traces, eligibility_counts, tiered_dropout,
    verify_traces,
)
from .loss_utility import (
    DEFAULT_LOSS_QUANTILES, LOSS_REPORT_BYTES, loss_report_transfers, validate_loss_quantiles, validate_loss_weight,
)
from .metrics import fairness, summarize_objective_components, summarize_telemetry
from .policies import AcceptedQueuePolicy, create_policy
from .search import validate_objective_weights
from .tasks import (
    Diverged, Learner, Partition, TaskData, content_sha256, dirichlet_partition, fedavg, head_payload_bytes,
    load_task, payload_bytes,
)

PACKAGE = Path(__file__).resolve().parents[1]
CODE_FILES = (
    "baselines.py", "deadlines.py", "dropout.py", "environment.py", "capacity_reference.py", "planner.py",
    "reproducibility.py", "model.py", "accounting.py", "rounds.py", "federation.py", "revision/search.py", "revision/policies.py", "revision/environment.py",
    "revision/tasks.py", "revision/metrics.py", "revision/loss_utility.py", "revision/run.py",
)
ENVIRONMENT = Path("data/experiment/processed/flhetbench/environment.json")


@dataclass(frozen=True)
class Study:
    study_id: str
    output_root: str
    tasks: dict[str, dict[str, Any]]
    methods: list[str]
    alphas: list[float]
    partitions: list[int]
    pressures: list[str] = field(default_factory=lambda: ["moderate"])
    clients: int = 300
    clients_per_round: int = 10
    rounds: int = 300
    round_seconds: float = 600.0
    dropout_mean: float = 0.3
    upload_variation: bool = True
    scheduler_reserve_seconds: float = 0.74
    report_allowance_seconds: float = 1.5
    batch_size: int = 32
    local_epochs: int = 1
    probe_examples: int = 16
    minimum_client_examples: int = 20
    request_rate: float = 0.1
    coverage_weight: float = 1.0
    queue_weight: float = 1.0
    loss_weight: float = 0.0
    loss_clip_quantiles: list[float] = field(default_factory=lambda: list(DEFAULT_LOSS_QUANTILES))
    method_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    test_last_rounds: int = 10
    master_seed: int = 20261224
    ready: bool = True  # false blocks a study whose settings still wait for the pilot

    def validate(self) -> "Study":
        if len(set(self.partitions)) != len(self.partitions) or not self.partitions:
            raise ValueError("partitions must be distinct and nonempty")
        if not set(self.pressures) <= set(PRESSURE_QUANTILES):
            raise ValueError(f"pressures must come from {sorted(PRESSURE_QUANTILES)}")
        if not 1 <= self.test_last_rounds <= self.rounds or self.clients_per_round > self.clients:
            raise ValueError("invalid round or client counts")
        validate_objective_weights(self.coverage_weight, self.queue_weight)
        validate_loss_weight(self.loss_weight)
        validate_loss_quantiles(self.loss_clip_quantiles)
        for options in self.method_options.values():
            validate_objective_weights(options.get("coverage_weight", self.coverage_weight),
                                       options.get("queue_weight", self.queue_weight))
            validate_loss_weight(options.get("loss_weight", self.loss_weight))
            validate_loss_quantiles(options.get("loss_clip_quantiles", self.loss_clip_quantiles))
        return self

    def settings(self) -> dict[str, Any]:
        """Everything that defines one run's result (not which runs are planned)."""
        skip = {"study_id", "output_root", "methods", "alphas", "partitions", "pressures", "tasks", "ready"}
        return {k: v for k, v in asdict(self).items() if k not in skip}


def load_study(path: Path) -> Study:
    return Study(**yaml.safe_load(path.read_text(encoding="utf-8"))).validate()


def code_sha256() -> str:
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode() + (PACKAGE / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def plan(study: Study) -> list[dict[str, Any]]:
    """Block by block, so an interrupted shard still leaves complete comparisons."""
    return [
        {"task": task, "pressure": pressure, "alpha": alpha, "partition": partition, "method": method,
         "run_id": f"{task}-{pressure}-a{alpha:g}-p{partition:03d}-{method}"}
        for partition in study.partitions for task in study.tasks for pressure in study.pressures
        for alpha in study.tasks[task].get("alphas", study.alphas) for method in study.methods
    ]


def setting_conflicts(left: Study, right: Study) -> list[str]:
    """Settings that must agree before two studies may be read together."""
    a, b = left.settings(), right.settings()
    found = [f"{key}: {a[key]} / {b[key]}" for key in a if a[key] != b[key]]
    for task in sorted(set(left.tasks) & set(right.tasks)):
        rates = [float(s.tasks[task]["learning_rate"]) for s in (left, right)]
        if rates[0] != rates[1]:
            found.append(f"{task} learning_rate: {rates[0]:g} / {rates[1]:g}")
    return found


@dataclass
class Block:
    """Everything the methods of one paired block share."""
    environment: VariableUploadEnvironment
    dropout: Any
    partition: Partition
    clients: dict[str, BaselineClient]
    deadline: Any
    eligible: dict[str, int]
    seeds: dict[str, int]
    payload: int
    head_payload: int


def build_block(study: Study, spec: Mapping[str, Any], data_spec, labels: np.ndarray) -> Block:
    def seed(domain: str, *parts) -> int:
        return keyed_seed("revision-block", study.master_seed, domain, spec["partition"], *parts)

    seeds = {name: seed(name) for name in
             ("traces", "upload", "dropout_tiers", "dropout", "model", "shuffle", "probe", "policy", "reference")}
    seeds["partition"] = seed("partition", spec["task"])
    partition = dirichlet_partition(labels, clients=study.clients, alpha=spec["alpha"],
                                    seed=seeds["partition"], minimum=study.minimum_client_examples)
    model = data_spec.factory()
    payload, head = payload_bytes(model), head_payload_bytes(model)
    environment = VariableUploadEnvironment(
        ENVIRONMENT, partition.client_ids, mapping_seed=seeds["traces"], outcome_seed=seeds["upload"],
        variation_path=ENVIRONMENT.with_name("upload_variation.npz") if study.upload_variation else None)
    dropout = tiered_dropout(partition.client_ids, delta=study.dropout_mean,
                             assignment_seed=seeds["dropout_tiers"], outcome_seed=seeds["dropout"])
    typical = np.ceil(len(labels) / study.clients / study.batch_size) * study.local_epochs * data_spec.batch_seconds
    deadline = deadline_from_traces(
        ENVIRONMENT, payload_bytes=payload, clients_per_round=study.clients_per_round,
        typical_compute_seconds=float(typical), pressure=spec["pressure"],
        reserve=study.scheduler_reserve_seconds, report_allowance=study.report_allowance_seconds,
        period=study.round_seconds)
    clients = {
        c: BaselineClient(c, len(partition.indices[c]), environment.computation_seconds(
            c, train_examples=len(partition.indices[c]), batch_size=study.batch_size,
            local_epochs=study.local_epochs, reference_batch_seconds=data_spec.batch_seconds),
            environment.upload_seconds(c, payload), environment.clients[c].computation_multiplier)
        for c in partition.client_ids}
    eligible = eligibility_counts(environment, {c: v.compute_seconds for c, v in clients.items()},
                                  {c: v.upload_seconds for c, v in clients.items()}, deadline,
                                  study.rounds, study.round_seconds)
    return Block(environment, dropout, partition, clients, deadline, eligible, seeds, payload, head)


def run_one(study: Study, spec: Mapping[str, Any], data: TaskData, *, block: Block | None = None,
            progress=None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    started = time.perf_counter()
    task = data.spec
    block = block or build_block(study, spec, task, data.labels)
    environment, deadline, clients, ids = block.environment, block.deadline, block.clients, block.partition.client_ids
    learner = Learner(data, block.partition, batch_size=study.batch_size, local_epochs=study.local_epochs,
                      learning_rate=float(study.tasks[spec["task"]]["learning_rate"]),
                      probe_examples=study.probe_examples, probe_seed=block.seeds["probe"],
                      model_seed=block.seeds["model"])
    policy = create_policy(
        spec["method"], tuple(clients.values()), keyed_seed(block.seeds["policy"], "policy"),
        clients_per_round=study.clients_per_round, request_rate=study.request_rate,
        coverage_weight=study.coverage_weight, queue_weight=study.queue_weight,
        loss_weight=study.loss_weight, loss_clip_quantiles=study.loss_clip_quantiles,
        reference_seed=block.seeds["reference"] % 2**32,
        options=study.method_options.get(spec["method"]))
    uses_loss = isinstance(policy, AcceptedQueuePolicy) and policy.loss_weight > 0
    state = learner.state()
    initial_model_sha256 = content_sha256({name: tensor.cpu().numpy() for name, tensor in state.items()})
    accepted_count = {c: 0 for c in ids}
    eligible_count = dict.fromkeys(ids, 0)
    totals = dict.fromkeys(("invited", "accepted", "dropout", "availability_failed", "late",
                            "deadline_misses", "nonempty_rounds", "rounds_with_a_miss", "accepted_examples",
                            "reports", "reserve_exceeded_rounds"), 0)
    scheduler_seconds, rounds, tests = [], [], []
    initial = learner.evaluate(state, "val")

    for round_id in range(1, study.rounds + 1):
        now = (round_id - 1) * study.round_seconds
        status = {c: environment.current_status(c, now) for c in ids}
        online = tuple(c for c in ids if status[c] == "eligible")
        for c in online:
            # Any online client with E_i > 0 meets the fixed singleton resource limits.
            eligible_count[c] += block.eligible[c] > 0
        request = policy.declare_reports(round_id, online, study.clients_per_round)

        # Reports: modelled time on the shared uplink, before the group is chosen.
        size = block.head_payload if request.kind == "gradient_probe" else request.payload_bytes_each
        if uses_loss:
            size += LOSS_REPORT_BYTES
        metadata_seconds, reporters = 0.0, set(online)
        gradient_report_upload_seconds = 0.0
        gradient_report_attempted_bytes = gradient_report_valid_bytes = 0
        loss_attempted_bytes = loss_valid_bytes = loss_wire_bytes = 0
        loss_upload_seconds = 0.0
        if request.client_ids:
            def work(c):
                multiplier = environment.clients[c].computation_multiplier
                if request.kind == "gradient_probe":
                    return task.probe_seconds * multiplier
                if request.kind == "current_full_loss":
                    return np.ceil(clients[c].num_examples / study.batch_size) * task.forward_seconds * multiplier
                return 0.0
            metadata = evaluate_metadata_phase(
                client_ids=request.client_ids, round_start_status=status,
                compute_seconds={c: float(work(c)) for c in request.client_ids},
                upload_seconds={c: report_upload_seconds(size, environment.clients[c].upload_kib_per_second)
                                for c in request.client_ids},
                cutoff_seconds=deadline.metadata_cutoff_seconds,
                scheduler_reserve_seconds=deadline.scheduler_reserve_seconds,
                current_status_at=lambda c, t: environment.current_status(c, now + t),
                interval_available=lambda c, a, b: environment.interval_available(c, now + a, now + b))
            metadata_seconds = min(metadata.reserved_phase_seconds, deadline.metadata_cutoff_seconds)
            reporters = set(metadata.valid_report_client_ids)
            totals["reports"] += len(request.client_ids)
            if request.kind == "gradient_probe":
                gradient_report_upload_seconds = max(0.0, metadata_seconds - metadata.parallel_compute_seconds)
                gradient_report_attempted_bytes = size * metadata.attempted_count
                gradient_report_valid_bytes = size * metadata.valid_report_count
                if uses_loss:
                    loss_attempted_bytes = LOSS_REPORT_BYTES * metadata.attempted_count
                    loss_valid_bytes = LOSS_REPORT_BYTES * metadata.valid_report_count
                    loss_wire_bytes, loss_upload_seconds = loss_report_transfers(metadata, size)
        dispatch = now + metadata_seconds + deadline.scheduler_reserve_seconds
        candidates = {}
        for c in online:
            alone = {c: ResourceReservation(c, True, clients[c].compute_seconds, clients[c].upload_seconds)}
            if (c in reporters and environment.current_status(c, dispatch) == "eligible"
                    and evaluate_deadline_group((c,), alone, deadline, metadata_seconds=metadata_seconds).feasible):
                candidates[c] = clients[c]
        reports: Mapping[str, Any] = {}
        probe_losses: dict[str, float] | None = {} if uses_loss else None
        if request.kind == "gradient_probe":
            if uses_loss:
                reports = learner.head_gradients(sorted(candidates), state, probe_losses=probe_losses)
            else:
                reports = learner.head_gradients(sorted(candidates), state)
        elif request.kind == "current_full_loss":
            reports = learner.losses(sorted(candidates), state)

        clock = time.perf_counter()
        if uses_loss:
            decision = policy.prepare_selection(round_id, candidates, reports, deadline, metadata_seconds,
                                                probe_losses=probe_losses)
        else:
            decision = policy.prepare_selection(round_id, candidates, reports, deadline, metadata_seconds)
        elapsed = time.perf_counter() - clock
        group = tuple(sorted(decision.final_group))
        planned = {c: ResourceReservation(c, True, v.compute_seconds, v.upload_seconds) for c, v in candidates.items()}
        if not evaluate_deadline_group(group, planned, deadline, metadata_seconds=metadata_seconds).feasible:
            raise RuntimeError(f"{spec['method']} chose an infeasible group")

        # The service clock always charges the full scheduler reserve, so results do
        # not depend on how fast the simulating computer is.
        realised = {c: ResourceReservation(c, True, clients[c].compute_seconds,
                                           clients[c].upload_seconds * environment.upload_slowdown(c, round_id))
                    for c in group}
        outcomes = evaluate_update_outcomes(
            group=group, reservations=realised, metadata_seconds=metadata_seconds,
            scheduler_seconds=deadline.scheduler_reserve_seconds, deadline_seconds=deadline.service_deadline_seconds,
            dropped={c: block.dropout.dropped(round_id, c) for c in group},
            interval_available=lambda c, a, b: environment.interval_available(c, now + a, now + b))
        # Updates that will not be accepted are never used, so they are not trained.
        trained = {o.client_id: learner.train(o.client_id, state, keyed_seed(
            block.seeds["shuffle"], round_id, o.client_id)) for o in outcomes if o.accepted}
        if trained:
            state = fedavg(list(trained.values()))
        feedback = []
        for o in outcomes:
            result = trained.get(o.client_id)
            feedback.append(PolicyFeedback(
                o.client_id, True, o.accepted, o.status,
                realised[o.client_id].compute_seconds + realised[o.client_id].upload_seconds,
                result.loss_squared_sum if result else None, result.observations if result else 0,
                result.mean_loss if result else None))
        clock = time.perf_counter()
        policy.receive_feedback(round_id, feedback)
        elapsed += time.perf_counter() - clock
        scheduler_seconds.append(elapsed)

        for c in trained:
            accepted_count[c] += 1
        invited_count = len(group)
        misses = sum(o.deadline_miss for o in outcomes)
        dropouts = sum(o.status == "dropout" for o in outcomes)
        totals["invited"] += invited_count
        totals["accepted"] += len(trained)
        totals["accepted_examples"] += sum(r.examples for r in trained.values())
        totals["dropout"] += dropouts
        totals["availability_failed"] += sum(o.status == "availability_failed" for o in outcomes)
        totals["late"] += sum(o.status == "late_return" for o in outcomes)
        totals["deadline_misses"] += misses
        totals["nonempty_rounds"] += bool(group)
        totals["rounds_with_a_miss"] += misses > 0
        totals["reserve_exceeded_rounds"] += elapsed > deadline.scheduler_reserve_seconds
        validation = learner.evaluate(state, "val")
        test = None
        if round_id > study.rounds - study.test_last_rounds:
            test = learner.evaluate(state, "test")
            tests.append(test)
        evidence = decision.evidence
        similarity = policy.diagnostics() if hasattr(policy, "diagnostics") else {}
        backlog = {}
        if isinstance(policy, AcceptedQueuePolicy):
            backlog = {"queue_backlog_total": float(policy.queue.sum()),
                       "queue_backlog_mean": float(policy.queue.mean()),
                       "queue_backlog_max": float(policy.queue.max())}
        rounds.append({
            "round": round_id, "online": len(online), "candidates": len(candidates), "selected": list(group),
            "accepted": sorted(trained), "statuses": {o.client_id: o.status for o in outcomes},
            "selected_count": invited_count, "accepted_count": len(trained),
            **fairness(accepted_count, eligible_count),
            "deadline_misses": misses, "deadline_miss_rate": misses / invited_count if invited_count else None,
            "dropout": dropouts, "dropout_rate": dropouts / invited_count if invited_count else None,
            "report_seconds": metadata_seconds, "gradient_report_upload_seconds": gradient_report_upload_seconds,
            "gradient_report_attempted_bytes": gradient_report_attempted_bytes,
            "gradient_report_valid_bytes": gradient_report_valid_bytes,
            "loss_report_attempted_bytes": loss_attempted_bytes, "loss_report_valid_bytes": loss_valid_bytes,
            "loss_report_wire_bytes": loss_wire_bytes, "loss_report_upload_seconds": loss_upload_seconds,
            "planned_upload_seconds": sum(clients[c].upload_seconds for c in group),
            "completion_seconds": max((o.unconstrained_completion_seconds for o in outcomes), default=None),
            "scheduler_host_seconds": elapsed, "scheduler_runtime_ms": 1000 * elapsed,
            "val": validation, "test": test,
            **({"similarity": similarity} if similarity else {}),
            "search": {k: evidence[k] for k in (
                "gain_over_greedy", "final_fitness", "incumbent_fitness", "fitness_requests",
                "raw_feasible_requests", "usable_requests", "coverage", "queue_service", "weighted_coverage",
                "weighted_queue_service", "loss_utility", "weighted_loss", "raw_probe_loss", "normalized_probe_loss",
                "queue_total",
                "objective_evaluations", "repair_count", "repair_removals") if k in evidence} | backlog,
        })
        if progress and round_id % 50 == 0:
            progress(f"    round {round_id}/{study.rounds}  val {validation['accuracy']:.3f}")

    offered = [r for r in rounds if r["candidates"]]
    searched = [r["search"] for r in rounds if "gain_over_greedy" in r["search"] and r["candidates"] >= 2]
    similar = [r["similarity"] for r in rounds if "similarity" in r]
    invited = totals["invited"]
    summary = {
        **spec, **totals, **fairness(accepted_count, block.eligible),
        "deadline_miss_rate": totals["deadline_misses"] / invited if invited else None,
        "dropout_rate": totals["dropout"] / invited if invited else None,
        "acceptance_rate": totals["accepted"] / invited if invited else None,
        "rounds_with_a_miss_rate": totals["rounds_with_a_miss"] / totals["nonempty_rounds"]
        if totals["nonempty_rounds"] else None,
        "initial_val": initial, "final_val": rounds[-1]["val"], "final_test": tests[-1],
        "test_accuracy": float(np.mean([t["accuracy"] for t in tests])),
        "validation_accuracy_tail_mean": float(np.mean([r["val"]["accuracy"] for r in rounds[-len(tests):]])),
        "test_loss": float(np.mean([t["loss"] for t in tests])),
        "test_rounds_averaged": len(tests),
        "scheduler_seconds_total": float(np.sum(scheduler_seconds)),
        "scheduler_seconds_median": float(np.median(scheduler_seconds)),
        **summarize_telemetry(rounds),
        # A round in which every candidate is selected cannot tell two methods apart.
        "took_everyone_share": float(np.mean([len(r["selected"]) == r["candidates"] for r in offered]))
        if offered else None,
        "mean_online": float(np.mean([r["online"] for r in rounds])),
        "mean_candidates": float(np.mean([r["candidates"] for r in rounds])),
        "ga_rounds": len(searched),
        "ga_improved_rounds": sum(s["gain_over_greedy"] > 1e-12 for s in searched),
        "ga_mean_relative_gain": float(np.mean([
            s["gain_over_greedy"] / max(s["incumbent_fitness"], 1e-12) for s in searched])) if searched else None,
        "longfed_similarity": {k: float(np.mean([s[k] for s in similar])) for k in similar[0]} if similar else None,
        "largest_val_class": float(data.y["val"].bincount().max()) / len(data.y["val"]),
        "accepted_counts": accepted_count, "eligible_counts": block.eligible,
        "deadline": asdict(deadline), "payload_bytes": block.payload,
        "initial_model_sha256": initial_model_sha256, "seeds": dict(block.seeds),
        "partition_sha256": block.partition.sha256, "partition_moved_examples": block.partition.moved_examples,
        "host_seconds": time.perf_counter() - started, "device": str(data.device),
        "device_name": torch.cuda.get_device_name(data.device) if data.device.type == "cuda" else "cpu",
    }
    if isinstance(policy, AcceptedQueuePolicy):
        summary.update(coverage_weight=policy.coverage_weight, queue_weight=policy.queue_weight,
                       loss_weight=policy.loss_weight, loss_clip_quantiles=list(policy.loss_clip_quantiles),
                       **summarize_objective_components(rounds))
    return summary, rounds


def identity(study: Study, spec: Mapping[str, Any], data_sha: str) -> dict[str, Any]:
    return {"run": dict(spec), "settings": study.settings(),
            "learning_rate": float(study.tasks[spec["task"]]["learning_rate"]),
            "code_sha256": code_sha256(), "data_sha256": data_sha,
            "trace_sha256": verify_traces(ENVIRONMENT.parent)}


def check_expected_data(study: Study, task: str, found: str) -> None:
    expected = str(study.tasks[task].get("expect_data", ""))
    if not found.startswith(expected):
        raise RuntimeError(f"{task}: prepared data {found[:12]} is not the pilot's {expected}")


def worker_share(runs: list[dict[str, Any]], index: int, count: int) -> list[dict[str, Any]]:
    """Deal out whole blocks, so the methods being compared always share one process."""
    blocks = list(dict.fromkeys((r["task"], r["pressure"], r["alpha"], r["partition"]) for r in runs))
    mine = set(blocks[index - 1::count])
    return [r for r in runs if (r["task"], r["pressure"], r["alpha"], r["partition"]) in mine]


def execute(study: Study, runs: list[dict[str, Any]], device: torch.device, max_hours: float | None,
            record_divergence: bool = False) -> int:
    root = Path(study.output_root)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    started, longest, done = time.perf_counter(), 0.0, 0
    data: TaskData | None = None
    block, block_key = None, None
    for number, spec in enumerate(runs, 1):
        if data is None or data.spec.name != spec["task"]:
            folder = study.tasks[spec["task"]].get("data")
            data = load_task(spec["task"], Path(folder) if folder else None, device)
            check_expected_data(study, spec["task"], data.content_sha256)
        who = identity(study, spec, data.content_sha256)
        target = root / "runs" / spec["run_id"]
        if target.exists():
            if json.loads((target / "identity.json").read_text(encoding="utf-8")) != who:
                raise RuntimeError(f"{target} was made with other settings, code or data; it was left untouched. "
                                   "Use a new output_root.")
            continue
        elapsed = time.perf_counter() - started
        if max_hours is not None and elapsed + 1.2 * longest > max_hours * 3600:
            print(f"Time limit reached: {len(runs) - number + 1} runs left. Start again to continue.")
            break
        print(f"[{number}/{len(runs)}] {spec['run_id']}", flush=True)
        key = (spec["task"], spec["pressure"], spec["alpha"], spec["partition"])
        if key != block_key:
            block, block_key = build_block(study, spec, data.spec, data.labels), key
        try:
            summary, rounds = run_one(study, spec, data, block=block, progress=lambda text: print(text, flush=True))
        except Diverged as error:
            if not record_divergence:
                raise
            target.mkdir()
            write_json(target / "identity.json", who)
            write_json(target / "diverged.json", {**spec, "message": str(error)})
            print(f"    {error}", flush=True)
            continue
        work = root / f".partial-{spec['run_id']}-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        write_json(work / "identity.json", who)
        write_json(work / "summary.json", {**summary, "software": {
            "torch": torch.__version__, "numpy": np.__version__}})
        with (work / "rounds.jsonl").open("w", encoding="utf-8") as stream:
            for record in rounds:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        os.replace(work, target)
        longest, done = max(longest, summary["host_seconds"]), done + 1
        print(f"    done in {summary['host_seconds']:.0f}s  val {summary['final_val']['accuracy']:.3f}  "
              f"Jain {summary['jain_accepted'] or 0:.3f}  misses {summary['deadline_miss_rate'] or 0:.1%}", flush=True)
    return done


def choose_device(name: str = "auto") -> torch.device:
    name = name if name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch.device(name)


def parse_numbers(text: str) -> set[int]:
    values: set[int] = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        values.update(range(int(low), int(high or low) + 1))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shard", default="1/1", help="i/n: this machine's share of the partitions")
    parser.add_argument("--worker", default="1/1", help="i/n: this process's share of the shard, one per GPU")
    parser.add_argument("--partitions", help="only these, for example 1-4")
    parser.add_argument("--methods", help="only these, comma separated")
    parser.add_argument("--max-hours", type=float, help="stop before starting a run that may not finish")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root")
    parser.add_argument("--list", action="store_true", help="show the plan and exit")
    arguments = parser.parse_args()
    study = load_study(arguments.config)
    if arguments.output_root:
        study = Study(**{**asdict(study), "output_root": arguments.output_root})
    index, count = (int(v) for v in arguments.shard.split("/"))
    worker, workers = (int(v) for v in arguments.worker.split("/"))
    if not 1 <= index <= count or not 1 <= worker <= workers:
        parser.error("--shard and --worker must look like 2/5")
    mine = {p for i, p in enumerate(study.partitions) if i % count == index - 1}
    if arguments.partitions:
        mine &= parse_numbers(arguments.partitions)
    methods = set(arguments.methods.split(",")) if arguments.methods else set(study.methods)
    if not methods <= set(study.methods):
        parser.error("unknown method for this study")
    runs = [r for r in plan(study) if r["partition"] in mine and r["method"] in methods]
    runs = worker_share(runs, worker, workers)
    print(f"{study.study_id}: {len(runs)} of {len(plan(study))} runs, partitions {sorted(mine)}")
    if arguments.list:
        for run in runs:
            done = (Path(study.output_root) / "runs" / run["run_id"]).exists()
            print(("done  " if done else "to do ") + run["run_id"])
        return
    if not study.ready:
        parser.error("this study is locked (ready: false) until the pilot has fixed its settings")
    device = choose_device(arguments.device)
    print(f"finished {execute(study, runs, device, arguments.max_hours, record_divergence=True)} runs on {device}")


if __name__ == "__main__":
    main()
