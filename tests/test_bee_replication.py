"""Synthetic fixtures only; no genuine data preparation/models/evaluation/probes."""
import copy
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from fcs.baselines import BaselineClient, PolicyFeedback
from fcs.deadlines import DeadlineConfig
from fcs.reproducibility import sha256_file
from fcs.revision import bee_replication as rep
from fcs.revision import policies
from fcs.revision import run
from fcs.revision.bee_search import BeePolicy
from fcs.revision.reference_timing import instrument_policy, validate_timings


def settings():
    return yaml.safe_load(rep.DEFAULT.read_text())


@pytest.mark.parametrize("abc", [False, True])
def test_instance_local_timing_preserves_reference_arrays_groups_queues_and_rng(abc):
    people = tuple(BaselineClient(f"c{i}", 20, .1, .2, 1) for i in range(3))
    make = lambda: BeePolicy(people, 12, enabled=True, request_rate=.1) if abc else policies.create_policy(
        "ga", people, 12, clients_per_round=2, request_rate=.1)
    original, timed = make(), instrument_policy(make())
    original_construction = policies.build_reference_archive
    original_solver = policies.solve_archive_mixture
    original_search = policies.genetic_search
    deadline = DeadlineConfig(600, 20, 2, .74, 2)
    reports = {c.client_id: np.eye(3)[i] for i, c in enumerate(people)}
    for round_id in range(1, 4):
        decisions, snapshots = [], []
        rng_before = np.random.get_state()
        for p in (original, timed):
            p._queue_audit_snapshot = {}
            p.declare_reports(round_id, tuple(reports), 2)
            d = p.prepare_selection(round_id, {c.client_id: c for c in people}, reports, deadline, 0)
            decisions.append(d)
            snapshots.append(p._queue_audit_snapshot)
            p.receive_feedback(round_id, [PolicyFeedback(c, True, i == 0, "success" if i == 0 else "dropout", .3)
                                         for i, c in enumerate(d.final_group)])
        assert decisions[0].final_group == decisions[1].final_group
        assert decisions[0].evidence["final_fitness"] == decisions[1].evidence["final_fitness"]
        for key in ("optimized_weights", "final_probabilities", "predicted_service"):
            assert np.array_equal(getattr(snapshots[0]["reference"], key), getattr(snapshots[1]["reference"], key))
        assert np.array_equal(original.arrivals, timed.arrivals)
        assert np.array_equal(original.queue, timed.queue) and np.array_equal(original.acceptance, timed.acceptance)
        assert original.archive.entries == timed.archive.entries
        validate_timings(timed._reference_timing)
        assert all(np.array_equal(a, b) for a, b in zip(rng_before, np.random.get_state()))
        assert policies.build_reference_archive is original_construction
        assert policies.solve_archive_mixture is original_solver
        assert policies.genetic_search is original_search


def test_timers_cover_empty_return_and_solver_failure(monkeypatch):
    people = (BaselineClient("c0", 20, .1, .2, 1),)
    deadline = DeadlineConfig(600, 20, 2, .74, 1)
    p = instrument_policy(policies.create_policy("ga", people, 1, clients_per_round=1, request_rate=.1))
    assert np.array_equal(p.capacity_limited_arrivals(1, (), {}, deadline, 0), [0.])
    t = p._reference_timing
    validate_timings(t)
    assert t["reference_construction_seconds"] == t["reference_solver_seconds"] == 0
    assert t["reference_total_seconds"] == t["reference_other_seconds"] and t["state"] == "ok"
    def broken(*args, **kwargs):
        raise RuntimeError("synthetic solver failure")
    monkeypatch.setattr(policies, "solve_archive_mixture", broken)
    p = instrument_policy(policies.create_policy("ga", people, 1, clients_per_round=1, request_rate=.1))
    p.declare_reports(1, ("c0",), 1)
    with pytest.raises(RuntimeError, match="synthetic solver"):
        p.capacity_limited_arrivals(1, ("c0",), {"c0": people[0]}, deadline, 0)
    validate_timings(p._reference_timing)
    assert p._reference_timing["state"] == "failed" and p._reference_timing["failure_type"] == "RuntimeError"
    invalid = {**p._reference_timing, "reference_other_seconds": -1}
    with pytest.raises(RuntimeError, match="negative"):
        validate_timings(invalid)
    monkeypatch.setattr(policies, "build_reference_archive", broken)
    p = instrument_policy(policies.create_policy("ga", people, 1, clients_per_round=1, request_rate=.1))
    with pytest.raises(RuntimeError, match="synthetic solver"):
        p.capacity_limited_arrivals(1, ("c0",), {"c0": people[0]}, deadline, 0)
    validate_timings(p._reference_timing)
    assert p._reference_timing["state"] == "failed" and p._reference_timing["reference_solver_seconds"] == 0


def test_exact_eight_run_grid_order_and_new_seed_domains():
    config = settings()
    grid = rep.grid(config)
    assert len(grid) == len({s["run_id"] for s in grid}) == 8
    assert [(s["block"], s["task"], s["arm"]) for s in grid] == [
        (1, "cifar10", "ga"), (1, "cifar10", "greedy_abc"), (1, "femnist", "greedy_abc"), (1, "femnist", "ga"),
        (2, "cifar10", "greedy_abc"), (2, "cifar10", "ga"), (2, "femnist", "ga"), (2, "femnist", "greedy_abc")]
    assert {s["partition"] for s in grid} == {29002, 29003}
    assert all(s["alpha"] == .1 and s["pressure"] == "moderate" for s in grid)
    bad = copy.deepcopy(config)
    bad["blocks"][1]["partition"] = 29002
    with pytest.raises(ValueError, match="duplicate"):
        rep.grid(bad)
    bad = copy.deepcopy(config)
    bad["blocks"][0]["seeds"]["dropout"] += 1
    with pytest.raises(ValueError, match="seed assignments"):
        rep.grid(bad)
    for block in config["blocks"]:
        assert block["seeds"] != rep.seed_record(config["master_seed"], 29001)["seeds"]


def test_plan_is_read_only_and_does_not_prepare_partitions_or_construct_models(monkeypatch, tmp_path):
    config = settings()
    config.update(output_root=str(tmp_path / "out"), partition_root=str(tmp_path / "parts"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    base = run.load_study(Path(config["base_config"]))
    old = {**asdict(base), "tasks": {k: {**v, "alphas": [.1]} for k, v in base.tasks.items()}}
    monkeypatch.setattr(rep, "check_prior", lambda s: ({"study": old, "audit": {"device": "cpu"}}, {"verified": True}))
    monkeypatch.setattr(rep, "reject_artifact_seed_collisions", lambda s: None)
    monkeypatch.setattr(rep, "data_id", lambda *a: {"train_examples": 100})
    monkeypatch.setattr(rep, "verify_traces", lambda *a: {})
    monkeypatch.setattr(rep.qa, "source_identity", lambda: {"behavior_files_sha256": {}})
    monkeypatch.setattr(rep, "dirichlet_partition", lambda *a, **k: pytest.fail("plan generated partition"))
    monkeypatch.setattr(run, "Learner", lambda *a, **k: pytest.fail("plan constructed model"))
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("plan loaded workload arrays"))
    _, _, manifest = rep.build_plan(path)
    assert len(manifest["specs"]) == 8 and len(manifest["missing_partitions"]) == 4
    assert not Path(config["output_root"]).exists() and not Path(config["partition_root"]).exists()


def test_manual_partition_roundtrip_uses_training_only_and_rejects_tampering(tmp_path):
    config = settings()
    config["partition_root"] = str(tmp_path / "parts")
    tasks = {}
    for task in ("cifar10", "femnist"):
        data = tmp_path / task
        data.mkdir()
        # There are deliberately no image/validation/test arrays in this synthetic fixture.
        np.savez(data / "data.npz", train_y=np.tile([0, 1], 50))
        tasks[task] = {"data": str(data), "learning_rate": .1}
    study = run.Study("fixture", "unused", tasks, ["ga", "greedy_abc"], [.1], [29002, 29003],
                      clients=4, minimum_client_examples=2)
    manifest = {"identity": {"data": {t: {"train_examples": 100} for t in tasks}}}
    rep.prepare_partitions(config, study, manifest)
    hashes = {}
    for block in config["blocks"]:
        for task in tasks:
            folder = rep.partition_folder(config, task, block["partition"])
            request = rep.partition_request(study, config, task, block, manifest["identity"]["data"][task])
            p = rep.load_partition(folder, request)
            assert np.array_equal(np.sort(np.concatenate(list(p.indices.values()))), np.arange(100))
            hashes[str(folder)] = sha256_file(folder / "manifest.json")
    rep.prepare_partitions(config, study, manifest)
    assert all(sha256_file(Path(p) / "manifest.json") == h for p, h in hashes.items())
    folder = rep.partition_folder(config, "cifar10", 29002)
    with (folder / "indices.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="identity mismatch"):
        rep.load_partition(folder, rep.partition_request(study, config, "cifar10", config["blocks"][0], {"train_examples": 100}))


def summary(accepted=10, examples=100, accuracy=.4, jain=.5, scheduler=2., host=20.):
    return {"native_summary": {"accepted": accepted, "accepted_examples": examples, "final_val": {"accuracy": accuracy},
            "jain_accepted": jain, "jain_eligibility_normalised": jain},
            "scheduler_timing_seconds": {"total": scheduler}, "end_to_end_host_seconds": host}


def test_comparison_units_missing_values_and_zero_denominators():
    d = rep.paired_difference(summary(), summary(accepted=8, examples=90, accuracy=.41, jain=.6, scheduler=1., host=19.))
    assert d["validation_accuracy_difference_percentage_points"] == pytest.approx(1.)
    assert d["jain_accepted_difference_index_units"] == pytest.approx(.1)
    assert d["accepted_update_retention_ratio"] == .8 and d["accepted_example_retention_ratio"] == .9
    assert d["scheduler_time_reduction_fraction"] == .5 and d["host_time_reduction_fraction"] == .05
    missing = rep.paired_difference(summary(accepted=0, examples=0, jain=None, scheduler=0, host=0), summary())
    assert missing["accepted_update_retention_ratio"] is None and missing["scheduler_time_reduction_fraction"] is None
    assert missing["jain_accepted_difference_index_units"] is None and missing["host_time_reduction_fraction"] is None
    assert rep.distributions([1, 2, 3])["p95"] == pytest.approx(2.9)
    assert rep.distributions([])["mean"] is None
    with pytest.raises(RuntimeError, match="nonfinite"):
        rep.distributions([float("nan")])


def test_pair_checks_online_and_keyed_dropout_without_forcing_probe_values(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    for p in (a, b):
        rep.write(p / "pairing.json", {"initial_model": "same", "seeds": "same"})
    record = {"online_ids": ["c"], "independently_feasible_ids": ["c"], "selected": ["c"],
              "keyed_dropout_uniform_after_feedback": {"c": .2}}
    rep.verify_pair(a, b, [record], [copy.deepcopy(record)])
    wrong = {**record, "keyed_dropout_uniform_after_feedback": {"c": .3}}
    with pytest.raises(RuntimeError, match="dropout"):
        rep.verify_pair(a, b, [record], [wrong])
    with pytest.raises(RuntimeError, match="opportunity"):
        rep.verify_pair(a, b, [record], [{**record, "online_ids": []}])


def test_resume_identity_active_process_and_duplicate_completed_rejection(tmp_path):
    manifest = {"identity_sha256": "frozen", "specs": [{"run_id": "x"}]}
    rep.write(tmp_path / "manifest.json", manifest)
    with pytest.raises(RuntimeError, match="incompatible"):
        rep.validate_resume(tmp_path, {**manifest, "identity_sha256": "changed"})
    attempt = tmp_path / "runs/x/attempt-001"
    attempt.mkdir(parents=True)
    rep.write(attempt / "status.json", {"state": "running", "rounds_complete": 1})
    rep.write(attempt / "process.json", {"pid": os.getpid(), "host": platform.node(), "process_token": rep.process_token(os.getpid())})
    with pytest.raises(RuntimeError, match="still running"):
        rep.validate_resume(tmp_path, manifest)
    rep.write(attempt / "status.json", {"state": "completed", "rounds_complete": 300})
    other = tmp_path / "runs/x/attempt-002"
    other.mkdir()
    rep.write(other / "status.json", {"state": "completed", "rounds_complete": 300})
    with pytest.raises(RuntimeError, match="duplicate completed"):
        rep.states(tmp_path, manifest)


def test_completion_hashes_are_required_and_tampering_is_rejected(tmp_path):
    spec = {"run_id": "x"}
    manifest = {"identity_sha256": "frozen"}
    for name in rep.COMPLETION_FILES:
        (tmp_path / name).write_text("synthetic artifact")
    rep.write(tmp_path / "manifest.json", {"run": spec, "plan_identity_sha256": "frozen", "no_test_evaluation": True})
    rep.write(tmp_path / "summary.json", {"run": spec, "test_evaluations": 0, "invariants_passed": True,
        "complete": True, "rounds": 300, "native_summary": {"test_rounds_averaged": 0, "final_test": None}})
    rep.write(tmp_path / "status.json", {"state": "completed", "rounds_complete": 300, "invariants_passed": True,
        "artifact_hashes": {n: sha256_file(tmp_path / n) for n in rep.COMPLETION_FILES}})
    assert rep.verified_summary(tmp_path, manifest, spec)["test_evaluations"] == 0
    (tmp_path / "rounds.jsonl").write_text("altered")
    with pytest.raises(ValueError, match="modified"):
        rep.verified_summary(tmp_path, manifest, spec)


@pytest.mark.parametrize("arm", ["ga", "greedy_abc"])
@pytest.mark.parametrize("drop", [False, True])
def test_replication_observer_accepted_credit_fallback_and_hidden_information(monkeypatch, tmp_path, arm, drop):
    import torch
    ids = ("client_000", "client_001")
    people = {c: BaselineClient(c, 20, .1, .2, 1) for c in ids}
    gate = {"feedback": False}
    class HiddenDropout:
        tiers = {ids[0]: "low", ids[1]: "high"}
        def dropped(self, *args): return drop
        def probability(self, c):
            assert gate["feedback"]
            return .15 if c == ids[0] else .45
        def uniform(self, *args):
            assert gate["feedback"]
            return .1 if drop else .9
    block = SimpleNamespace(
        partition=SimpleNamespace(client_ids=ids, sha256="synthetic-partition", moved_examples=0),
        environment=SimpleNamespace(
            clients={c: SimpleNamespace(computation_multiplier=1., upload_kib_per_second=1000.) for c in ids},
            current_status=lambda *a: "eligible", interval_available=lambda *a: True,
            upload_slowdown=lambda *a: 1., mapping_record=lambda: {"synthetic": True}),
        clients=people, dropout=HiddenDropout(), deadline=DeadlineConfig(600, 20, 2, .74, 1),
        seeds=rep.seed_record(20261224, 29002)["seeds"], eligible={c: 1 for c in ids}, payload=10, head_payload=2)
    trained = []
    class FakeLearner:
        def __init__(self, *a, **k): pass
        def state(self): return {"weight": torch.tensor([1.])}
        def evaluate(self, state, split):
            assert split == "val"
            return {"accuracy": .5, "loss": float(state["weight"][0])}
        def head_gradients(self, clients, state):
            return {c: np.eye(2)[i] for i, c in enumerate(clients)}
        def train(self, c, *args):
            assert not drop
            trained.append(c)
            return SimpleNamespace(state={"weight": torch.tensor([2.])}, examples=20,
                                   loss_squared_sum=1., observations=20, mean_loss=1.)
    monkeypatch.setattr(run, "Learner", FakeLearner)
    config = settings()
    config["partition_root"] = str(tmp_path / "partitions-not-generated")
    folder = tmp_path / "attempt"
    folder.mkdir()
    manifest = {"identity_sha256": "synthetic", "identity": {"partitions": {
        str(rep.partition_folder(config, "cifar10", 29002)): {"partition_sha256": "synthetic-partition"}}}}
    observer = rep.ReplicationObserver(folder, config, tmp_path, manifest)
    study = run.Study("synthetic", str(tmp_path), {"cifar10": {"learning_rate": .1}}, [arm], [.1], [29002],
                      clients=2, clients_per_round=1, rounds=1, test_last_rounds=1)
    spec = {**run.plan(study)[0], "block": 1, "arm": arm}
    def guarded_factory(name, population, seed, **kwargs):
        assert set(kwargs) == {"clients_per_round", "request_rate", "coverage_weight", "reference_seed", "options"}
        policy = rep.factory(name, population, seed, **kwargs)
        receive = policy.receive_feedback
        def feedback(*a):
            receive(*a)
            gate["feedback"] = True
        policy.receive_feedback = feedback
        return policy
    data = SimpleNamespace(spec=SimpleNamespace(name="cifar10", probe_seconds=.001), device=torch.device("cpu"),
                           y={"val": torch.tensor([0, 1])})
    native, _ = run.run_one(study, spec, data, block=block, evaluate_test=False, observer=observer, policy_factory=guarded_factory)
    record = json.loads((folder / "rounds.jsonl").read_text())
    assert record["fallback_occurred"] is False and isinstance(record["fallback_reason"], str)
    assert record["accepted_count"] == len(trained) == int(not drop)
    assert sum(record["accepted_credit"]) == native["accepted"] == int(not drop)
    assert native["final_test"] is None and native["test_rounds_averaged"] == 0
    assert native["final_val"]["loss"] == (1. if drop else 2.)
    validate_timings(record["reference_timing"])
    final = rep.read(folder / "summary.json")
    assert final["deadline_flag_rate"]["denominator"] == 1 and final["validation_auc"] is None
    assert final["scheduler_timing_seconds"]["total"] == pytest.approx(native["scheduler_seconds_total"])
    if arm == "ga":
        assert record["total_search_score_requests_including_helpers"] is None
        assert record["abc_counters"] is None
    else:
        assert record["abc_counters"]["abc_score_requests"] <= 128
        assert record["final_search_fitness"] >= record["greedy_starting_fitness"] - 1e-12


def test_resume_preserves_old_attempt_skips_completed_and_runs_in_fixed_order(monkeypatch, tmp_path):
    config = settings()
    config.update(output_root=str(tmp_path / "out"), protocol=str(tmp_path / "protocol.md"))
    Path(config["protocol"]).write_text("synthetic protocol")
    study = run.Study("synthetic", config["output_root"], {"cifar10": {"learning_rate": .1}},
                      ["ga", "greedy_abc"], [.1], [29002, 29003])
    manifest = {"identity_sha256": "frozen", "specs": rep.grid(config), "missing_partitions": [], "software": {}}
    root = rep.freeze_root(config, study, manifest)
    first, second = manifest["specs"][:2]
    one = root / "runs" / first["run_id"] / "attempt-001"
    two = root / "runs" / second["run_id"] / "attempt-001"
    one.mkdir(parents=True); two.mkdir(parents=True)
    rep.write(one / "status.json", {"state": "completed", "rounds_complete": 300})
    rep.write(two / "status.json", {"state": "incomplete", "rounds_complete": 12})
    (two / "partial.txt").write_text("preserve this")
    monkeypatch.setattr(rep, "verified_summary", lambda *args: {})
    launched = []
    class FakeProcess:
        pid = os.getpid()
        exitcode = 0
        def __init__(self, *, target, args): self.args = args
        def start(self):
            _, _, _, spec, folder = self.args
            launched.append(spec["run_id"])
            rep.write(Path(folder) / "summary.json", {"synthetic": True})
            for name in rep.COMPLETION_FILES:
                p = Path(folder) / name
                if not p.exists(): p.write_text("synthetic artifact")
            rep.write(Path(folder) / "status.json", {"state": "finalizing", "rounds_complete": 300, "invariants_passed": True})
        def is_alive(self): return False
    monkeypatch.setattr(rep.mp, "get_context", lambda method: SimpleNamespace(Process=FakeProcess))
    monkeypatch.setattr(rep, "aggregate", lambda root, m: {"counts": {"completed": 8, "failed": 0, "incomplete": 0, "running": 0, "pending": 0}})
    rep.execute(config, study, manifest, resume=True)
    assert launched == [s["run_id"] for s in manifest["specs"][1:]]
    assert (two / "partial.txt").read_text() == "preserve this"
    assert (two.parent / "attempt-002" / "status.json").exists()
    assert not (one.parent / "attempt-002").exists()
    assert rep.read(root / "status.json")["completed"] == 8
