"""Synthetic search/protocol tests; no workload training, model evaluation or probes."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fcs.baselines import BaselineClient, PolicyFeedback
from fcs.deadlines import DeadlineConfig
from fcs.revision import bee_pilot as pilot
from fcs.revision import run
from fcs.revision.bee_search import (
    ABC_DOMAIN, BeeConfig, BeePolicy, CountedProblem, bee_search, neighbour, recruitment,
)
from fcs.revision.policies import create_policy
from fcs.revision.search import GroupProblem

D = DeadlineConfig(600, 20, 2, .74, 2)


def problem(n=4, **changes):
    values = dict(client_ids=tuple(f"c{i:03d}" for i in range(n)), similarity=np.eye(n),
                  queues=np.arange(n) / 4, acceptance=np.full(n, .5),
                  compute=np.full(n, .1), upload=np.full(n, .2), deadline=D, metadata_seconds=0)
    return CountedProblem(**{**values, **changes})


def stable_audit(audit):
    return {k: v for k, v in audit.items() if not k.endswith("_seconds")}


def test_original_objective_feasibility_and_greedy_incumbent():
    original = GroupProblem(("c0", "c1", "c2", "c3"), np.eye(4), np.arange(4) / 4,
                            np.full(4, .5), np.full(4, .1), np.full(4, .2), D, 0)
    greedy = original.greedy()
    best, audit = bee_search(problem(), BeeConfig(), seed=5, round_id=1)
    assert original.feasible(best.group)
    assert best == original.score(best.group)
    assert best.rank <= greedy.rank
    assert audit["abc_score_requests"] <= 128
    assert audit["total_score_requests"] == sum(v["score_requests"] for v in audit["accounting"].values())
    assert audit["total_cache_misses"] <= audit["total_score_requests"]


def test_employed_onlooker_scout_recruitment_and_trial_rules():
    best, audit = bee_search(problem(1, queues=[0], similarity=np.zeros((1, 1)), compute=[0], upload=[0]),
                             BeeConfig(), seed=5, round_id=1)
    events = audit["events"]
    assert all(any(e["phase"] == phase for e in events) for phase in ("employed", "recruitment", "onlooker", "scout"))
    trials = [0, 0]
    for e in events:
        if e["phase"] in ("employed", "onlooker"):
            i = e["source"]
            trials[i] = 0 if e["improved"] else trials[i] + 1
            assert e["trials"] == trials
        elif e["phase"] == "scout":
            assert e["old_trial"] >= 3
            trials[e["source"]] = 0
            assert e["trials"] == trials
        elif e["phase"] == "recruitment":
            assert e["probabilities"] == [.5, .5]
    assert best.group == () and audit["completed_cycles"] == 6
    assert audit["completed_proposals"]["employed"] == 12
    assert audit["completed_proposals"]["onlooker"] == 12
    assert audit["completed_proposals"]["scout"] <= 6


def test_positive_monotone_recruitment_and_neighbour_bounds():
    p = problem(3)
    scores = [p.score(()), p.score((0,)), p.score((1, 2))]
    values = recruitment(scores)
    assert np.all(values > 0) and sum(values) == pytest.approx(1)
    assert values[0] < values[1] < values[2]
    rng = np.random.default_rng(14)
    moves = set()
    for _ in range(50):
        group, move = neighbour((0, 1), (1, 2), 4, rng)
        moves.add(move)
        assert tuple(sorted(set(group))) == group
        assert set(group) <= set(range(4)) and len(set(group) ^ {0, 1}) <= 2
    assert moves == {"add", "remove", "swap"}
    assert neighbour((), (), 0, rng) == ((), "unchanged")


def test_duplicates_cache_hits_and_repair_helpers_count_toward_hard_cap():
    # Plateaus deliberately generate many duplicates; all score calls still count.
    p = problem(1, queues=[0], similarity=np.zeros((1, 1)), compute=[0], upload=[0], max_requests=4)
    best, audit = bee_search(p, BeeConfig(max_requests=4), seed=2, round_id=1)
    assert audit["abc_score_requests"] == 4 and audit["termination"] == "score_request_cap"
    assert sum(v["cache_misses"] for k, v in audit["accounting"].items() if k != "greedy") < 4
    assert best.group == ()
    p = problem(20, max_requests=2)
    best, audit = bee_search(p, BeeConfig(max_requests=2), seed=1, round_id=1)
    assert audit["abc_score_requests"] == 2
    assert sum(v["repair_calls"] for v in audit["accounting"].values()) > 0
    assert sum(v["incomplete_repairs"] for v in audit["accounting"].values()) == 1
    assert p.feasible(best.group)  # no additional score request


@pytest.mark.parametrize("n", [0, 1, 2, 7])
def test_finite_tiny_spaces_and_deterministic_rng_isolation(n):
    state = np.random.get_state()
    one, a = bee_search(problem(n), BeeConfig(), seed=9, round_id=3)
    two, b = bee_search(problem(n), BeeConfig(), seed=9, round_id=3)
    assert one == two and stable_audit(a) == stable_audit(b)
    assert all(np.array_equal(x, y) for x, y in zip(state, np.random.get_state()))
    assert a["rng_domain"] == ABC_DOMAIN
    assert a["abc_score_requests"] <= 128 and a["completed_cycles"] <= 6
    if n == 0:
        assert a["termination"] == "empty_candidates" and a["abc_score_requests"] == 0


def test_plain_greedy_matches_original_policy_and_persistent_credit(tmp_path):
    people = tuple(BaselineClient(f"c{i}", 20, .1, .2, 1) for i in range(3))
    old = create_policy("greedy", people, 2, clients_per_round=2, request_rate=.1)
    new = BeePolicy(people, 2, enabled=False, request_rate=.1)
    native_ga = create_policy("ga", people, 2, clients_per_round=2, request_rate=.1)
    assert native_ga.search == "ga" and native_ga.search_config.memory_enabled
    assert native_ga.search_config.repair_enabled
    for r in range(1, 4):
        reports = {c.client_id: np.eye(3)[i] for i, c in enumerate(people)}
        decisions = []
        for p in (old, new):
            p.declare_reports(r, tuple(reports), 2)
            d = p.prepare_selection(r, {c.client_id: c for c in people}, reports, D, 0)
            decisions.append(d)
            p.receive_feedback(r, [PolicyFeedback(c, True, i == 0, "success" if i == 0 else "dropout", .3)
                                   for i, c in enumerate(d.final_group)])
        assert decisions[0].final_group == decisions[1].final_group
        assert decisions[0].evidence["final_fitness"] == decisions[1].evidence["final_fitness"]
        assert np.array_equal(old.queue, new.queue) and np.array_equal(old.acceptance, new.acceptance)
        assert new.archive.entries == () and not new.search_config.memory_enabled
    assert np.any(new.queue > 0)


def test_source_reuse_rejects_behavior_changes(tmp_path):
    original = b"def f(progress=None, observer=None, evaluate_test=True):\n    policy = create_policy()\n"
    path = tmp_path / "run.py"
    path.write_bytes(original.replace(b"evaluate_test=True)", b"evaluate_test=True, policy_factory=None)")
                     .replace(b"policy = create_policy(", b"policy = (policy_factory or create_policy)("))
    expected = hashlib.sha256(original).hexdigest()
    assert pilot.compatible_source(path, expected)
    path.write_bytes(path.read_bytes().replace(b"create_policy", b"other_policy"))
    assert not pilot.compatible_source(path, expected)


def test_reporting_only_normalization_keeps_missing_random_queue_fields_na():
    value = dict(rounds=3, empty_candidate_rounds=1, nonempty_candidate_rounds=0, queue_rounds=0, arrivals={})
    result = pilot.export_summary(value)
    assert result["nonempty_candidate_rounds"] == 2 and result["nonempty_queue_candidate_rounds"] is None
    assert result["arrivals"] is None and not result["queue_fields_available"]
    assert value["nonempty_candidate_rounds"] == 0  # no historical mutation


def test_preparation_protects_outputs_and_execution_checks_identity_before_starting(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.md"
    protocol.write_text("fixed before execution")
    settings = dict(protocol=str(protocol))
    study = SimpleNamespace(output_root=str(tmp_path / "out"))
    monkeypatch.setattr(pilot, "asdict", lambda s: {"output_root": s.output_root})
    manifest = dict(identity_sha256="old", runs=[], compatibility={"controls": {}})
    root = pilot.prepare_root(None, settings, study, manifest)
    assert (root / "protocol.md").read_text() == "fixed before execution"
    with pytest.raises(FileExistsError):
        pilot.prepare_root(None, settings, study, manifest)
    with pytest.raises(RuntimeError, match="identities changed"):
        pilot.execute(settings, study, {**manifest, "identity_sha256": "changed"})
    (root / "status.json").write_text(json.dumps({"state": "stopped"}))
    with pytest.raises(RuntimeError, match="protected"):
        pilot.execute(settings, study, manifest)


def test_frozen_plan_has_only_four_new_runs_and_no_control_reruns(monkeypatch):
    monkeypatch.setattr(pilot, "check_controls", lambda *a: {"controls": {}, "trace_hashes": {}, "compatible": True})
    settings, study, manifest = pilot.build_plan()
    assert len(manifest["runs"]) == 4
    assert set(study.methods) == {"greedy", "greedy_abc"}
    assert study.partitions == [29001] and study.alphas == [.1] and study.rounds == 300
    assert settings["bee"] == asdict(BeeConfig())
    assert all(s["method"] != "ga" and s["method"] != "random" for s in manifest["runs"])


@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("arm", ["greedy", "greedy_abc"])
def test_shared_runner_accepted_only_and_zero_acceptance_with_fake_learner(monkeypatch, tmp_path, drop, arm):
    ids = ("c0", "c1")
    people = {c: BaselineClient(c, 20, .1, .2, 1) for c in ids}
    seed_keys = ("probe", "model", "policy", "reference", "shuffle")
    block = SimpleNamespace(
        partition=SimpleNamespace(client_ids=ids, sha256="fake", moved_examples=0),
        environment=SimpleNamespace(clients={c: SimpleNamespace(computation_multiplier=1, upload_kib_per_second=1000) for c in ids},
            current_status=lambda *a: "eligible", interval_available=lambda *a: True, upload_slowdown=lambda *a: 1),
        dropout=SimpleNamespace(dropped=lambda *a: drop, tiers={"c0": "low", "c1": "high"},
                                probability=lambda c: .15 if c == "c0" else .45),
        clients=people, deadline=DeadlineConfig(600, 20, 2, .74, 1), seeds={k: 1 for k in seed_keys},
        eligible={c: 1 for c in ids}, head_payload=2, payload=10)
    seen, trained = [], []
    class FakeLearner:
        def __init__(self, *a, **k): pass
        def state(self): return {"w": torch.tensor([1.])}
        def evaluate(self, state, split):
            assert split == "val"
            seen.append(float(state["w"][0]))
            return {"accuracy": .5, "loss": seen[-1]}
        def head_gradients(self, clients, state):
            return {c: np.eye(2)[i] for i, c in enumerate(clients)}
        def train(self, c, *a):
            assert not drop
            trained.append(c)
            return SimpleNamespace(state={"w": torch.tensor([2.])}, examples=20,
                                   loss_squared_sum=1, observations=20, mean_loss=1)
    monkeypatch.setattr(run, "Learner", FakeLearner)
    study = run.Study("fake", "unused", {"synthetic": {"learning_rate": .1}}, [arm], [.1], [1],
                      clients=2, clients_per_round=1, rounds=1, test_last_rounds=1)
    data = SimpleNamespace(spec=SimpleNamespace(name="synthetic", probe_seconds=.001), device=torch.device("cpu"),
                           y={"val": torch.tensor([0, 1])})
    settings = dict(epsilon=1e-12, enumeration_cap=10000, progress_every=301,
                    memory_mib_per_run=4096, wall_seconds_per_run=900)
    control = tmp_path / "control"
    control.mkdir()
    original_observer = pilot.qa.QueueObserver(control, settings)
    old_study = run.Study(**{**asdict(study), "methods": ["ga"]})
    run.run_one(old_study, run.plan(old_study)[0], data, block=block, observer=original_observer, evaluate_test=False)
    seen.clear()
    trained.clear()
    target = tmp_path / "new"
    target.mkdir()
    observer = pilot.SearchObserver(target, settings, expected_pairing=pilot.read(control / "pairing.json"))
    summary, rows = run.run_one(study, run.plan(study)[0], data, block=block,
        evaluate_test=False, policy_factory=pilot.factory, observer=observer)
    assert summary["accepted"] == int(not drop) and len(trained) == int(not drop)
    assert seen == [1., 1. if drop else 2.]
    assert summary["final_test"] is None and summary["test_rounds_averaged"] == 0
    assert summary["invited"] == summary["accepted"] + summary["dropout"]
    exported = pilot.read(target / "summary.json")
    assert exported["native_summary"]["ga_rounds"] == 0  # ABC is never mislabeled as GA
    assert exported["search_module"]["abc_score_requests"] <= 128
    assert exported["nonempty_candidate_rounds"] == 1
    with (target / "client_summary.csv").open() as stream:
        import csv
        clients = list(csv.DictReader(stream))
    assert all(c["method"] == arm and c["run_id"] == summary["run_id"] for c in clients)
    assert sum(int(c["accepted"]) for c in clients) == summary["accepted"]
