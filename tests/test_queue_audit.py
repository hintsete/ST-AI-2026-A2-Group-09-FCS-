"""Synthetic policy/observer checks only; no model, dataset evaluation or training."""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fcs.baselines import BaselineClient, PolicyFeedback
from fcs.deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group, evaluate_update_outcomes
from fcs.revision import queue_audit as audit
from fcs.revision import run
from fcs.revision.environment import tiered_dropout
from fcs.revision.policies import create_policy
from fcs.revision.search import GroupProblem


SETTINGS = dict(epsilon=1e-12, enumeration_cap=10000, progress_every=25,
                wall_seconds_per_run=900, memory_mib_per_run=4096)
IDS = ("A", "B", "C")
PEOPLE = {c: BaselineClient(c, 20, .1, .2, 1) for c in IDS}
DEADLINE = DeadlineConfig(600, 20, 2, .74, 1)


def setup_observer(tmp_path, method="ga", rounds=3):
    study = run.Study("fixture", str(tmp_path), {"synthetic": {"learning_rate": .1}}, [method], [.1], [29001],
                      clients=3, clients_per_round=1, rounds=rounds, test_last_rounds=1)
    spec = run.plan(study)[0]
    policy = create_policy(method, tuple(PEOPLE.values()), 42, clients_per_round=1, request_rate=1)
    block = SimpleNamespace(partition=SimpleNamespace(client_ids=IDS, sha256="synthetic", moved_examples=0), seeds={"model": 1},
                            deadline=DEADLINE, payload=10, head_payload=2, clients=PEOPLE,
                            eligible={c: rounds for c in IDS},
                            dropout=tiered_dropout(IDS, delta=.3, assignment_seed=2, outcome_seed=3))
    observer = audit.QueueObserver(tmp_path, SETTINGS)
    observer.start(study, spec, block, policy)
    return observer, policy


def step(observer, policy, round_id, candidates=None, accepted=True):
    candidates = PEOPLE if candidates is None else candidates
    request = policy.declare_reports(round_id, IDS, 1)
    reports = {c: np.array([1., i / 3]) for i, c in enumerate(candidates)}
    observer.before_selection(policy)
    decision = policy.prepare_selection(round_id, candidates, reports, DEADLINE, 0)
    reservations = {c: ResourceReservation(c, True, .1, .2) for c in decision.final_group}
    outcomes = evaluate_update_outcomes(group=decision.final_group, reservations=reservations,
        metadata_seconds=0, scheduler_seconds=.74, deadline_seconds=20,
        dropped={c: not accepted for c in decision.final_group}, interval_available=lambda *args: True)
    trained = {o.client_id: SimpleNamespace(examples=20) for o in outcomes if o.accepted}
    policy.receive_feedback(round_id, [PolicyFeedback(o.client_id, True, o.accepted, o.status, .3) for o in outcomes])
    before_observation = copy.deepcopy({k: v for k, v in vars(policy).items() if k != "_queue_audit_snapshot"})
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    observer.round_end(policy=policy, round_record={"round": round_id, "online": 3, "candidates": len(candidates)},
        online=IDS, candidates=candidates, reports=reports, request=request,
        reporters=set(candidates), metadata=None, decision=decision, outcomes=outcomes, trained=trained, metadata_seconds=0)
    assert np.array_equal(torch.random.get_rng_state(), torch_state)
    after_rng = np.random.get_state()
    assert all(np.array_equal(a, b) for a, b in zip(numpy_state, after_rng))
    for key in ("queue", "acceptance", "arrivals"):
        if hasattr(policy, key):
            assert np.array_equal(getattr(policy, key), before_observation[key])
    if hasattr(policy, "archive"):
        assert policy.archive.entries == before_observation["archive"].entries
    assert "dropout" not in vars(policy) and "tiers" not in vars(policy)
    return decision, reports, outcomes


def test_observation_preserves_decisions_queues_estimates_and_memory(tmp_path):
    observer, policy = setup_observer(tmp_path)
    plain = create_policy("ga", tuple(PEOPLE.values()), 42, clients_per_round=1, request_rate=1)
    for r in range(1, 4):
        seen, reports, outcomes = step(observer, policy, r, accepted=(r != 2))
        plain.declare_reports(r, IDS, 1)
        expected = plain.prepare_selection(r, PEOPLE, reports, DEADLINE, 0)
        assert seen.final_group == expected.final_group
        assert seen.evidence == expected.evidence
        plain.receive_feedback(r, [PolicyFeedback(o.client_id, True, o.accepted, o.status, .3) for o in outcomes])
        assert np.array_equal(policy.queue, plain.queue)
        assert np.array_equal(policy.acceptance, plain.acceptance)
        assert policy.archive.entries == plain.archive.entries
    native = dict(scheduler_seconds_total=.123, test_rounds_averaged=0, final_val={}, invited=3, accepted=2)
    observer.finish(native)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["invariants_passed"] and result["native_scheduler_seconds"] == .123
    assert result["diagnostic_seconds"] > 0 and result["test_evaluations"] == 0
    assert sum(t["invited"] for t in result["tiers"]) == 3
    assert sum(t["accepted"] for t in result["tiers"]) == 2


def test_empty_candidates_zero_denominators_and_exclusion_withholding(tmp_path):
    observer, policy = setup_observer(tmp_path, rounds=1)
    step(observer, policy, 1, candidates={})
    record = observer.rows[-1]["queue"]
    assert record["all_zero"] is None and record["zero_fraction"] is None
    assert record["full_population_all_zero"] is True
    assert record["candidate_capped_count"] == 0
    assert record["candidate_capped_fraction"] is None
    assert record["noncandidate_withheld"] == 3 and record["candidate_withheld"] == 0
    assert record["reference"] is None and record["queue_objective_share"] is None
    _, tiers = observer.export_clients()
    assert all(t["accepted_per_invitation"] is None for t in tiers)
    observer.stream.close()


def test_capping_is_measured_only_for_decision_candidates(tmp_path):
    observer, policy = setup_observer(tmp_path, rounds=1)
    step(observer, policy, 1, candidates={"A": PEOPLE["A"]})
    q = observer.rows[-1]["queue"]
    assert q["candidate_capped_count"] == 1 and q["candidate_capped_fraction"] == 1
    assert q["noncandidate_withheld"] == 2
    assert q["withheld_total"] == pytest.approx(q["candidate_withheld"] + q["noncandidate_withheld"])
    assert q["reference"]["witness_supports_arrivals"]
    observer.stream.close()


def test_random_exports_outcomes_but_has_no_queue_state(tmp_path):
    observer, policy = setup_observer(tmp_path, method="random", rounds=1)
    step(observer, policy, 1, accepted=False)
    assert observer.rows[0]["queue"] is None
    assert sum(c["invited"] for c in observer.clients.values()) == 1
    assert sum(c["dropout"] for c in observer.clients.values()) == 1
    observer.stream.close()


def test_transition_corruption_is_detected(tmp_path):
    observer, policy = setup_observer(tmp_path, rounds=1)
    original = policy.receive_feedback
    def broken(*args):
        original(*args)
        policy.queue += 1
    policy.receive_feedback = broken
    with pytest.raises(RuntimeError, match="queue transition"):
        step(observer, policy, 1)
    observer.stream.close()


def test_shadow_detects_queue_influence_and_obeys_production_feasibility():
    problem = GroupProblem(("A", "B"), np.eye(2), [0, 2], [.5, .5], [.1, .1], [.2, .2], DEADLINE, 0)
    assert audit.shadow_check(problem, ("A",), 1)["available"] is False
    result = audit.shadow_check(problem, ("A",), 2)
    assert result["available"] and result["groups_differ"]
    assert result["full_best"]["group"] == ["B"] and result["coverage_best"]["group"] == ["A"]
    assert result["executed_full_gap"] == pytest.approx(1)
    reservations = {c: ResourceReservation(c, True, .1, .2) for c in ("A", "B")}
    assert evaluate_deadline_group(tuple(result["full_best"]["group"]), reservations, DEADLINE, metadata_seconds=0).feasible


def test_plan_is_exactly_four_fresh_paired_runs_without_loading_data(monkeypatch, tmp_path):
    # A completed real audit may exist locally; this synthetic plan test owns no output.
    actual_exists = Path.exists
    audit_root = "outputs/queue-audit/queue-activity-dropout-p29001-v1"
    monkeypatch.setattr(Path, "exists", lambda self: False if str(self) == audit_root else actual_exists(self))
    monkeypatch.setattr(audit, "source_identity", lambda: {})
    monkeypatch.setattr(run, "build_block", lambda *a: pytest.fail("plan constructed an environment/model"))
    monkeypatch.setattr(run, "Learner", lambda *a, **k: pytest.fail("plan constructed a learner"))
    settings, study, manifest = audit.prepare(Path("experimental-revision/configs/queue_audit.yaml"))
    assert len(manifest["runs"]) == 4 and study.partitions == [29001]
    assert study.master_seed == 20261224 and study.rounds == 300
    assert {(r["task"], r["method"], r["alpha"]) for r in manifest["runs"]} == {
        (task, method, .1) for task in ("cifar10", "femnist") for method in ("random", "ga")}
    for task in study.tasks:
        pair = [r for r in manifest["runs"] if r["task"] == task]
        assert [{k: v for k, v in r.items() if k not in ("method", "run_id")} for r in pair][0] == {
            k: v for k, v in pair[1].items() if k not in ("method", "run_id")}
    # No output is created by plan. Refuse any existing output root.
    monkeypatch.setattr(Path, "exists", lambda self: str(self) == study.output_root or actual_exists(self))
    with pytest.raises(FileExistsError, match="preserving existing"):
        audit.prepare(Path("experimental-revision/configs/queue_audit.yaml"))


def test_train_val_only_construction_never_accesses_test_arrays():
    from fcs.revision.tasks import TASKS, TaskData
    arrays = {"train_x": np.zeros((2, 1), dtype=np.uint8), "train_y": np.zeros(2, dtype=np.int64),
              "val_x": np.zeros((1, 1), dtype=np.uint8), "val_y": np.zeros(1, dtype=np.int64)}
    data = TaskData(TASKS["cifar10"], arrays, torch.device("cpu"), "fixture", splits=("train", "val"))
    assert set(data.x) == set(data.y) == {"train", "val"}


def test_shared_loop_observer_never_evaluates_test_split_or_trains_a_model(monkeypatch, tmp_path):
    observer, _ = setup_observer(tmp_path, method="random", rounds=1)
    block = observer.block
    block.environment = SimpleNamespace(
        clients={c: SimpleNamespace(computation_multiplier=1) for c in IDS},
        current_status=lambda *a: "eligible", upload_slowdown=lambda *a: 1.,
        interval_available=lambda *a: True)
    calls = []
    class FakeLearner:
        def __init__(self, *a, **k): pass
        def state(self): return {"w": torch.zeros(1)}
        def evaluate(self, state, split):
            assert split == "val", "diagnostic attempted test evaluation"
            calls.append(split)
            return {"accuracy": .5, "loss": 1.}
        def train(self, *a):
            # Fake protocol outcome only: no model forward/backward or optimizer.
            return SimpleNamespace(state=self.state(), examples=20, loss_squared_sum=1,
                                   observations=20, mean_loss=1)
    monkeypatch.setattr(run, "Learner", FakeLearner)
    block.seeds.update({k: 1 for k in ("probe", "model", "policy", "reference", "shuffle")})
    data = SimpleNamespace(spec=SimpleNamespace(name="synthetic"), device=torch.device("cpu"),
                           y={"val": torch.tensor([0, 1])})
    summary, rounds = run.run_one(observer.study, observer.spec, data, block=block, observer=observer,
                                 evaluate_test=False)
    assert calls == ["val", "val"]
    assert summary["final_test"] is None and summary["test_rounds_averaged"] == 0
    assert summary["test_accuracy"] is None and len(rounds) == 1


def test_hidden_tiers_unreadable_until_feedback(tmp_path):
    observer, policy = setup_observer(tmp_path, rounds=1)
    original = observer.block.dropout
    gate = {"after_feedback": False}
    class GuardedDropout:
        @property
        def tiers(self):
            assert gate["after_feedback"]
            return original.tiers
        def probability(self, c):
            assert gate["after_feedback"]
            return original.probability(c)
    observer.block.dropout = GuardedDropout()
    receive = policy.receive_feedback
    def feedback(*args):
        receive(*args)
        gate["after_feedback"] = True
    policy.receive_feedback = feedback
    step(observer, policy, 1)
    observer.stream.close()
