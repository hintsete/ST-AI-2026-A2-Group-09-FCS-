from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.baselines import BaselineClient, PolicyFeedback
from fcs.deadlines import DeadlineConfig
from fcs.revision import analyse, run
from fcs.revision.policies import B0_OBJECTIVE_LABELS, create_policy
from fcs.revision.search import GroupProblem, SearchConfig, genetic_search
from fcs.revision.tasks import load_task


def problem(coverage_weight=1.0, queue_weight=1.0):
    similarity = [[1., .8, 0.], [.8, 1., 0.], [0., 0., 1.]]
    deadline = DeadlineConfig(600.0, 4., 2., .74, 1)
    return GroupProblem(("a", "b", "c"), similarity, [0., 0., 1.], [.5] * 3,
                        [.1] * 3, [.4] * 3, deadline, 0., coverage_weight, queue_weight)


@pytest.mark.parametrize("coverage, queue, winner", [(1, 1, 2), (1, .5, 0), (1, 2, 2), (1, .25, 0), (1, 0, 0), (0, 1, 2)])
def test_weighted_scores_drive_greedy_repair_and_ga_without_changing_feasibility(coverage, queue, winner):
    weighted, base = problem(coverage, queue), problem()
    for group in ((), (0,), (1,), (2,), (0, 2)):
        score = weighted.score(group)
        original = base.score(group)
        assert (score.coverage, score.queue) == (original.coverage, original.queue)
        assert score.fitness == coverage * original.coverage + queue * original.queue
        assert weighted.feasible(group) == base.feasible(group)
    assert weighted.greedy().group == (winner,)
    assert weighted.repair((0, 2)) == ((winner,), 1)
    result = genetic_search(weighted, SearchConfig(memory_enabled=False), seed=9, round_id=3)
    assert result.selected.group == weighted.exact().group == (winner,)
    assert result.audit["fitness_requests"] == 504 and result.audit["generations"] == 20


@pytest.mark.parametrize("coverage, queue", [(0, 0), (1, -1), (-1, 1), (np.nan, 1), (1, np.inf), ("1", 1), (True, 1)])
def test_invalid_objective_weights_rejected(coverage, queue):
    with pytest.raises(ValueError, match="objective weights"):
        problem(coverage, queue)


def test_method_overrides_are_independent_and_do_not_change_credit_or_arrivals():
    candidates = {c: BaselineClient(c, 20, .1, .4) for c in "abc"}
    reports = dict(zip(candidates, np.eye(3), strict=True))
    deadline = DeadlineConfig(600., 5., 2., .74, 2)
    feedback = [PolicyFeedback("a", True, True, "success", .5),
                PolicyFeedback("b", True, False, "dropout", .5)]
    results = []
    for opts in ({}, {"coverage_weight": 1.0, "queue_weight": 2.0}, {"coverage_weight": 0., "queue_weight": 1.}):
        policy = create_policy("b0_wq1", tuple(candidates.values()), 5, clients_per_round=2,
                               request_rate=0.1, coverage_weight=0.5, queue_weight=1.0, options=opts)
        policy.queue[:] = [1.0, 1.0, 0.4]
        policy.declare_reports(1, tuple(candidates), 2)
        evidence = policy.prepare_selection(1, candidates, reports, deadline, 0.).evidence
        assert policy.archive is None and policy.credit == "accepted"
        assert evidence["weighted_coverage"] == evidence["coverage"] * opts.get("coverage_weight", 0.5)
        assert evidence["weighted_queue_service"] == evidence["queue_service"] * opts.get("queue_weight", 1.0)
        assert evidence["final_fitness"] == evidence["weighted_coverage"] + evidence["weighted_queue_service"]
        policy.receive_feedback(1, feedback)
        assert policy.queue == pytest.approx(np.array([0., 1., .4]) + policy.arrivals)
        assert policy.acceptance == pytest.approx([.6, .4, .5])
        results.append(policy)
    for policy in results[1:]:
        np.testing.assert_array_equal(policy.arrivals, results[0].arrivals)
        np.testing.assert_array_equal(policy.queue, results[0].queue)


@pytest.mark.parametrize("preset, horizon", [("smoke", 10), ("pilot", 100)])
def test_femnist_matrix_uses_paired_conditions(preset, horizon):
    base = Path("experimental-revision/configs")
    study = run.load_study(base / f"ausr_objective_{preset}.yaml")
    original = run.load_study(base / f"ausr_femnist_{preset}.yaml")
    assert study.tasks == original.tasks and study.rounds == horizon and study.partitions == [101]
    assert set(study.methods) == B0_OBJECTIVE_LABELS.keys()
    assert {r["alpha"] for r in run.plan(study)} == {0.1}
    assert run.setting_conflicts(study, original) == [f"method_options: {study.method_options} / {{}}"]


def test_study_rejects_effective_zero_objective(tmp_path):
    study = run.Study("invalid", str(tmp_path), {"synthetic": {"learning_rate": .1}}, ["b0_wq1"], [.1], [101],
                      method_options={"b0_wq1": {"coverage_weight": 0., "queue_weight": 0.}})
    with pytest.raises(ValueError, match="both be zero"):
        study.validate()


def test_default_runner_matches_b0_and_logs_scale_statistics(tmp_path):
    arms = ["row_c", "b0_wq1", "b0_wq05", "b0_queue_only"]
    study = run.Study("weights", str(tmp_path), {"synthetic": {"learning_rate": .1}}, arms, [.1], [101],
                      clients=100, clients_per_round=3, rounds=4, test_last_rounds=2, minimum_client_examples=8,
                      method_options={"b0_wq05": {"queue_weight": .5}, "b0_queue_only": {"coverage_weight": 0.}}).validate()
    data = load_task("synthetic", None, torch.device("cpu"))
    specs = run.plan(study)
    block = run.build_block(study, specs[0], data.spec, data.labels)
    by_arm = {r["method"]: run.run_one(study, r, data, block=block) for r in specs}
    base, baseline = by_arm["row_c"]
    b0, rounds = by_arm["b0_wq1"]
    for key in ("eligible_counts", "initial_model_sha256", "seeds", "accepted_counts", "test_accuracy"):
        assert b0[key] == base[key]
    for original, current in zip(baseline, rounds, strict=True):
        for key in ("report_seconds", "selected", "accepted", "search", "statuses", "val"):
            assert original[key] == current[key]
    for summary, records in by_arm.values():
        assert summary["coverage_dominant_rounds"] + summary["queue_dominant_rounds"] + summary[
            "objective_component_tied_rounds"] == study.rounds
        for r in records:
            s = r["search"]
            assert s["weighted_coverage"] + s["weighted_queue_service"] == s["final_fitness"]
        assert summary["queue_service_mean"] == pytest.approx(np.mean([r["search"]["queue_service"] for r in records]))
    assert by_arm["b0_queue_only"][0]["weighted_coverage_max"] == 0.0
    blocks = {("synthetic", "moderate", .1): {101: {method: s for method, (s, _) in by_arm.items()}}}
    table = analyse.describe(study, blocks)
    assert table[1]["queue_objective_share_mean"] == b0["queue_objective_share"]
    assert table[2]["queue_weight_mean"] == .5
