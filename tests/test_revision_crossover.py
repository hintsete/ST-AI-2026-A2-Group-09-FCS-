from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group
from fcs.revision import analyse, run, search
from fcs.revision.search import GroupProblem, SearchConfig, feasible_crossover, genetic_search
from fcs.revision.tasks import load_task


def fixture_problem(*, limit=3, window=1.5, deadline=4.0):
    config = DeadlineConfig(600, deadline, window, 0.74, limit)
    compute, upload = [.1, .35, .2, .05], [.3, .65, .65, .1]
    ids = ("a", "b", "c", "d")
    resources = {c: ResourceReservation(c, True, t, u) for c, t, u in zip(ids, compute, upload, strict=True)}
    problem = GroupProblem(ids, np.eye(4), [.4] * 4, [.6] * 4, compute, upload, config, .2)
    return problem, config, resources


@pytest.mark.parametrize("config", [{"limit": 2}, {"window": 1.2}, {"window": 4., "deadline": 2.25}])
def test_crossover_checks_count_window_and_deadline(config):
    problem, deadline, resources = fixture_problem(**config)
    left, right = (0, 1), (0, 2)
    assert problem.feasible(left) and problem.feasible(right) and not problem.feasible((0, 1, 2))
    found = set()
    for seed in range(20):
        children = feasible_crossover(problem, left, right, np.random.default_rng(seed))
        assert children == feasible_crossover(problem, left, right, np.random.default_rng(seed))
        for child in children:
            found.add(child)
            assert child == tuple(sorted(set(child))) and 0 in child
            assert set(child) <= set(left) | set(right)
            ids = tuple(problem.ids[i] for i in child)
            assert evaluate_deadline_group(ids, resources, deadline, metadata_seconds=.2).feasible
    assert found == {left, right}


@pytest.mark.parametrize("parents", [((0, 1), (0, 1)), ((), ()), ((), (0,)), ((1,), (2,)), ((0,), (0,))])
def test_crossover_edge_cases(parents):
    problem, _, _ = fixture_problem()
    left, right = parents
    rng, uniform_rng = np.random.default_rng(17), np.random.default_rng(17)
    children = feasible_crossover(problem, left, right, rng)
    uniform_rng.random(problem.n)
    assert rng.random() == uniform_rng.random()
    for child in children:
        assert problem.feasible(child)
        assert set(left) & set(right) <= set(child) <= set(left) | set(right)
    if left == right:
        assert children == (left, right)


def test_crossover_checks_exact_boundary_and_rejects_unknown_candidate():
    problem, deadline, resources = fixture_problem(window=1.6)
    left, right = (0, 1), (0, 2)
    assert feasible_crossover(problem, left, right, np.random.default_rng(2)) == ((0, 1, 2),) * 2
    assert evaluate_deadline_group(("a", "b", "c"), resources, deadline, metadata_seconds=.2).feasible
    with pytest.raises(ValueError, match="unknown candidate"):
        feasible_crossover(problem, (-1,), (0,), np.random.default_rng(2))
    with pytest.raises(ValueError, match="crossover_mode"):
        SearchConfig(crossover_mode="unknown")


def constrained_problem():
    n = 16
    ids = tuple(f"c{i:02d}" for i in range(n))
    vectors = np.random.default_rng(17).random((n, 8))
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return GroupProblem(ids, unit @ unit.T, [i / n for i in range(n)], [.5] * n, [.1] * n, [.4] * n,
                        DeadlineConfig(600, 3., 1., .74, 2), .2)


def test_search_uses_feasible_phenotypes_preserves_mutation_and_measures_repairs(monkeypatch):
    seen = []
    crossover = search.feasible_crossover

    def observe(problem, left, right, rng):
        assert problem.feasible(left) and problem.feasible(right)
        seen.append((left, right))
        return crossover(problem, left, right, rng)

    monkeypatch.setattr(search, "feasible_crossover", observe)
    cfg = SearchConfig(memory_enabled=False, crossover_mode="feasible")
    problem = constrained_problem()
    first = genetic_search(problem, cfg, seed=5, round_id=3)
    assert first.audit["crossover_operations"] == len(seen) > 0
    assert first.audit["crossover_offspring"] == 2 * len(seen)
    assert first.audit["infeasible_after_crossover"] == 0
    assert first.audit["mutated_offspring"] == (24 - 2) * 20
    assert first.audit["infeasible_after_mutation"] > 0
    assert first.audit["repair_calls"] == problem.repair_count > 0
    assert first.audit["crossover_seconds"] > 0 and first.audit["repair_seconds"] > 0
    assert first.audit["fitness_requests"] == 504 and first.audit["generations"] == 20
    assert 0 < first.audit["population_unique_fraction_mean"] <= 1
    assert problem.feasible(first.selected.group) and first.selected.rank <= first.incumbent.rank
    second = genetic_search(constrained_problem(), cfg, seed=5, round_id=3)
    assert first.selected == second.selected and first.incumbent == second.incumbent
    for key in first.audit.keys() - {"repair_seconds", "crossover_seconds", "mutation_seconds"}:
        assert first.audit[key] == second.audit[key]


def test_uniform_is_default_and_instrumentation_preserves_search():
    untouched = genetic_search(constrained_problem(), SearchConfig(memory_enabled=False), seed=5, round_id=3)
    measured = genetic_search(constrained_problem(), SearchConfig(memory_enabled=False, crossover_mode="uniform",
                                                                  track_operator_metrics=True), seed=5, round_id=3)
    assert SearchConfig().crossover_mode == "uniform" and "crossover_operations" not in untouched.audit
    assert measured.selected == untouched.selected and measured.incumbent == untouched.incumbent
    assert all(measured.audit[k] == v for k, v in untouched.audit.items())
    assert measured.audit["infeasible_after_crossover"] > 0


@pytest.mark.parametrize("preset, rounds", [("smoke", 10), ("pilot", 100)])
def test_matrix_keeps_matched_b0_conditions(preset, rounds):
    folder = Path("experimental-revision/configs")
    study = run.load_study(folder / f"ausr_crossover_{preset}.yaml")
    base = run.load_study(folder / f"ausr_femnist_{preset}.yaml")
    assert study.tasks == base.tasks and not run.setting_conflicts(study, base) and study.rounds == rounds
    assert {(r["partition"], r["alpha"], r["method"]) for r in run.plan(study)} == {
        (101, 0.1, "b0_uniform"), (101, 0.1, "b0_feasible")}


def test_runner_totals_and_comparison_include_operator_metrics(tmp_path):
    methods = ["row_c", "b0_uniform", "b0_feasible"]
    study = run.Study("crossover", str(tmp_path), {"synthetic": {"learning_rate": .1}}, methods, [.1], [101],
                      clients=100, clients_per_round=3, rounds=4, test_last_rounds=2, minimum_client_examples=8).validate()
    data = load_task("synthetic", None, torch.device("cpu"))
    specs = run.plan(study)
    block = run.build_block(study, specs[0], data.spec, data.labels)
    results = {r["method"]: run.run_one(study, r, data, block=block) for r in specs}
    previous, uniform = results["row_c"][1], results["b0_uniform"][1]
    for a, b in zip(previous, uniform, strict=True):
        for key in ("selected", "accepted", "statuses", "val", "report_seconds"):
            assert a[key] == b[key]
    for method in methods[1:]:
        summary, rounds = results[method]
        for key in search.OPERATOR_TOTALS:
            assert summary[f"{key}_total"] == sum(r["search"][key] for r in rounds)
        assert summary["objective_evaluations_total"] == sum(r["search"]["objective_evaluations"] for r in rounds)
    assert results["b0_uniform"][0]["infeasible_after_crossover_total"] > 0
    assert results["b0_feasible"][0]["crossover_infeasible_rate"] == 0
    blocks = {("synthetic", "moderate", .1): {101: {arm: summary for arm, (summary, _) in results.items()}}}
    assert analyse.describe(study, blocks)[-1]["crossover_infeasible_rate_mean"] == 0
