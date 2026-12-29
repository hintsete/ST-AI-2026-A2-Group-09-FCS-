from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group
from fcs.revision import analyse, run
from fcs.revision.mutation import MAX_SWAP_PROPOSALS, GuidedSwap
from fcs.revision.search import OPERATOR_TOTALS, GroupProblem, SearchConfig, genetic_search
from fcs.revision.tasks import load_task


def made_problem(uploads, queues, *, limit=2, window=1.0, deadline=4.0, compute=None):
    ids = tuple(f"c{i:04d}" for i in range(len(uploads)))
    compute = compute if compute is not None else [.1] * len(ids)
    config = DeadlineConfig(600.0, deadline, window, .74, limit)
    problem = GroupProblem(ids, np.eye(len(ids)), queues, [.5] * len(ids), compute, uploads, config, .2)
    resources = {c: ResourceReservation(c, True, a, b) for c, a, b in zip(ids, compute, uploads, strict=True)}
    return problem, config, resources


def test_guided_swap_prefers_an_exact_feasible_gain():
    problem, config, reservations = made_problem([.45, .2, .1, .18], [.1, 1., 2., .3])
    start = (0, 1)
    guide = GuidedSwap(problem)
    result = guide.mutate(start, True, np.random.default_rng(5), 0.0)
    assert result.group == (1, 2)
    assert 0 < result.proposals <= MAX_SWAP_PROPOSALS
    assert problem.objective_evaluations == 0  # The guide uses marginal terms rather than full fitness calls.
    ids = tuple(problem.ids[i] for i in result.group)
    assert evaluate_deadline_group(ids, reservations, config, metadata_seconds=.2).feasible
    assert problem.score(result.group).fitness > problem.score(start).fitness


@pytest.mark.parametrize("resources", [
    {"uploads": [.35, .35, .85, .85], "window": .95},
    {"uploads": [.35, .35, .85, .85], "window": 2.0, "deadline": 2.45, "compute": [.1, .1, .55, .55]},
])
def test_no_feasible_swap_retains_original_under_window_or_deadline(resources):
    problem, _, _ = made_problem(queues=[.1, .2, 2., 3.], **resources)
    assert problem.feasible((0, 1)) and problem.feasible((2,)) and problem.feasible((3,))
    for exploration in (0.0, 1.0):
        result = GuidedSwap(problem).mutate((0, 1), True, np.random.default_rng(4), exploration)
        assert result.group == (0, 1) and result.proposals == 4


def test_guide_can_rescue_infeasible_swap_and_leaves_cardinality_to_repair():
    problem, _, _ = made_problem([.65, .65, .1, .1], [10., 9., 1., 0.])
    guide = GuidedSwap(problem)
    assert not problem.feasible((0, 1))
    swap = guide.mutate((0, 1), False, np.random.default_rng(4), 0.)
    assert swap.group == (0, 2) and problem.feasible(swap.group)
    assert problem.score(swap.group).fitness < problem.score((0, 1)).fitness
    assert guide.mutate((), True, np.random.default_rng(4), 1.).proposals == 0
    assert guide.mutate((0, 1, 2), False, np.random.default_rng(4), 1.).group == (0, 1, 2)
    assert guide.mutate((0, 1, 2, 3), False, np.random.default_rng(4), 1.).proposals == 0


def test_exploration_can_take_a_feasible_downhill_swap_and_is_seeded():
    problem, _, _ = made_problem([.2] * 12, [100.] + [0.] * 11, limit=1)
    guide = GuidedSwap(problem)
    assert guide.mutate((0,), True, np.random.default_rng(9), 0.).group == (0,)
    explored = guide.mutate((0,), True, np.random.default_rng(9), 1.)
    assert explored == guide.mutate((0,), True, np.random.default_rng(9), 1.)
    assert explored.group != (0,) and explored.proposals == 1 and problem.feasible(explored.group)


@pytest.mark.parametrize("exploration", [0., 1.])
def test_guide_limits_proposals_on_large_candidate_sets(exploration):
    problem, _, _ = made_problem([.35, .35] + [.85] * 298, [0.] * 300, window=.95)
    result = GuidedSwap(problem).mutate((0, 1), True, np.random.default_rng(3), exploration)
    assert result.group == (0, 1) and result.proposals == MAX_SWAP_PROPOSALS


@pytest.mark.parametrize("crossover", ["uniform", "feasible"])
def test_ga_keeps_the_bitflip_gate_and_breeding_budget_with_either_crossover(crossover):
    results = {}
    for mutation in ("bitflip", "guided-swap"):
        cfg = SearchConfig(memory_enabled=False, crossover_mode=crossover, mutation_mode=mutation,
                           track_operator_metrics=True)
        problem, _, _ = made_problem([.25, .36, .45, .53] * 4, [float(i) / 16 for i in range(16)])
        result = genetic_search(problem, cfg, seed=5, round_id=2)
        stats = result.audit
        assert stats["fitness_requests"] == 504 and stats["generations"] == 20
        assert stats["mutated_offspring"] == (24 - 2) * 20
        assert problem.feasible(result.selected.group) and result.selected.rank <= result.incumbent.rank
        assert stats["mutation_seconds"] > 0
        assert stats["repair_required_requests"] == stats["fitness_requests"] - stats["raw_feasible_requests"]
        assert stats["swap_proposals"] == stats["successful_swaps"] + stats["rejected_swaps"]
        assert stats["swap_proposals"] <= MAX_SWAP_PROPOSALS * stats["mutation_attempts"]
        if mutation == "guided-swap":
            assert stats["successful_swaps"] > 0
            replay = genetic_search(made_problem([.25, .36, .45, .53] * 4, [float(i) / 16 for i in range(16)])[0],
                                    cfg, seed=5, round_id=2)
            assert result.selected == replay.selected
            for field in stats.keys() - {"crossover_seconds", "mutation_seconds", "repair_seconds"}:
                assert stats[field] == replay.audit[field]
        else:
            assert stats["successful_swaps"] == 0
        results[mutation] = stats
    assert results["bitflip"]["mutation_attempts"] == results["guided-swap"]["mutation_attempts"]
    assert results["bitflip"]["crossover_operations"] == results["guided-swap"]["crossover_operations"]


@pytest.mark.parametrize("mode, exploration", [("other", .1), ("guided-swap", -.1), ("bitflip", np.nan)])
def test_invalid_mutation_options(mode, exploration):
    with pytest.raises(ValueError, match="mutation_"):
        SearchConfig(mutation_mode=mode, mutation_exploration=exploration)


@pytest.mark.parametrize("preset, rounds", [("smoke", 10), ("pilot", 100)])
def test_matrix_matches_baseline_settings(preset, rounds):
    folder = Path("experimental-revision/configs")
    study = run.load_study(folder / f"ausr_mutation_{preset}.yaml")
    base = run.load_study(folder / f"ausr_crossover_{preset}.yaml")
    assert study.tasks == base.tasks and study.rounds == rounds
    assert study.methods == [*base.methods, "b0_uniform_swap", "b0_feasible_swap"]
    assert {(item["alpha"], item["partition"]) for item in run.plan(study)} == {(.1, 101)}
    disagreements = run.setting_conflicts(study, base)
    assert len(disagreements) == 1 and disagreements[0].startswith("method_options:")


def test_runner_and_analysis_save_mutation_metrics(tmp_path):
    methods = ["b0_uniform", "b0_feasible", "b0_uniform_swap", "b0_feasible_swap"]
    study = run.Study("mutation", str(tmp_path), {"synthetic": {"learning_rate": .1}}, methods, [.1], [101],
                      clients=70, clients_per_round=3, rounds=3, test_last_rounds=2, minimum_client_examples=8).validate()
    data = load_task("synthetic", None, torch.device("cpu"))
    specs = run.plan(study)
    block = run.build_block(study, specs[0], data.spec, data.labels)
    results = {item["method"]: run.run_one(study, item, data, block=block) for item in specs}
    for method, (summary, rows) in results.items():
        assert all(summary[f"{k}_total"] == sum(r["search"][k] for r in rows) for k in OPERATOR_TOTALS)
        assert summary["mutation_attempt_rate"] == summary["mutation_attempts_total"] / summary["mutated_offspring_total"]
        assert summary["repair_rate"] == summary["repair_required_requests_total"] / summary["fitness_requests_total"]
        if method.startswith("b0_feasible"):
            assert summary["infeasible_after_crossover_total"] == 0
        if method.endswith("_swap"):
            assert summary["swap_proposals_total"] > 0
    blocks = {("synthetic", "moderate", .1): {101: {method: s for method, (s, _) in results.items()}}}
    table = analyse.describe(study, blocks)
    assert table[2]["mutation_seconds_total_mean"] > 0 and table[2]["repair_rate_mean"] is not None
