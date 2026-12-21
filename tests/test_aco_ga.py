from __future__ import annotations

import numpy as np
import pytest

from fcs.gradient_coverage import SimilarityMatrix
from fcs.aco_ga import (
    ACOGAConfig, construction_probabilities, initialize_pheromones,
    pair_key, reinforce_pheromones, run_aco_ga,
)
from fcs.deadlines import DeadlineConfig, ResourceReservation
from fcs.direct_ga import RevisionFitnessState, RevisionGAConfig, run_direct_ga, score_group


def state(*, zero_cost: bool = False) -> RevisionFitnessState:
    ids = ("A", "B", "C")
    resources = {client: ResourceReservation(
        client, True, 0.0 if zero_cost else 0.1, 0.0 if zero_cost else 0.1)
        for client in ids}
    return RevisionFitnessState(
        SimilarityMatrix(ids, np.array([[1, .8, .1], [.8, 1, .2], [.1, .2, 1.]])),
        {"A": .1, "B": .4, "C": .7}, {"A": .8, "B": .6, "C": .5}, resources,
        DeadlineConfig(10, 2, 1, .74, 2), 0, 1,
    )


def test_disabled_hybrid_is_exact_original_path() -> None:
    cfg = RevisionGAConfig(population_size=24, generations=2, max_fitness_requests=300)
    original = run_direct_ga(state(), cfg, seed=9, round_id=2)
    disabled = run_aco_ga(state(), cfg, ACOGAConfig(), seed=9, round_id=2)
    assert disabled.selected == original.selected
    assert disabled.feasible_groups == original.feasible_groups
    for key in original.audit:
        if key not in {"runtime_seconds", "component_seconds"}:
            assert disabled.audit[key] == original.audit[key]


def test_hand_marginals_and_pheromone_changes_probability() -> None:
    current = state()
    prefix = ("A",)
    base = score_group(current, prefix).fitness
    marginals = {c: score_group(current, (*prefix, c)).fitness - base for c in ("B", "C")}
    tau = initialize_pheromones(current.client_ids)
    plain = construction_probabilities(state=current, prefix=prefix, candidates=("B", "C"),
        marginals=marginals, pheromones=tau, pheromone_enabled=False)
    tau[pair_key("A", "B")] = 1.0
    tau[pair_key("A", "C")] = .1
    learned = construction_probabilities(state=current, prefix=prefix, candidates=("B", "C"),
        marginals=marginals, pheromones=tau, pheromone_enabled=True)
    assert sum(plain.values()) == pytest.approx(1)
    assert sum(learned.values()) == pytest.approx(1)
    assert learned["B"] > plain["B"]


def test_zero_cost_is_finite_uniform_limiting_case() -> None:
    current = state(zero_cost=True)
    probabilities = construction_probabilities(
        state=current, prefix=(), candidates=("A", "B"),
        marginals={"A": 1, "B": 2}, pheromones=initialize_pheromones(current.client_ids),
        pheromone_enabled=True)
    assert probabilities == pytest.approx({"A": .5, "B": .5})
    assert all(np.isfinite(list(probabilities.values())))


def test_pair_symmetry_bounds_reinforcement_and_reset() -> None:
    current = state()
    initial = initialize_pheromones(current.client_ids)
    assert pair_key("B", "A") == ("A", "B")
    ranked = (score_group(current, ("A", "B")), score_group(current, ("C",)))
    updated = reinforce_pheromones(initial, ranked, current, ACOGAConfig(True, True))
    assert all(.1 <= value <= 1 for value in updated.values())
    assert initialize_pheromones(current.client_ids) == initial
    assert updated != initial


@pytest.mark.parametrize("pheromone", [False, True])
def test_hybrid_bounded_feasible_canonical_and_incumbent_retained(pheromone: bool) -> None:
    result = run_aco_ga(
        state(), RevisionGAConfig(population_size=24, generations=2, max_fitness_requests=300),
        ACOGAConfig(True, pheromone), seed=11, round_id=1)
    assert result.audit["fitness_requests"] <= 300
    assert result.selected.fitness + 1e-12 >= result.incumbent.fitness
    assert result.selected.group == tuple(sorted(result.selected.group))
    assert all(score.group == tuple(sorted(score.group)) for score in result.evaluated_best_first)
    assert all(np.isfinite([score.fitness for score in result.evaluated_best_first]))


def test_empty_singleton_and_exhausted_budget_terminate() -> None:
    empty = RevisionFitnessState(SimilarityMatrix((), np.zeros((0, 0))), {}, {}, {},
        DeadlineConfig(10, 1, 1, .74, 2), 0, 1)
    assert "tiny_space" in run_aco_ga(empty, RevisionGAConfig(), ACOGAConfig(True, True),
        seed=1, round_id=1).audit["stop_reason"]
    result = run_aco_ga(state(), RevisionGAConfig(max_fitness_requests=25),
        ACOGAConfig(True, True), seed=1, round_id=1)
    assert result.audit["stop_reason"] == "fitness_request_budget"
    assert result.audit["fitness_requests"] == 25
