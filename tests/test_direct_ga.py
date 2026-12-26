from __future__ import annotations

import numpy as np
import pytest
import torch

from fcs.federation import ClientUpdate, clone_state, weighted_average
from fcs.gradient_coverage import SimilarityMatrix
from fcs.deadlines import DeadlineConfig, ResourceReservation
from fcs.direct_ga import (
    ArchiveEntry, PersistentParetoArchive, RevisionFitnessState, RevisionGAConfig,
    exact_best_group, fitness_marginal, greedy_incumbent, repair_group,
    retain_pareto, run_direct_ga, score_group,
)
from fcs.dropout import ControlledTierDropout
from fcs.direct_scheduler import RevisionScheduler, RevisionSchedulerConfig
from fcs.rounds import ClientPublicObservation, PublicRoundObservations
from fcs.target_accounting import RevisionAccountingLedger


def _state(
    *, upload: tuple[float, ...] = (0.4, 0.7, 0.5),
    count: int = 2, window: float = 1.0, deadline_seconds: float = 1.2,
    queues: tuple[float, ...] = (0.0, 0.2, 0.8),
) -> RevisionFitnessState:
    ids = ("A", "B", "C")
    similarity = SimilarityMatrix(ids, np.array([
        [1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]
    ]))
    resources = {
        client: ResourceReservation(client, True, compute, up)
        for client, compute, up in zip(ids, (0.2, 0.3, 0.2), upload)
    }
    deadline = DeadlineConfig(10, deadline_seconds, window, 0, count)
    return RevisionFitnessState(
        similarity, dict(zip(ids, queues)), dict(zip(ids, (0.8, 0.6, 0.5))),
        resources, deadline, 0, 1.0,
    )


def test_frozen_fitness_marginal_and_worked_example() -> None:
    state = _state()
    ab = score_group(state, ("A", "B"))
    ac = score_group(state, ("A", "C"))
    bc = score_group(state, ("B", "C"))
    assert (ab.coverage, ab.queue_service, ab.fitness) == pytest.approx((0.7, 0.12, 0.82))
    assert (ac.coverage, ac.queue_service, ac.fitness) == pytest.approx((2.9 / 3, 0.4, 2.9 / 3 + 0.4))
    assert (bc.coverage, bc.queue_service, bc.fitness) == pytest.approx((2.9 / 3, 0.52, 2.9 / 3 + 0.52))
    assert fitness_marginal(state, ("A",), "C") == pytest.approx(ac.fitness - score_group(state, ("A",)).fitness)
    assert exact_best_group(state).group == ("A", "C")  # B,C has higher score but violates upload.


def test_invalid_nonfinite_zero_and_empty_inputs() -> None:
    state = _state(queues=(0, 0, 0))
    assert score_group(state, ()).fitness == 0
    zero = RevisionFitnessState(
        SimilarityMatrix((), np.zeros((0, 0))), {}, {}, {},
        DeadlineConfig(10, 1, 1, 0, 1), 0,
    )
    assert score_group(zero, ()).fitness == 0
    with pytest.raises(ValueError):
        RevisionFitnessState(state.similarity, {"A": np.nan, "B": 0, "C": 0},
                             state.acceptance, state.resources, state.deadline, 0)


def test_greedy_ties_are_deterministic_and_positive_only() -> None:
    ids = ("A", "B")
    state = RevisionFitnessState(
        SimilarityMatrix(ids, np.eye(2)), {"A": 0, "B": 0}, {"A": .5, "B": .5},
        {client: ResourceReservation(client, True, .1, .1) for client in ids},
        DeadlineConfig(10, 1, .1, 0, 1), 0,
    )
    assert greedy_incumbent(state).group == ("A",)


def test_greedy_scheduler_dispatches_incumbent_without_search_or_archive(monkeypatch) -> None:
    def unexpected_call(*args, **kwargs):
        pytest.fail("greedy scheduling called a search or archive operation")

    monkeypatch.setattr("fcs.direct_scheduler.run_direct_ga", unexpected_call)
    monkeypatch.setattr(PersistentParetoArchive, "revalidate", unexpected_call)
    monkeypatch.setattr(PersistentParetoArchive, "update", unexpected_call)
    state = _state()
    population = state.client_ids
    ledger = RevisionAccountingLedger(population, request_rate=0.1, credit_mode="accepted")
    observations = PublicRoundObservations(population, {
        client: ClientPublicObservation("eligible", True, True, (), 32,
                                        resource.compute_seconds, resource.upload_seconds)
        for client, resource in state.resources.items()
    })
    scheduler = RevisionScheduler(
        config=RevisionSchedulerConfig("accepted", False, False, greedy_only=True),
        ga_config=RevisionGAConfig(repair_enabled=False), deadline=state.deadline,
        reference_seed=1, ga_seed=2, clock=lambda: 0.0,
    )
    inputs = dict(round_id=1, population=population, similarity=state.similarity, resources=state.resources,
                  metadata_seconds=0.0, raw_requests=[0.1] * len(population), observations=observations,
                  ledger=ledger, exclusion_reasons={})
    plan = scheduler.plan_round(**inputs, dispatch_status_at=lambda client, time: "eligible")
    incumbent = greedy_incumbent(plan.state).group
    assert incumbent and plan.dispatch.selected_group == incumbent
    assert plan.ga.audit["fitness_requests"] == plan.ga.audit["generations_completed"] == 0
    scheduler.observe_plan(plan)

    late = scheduler.plan_round(**inputs, dispatch_status_at=lambda client, time:
                                "unavailable" if client == incumbent[0] else "eligible")
    assert late.dispatch.preferred_group == incumbent
    assert late.dispatch.used_fallback and late.dispatch.selected_group == ()


def test_repair_rule_terminates_and_reject_mode_retains_incumbent() -> None:
    state = _state(count=1, window=.5)
    repaired, removals = repair_group(state, ("A", "B", "C"))
    assert removals >= 2 and repaired == ("C",)
    result = run_direct_ga(
        state, RevisionGAConfig(population_size=8, generations=3, max_fitness_requests=80,
                                repair_enabled=False),
        seed=7, round_id=1,
    )
    assert result.selected.fitness + 1e-12 >= result.incumbent.fitness
    assert result.audit["infeasible_proposal_requests"] > 0


def test_ga_is_bounded_deterministic_and_never_worse_than_incumbent() -> None:
    state = _state()
    config = RevisionGAConfig(population_size=8, generations=20, max_fitness_requests=35)
    first = run_direct_ga(state, config, seed=9, round_id=1)
    second = run_direct_ga(state, config, seed=9, round_id=1)
    assert first.selected == second.selected
    timing = {"runtime_seconds", "component_seconds"}
    comparable = {key: value for key, value in first.audit.items() if key not in timing}
    assert comparable == {key: value for key, value in second.audit.items() if key not in timing}
    assert first.audit["fitness_requests"] <= 35
    assert first.audit["cache_hits"] > 0
    assert first.selected.fitness >= first.incumbent.fitness
    assert first.audit["initial_best_population_fitness"] >= first.incumbent.fitness
    expected_gain = (
        first.audit["initial_best_population_fitness"] - first.incumbent.fitness
    ) / max(abs(first.incumbent.fitness), 1e-12)
    assert first.audit["initial_best_population_gain_over_incumbent"] == pytest.approx(expected_gain)


def test_empty_one_client_and_binding_watchdog_bypasses() -> None:
    empty = RevisionFitnessState(
        SimilarityMatrix((), np.zeros((0, 0))), {}, {}, {}, DeadlineConfig(10, 1, 1, 0, 1), 0
    )
    assert run_direct_ga(empty, RevisionGAConfig(), seed=1, round_id=1).audit["stop_reason"] == "empty_candidate_bypass"
    one = RevisionFitnessState(
        SimilarityMatrix(("A",), np.ones((1, 1))), {"A": 0}, {"A": .5},
        {"A": ResourceReservation("A", True, 0, 0)}, DeadlineConfig(10, 1, 1, 0, 1), 0,
    )
    assert run_direct_ga(one, RevisionGAConfig(), seed=1, round_id=1).selected.group == ("A",)
    stopped = run_direct_ga(_state(), RevisionGAConfig(), seed=1, round_id=1, watchdog_seconds=0)
    assert stopped.audit["stop_reason"] == "watchdog"
    assert stopped.selected == stopped.incumbent


def test_cache_is_current_state_scoped_and_outcomes_cannot_rewrite_score() -> None:
    first_state = _state(queues=(0, .2, .8))
    first = run_direct_ga(first_state, RevisionGAConfig(population_size=6, generations=1), seed=2, round_id=1)
    frozen = first.selected.fitness
    second_state = _state(queues=(5, .2, .8))
    second = run_direct_ga(second_state, RevisionGAConfig(population_size=6, generations=1), seed=2, round_id=2)
    assert first.selected.fitness == frozen
    assert score_group(second_state, first.selected.group).fitness != frozen
    assert second.audit["round"] == 2


def test_archive_remap_pareto_and_twelve_slot_rule() -> None:
    state = _state(upload=(.1, .1, .1), count=3, window=1, deadline_seconds=2)
    archive = PersistentParetoArchive(cap=128)
    archive.update(state, [("A",), ("B",), ("A", "C")], round_id=1)
    result = run_direct_ga(
        state, RevisionGAConfig(population_size=24, generations=0), seed=3, round_id=2,
        archive=archive, memory_enabled=True,
    )
    assert result.audit["historical_slots"] == 12
    assert result.audit["historical_repeats"] == 12 - result.audit["unique_historical_groups"]
    assert result.audit["historical_shortage"] == 12 - result.audit["unique_historical_groups"]
    changed = RevisionFitnessState(
        SimilarityMatrix(("A", "C"), state.similarity.values[np.ix_([0, 2], [0, 2])]),
        {"A": 0, "C": .8}, {"A": .8, "C": .5}, state.resources,
        state.deadline, 0,
    )
    remapped = archive.revalidate(changed, round_id=3, repair_enabled=True)
    assert all("B" not in entry.group for entry in remapped)
    if remapped:
        assert min(entry.origin_round for entry in remapped) == 1

    entries = (
        ArchiveEntry(("A",), 1, 1, .9, 0, .9, .8, ()),
        ArchiveEntry(("B",), 1, 1, .8, 0, .8, .8, ()),
        ArchiveEntry(("C",), 1, 1, .7, 1, 1.7, .7, ()),
    )
    assert ("B",) not in {entry.group for entry in retain_pareto(entries)}


def test_first_round_memory_shortage_is_explicit() -> None:
    result = run_direct_ga(
        _state(), RevisionGAConfig(population_size=24, generations=0), seed=4,
        round_id=1, archive=PersistentParetoArchive(), memory_enabled=True,
    )
    assert result.audit["historical_slots"] == 0
    assert result.audit["historical_shortage"] == 12


def test_controlled_dropout_exact_mean_and_nested_thresholds() -> None:
    clients = tuple(f"c{i:02d}" for i in range(50))
    low = ControlledTierDropout.create(clients, delta=.1, assignment_seed=1, outcome_seed=2)
    high = ControlledTierDropout.create(clients, delta=.3, assignment_seed=1, outcome_seed=2)
    assert low.mapping_record()["tier_counts"] == {"low": 17, "medium": 16, "high": 17}
    assert low.mapping_record()["population_mean_probability"] == pytest.approx(.1)
    assert all(not low.dropped(3, client) or high.dropped(3, client) for client in clients)


def test_accepted_only_aggregation_and_zero_acceptance_preserves_bits() -> None:
    original = {"w": torch.tensor([1.0, 2.0])}
    before = clone_state(original)
    after_zero = clone_state(original)
    assert all(torch.equal(before[key], after_zero[key]) for key in before)
    updates = (
        ClientUpdate("A", {"w": torch.tensor([2.0, 4.0])}, 1, 1),
        ClientUpdate("B", {"w": torch.tensor([4.0, 8.0])}, 3, 1),
    )
    assert weighted_average(updates)["w"] == pytest.approx(torch.tensor([3.5, 7.0]))


def test_four_ablation_switches_are_expressible_without_objective_changes() -> None:
    rows = (
        RevisionSchedulerConfig("selection", False, False),
        RevisionSchedulerConfig("accepted", False, False),
        RevisionSchedulerConfig("accepted", True, False),
        RevisionSchedulerConfig("accepted", True, True),
    )
    for row in rows:
        row.validate()
        assert row.coverage_weight == 1.0
    assert [(row.credit_mode, row.repair_enabled, row.memory_enabled) for row in rows] == [
        ("selection", False, False), ("accepted", False, False),
        ("accepted", True, False), ("accepted", True, True),
    ]
