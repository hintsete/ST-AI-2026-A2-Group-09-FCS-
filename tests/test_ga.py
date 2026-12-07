from __future__ import annotations

import numpy as np
import pytest

from fcs.accounting import ParticipationLedger
from fcs.ga import (
    GAArchiveMixturePlanner,
    GAConfig,
    decode_chromosome,
    encode_group,
    exhaustive_best_group,
    mutate_bits,
    repair_chromosome,
    run_bounded_ga,
    score_group,
    uniform_crossover,
)
from fcs.rounds import ClientPublicObservation, PublicRoundObservations, evaluate_group_feasibility
from fcs.planner import PlannerConfig, mixture_objective_and_gradient, solve_archive_mixture


def _observations(specs) -> PublicRoundObservations:
    return PublicRoundObservations(
        client_ids=tuple(specs),
        clients={
            client: ClientPublicObservation(
                current_status="eligible" if available else "not_eligible",
                eligible=available,
                individually_feasible=feasible,
                individual_infeasibility_reasons=() if feasible else ("upload_capacity",),
                training_examples=10,
                predicted_compute_seconds=compute,
                reserved_upload_seconds=upload,
            )
            for client, (available, feasible, compute, upload) in specs.items()
        },
    )


def _ga_config(**overrides) -> GAConfig:
    values = dict(
        enabled=True,
        population_size=12,
        generations=8,
        tournament_size=3,
        crossover_probability=0.9,
        mutation_rate_scale=1.0,
        elites=2,
        enrichment_passes=2,
        new_groups_per_pass=2,
        max_fitness_requests_per_round=300,
        pricing_gain_tolerance=1e-12,
        objective_retention_tolerance=1e-10,
        exhaustive_max_clients=12,
    )
    values.update(overrides)
    return GAConfig(**values)


def _planner_config(**overrides) -> PlannerConfig:
    values = dict(
        lambda_service=0.0,
        epsilon=0.1,
        random_greedy_passes=0,
        max_archive_size=128,
        max_iterations=1000,
        tolerance=1e-10,
        initial_step=10.0,
        backtracking_shrink=0.5,
        armijo_coefficient=1e-4,
        minimum_step=1e-12,
    )
    values.update(overrides)
    return PlannerConfig(**values)


def test_chromosome_encoding_decoding_and_operators() -> None:
    genes = ("a", "b", "c")
    assert encode_group(("a", "c"), genes) == (1, 0, 1)
    assert decode_chromosome((1, 0, 1), genes) == ("a", "c")
    with pytest.raises(ValueError, match="binary"):
        decode_chromosome((1, 2, 0), genes)

    rng = np.random.default_rng(4)
    assert uniform_crossover((1, 1), (0, 0), rng, probability=0.0) == ((1, 1), (0, 0))
    assert mutate_bits((1, 0, 1), np.random.default_rng(1), probability=0.0) == (1, 0, 1)
    assert mutate_bits((1, 0, 1), np.random.default_rng(1), probability=1.0) == (0, 1, 0)


def test_repair_uses_density_and_handles_zero_upload() -> None:
    observations = _observations({
        "a": (True, True, 0.1, 0.4),
        "b": (True, True, 0.1, 0.3),
        "c": (True, True, 0.1, 0.0),
    })
    repaired, removals = repair_chromosome(
        (1, 1, 1), ("a", "b", "c"), {"a": 0.4, "b": 0.1, "c": 0.2}, observations,
        clients_per_round=2, upload_window_seconds=1.0, round_period_seconds=1.0,
    )
    assert repaired == (1, 0, 1)  # Positive-price zero-upload c has infinite density.
    assert removals == 1
    assert evaluate_group_feasibility(
        decode_chromosome(repaired, ("a", "b", "c")), observations,
        clients_per_round=2, upload_window_seconds=1.0, round_period_seconds=1.0,
    ).feasible

    zero_price, _ = repair_chromosome(
        (1, 1, 1), ("a", "b", "c"), {"a": 0.4, "b": 0.1, "c": 0.0}, observations,
        clients_per_round=2, upload_window_seconds=1.0, round_period_seconds=1.0,
    )
    assert zero_price == (1, 1, 0)


def test_bounded_ga_is_deterministic_feasible_cached_and_exactly_bounded() -> None:
    observations = _observations({
        "a": (True, True, 0.1, 0.2),
        "b": (True, True, 0.1, 0.2),
        "c": (True, True, 0.1, 0.2),
    })
    genes = ("a", "b", "c")
    prices = {"a": 0.4, "b": 0.3, "c": 0.1}
    kwargs = dict(
        clients_per_round=2, upload_window_seconds=0.5, round_period_seconds=0.8,
        config=_ga_config(), seed=99, fitness_request_budget=40,
    )
    first = run_bounded_ga(genes, prices, observations, [(), ("a",), ("b",)], **kwargs)
    second = run_bounded_ga(genes, prices, observations, [(), ("a",), ("b",)], **kwargs)
    assert first == second
    assert first.fitness_requests == 40
    assert first.stopped_reason == "fitness_budget"
    assert first.cache_hits > 0
    assert list(first.best_score_by_generation) == sorted(first.best_score_by_generation)
    for chromosome in first.chromosomes:
        group = decode_chromosome(chromosome, genes)
        assert evaluate_group_feasibility(
            group, observations, clients_per_round=2,
            upload_window_seconds=0.5, round_period_seconds=0.8,
        ).feasible

    exact = exhaustive_best_group(
        genes, prices, observations, clients_per_round=2,
        upload_window_seconds=0.5, round_period_seconds=0.8,
        safe_client_threshold=3,
    )
    assert first.best_score <= exact.best_score + 1e-12
    assert exact.best_group == ("a", "b")
    assert set(first.chromosomes).issubset({
        encode_group(group, genes) for group in exact.feasible_groups
    })


def test_finite_ga_can_miss_exact_optimum_without_claiming_global_search() -> None:
    observations = _observations({
        "a": (True, True, 0.1, 0.1),
        "b": (True, True, 0.1, 0.1),
    })
    prices = {"a": 0.4, "b": 0.3}
    result = run_bounded_ga(
        ("a", "b"), prices, observations, [()],
        clients_per_round=2, upload_window_seconds=1.0, round_period_seconds=1.0,
        config=_ga_config(population_size=1, generations=0), seed=5,
        fitness_request_budget=1,
    )
    exact = exhaustive_best_group(
        ("a", "b"), prices, observations,
        clients_per_round=2, upload_window_seconds=1.0, round_period_seconds=1.0,
        safe_client_threshold=2,
    )
    assert decode_chromosome(result.best_chromosome, ("a", "b")) == ()
    assert result.best_score < exact.best_score
    assert exact.best_group == ("a", "b")


@pytest.mark.parametrize("genes", [(), ("a",)])
def test_ga_handles_empty_and_one_client_populations(genes) -> None:
    specs = {} if not genes else {"a": (True, True, 0.1, 0.1)}
    observations = _observations(specs)
    prices = {client: 0.0 for client in genes}
    result = run_bounded_ga(
        genes, prices, observations, [()], clients_per_round=1,
        upload_window_seconds=1.0, round_period_seconds=1.0,
        config=_ga_config(population_size=4, generations=2), seed=7,
        fitness_request_budget=20,
    )
    assert result.fitness_requests <= 20
    assert result.best_score == 0.0
    assert all(score == 0.0 for score in result.scores.values())


def test_pricing_gain_matches_nonzero_exploration_finite_difference() -> None:
    matrix = np.asarray([[0.0, 0.8, 0.0], [0.0, 0.0, 0.4]])
    deficits = np.asarray([0.5, 0.5])
    epsilon = 0.4
    nu = np.asarray([0.0, 0.5, 0.5])
    w = np.asarray([0.2, 0.3, 0.5])
    q = (1.0 - epsilon) * w + epsilon * nu
    objective, _, service = mixture_objective_and_gradient(
        matrix, deficits, q, lambda_service=0.1
    )
    estimates = np.asarray([0.8, 0.4])
    prices = estimates * (2.0 * np.maximum(deficits - service, 0.0) + 0.1) / 2
    group_scores = np.asarray([0.0, prices[0], prices[1]])
    reference = float(np.dot(w, group_scores))
    candidate_score = float(prices.sum())
    gain = (1.0 - epsilon) * (candidate_score - reference)

    expanded = np.column_stack([matrix, estimates])
    expanded_nu = np.append(nu, 0.0)
    step = 1e-7
    moved_w = np.append((1.0 - step) * w, step)
    moved_q = (1.0 - epsilon) * moved_w + epsilon * expanded_nu
    moved_objective, _, _ = mixture_objective_and_gradient(
        expanded, deficits, moved_q, lambda_service=0.1
    )
    assert (moved_objective - objective) / step == pytest.approx(-gain, abs=2e-7)


def test_missing_group_positive_gain_and_warm_start_improves_surrogate() -> None:
    estimates = np.asarray([0.8, 0.4])
    deficits = np.asarray([0.5, 0.5])
    initial_matrix = np.asarray([[0.0, 0.8, 0.0], [0.0, 0.0, 0.4]])
    nu = np.asarray([0.0, 0.5, 0.5])
    config = _planner_config(epsilon=0.1)
    initial = solve_archive_mixture(initial_matrix, deficits, nu, config)
    shortfall = np.maximum(deficits - initial.predicted_service, 0.0)
    prices = estimates * (2.0 * shortfall) / 2
    reference = float(np.dot(initial.optimized_weights, [0.0, prices[0], prices[1]]))
    assert (1.0 - config.epsilon) * (prices.sum() - reference) > 0

    expanded_matrix = np.column_stack([initial_matrix, estimates])
    expanded = solve_archive_mixture(
        expanded_matrix, deficits, np.append(nu, 0.0), config,
        initial_weights=np.append(initial.optimized_weights, 0.0),
    )
    assert expanded.initial_objective == pytest.approx(initial.final_objective, abs=1e-12)
    assert expanded.final_objective < initial.final_objective - 1e-8
    assert expanded.final_probabilities[-1] > 0


def test_ga_disabled_reproduces_archive_plan_and_capacity_exhaustion() -> None:
    observations = _observations({
        "a": (True, True, 0.1, 0.2),
        "b": (True, True, 0.1, 0.2),
    })
    ledger = ParticipationLedger(observations.client_ids, request_rate=0.1)
    prepared = ledger.prepare_round(1, observations)
    config = _planner_config(max_archive_size=4)
    from fcs.planner import ArchiveMixturePlanner

    phase4 = ArchiveMixturePlanner(
        config=config, archive_root_seed=11, execution_root_seed=12
    ).plan_round(
        1, observations, prepared, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=1.0,
    )
    disabled = GAArchiveMixturePlanner(
        planner_config=config, ga_config=_ga_config(enabled=False),
        archive_root_seed=11, execution_root_seed=12, ga_root_seed=13,
    ).plan_round(
        1, observations, prepared, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=1.0,
    )
    assert disabled.client_ids == phase4.client_ids
    assert disabled.archive.to_dict() == phase4.archive.to_dict()
    assert disabled.solver.final_probabilities == pytest.approx(phase4.solver.final_probabilities)
    assert disabled.ga_enrichment["stop_reason"] == "ga_disabled"

    enabled = GAArchiveMixturePlanner(
        planner_config=config, ga_config=_ga_config(enabled=True),
        archive_root_seed=11, execution_root_seed=12, ga_root_seed=13,
    ).plan_round(
        1, observations, prepared, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=1.0,
    )
    assert len(enabled.archive.groups) == 4
    assert enabled.ga_enrichment["stop_reason"] in {
        "archive_capacity", "no_positive_missing_candidate"
    }