from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from fcs.accounting import ParticipationLedger
from fcs.environment import ClientEnvironment, FixtureEnvironment
from fcs.federation import ClientUpdate, clone_state
from fcs.rounds import (
    ClientPublicObservation,
    EnvironmentFedAvgCoordinator,
    PublicRoundObservations,
    RandomOrderFeasibleAdmission,
    evaluate_group_feasibility,
)
from fcs.planner import (
    ArchiveMixturePlanner,
    PlannerConfig,
    build_group_archive,
    mixture_objective_and_gradient,
    project_probability_simplex,
    solve_archive_mixture,
)


def _config(**overrides) -> PlannerConfig:
    values = {
        "lambda_service": 0.0,
        "epsilon": 0.0,
        "random_greedy_passes": 8,
        "max_archive_size": 128,
        "max_iterations": 1000,
        "tolerance": 1e-10,
        "initial_step": 1.0,
        "backtracking_shrink": 0.5,
        "armijo_coefficient": 1e-4,
        "minimum_step": 1e-12,
    }
    values.update(overrides)
    return PlannerConfig(**values)


def test_analytical_two_client_solution_and_dense_grid_agree() -> None:
    matrix = np.asarray([[0.0, 0.8, 0.0], [0.0, 0.0, 0.4]])
    deficits = np.asarray([0.5, 0.5])
    result = solve_archive_mixture(matrix, deficits, np.asarray([1.0, 0.0, 0.0]), _config())
    assert result.converged
    assert result.final_probabilities == pytest.approx([0.0, 0.45, 0.55], abs=2e-5)
    assert result.predicted_service == pytest.approx([0.36, 0.22], abs=2e-5)
    assert result.final_objective == pytest.approx(0.049, abs=2e-8)
    assert result.final_objective < result.initial_objective
    assert result.optimality_gap <= 2e-10

    dense_best = float("inf")
    dense_q = None
    for a_mass in np.linspace(0.0, 1.0, 1001):
        for b_mass in (1.0 - a_mass,):
            q = np.asarray([0.0, a_mass, b_mass])
            objective, _, _ = mixture_objective_and_gradient(
                matrix, deficits, q, lambda_service=0.0
            )
            if objective < dense_best:
                dense_best, dense_q = objective, q
    assert dense_best == pytest.approx(result.final_objective, abs=2e-7)
    assert dense_q == pytest.approx([0.0, 0.45, 0.55], abs=0.001)


def test_nonzero_exploration_optimizes_final_distribution_and_chain_gradient() -> None:
    matrix = np.asarray([[0.0, 0.8, 0.0], [0.0, 0.0, 0.4]])
    deficits = np.asarray([0.5, 0.5])
    exploration = np.asarray([0.0, 0.5, 0.5])
    epsilon = 0.4
    result = solve_archive_mixture(
        matrix,
        deficits,
        exploration,
        _config(epsilon=epsilon, tolerance=1e-12, initial_step=10.0),
    )
    assert result.converged
    assert result.optimized_weights == pytest.approx(
        [0.0, 5.0 / 12.0, 7.0 / 12.0], abs=2e-5
    )
    assert result.final_probabilities == pytest.approx([0.0, 0.45, 0.55], abs=2e-5)
    assert result.final_probabilities != pytest.approx([0.0, 0.47, 0.53], abs=1e-3)
    assert result.predicted_service == pytest.approx([0.36, 0.22], abs=2e-5)
    # The uniform-w initial log evaluates explored q=(0.2, 0.4, 0.4), not w itself.
    assert result.initial_objective == pytest.approx(0.074, abs=1e-12)
    assert result.final_objective == pytest.approx(0.049, abs=2e-8)

    weights = np.asarray([0.2, 0.3, 0.5])

    def explored_objective(candidate_weights: np.ndarray) -> float:
        final_probabilities = (
            (1.0 - epsilon) * candidate_weights + epsilon * exploration
        )
        objective, _, _ = mixture_objective_and_gradient(
            matrix, deficits, final_probabilities, lambda_service=0.0
        )
        return objective

    final_probabilities = (1.0 - epsilon) * weights + epsilon * exploration
    _, gradient_q, _ = mixture_objective_and_gradient(
        matrix, deficits, final_probabilities, lambda_service=0.0
    )
    expected_gradient_w = (1.0 - epsilon) * gradient_q
    step = 1e-6
    numerical_gradient_w = []
    for index in range(weights.size):
        plus, minus = weights.copy(), weights.copy()
        plus[index] += step
        minus[index] -= step
        numerical_gradient_w.append(
            (explored_objective(plus) - explored_objective(minus)) / (2.0 * step)
        )
    assert expected_gradient_w == pytest.approx(numerical_gradient_w, abs=1e-8)


def test_iteration_limit_retains_feasible_iterate_and_marks_unconverged() -> None:
    matrix = np.asarray([[0.0, 0.8, 0.0], [0.0, 0.0, 0.4]])
    result = solve_archive_mixture(
        matrix,
        np.asarray([0.5, 0.5]),
        np.asarray([1.0, 0.0, 0.0]),
        _config(max_iterations=1, tolerance=1e-15, initial_step=0.01),
    )
    assert not result.converged
    assert result.iterations == 1
    assert np.all(np.isfinite(result.final_probabilities))
    assert result.final_probabilities.sum() == pytest.approx(1.0)
    assert np.min(result.final_probabilities) >= 0


def test_objective_gradient_matches_finite_differences() -> None:
    matrix = np.asarray([[0.2, 0.7, 0.0], [0.0, 0.3, 0.5]])
    deficits = np.asarray([0.4, 0.6])
    q = np.asarray([0.2, 0.5, 0.3])
    _, gradient, _ = mixture_objective_and_gradient(
        matrix, deficits, q, lambda_service=0.1
    )
    step = 1e-6
    numerical = []
    for index in range(q.size):
        plus, minus = q.copy(), q.copy()
        plus[index] += step
        minus[index] -= step
        plus_value, _, _ = mixture_objective_and_gradient(
            matrix, deficits, plus, lambda_service=0.1
        )
        minus_value, _, _ = mixture_objective_and_gradient(
            matrix, deficits, minus, lambda_service=0.1
        )
        numerical.append((plus_value - minus_value) / (2 * step))
    assert gradient == pytest.approx(numerical, abs=1e-8)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]),
        ([-1.0, 2.0], [0.0, 1.0]),
        ([2.0, 2.0], [0.5, 0.5]),
        ([0.0], [1.0]),
    ],
)
def test_simplex_projection_understandable_cases(values, expected) -> None:
    projected = project_probability_simplex(values)
    assert projected == pytest.approx(expected)
    assert projected.sum() == pytest.approx(1.0)
    assert np.min(projected) >= 0


def _observations(specs) -> PublicRoundObservations:
    clients = {}
    for client_id, spec in specs.items():
        available, feasible, compute, upload = spec
        clients[client_id] = ClientPublicObservation(
            current_status="eligible" if available else "not_eligible",
            eligible=available,
            individually_feasible=feasible,
            individual_infeasibility_reasons=() if feasible else ("upload_capacity",),
            training_examples=10,
            predicted_compute_seconds=compute,
            reserved_upload_seconds=upload,
        )
    return PublicRoundObservations(client_ids=tuple(specs), clients=clients)


def _prepared(observations, *, request_rate=0.5):
    ledger = ParticipationLedger(observations.client_ids, request_rate=request_rate)
    return ledger, ledger.prepare_round(1, observations)


def test_archive_mandatory_coverage_deduplication_and_all_constraints() -> None:
    observations = _observations({
        "a": (True, True, 0.2, 0.2),
        "b": (True, True, 0.3, 0.3),
        "c": (True, False, 0.1, 2.0),
        "d": (False, False, 0.1, 0.1),
    })
    _, prepared = _prepared(observations)
    archive = build_group_archive(
        observations, prepared, clients_per_round=2, upload_window_seconds=0.6,
        round_period_seconds=0.9, random_greedy_passes=8,
        max_archive_size=128, archive_seed=77,
    )
    groups = [group.client_ids for group in archive.groups]
    assert () in groups and ("a",) in groups and ("b",) in groups
    assert all("c" not in group and "d" not in group for group in groups)
    assert len(groups) == len(set(groups))
    assert any(len(group.generated_by) > 1 for group in archive.groups)
    for group in groups:
        result = evaluate_group_feasibility(
            group, observations, clients_per_round=2,
            upload_window_seconds=0.6, round_period_seconds=0.9,
        )
        assert result.feasible
        assert len(group) <= 2
        assert result.reserved_upload_seconds <= 0.6 + 1e-12
        assert result.reserved_completion_seconds <= 0.9 + 1e-12


def test_no_feasible_client_produces_empty_only_and_archive_limit_preserves_mandatory() -> None:
    observations = _observations({"a": (False, False, 0.1, 0.1)})
    _, prepared = _prepared(observations)
    archive = build_group_archive(
        observations, prepared, clients_per_round=1, upload_window_seconds=1,
        round_period_seconds=1, random_greedy_passes=2,
        max_archive_size=1, archive_seed=1,
    )
    assert [group.client_ids for group in archive.groups] == [()]

    available = _observations({"a": (True, True, 0.1, 0.1)})
    _, prepared_available = _prepared(available)
    with pytest.raises(ValueError, match="empty group"):
        build_group_archive(
            available, prepared_available, clients_per_round=1,
            upload_window_seconds=1, round_period_seconds=1,
            random_greedy_passes=0, max_archive_size=1, archive_seed=1,
        )


def test_exploration_coverage_negative_credit_and_planning_are_deterministic() -> None:
    observations = _observations({
        "a": (True, True, 0.1, 0.2),
        "b": (True, True, 0.1, 0.2),
        "c": (True, False, 0.1, 2.0),
    })
    ledger, first = _prepared(observations, request_rate=0.0)
    # Give a prior accepted contribution to a so its signed credit is negative.
    ledger.commit_round(
        first, admitted_client_ids=["a"], accepted_client_ids=["a"],
        terminal_statuses={"a": "success", "b": "planner_not_selected", "c": "planner_not_selected"},
    )
    second = ledger.prepare_round(2, observations)
    config = _config(epsilon=0.1, lambda_service=0.1)
    first_planner = ArchiveMixturePlanner(
        config=config, archive_root_seed=11, execution_root_seed=12
    )
    second_planner = ArchiveMixturePlanner(
        config=config, archive_root_seed=11, execution_root_seed=12
    )
    before = ledger.to_dict()
    plan = first_planner.plan_round(
        2, observations, second, clients_per_round=2,
        upload_window_seconds=1, round_period_seconds=1,
    )
    repeated = second_planner.plan_round(
        2, observations, second, clients_per_round=2,
        upload_window_seconds=1, round_period_seconds=1,
    )
    assert plan.client_ids == repeated.client_ids
    assert plan.archive.to_dict() == repeated.archive.to_dict()
    assert plan.solver.final_probabilities == pytest.approx(
        repeated.solver.final_probabilities
    )
    assert plan.deficits[0] == pytest.approx(-1.0)
    assert ledger.to_dict() == before  # Predicted service never commits accounting.

    for client_id in ("a", "b"):
        invitation_probability = sum(
            probability
            for probability, group in zip(plan.solver.final_probabilities, plan.archive.groups)
            if client_id in group.client_ids
        )
        assert invitation_probability >= 0.05 - 1e-12
        singleton_index = next(
            index
            for index, group in enumerate(plan.archive.groups)
            if group.client_ids == (client_id,)
        )
        assert plan.solver.final_probabilities[singleton_index] >= 0.05 - 1e-12
    assert plan.solver.final_probabilities.sum() == pytest.approx(1.0)
    assert plan.acceptance_estimates == pytest.approx([0.6, 0.5, 0.5])


def _profile(client_id: str) -> ClientEnvironment:
    return ClientEnvironment(
        client_id=client_id, availability_source_id=f"trace-{client_id}",
        trace_start_seconds=0.0, trace_end_seconds=100.0,
        ready_intervals_seconds=((0.0, 100.0),), phase_seconds=0.0,
        upload_source_id=f"upload-{client_id}", upload_kib_per_second=1_000_000.0,
        computation_source_id=f"compute-{client_id}", computation_phone_model="fixture",
        computation_multiplier=1.0,
    )


def test_planned_group_bypasses_random_admission_and_uses_canonical_order() -> None:
    class ForbiddenAdmission(RandomOrderFeasibleAdmission):
        def admit(self, *args, **kwargs):
            raise AssertionError("random admission must not run for a planned group")

    profiles = {client: _profile(client) for client in ("a", "b")}
    datasets = {
        client: TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))
        for client in profiles
    }

    def trainer(client_id, dataset, initial_state, **kwargs):
        del kwargs
        return ClientUpdate(client_id, clone_state(initial_state), len(dataset), 0.0)

    coordinator = EnvironmentFedAvgCoordinator(
        client_ids=["a", "b"], train_datasets=datasets,
        environment=FixtureEnvironment(profiles), admission=ForbiddenAdmission(3),
        device=torch.device("cpu"), learning_rate=0.01, batch_size=1, local_epochs=1,
        run_seed=7, reference_batch_seconds=0.1, client_trainer=trainer,
    )
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0, clients_per_round=2,
        upload_window_seconds=1, round_period_seconds=10,
        group_selection_callback=lambda observations: ("a", "b"),
    )
    assert result.admission.admitted == ("a", "b")
    assert [update.client_id for update in result.accepted_updates] == ["a", "b"]


def test_invalid_planner_inputs_raise_instead_of_fallback() -> None:
    with pytest.raises(ValueError):
        project_probability_simplex([0.0, float("nan")])
    with pytest.raises(ValueError, match="epsilon"):
        _config(epsilon=1.0).validate()
    with pytest.raises(ValueError, match="negative"):
        solve_archive_mixture(
            np.asarray([[-0.1]]), np.asarray([0.1]), np.asarray([1.0]), _config()
        )