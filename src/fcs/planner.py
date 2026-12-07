"""Feasible-group archive and archive-restricted mixture planner."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .accounting import PreparedAccountingRound
from .rounds import GroupFeasibility, PublicRoundObservations, evaluate_group_feasibility
from .reproducibility import keyed_seed


@dataclass(frozen=True)
class PlannerConfig:
    lambda_service: float
    epsilon: float
    random_greedy_passes: int
    max_archive_size: int
    max_iterations: int
    tolerance: float
    initial_step: float
    backtracking_shrink: float
    armijo_coefficient: float
    minimum_step: float

    def validate(self) -> None:
        finite = (
            self.lambda_service,
            self.epsilon,
            self.tolerance,
            self.initial_step,
            self.backtracking_shrink,
            self.armijo_coefficient,
            self.minimum_step,
        )
        if not all(math.isfinite(value) for value in finite):
            raise ValueError("Planner floating-point parameters must be finite")
        if self.lambda_service < 0:
            raise ValueError("lambda_service must be nonnegative")
        if not 0 <= self.epsilon < 1:
            raise ValueError("epsilon must be in [0,1)")
        if self.random_greedy_passes < 0:
            raise ValueError("random_greedy_passes must be nonnegative")
        if self.max_archive_size < 1 or self.max_iterations < 1:
            raise ValueError("Archive size and solver iteration limit must be positive")
        if self.tolerance <= 0 or self.initial_step <= 0 or self.minimum_step <= 0:
            raise ValueError("Solver tolerance and step sizes must be positive")
        if self.minimum_step > self.initial_step:
            raise ValueError("minimum_step cannot exceed initial_step")
        if not 0 < self.backtracking_shrink < 1:
            raise ValueError("backtracking_shrink must be in (0,1)")
        if not 0 < self.armijo_coefficient < 1:
            raise ValueError("armijo_coefficient must be in (0,1)")


@dataclass(frozen=True)
class ArchiveGroup:
    client_ids: tuple[str, ...]
    generated_by: tuple[str, ...]
    max_compute_seconds: float
    reserved_upload_seconds: float
    reserved_completion_seconds: float

    @classmethod
    def from_feasibility(
        cls, client_ids: tuple[str, ...], labels: tuple[str, ...], feasibility: GroupFeasibility
    ) -> ArchiveGroup:
        return cls(
            client_ids,
            labels,
            feasibility.max_compute_seconds,
            feasibility.reserved_upload_seconds,
            feasibility.reserved_completion_seconds,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_ids": list(self.client_ids),
            "generated_by": list(self.generated_by),
            "max_compute_seconds": self.max_compute_seconds,
            "reserved_upload_seconds": self.reserved_upload_seconds,
            "reserved_completion_seconds": self.reserved_completion_seconds,
        }


@dataclass(frozen=True)
class GroupArchive:
    groups: tuple[ArchiveGroup, ...]
    feasible_singletons: tuple[str, ...]
    archive_seed: int
    truncated_optional_groups: int

    def exploration_distribution(self) -> np.ndarray:
        """Distribute exploration across feasible singletons, or the empty group."""
        positions = {group.client_ids: index for index, group in enumerate(self.groups)}
        probabilities = np.zeros(len(self.groups), dtype=np.float64)
        if self.feasible_singletons:
            mass = 1.0 / len(self.feasible_singletons)
            for client in self.feasible_singletons:
                probabilities[positions[(client,)]] = mass
        else:
            probabilities[positions[()]] = 1.0
        return probabilities

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_seed": self.archive_seed,
            "canonical_upload_order": "sorted_client_ids",
            "feasible_singletons": list(self.feasible_singletons),
            "truncated_optional_groups": self.truncated_optional_groups,
            "groups": [group.to_dict() for group in self.groups],
        }


@dataclass(frozen=True)
class SolverResult:
    optimized_weights: np.ndarray
    final_probabilities: np.ndarray
    predicted_service: np.ndarray
    initial_objective: float
    final_objective: float
    iterations: int
    converged: bool
    optimality_gap: float


@dataclass(frozen=True)
class PlannedGroup:
    archive: GroupArchive
    client_ids: tuple[str, ...]
    exploration_distribution: np.ndarray
    solver: SolverResult
    deficits: np.ndarray
    acceptance_estimates: np.ndarray
    sampled_group_index: int
    execution_seed: int
    solver_runtime_seconds: float
    archive_runtime_seconds: float

    def to_dict(self, population: Sequence[str]) -> dict[str, Any]:
        return {
            "deficits_including_current_request": {
                client: float(self.deficits[index])
                for index, client in enumerate(population)
            },
            "pre_decision_acceptance_estimates": {
                client: float(self.acceptance_estimates[index])
                for index, client in enumerate(population)
            },
            "archive": self.archive.to_dict(),
            "exploration_distribution": self.exploration_distribution.tolist(),
            "optimized_weights": self.solver.optimized_weights.tolist(),
            "final_execution_probabilities": self.solver.final_probabilities.tolist(),
            "predicted_service": {
                client: float(self.solver.predicted_service[index])
                for index, client in enumerate(population)
            },
            "initial_objective": self.solver.initial_objective,
            "final_objective": self.solver.final_objective,
            "solver_iterations": self.solver.iterations,
            "solver_converged": self.solver.converged,
            "archive_restricted_optimality_gap": self.solver.optimality_gap,
            "solver_runtime_seconds": self.solver_runtime_seconds,
            "archive_runtime_seconds": self.archive_runtime_seconds,
            "execution_seed": self.execution_seed,
            "sampled_group_index": self.sampled_group_index,
            "sampled_group_client_ids": list(self.client_ids),
        }


def group_membership(population: Sequence[str], groups: Sequence[ArchiveGroup]) -> np.ndarray:
    """Build a matrix whose rows are clients and columns are archive groups."""
    positions = {client: index for index, client in enumerate(population)}
    membership = np.zeros((len(population), len(groups)), dtype=np.float64)
    for group_index, group in enumerate(groups):
        for client in group.client_ids:
            membership[positions[client], group_index] = 1.0
    return membership


def project_probability_simplex(values: Sequence[float]) -> np.ndarray:
    """Euclidean projection onto {x >= 0, sum(x) = 1}."""
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError("Simplex projection requires a finite non-empty vector")
    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    positive = np.nonzero(ordered - cumulative / np.arange(1, vector.size + 1) > 0)[0]
    if positive.size == 0:
        raise RuntimeError("Simplex projection failed to find an active component")
    rho = int(positive[-1])
    threshold = cumulative[rho] / (rho + 1)
    projected = np.maximum(vector - threshold, 0.0)
    projected /= projected.sum()
    return projected


def _validate_simplex(probabilities: np.ndarray, name: str) -> None:
    if (
        probabilities.ndim != 1
        or probabilities.size == 0
        or not np.all(np.isfinite(probabilities))
        or np.min(probabilities) < -1e-10
        or not math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-9)
    ):
        raise ValueError(f"{name} is not a finite probability simplex vector")


def mixture_objective_and_gradient(
    service_matrix: np.ndarray,
    deficits: np.ndarray,
    probabilities: np.ndarray,
    *,
    lambda_service: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    matrix = np.asarray(service_matrix, dtype=np.float64)
    d = np.asarray(deficits, dtype=np.float64)
    q = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2 or d.shape != (matrix.shape[0],) or q.shape != (matrix.shape[1],):
        raise ValueError("Service matrix, deficit vector, and probabilities have incompatible shapes")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Planner objective requires non-empty client and group dimensions")
    if not all(np.all(np.isfinite(value)) for value in (matrix, d, q)):
        raise ValueError("Planner objective inputs must be finite")
    if np.min(matrix) < 0 or lambda_service < 0 or not math.isfinite(lambda_service):
        raise ValueError("Service values and lambda_service must be nonnegative and finite")
    service = matrix @ q
    positive_shortfall = np.maximum(d - service, 0.0)
    clients = matrix.shape[0]
    objective = (
        float(np.dot(positive_shortfall, positive_shortfall)) / clients
        - lambda_service * float(service.sum()) / clients
    )
    gradient = -(
        matrix.T @ (2.0 * positive_shortfall + lambda_service)
    ) / clients
    if not math.isfinite(objective) or not np.all(np.isfinite(gradient)):
        raise ValueError("Planner objective produced nonfinite values")
    return objective, gradient, service


def solve_archive_mixture(
    service_matrix: np.ndarray,
    deficits: np.ndarray,
    exploration_distribution: np.ndarray,
    config: PlannerConfig,
    *,
    initial_weights: np.ndarray | None = None,
    group_rewards: np.ndarray | None = None,
) -> SolverResult:
    config.validate()
    matrix = np.asarray(service_matrix, dtype=np.float64)
    d = np.asarray(deficits, dtype=np.float64)
    nu = np.asarray(exploration_distribution, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Service matrix must have non-empty client and group dimensions")
    if d.shape != (matrix.shape[0],) or nu.shape != (matrix.shape[1],):
        raise ValueError("Solver inputs have incompatible shapes")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(d)):
        raise ValueError("Solver inputs must be finite")
    if np.min(matrix) < 0:
        raise ValueError("Estimated service matrix cannot be negative")
    _validate_simplex(nu, "exploration_distribution")

    groups = matrix.shape[1]
    rewards = None if group_rewards is None else np.asarray(group_rewards, dtype=np.float64)
    if rewards is not None and (rewards.shape != (groups,) or not np.all(np.isfinite(rewards))):
        raise ValueError("Group rewards must contain one finite value per archive group")
    if initial_weights is None:
        w = np.full(groups, 1.0 / groups, dtype=np.float64)
    else:
        w = np.asarray(initial_weights, dtype=np.float64).copy()
        if w.shape != (groups,):
            raise ValueError("Initial weights have the wrong archive dimension")
        _validate_simplex(w, "initial_weights")

    def evaluate(weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        q = (1.0 - config.epsilon) * weights + config.epsilon * nu
        _validate_simplex(q, "final probabilities")
        objective, gradient_q, service = mixture_objective_and_gradient(
            matrix, d, q, lambda_service=config.lambda_service
        )
        if rewards is not None:
            objective -= float(rewards @ q)
            gradient_q -= rewards
        return objective, (1.0 - config.epsilon) * gradient_q, service, q

    initial_objective, gradient, service, q = evaluate(w)
    if groups == 1:
        return SolverResult(
            optimized_weights=w,
            final_probabilities=q,
            predicted_service=service,
            initial_objective=initial_objective,
            final_objective=initial_objective,
            iterations=0,
            converged=True,
            optimality_gap=0.0,
        )

    converged = False
    iterations = 0
    objective = initial_objective
    for iteration in range(config.max_iterations):
        gap = max(0.0, float(np.dot(gradient, w) - np.min(gradient)))
        if gap <= config.tolerance:
            converged = True
            break
        step = config.initial_step
        accepted = False
        while step >= config.minimum_step:
            candidate = project_probability_simplex(w - step * gradient)
            candidate_objective, candidate_gradient, candidate_service, candidate_q = evaluate(
                candidate
            )
            direction = candidate - w
            if candidate_objective <= (
                objective + config.armijo_coefficient * float(np.dot(gradient, direction))
            ) + 1e-15:
                w = candidate
                objective = candidate_objective
                gradient = candidate_gradient
                service = candidate_service
                q = candidate_q
                accepted = True
                iterations = iteration + 1
                break
            step *= config.backtracking_shrink
        if not accepted:
            raise RuntimeError("Projected-gradient backtracking failed to find a descent step")

    final_gap = max(0.0, float(np.dot(gradient, w) - np.min(gradient)))
    if final_gap <= config.tolerance:
        converged = True
    _validate_simplex(w, "optimized weights")
    _validate_simplex(q, "final probabilities")
    if objective > initial_objective + 1e-10:
        raise RuntimeError("Planner solver increased the objective")
    return SolverResult(
        optimized_weights=w,
        final_probabilities=q,
        predicted_service=service,
        initial_objective=initial_objective,
        final_objective=objective,
        iterations=iterations,
        converged=converged,
        optimality_gap=final_gap,
    )


def build_group_archive(
    observations: PublicRoundObservations,
    prepared: PreparedAccountingRound,
    *,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
    random_greedy_passes: int,
    max_archive_size: int,
    archive_seed: int,
    estimate_overrides: Mapping[str, float] | None = None,
) -> GroupArchive:
    if tuple(observations.client_ids) != tuple(prepared.clients):
        raise ValueError("Planner observations and accounting population/order disagree")
    if random_greedy_passes < 0 or max_archive_size < 1:
        raise ValueError("Archive pass count and size are invalid")
    population = tuple(observations.client_ids)
    feasible_clients: list[str] = []
    deficits: dict[str, float] = {}
    estimates: dict[str, float] = {}
    for client_id in population:
        observation = observations.clients[client_id]
        values = (
            observation.predicted_compute_seconds,
            observation.reserved_upload_seconds,
            float(prepared.clients[client_id]["balance_including_request_before_outcome"]),
            float(estimate_overrides[client_id]) if estimate_overrides is not None else float(
                prepared.clients[client_id]["prior_acceptance_estimator"][
                    "ewma_acceptance_estimate"
                ]
            ),
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Archive inputs must be finite")
        if values[0] < 0 or values[1] < 0 or not 0 <= values[3] <= 1:
            raise ValueError("Archive reservations or acceptance estimates are invalid")
        deficits[client_id] = values[2]
        estimates[client_id] = values[3]
        if observation.individually_feasible:
            feasible_clients.append(client_id)
    feasible_clients.sort()
    mandatory_count = 1 + len(feasible_clients)
    if max_archive_size < mandatory_count:
        raise ValueError(
            "max_archive_size cannot retain the empty group and all feasible singletons"
        )

    group_labels: dict[tuple[str, ...], list[str]] = {}
    group_feasibility: dict[tuple[str, ...], GroupFeasibility] = {}
    truncated = 0

    def add_group(group: Sequence[str], label: str, *, mandatory: bool = False) -> None:
        nonlocal truncated
        canonical = tuple(sorted(group))
        feasibility = evaluate_group_feasibility(
            canonical,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not feasibility.feasible:
            raise RuntimeError(f"Archive attempted to add infeasible group: {feasibility.reasons}")
        if canonical in group_labels:
            if label not in group_labels[canonical]:
                group_labels[canonical].append(label)
            return
        if len(group_labels) >= max_archive_size:
            if mandatory:
                raise RuntimeError("Mandatory archive coverage exceeded configured limit")
            truncated += 1
            return
        group_labels[canonical] = [label]
        group_feasibility[canonical] = feasibility

    add_group((), "mandatory_empty", mandatory=True)
    for client_id in feasible_clients:
        add_group((client_id,), "mandatory_singleton", mandatory=True)

    def greedy(order: Sequence[str], label: str) -> None:
        selected: list[str] = []
        for client_id in order:
            candidate = tuple(sorted([*selected, client_id]))
            feasibility = evaluate_group_feasibility(
                candidate,
                observations,
                clients_per_round=clients_per_round,
                upload_window_seconds=upload_window_seconds,
                round_period_seconds=round_period_seconds,
            )
            if feasibility.feasible:
                selected.append(client_id)
        add_group(selected, label)

    shortfall_order = sorted(
        feasible_clients, key=lambda client: (-max(deficits[client], 0.0), client)
    )
    greedy(shortfall_order, "deterministic_positive_shortfall")

    def service_upload_key(client_id: str) -> tuple[float, float, str]:
        upload = observations.clients[client_id].reserved_upload_seconds
        estimate = estimates[client_id]
        zero_positive = float(upload == 0 and estimate > 0)
        ratio = estimate / upload if upload > 0 else 0.0
        return (-zero_positive, -ratio, client_id)

    service_order = sorted(feasible_clients, key=service_upload_key)
    greedy(service_order, "deterministic_service_per_upload")

    for pass_index in range(random_greedy_passes):
        pass_seed = keyed_seed("phase4-archive-random-pass", archive_seed, pass_index)
        order = list(feasible_clients)
        np.random.default_rng(pass_seed).shuffle(order)
        greedy(order, f"random_greedy_{pass_index}")

    groups = tuple(
        ArchiveGroup.from_feasibility(group, tuple(group_labels[group]), group_feasibility[group])
        for group in group_labels
    )
    return GroupArchive(
        groups=groups,
        feasible_singletons=tuple(feasible_clients),
        archive_seed=archive_seed,
        truncated_optional_groups=truncated,
    )


class ArchiveMixturePlanner:
    def __init__(
        self,
        *,
        config: PlannerConfig,
        archive_root_seed: int,
        execution_root_seed: int,
    ) -> None:
        config.validate()
        self.config = config
        self.archive_root_seed = archive_root_seed
        self.execution_root_seed = execution_root_seed

    def plan_round(
        self,
        round_id: int,
        observations: PublicRoundObservations,
        prepared: PreparedAccountingRound,
        *,
        clients_per_round: int,
        upload_window_seconds: float,
        round_period_seconds: float,
    ) -> PlannedGroup:
        if round_id < 1 or prepared.round_id != round_id:
            raise ValueError("Planner round ID and accounting snapshot disagree")
        population = tuple(observations.client_ids)
        archive_seed = keyed_seed("phase4-archive", self.archive_root_seed, round_id)
        archive_started = time.perf_counter()
        archive = build_group_archive(
            observations,
            prepared,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
            random_greedy_passes=self.config.random_greedy_passes,
            max_archive_size=self.config.max_archive_size,
            archive_seed=archive_seed,
        )
        archive_runtime = time.perf_counter() - archive_started
        deficits = np.asarray(
            [
                prepared.clients[client]["balance_including_request_before_outcome"]
                for client in population
            ],
            dtype=np.float64,
        )
        estimates = np.asarray(
            [
                prepared.clients[client]["prior_acceptance_estimator"][
                    "ewma_acceptance_estimate"
                ]
                for client in population
            ],
            dtype=np.float64,
        )
        service_matrix = group_membership(population, archive.groups) * estimates[:, None]
        exploration = archive.exploration_distribution()

        started = time.perf_counter()
        solver = solve_archive_mixture(service_matrix, deficits, exploration, self.config)
        runtime = time.perf_counter() - started
        execution_seed = keyed_seed("phase4-execution", self.execution_root_seed, round_id)
        sampled_index = int(
            np.random.default_rng(execution_seed).choice(
                len(archive.groups), p=solver.final_probabilities
            )
        )
        selected = archive.groups[sampled_index].client_ids
        feasibility = evaluate_group_feasibility(
            selected,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not feasibility.feasible:
            raise RuntimeError("Sampled archive group failed pre-execution revalidation")
        return PlannedGroup(
            archive=archive,
            client_ids=selected,
            exploration_distribution=exploration,
            solver=solver,
            deficits=deficits,
            acceptance_estimates=estimates,
            sampled_group_index=sampled_index,
            execution_seed=execution_seed,
            solver_runtime_seconds=runtime,
            archive_runtime_seconds=archive_runtime,
        )