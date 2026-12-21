"""Resource-only capacity-reference archive and direct-simplex solve."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .planner import PlannerConfig, solve_archive_mixture
from .reproducibility import keyed_seed
from .deadlines import DeadlineConfig, DeadlineFeasibility, ResourceReservation, evaluate_deadline_group


@dataclass(frozen=True)
class ReferenceGroup:
    client_ids: tuple[str, ...]
    generated_by: tuple[str, ...]
    feasibility: DeadlineFeasibility


@dataclass(frozen=True)
class ReferenceArchive:
    population: tuple[str, ...]
    groups: tuple[ReferenceGroup, ...]
    feasible_singletons: tuple[str, ...]
    construction_seed: int
    random_pass_seeds: tuple[int, ...]
    planning_metadata_seconds: float
    planning_scheduler_seconds: float


@dataclass(frozen=True)
class CapacityReferenceResult:
    archive: ReferenceArchive
    probabilities: np.ndarray
    predicted_service: np.ndarray
    objective: float
    first_order_residual: float
    iterations: int
    converged: bool
    runtime_seconds: float
    planning_metadata_seconds: float
    planning_scheduler_seconds: float
    witness_satisfies_arrivals: bool


def build_reference_archive(
    *,
    population: Sequence[str],
    reservations: Mapping[str, ResourceReservation],
    deadline: DeadlineConfig,
    metadata_seconds: float,
    construction_seed: int,
    random_passes: int = 8,
) -> ReferenceArchive:
    if len(population) == 0 or len(set(population)) != len(population):
        raise ValueError("reference population must be nonempty and unique")
    if tuple(sorted(population)) != tuple(population):
        raise ValueError("reference population must use stable sorted client-ID order")
    if set(reservations) != set(population):
        raise ValueError("reservations must cover the reference population exactly")
    if random_passes < 0:
        raise ValueError("random_passes must be nonnegative")
    labels: dict[tuple[str, ...], list[str]] = {}
    feasibility: dict[tuple[str, ...], DeadlineFeasibility] = {}

    def add(group: Sequence[str], label: str) -> None:
        canonical = tuple(sorted(group))
        fit = evaluate_deadline_group(canonical, reservations, deadline, metadata_seconds=metadata_seconds)
        if not fit.feasible:
            raise RuntimeError(f"reference construction produced infeasible group: {fit.reasons}")
        if canonical not in labels:
            labels[canonical] = []
            feasibility[canonical] = fit
        if label not in labels[canonical]:
            labels[canonical].append(label)

    add((), "mandatory_empty")
    singletons: list[str] = []
    for client in population:
        fit = evaluate_deadline_group((client,), reservations, deadline, metadata_seconds=metadata_seconds)
        if fit.feasible:
            singletons.append(client)
            add((client,), "mandatory_singleton")

    pass_seeds: list[int] = []
    for index in range(random_passes):
        seed = keyed_seed("revision-capacity-reference-random-greedy", construction_seed, index)
        pass_seeds.append(seed)
        order = list(singletons)
        np.random.default_rng(seed).shuffle(order)
        group: list[str] = []
        for client in order:
            candidate = tuple(sorted([*group, client]))
            fit = evaluate_deadline_group(candidate, reservations, deadline, metadata_seconds=metadata_seconds)
            if fit.feasible:
                group.append(client)
        add(group, f"random_resource_greedy_{index}")
    groups = tuple(
        ReferenceGroup(group, tuple(labels[group]), feasibility[group])
        for group in sorted(labels, key=lambda value: (len(value), value))
    )
    return ReferenceArchive(
        tuple(population), groups, tuple(singletons), construction_seed, tuple(pass_seeds),
        float(metadata_seconds), float(deadline.scheduler_reserve_seconds),
    )


def solve_capacity_reference(
    *,
    archive: ReferenceArchive,
    requests: Sequence[float],
    acceptance_estimates: Sequence[float],
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> CapacityReferenceResult:
    started = time.perf_counter()
    request = np.asarray(requests, dtype=np.float64)
    estimates = np.asarray(acceptance_estimates, dtype=np.float64)
    clients = len(archive.population)
    groups = len(archive.groups)
    if request.shape != (clients,) or estimates.shape != (clients,):
        raise ValueError("request and estimate dimensions must match the population")
    if not np.all(np.isfinite(request)) or np.any(request < 0):
        raise ValueError("raw requests must be finite and nonnegative")
    if not np.all(np.isfinite(estimates)) or np.any(estimates < 0) or np.any(estimates > 1):
        raise ValueError("acceptance estimates must be finite probabilities")
    membership = np.zeros((clients, groups), dtype=np.float64)
    positions = {client: index for index, client in enumerate(archive.population)}
    for group_index, group in enumerate(archive.groups):
        for client in group.client_ids:
            membership[positions[client], group_index] = 1.0
    service_matrix = estimates[:, None] * membership
    solver_config = PlannerConfig(
        lambda_service=0.0, epsilon=0.0, random_greedy_passes=0,
        max_archive_size=max(1, groups), max_iterations=max_iterations,
        tolerance=tolerance, initial_step=100.0, backtracking_shrink=0.5,
        armijo_coefficient=1e-4, minimum_step=1e-14,
    )
    solver = solve_archive_mixture(
        service_matrix, request, np.eye(1, groups, 0, dtype=np.float64).reshape(-1), solver_config
    )
    probabilities = solver.final_probabilities
    service = solver.predicted_service
    if not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(service)):
        raise RuntimeError("capacity reference produced nonfinite output")
    if np.any(probabilities < -1e-10) or not math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-9):
        raise RuntimeError("capacity reference probabilities violate the simplex")
    if np.any(service < -1e-10) or np.any(service > estimates + 1e-9):
        raise RuntimeError("capacity reference service is outside per-client bounds")
    arrivals = np.minimum(request, service)
    return CapacityReferenceResult(
        archive, probabilities, service, solver.final_objective, solver.optimality_gap,
        solver.iterations, solver.converged, time.perf_counter() - started,
        archive.planning_metadata_seconds,
        archive.planning_scheduler_seconds,
        bool(np.all(service + 1e-10 >= arrivals)),
    )


@dataclass(frozen=True)
class OperationalArrivals:
    client_ids: tuple[str, ...]
    raw_requests: np.ndarray
    arrivals: np.ndarray
    withheld: np.ndarray
    exclusion_reasons: Mapping[str, str]
    witness_valid_at_freeze: bool


def freeze_operational_arrivals(
    *, raw_requests: Sequence[float], reference: CapacityReferenceResult,
    excluded_reasons: Mapping[str, str] | None = None,
) -> OperationalArrivals:
    raw = np.asarray(raw_requests, dtype=np.float64)
    if raw.shape != reference.predicted_service.shape or not np.all(np.isfinite(raw)) or np.any(raw < 0):
        raise ValueError("raw requests must be finite, nonnegative, and population-aligned")
    reasons = dict(excluded_reasons or {})
    unknown = set(reasons) - set(reference.archive.population)
    if unknown:
        raise ValueError(f"unknown excluded clients: {sorted(unknown)}")
    arrivals = np.minimum(raw, reference.predicted_service)
    positions = {client: index for index, client in enumerate(reference.archive.population)}
    for client in reasons:
        arrivals[positions[client]] = 0.0
    withheld = raw - arrivals
    if np.any(arrivals < -1e-12) or np.any(arrivals > raw + 1e-12):
        raise RuntimeError("operational arrival bounds violated")
    if np.any(arrivals > reference.predicted_service + 1e-10):
        raise RuntimeError("operational arrival exceeds predicted reference service")
    return OperationalArrivals(reference.archive.population, raw, arrivals, withheld, reasons,
                               reference.witness_satisfies_arrivals)
