"""One direct-GA revision decision with frozen reference targets and dispatch fallback."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .gradient_coverage import SimilarityMatrix
from .target_accounting import PreparedRevisionRound, RevisionAccountingLedger
from .capacity_reference import (
    CapacityReferenceResult, OperationalArrivals, ReferenceArchive,
    build_reference_archive, freeze_operational_arrivals, solve_capacity_reference,
)
from .deadlines import (
    DeadlineConfig, DispatchDecision, ResourceReservation, dispatch_with_fallback,
    evaluate_deadline_group,
)
from .direct_ga import (
    DirectGAResult, PersistentParetoArchive, RevisionFitnessState, RevisionGAConfig,
    greedy_incumbent, run_direct_ga,
)
from .aco_ga import ACOGAConfig, run_aco_ga
from .rounds import PublicRoundObservations


@dataclass(frozen=True)
class RevisionSchedulerConfig:
    credit_mode: str = "accepted"
    repair_enabled: bool = True
    memory_enabled: bool = True
    coverage_weight: float = 1.0
    archive_cap: int = 128
    dispatch_allowance_seconds: float = 0.005
    greedy_only: bool = False

    def validate(self) -> None:
        if self.credit_mode not in ("accepted", "selection"):
            raise ValueError("credit mode must be accepted or selection")
        if self.greedy_only and (self.repair_enabled or self.memory_enabled):
            raise ValueError("greedy selection has no offspring repair or archive memory")
        if (self.coverage_weight < 0 or self.archive_cap < 1
                or not math.isfinite(self.dispatch_allowance_seconds)
                or self.dispatch_allowance_seconds < 0):
            raise ValueError("coverage weight and archive cap are invalid")


@dataclass(frozen=True)
class SchedulerBudgetSnapshot:
    total_seconds: float
    elapsed_before_search_seconds: float
    dispatch_allowance_seconds: float
    remaining_search_seconds: float


def allocate_search_budget(
    *, total_seconds: float, elapsed_seconds: float,
    dispatch_allowance_seconds: float,
) -> SchedulerBudgetSnapshot:
    values = (total_seconds, elapsed_seconds, dispatch_allowance_seconds)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("scheduler budget values must be finite and nonnegative")
    remaining = max(0.0, total_seconds - elapsed_seconds - dispatch_allowance_seconds)
    return SchedulerBudgetSnapshot(total_seconds, elapsed_seconds,
                                   dispatch_allowance_seconds, remaining)


@dataclass(frozen=True)
class ReferenceWitnessAudit:
    status: str
    reserve_exceeded: bool
    simplex_valid: bool
    service_inequalities_valid: bool
    support_probability_mass: float
    violating_support_probability_mass: float
    support_tolerance: float
    numerical_tolerance: float
    verification_scheduler_seconds: float
    support: tuple[Mapping[str, Any], ...]
    reasons: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return self.status == "reference_witness_valid"


def verify_reference_witness(
    *, reference: CapacityReferenceResult, arrivals: OperationalArrivals,
    resources: Mapping[str, ResourceReservation], deadline: DeadlineConfig,
    metadata_seconds: float, scheduler_seconds: float,
    dispatch_status: Mapping[str, str] | None,
    numerical_tolerance: float = 1e-9, support_tolerance: float = 1e-12,
) -> ReferenceWitnessAudit:
    probabilities = np.asarray(reference.probabilities, dtype=np.float64)
    service = np.asarray(reference.predicted_service, dtype=np.float64)
    frozen = np.asarray(arrivals.arrivals, dtype=np.float64)
    groups = reference.archive.groups
    if probabilities.shape != (len(groups),) or not np.all(np.isfinite(probabilities)):
        raise ValueError("reference distribution is nonfinite or dimensionally invalid")
    if np.any(probabilities < -numerical_tolerance):
        raise ValueError("reference distribution has negative probability")
    if not math.isclose(float(probabilities.sum()), 1.0, abs_tol=numerical_tolerance):
        raise ValueError("reference distribution violates the simplex")
    if service.shape != frozen.shape or not np.all(np.isfinite(service)) or not np.all(np.isfinite(frozen)):
        raise ValueError("reference service/arrival vectors are nonfinite or misaligned")
    if np.any(frozen < -numerical_tolerance) or np.any(service + numerical_tolerance < frozen):
        service_valid = False
    else:
        service_valid = True
    if dispatch_status is None:
        return ReferenceWitnessAudit(
            "unable_to_verify", scheduler_seconds > deadline.scheduler_reserve_seconds + numerical_tolerance,
            True, service_valid, float(probabilities[probabilities > support_tolerance].sum()),
            math.nan, support_tolerance, numerical_tolerance, scheduler_seconds, (),
            ("dispatch_public_state_unavailable",),
        )
    if set(dispatch_status) != set(reference.archive.population):
        raise ValueError("dispatch status does not cover the reference population")
    adjusted = {
        client: ResourceReservation(
            client, resource.candidate and dispatch_status[client] == "eligible",
            resource.compute_seconds, resource.upload_seconds,
        ) for client, resource in resources.items()
    }
    support_records: list[Mapping[str, Any]] = []
    violating_mass = 0.0
    support_mass = 0.0
    for probability, group in zip(probabilities, groups, strict=True):
        probability = float(probability)
        if probability <= support_tolerance:
            continue
        support_mass += probability
        fit = evaluate_deadline_group(
            group.client_ids, adjusted, deadline, metadata_seconds=metadata_seconds,
            scheduler_seconds=scheduler_seconds,
        )
        invalid_status = tuple(
            client for client in group.client_ids if dispatch_status[client] != "eligible"
        )
        valid = fit.feasible and not invalid_status
        if not valid:
            violating_mass += probability
        support_records.append({
            "group": list(group.client_ids), "probability": probability,
            "valid": valid, "feasibility_reasons": list(fit.reasons),
            "noneligible_members": list(invalid_status),
            "completion_from_round_start_seconds": fit.completion_from_round_start_seconds,
        })
    reasons = []
    if not service_valid:
        reasons.append("service_below_frozen_arrivals")
    if violating_mass > numerical_tolerance:
        reasons.append("positive_probability_support_infeasible")
    status = "reference_witness_valid" if not reasons else "reference_witness_invalid"
    return ReferenceWitnessAudit(
        status, scheduler_seconds > deadline.scheduler_reserve_seconds + numerical_tolerance,
        True, service_valid, support_mass, violating_mass, support_tolerance,
        numerical_tolerance, scheduler_seconds, tuple(support_records), tuple(reasons),
    )


@dataclass(frozen=True)
class RevisionPlan:
    round_id: int
    state: RevisionFitnessState
    reference_archive: ReferenceArchive
    reference: CapacityReferenceResult
    arrivals: OperationalArrivals
    prepared_accounting: PreparedRevisionRound
    ga: DirectGAResult
    dispatch: DispatchDecision
    revalidated_archive_count: int
    scheduler_seconds: float
    target_witness_valid_at_dispatch: bool
    unavailable_at_dispatch: tuple[str, ...]
    reference_witness: ReferenceWitnessAudit
    component_seconds: Mapping[str, float]
    budget: SchedulerBudgetSnapshot

    def to_dict(self) -> dict[str, Any]:
        selected = self.ga.selected
        return {
            "round": self.round_id,
            "candidate_ids": list(self.state.client_ids),
            "selected_pre_dispatch": list(selected.group),
            "dispatched_ids": list(self.dispatch.selected_group),
            "selection_strategy": "greedy" if self.ga.audit["stop_reason"] == "greedy_only" else "genetic",
            "fitness": {
                "selected_coverage": selected.coverage,
                "selected_expected_queue_service": selected.queue_service,
                "selected_total": selected.fitness,
                "incumbent_group": list(self.ga.incumbent.group),
                "incumbent_coverage": self.ga.incumbent.coverage,
                "incumbent_queue_service": self.ga.incumbent.queue_service,
                "incumbent_total": self.ga.incumbent.fitness,
                "improvement": selected.fitness - self.ga.incumbent.fitness,
                "interpretation": "selected-group representational coverage; not expected accepted-subset coverage",
            },
            "ga": dict(self.ga.audit),
            "reference": {
                "groups": [list(group.client_ids) for group in self.reference_archive.groups],
                "probabilities": self.reference.probabilities.tolist(),
                "predicted_service": self.reference.predicted_service.tolist(),
                "raw_requests": self.arrivals.raw_requests.tolist(),
                "operational_arrivals": self.arrivals.arrivals.tolist(),
                "withheld": self.arrivals.withheld.tolist(),
                "residual": self.reference.first_order_residual,
                "converged": self.reference.converged,
                "witness_valid_at_freeze": self.reference.witness_satisfies_arrivals,
                "witness_valid_at_dispatch": self.target_witness_valid_at_dispatch,
                "dispatch_audit": {
                    "status": self.reference_witness.status,
                    "reserve_exceeded": self.reference_witness.reserve_exceeded,
                    "support_probability_mass": self.reference_witness.support_probability_mass,
                    "violating_support_probability_mass": self.reference_witness.violating_support_probability_mass,
                    "service_inequalities_valid": self.reference_witness.service_inequalities_valid,
                    "verification_scheduler_seconds": self.reference_witness.verification_scheduler_seconds,
                    "reasons": list(self.reference_witness.reasons),
                    "support": list(self.reference_witness.support),
                },
                "not_executed": True,
            },
            "archive": {
                "revalidated_count": self.revalidated_archive_count,
                "postdecision_count": len(self.ga.feasible_groups),
            },
            "dispatch": {
                "preferred": list(self.dispatch.preferred_group),
                "selected": list(self.dispatch.selected_group),
                "used_fallback": self.dispatch.used_fallback,
                "scheduler_reserve_exceeded": self.dispatch.scheduler_reserve_exceeded,
                "metadata_scheduler_overrun": self.dispatch.metadata_scheduler_overrun,
                "unavailable_candidate_ids": list(self.unavailable_at_dispatch),
            },
            "scheduler_seconds": self.scheduler_seconds,
            "scheduler_component_seconds": dict(self.component_seconds),
            "scheduler_budget": self.budget.__dict__,
        }


class RevisionScheduler:
    def __init__(
        self, *, config: RevisionSchedulerConfig, ga_config: RevisionGAConfig,
        deadline: DeadlineConfig, reference_seed: int, ga_seed: int,
        aco_config: ACOGAConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        config.validate()
        ga_config.validate()
        if ga_config.repair_enabled != config.repair_enabled:
            raise ValueError("scheduler and GA repair switches disagree")
        self.config = config
        self.ga_config = ga_config
        self.deadline = deadline
        self.reference_seed = reference_seed
        self.ga_seed = ga_seed
        self.aco_config = aco_config or ACOGAConfig()
        self.aco_config.validate()
        if config.greedy_only and self.aco_config.constructive_enabled:
            raise ValueError("greedy selection cannot be combined with ACO proposals")
        self.archive = PersistentParetoArchive(cap=config.archive_cap)
        self.clock = clock

    def plan_round(
        self, *, round_id: int, population: Sequence[str], similarity: SimilarityMatrix,
        resources: Mapping[str, ResourceReservation], metadata_seconds: float,
        raw_requests: Sequence[float], observations: PublicRoundObservations,
        ledger: RevisionAccountingLedger, exclusion_reasons: Mapping[str, str],
        dispatch_status_at: Callable[[str, float], str] | None = None,
        enforce_budget: bool = True,
    ) -> RevisionPlan:
        started = self.clock()
        population = tuple(population)
        component_started = self.clock()
        reference_archive = build_reference_archive(
            population=population, reservations=resources, deadline=self.deadline,
            metadata_seconds=metadata_seconds,
            construction_seed=self.reference_seed + round_id,
        )
        reference_construction_seconds = self.clock() - component_started
        estimates = np.array([
            ledger.participation.to_dict()["clients"][client]["ewma_acceptance_estimate"]
            for client in population
        ], dtype=np.float64)
        component_started = self.clock()
        reference = solve_capacity_reference(
            archive=reference_archive, requests=raw_requests, acceptance_estimates=estimates
        )
        reference_solve_seconds = self.clock() - component_started
        component_started = self.clock()
        arrivals = freeze_operational_arrivals(
            raw_requests=raw_requests, reference=reference, excluded_reasons=exclusion_reasons
        )
        prepared = ledger.prepare_round(round_id, observations, arrivals)
        candidate_acceptance = {client: prepared.prior_acceptance_estimates[client] for client in similarity.client_ids}
        candidate_queues = {client: prepared.prior_virtual_queues[client] for client in similarity.client_ids}
        state = RevisionFitnessState(
            similarity, candidate_queues, candidate_acceptance, resources, self.deadline,
            metadata_seconds, self.config.coverage_weight,
        )
        accounting_state_seconds = self.clock() - component_started
        component_started = self.clock()
        revalidated = self.archive.revalidate(
            state, round_id=round_id, repair_enabled=self.config.repair_enabled
        ) if self.config.memory_enabled else ()
        archive_revalidation_seconds = self.clock() - component_started
        elapsed_before_ga = self.clock() - started
        budget = allocate_search_budget(
            total_seconds=self.deadline.scheduler_reserve_seconds,
            elapsed_seconds=elapsed_before_ga,
            dispatch_allowance_seconds=self.config.dispatch_allowance_seconds,
        )
        watchdog = budget.remaining_search_seconds if enforce_budget else None
        if self.config.greedy_only:
            incumbent = greedy_incumbent(state)
            ga = DirectGAResult(incumbent, incumbent, (incumbent,), (), {
                "stop_reason": "greedy_only", "fitness_requests": 0, "generations_completed": 0,
                "feasible_proposal_requests": 0, "infeasible_proposal_requests": 0,
                "historical_slots": 0, "historical_repeats": 0, "unique_historical_groups": 0,
            })
        elif self.aco_config.constructive_enabled:
            ga = run_aco_ga(
                state, self.ga_config, self.aco_config, seed=self.ga_seed,
                round_id=round_id, archive=self.archive,
                memory_enabled=self.config.memory_enabled,
                watchdog_seconds=watchdog, clock=self.clock,
            )
        else:
            ga = run_direct_ga(
                state, self.ga_config, seed=self.ga_seed, round_id=round_id,
                archive=self.archive, memory_enabled=self.config.memory_enabled,
                watchdog_seconds=watchdog, clock=self.clock,
            )
        ga_seconds = self.clock() - started - elapsed_before_ga
        component_started = self.clock()
        dispatch_resources = dict(resources)
        unavailable_at_dispatch: list[str] = []
        # Use the whole declared reserve while within budget.  After an overrun,
        # conservatively include the post-search allowance in the check time.
        verification_scheduler_seconds = max(
            self.deadline.scheduler_reserve_seconds,
            self.clock() - started + self.config.dispatch_allowance_seconds,
        )
        dispatch_status = None
        if dispatch_status_at is not None:
            dispatch_time = metadata_seconds + verification_scheduler_seconds
            dispatch_status = {
                client: dispatch_status_at(client, dispatch_time) for client in population
            }
            for client in similarity.client_ids:
                if dispatch_status[client] != "eligible":
                    unavailable_at_dispatch.append(client)
                    resource = resources[client]
                    dispatch_resources[client] = ResourceReservation(
                        client, False, resource.compute_seconds, resource.upload_seconds
                    )
        dispatch = dispatch_with_fallback(
            preferred_group=ga.selected.group,
            evaluated_incumbents_best_first=[score.group for score in ga.evaluated_best_first],
            reservations=dispatch_resources, config=self.deadline, metadata_seconds=metadata_seconds,
            measured_scheduler_seconds=verification_scheduler_seconds,
        )
        witness = verify_reference_witness(
            reference=reference, arrivals=arrivals, resources=resources,
            deadline=self.deadline, metadata_seconds=metadata_seconds,
            scheduler_seconds=verification_scheduler_seconds,
            dispatch_status=dispatch_status,
        )
        dispatch_witness_seconds = self.clock() - component_started
        scheduler_seconds = self.clock() - started
        reserve_exceeded = scheduler_seconds > self.deadline.scheduler_reserve_seconds + 1e-9
        witness = replace(witness, reserve_exceeded=reserve_exceeded)
        if reserve_exceeded != dispatch.scheduler_reserve_exceeded:
            dispatch = replace(dispatch, scheduler_reserve_exceeded=reserve_exceeded,
                               scheduler_seconds=scheduler_seconds)
        component_seconds = {
            "reference_construction": reference_construction_seconds,
            "capacity_solve": reference_solve_seconds,
            "accounting_and_fitness_state": accounting_state_seconds,
            "archive_revalidation_before_search": archive_revalidation_seconds,
            "greedy_incumbent_and_ga": ga_seconds,
            "archive_maintenance_before_dispatch": 0.0,
            "dispatch_and_reference_witness": dispatch_witness_seconds,
        }
        return RevisionPlan(
            round_id, state, reference_archive, reference, arrivals, prepared, ga,
            dispatch, len(revalidated), scheduler_seconds, witness.valid,
            tuple(unavailable_at_dispatch), witness, component_seconds, budget,
        )

    def observe_plan(self, plan: RevisionPlan) -> None:
        if self.config.memory_enabled:
            revalidated = self.archive.revalidate(
                plan.state, round_id=plan.round_id, repair_enabled=self.config.repair_enabled
            )
            self.archive.update(
                plan.state, plan.ga.feasible_groups, round_id=plan.round_id,
                revalidated=revalidated,
            )
