"""Bounded genetic search for feasible archive groups."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .accounting import PreparedAccountingRound
from .rounds import PublicRoundObservations, evaluate_group_feasibility, iter_feasible_groups
from .planner import (
    ArchiveGroup,
    ArchiveMixturePlanner,
    GroupArchive,
    PlannedGroup,
    PlannerConfig,
    group_membership,
    solve_archive_mixture,
)
from .reproducibility import keyed_seed

Chromosome = tuple[int, ...]


@dataclass(frozen=True)
class GAConfig:
    enabled: bool
    population_size: int
    generations: int
    tournament_size: int
    crossover_probability: float
    mutation_rate_scale: float
    elites: int
    enrichment_passes: int
    new_groups_per_pass: int
    max_fitness_requests_per_round: int
    pricing_gain_tolerance: float
    objective_retention_tolerance: float
    exhaustive_max_clients: int

    def validate(self) -> None:
        integer_values = (
            self.population_size,
            self.generations,
            self.tournament_size,
            self.elites,
            self.enrichment_passes,
            self.new_groups_per_pass,
            self.max_fitness_requests_per_round,
            self.exhaustive_max_clients,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_values):
            raise ValueError("GA count parameters must be integers")
        if self.population_size < 1 or self.generations < 0 or self.tournament_size < 1:
            raise ValueError("GA population/tournament must be positive and generations nonnegative")
        if self.elites < 0 or self.enrichment_passes < 0 or self.new_groups_per_pass < 0:
            raise ValueError("GA elite, pass, and addition counts must be nonnegative")
        if self.max_fitness_requests_per_round < 1 or self.exhaustive_max_clients < 0:
            raise ValueError("GA evaluation cap must be positive and exhaustive cap nonnegative")
        floats = (
            self.crossover_probability,
            self.mutation_rate_scale,
            self.pricing_gain_tolerance,
            self.objective_retention_tolerance,
        )
        if not all(math.isfinite(value) for value in floats):
            raise ValueError("GA floating-point parameters must be finite")
        if not 0 <= self.crossover_probability <= 1:
            raise ValueError("GA crossover probability must be in [0,1]")
        if self.mutation_rate_scale < 0:
            raise ValueError("GA mutation scale must be nonnegative")
        if self.pricing_gain_tolerance < 0 or self.objective_retention_tolerance < 0:
            raise ValueError("GA numerical tolerances must be nonnegative")


@dataclass(frozen=True)
class GASearchResult:
    chromosomes: tuple[Chromosome, ...]
    scores: Mapping[Chromosome, float]
    best_chromosome: Chromosome
    best_score: float
    best_score_by_generation: tuple[float, ...]
    population_unique_by_generation: tuple[int, ...]
    effective_population_size: int
    generations_completed: int
    fitness_requests: int
    uncached_evaluations: int
    repaired_candidates: int
    seed: int
    stopped_reason: str

    @property
    def cache_hits(self) -> int:
        return self.fitness_requests - self.uncached_evaluations

    def to_dict(self, gene_clients: Sequence[str], config: GAConfig) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "parameters": {
                "population_size": config.population_size,
                "generations": config.generations,
                "tournament_size": config.tournament_size,
                "crossover_probability": config.crossover_probability,
                "mutation_probability": (
                    min(1.0, config.mutation_rate_scale / len(gene_clients))
                    if gene_clients else 0.0
                ),
                "elites": config.elites,
                "fitness_request_budget_for_round": config.max_fitness_requests_per_round,
            },
            "effective_population_size": self.effective_population_size,
            "generations_completed": self.generations_completed,
            "fitness_requests": self.fitness_requests,
            "uncached_score_evaluations": self.uncached_evaluations,
            "cache_hits": self.cache_hits,
            "duplicate_fitness_requests": self.cache_hits,
            "repaired_candidates": self.repaired_candidates,
            "unique_feasible_groups_discovered": len(self.chromosomes),
            "best_score": self.best_score,
            "best_group": list(decode_chromosome(self.best_chromosome, gene_clients)),
            "best_score_by_generation": list(self.best_score_by_generation),
            "population_unique_by_generation": list(self.population_unique_by_generation),
            "stopped_reason": self.stopped_reason,
        }


@dataclass(frozen=True)
class ExhaustiveSubsetResult:
    feasible_groups: tuple[tuple[str, ...], ...]
    best_group: tuple[str, ...]
    best_score: float


@dataclass(frozen=True)
class GAPlannedGroup(PlannedGroup):
    ga_enrichment: Mapping[str, Any]
    ga_runtime_seconds: float

    def to_dict(self, population: Sequence[str]) -> dict[str, Any]:
        record = super().to_dict(population)
        record["ga_enrichment"] = dict(self.ga_enrichment)
        record["ga_runtime_seconds"] = self.ga_runtime_seconds
        return record


def _ordered_genes(gene_clients: Sequence[str]) -> tuple[str, ...]:
    genes = tuple(gene_clients)
    if len(set(genes)) != len(genes) or genes != tuple(sorted(genes)):
        raise ValueError("GA gene clients must be unique and sorted")
    return genes


def encode_group(group: Sequence[str], gene_clients: Sequence[str]) -> Chromosome:
    genes = _ordered_genes(gene_clients)
    members = tuple(group)
    if len(set(members)) != len(members) or any(client not in genes for client in members):
        raise ValueError("Group cannot be encoded in the current feasible-client genes")
    member_set = set(members)
    return tuple(int(client in member_set) for client in genes)


def decode_chromosome(chromosome: Sequence[int], gene_clients: Sequence[str]) -> tuple[str, ...]:
    bits = tuple(chromosome)
    genes = _ordered_genes(gene_clients)
    if len(bits) != len(genes) or any(bit not in (0, 1) for bit in bits):
        raise ValueError("Chromosome must be binary and match the gene population")
    return tuple(client for bit, client in zip(bits, genes) if bit)


def uniform_crossover(
    left: Chromosome,
    right: Chromosome,
    rng: np.random.Generator,
    *,
    probability: float,
) -> tuple[Chromosome, Chromosome]:
    if len(left) != len(right) or any(bit not in (0, 1) for bit in (*left, *right)):
        raise ValueError("Crossover requires equally sized binary chromosomes")
    if not 0 <= probability <= 1:
        raise ValueError("Crossover probability must be in [0,1]")
    if not left or rng.random() >= probability:
        return left, right
    mask = rng.random(len(left)) < 0.5
    first = tuple(right[i] if mask[i] else left[i] for i in range(len(left)))
    second = tuple(left[i] if mask[i] else right[i] for i in range(len(left)))
    return first, second


def mutate_bits(
    chromosome: Chromosome,
    rng: np.random.Generator,
    *,
    probability: float,
) -> Chromosome:
    if any(bit not in (0, 1) for bit in chromosome) or not 0 <= probability <= 1:
        raise ValueError("Mutation requires binary genes and probability in [0,1]")
    return tuple(
        1 - bit if rng.random() < probability else bit for bit in chromosome
    )


def repair_chromosome(
    chromosome: Chromosome,
    gene_clients: Sequence[str],
    prices: Mapping[str, float],
    observations: PublicRoundObservations,
    *,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
) -> tuple[Chromosome, int]:
    members = list(decode_chromosome(chromosome, gene_clients))
    for client in gene_clients:
        if client not in prices or not math.isfinite(float(prices[client])) or prices[client] < 0:
            raise ValueError("Repair prices must be finite and nonnegative")
        observation = observations.clients[client]
        if (
            not observation.individually_feasible
            or not math.isfinite(observation.reserved_upload_seconds)
            or not math.isfinite(observation.predicted_compute_seconds)
            or observation.reserved_upload_seconds < 0
            or observation.predicted_compute_seconds < 0
        ):
            raise ValueError("GA genes must have valid individually feasible observations")

    removals = 0
    while True:
        feasibility = evaluate_group_feasibility(
            tuple(sorted(members)),
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if feasibility.feasible:
            return encode_group(tuple(sorted(members)), gene_clients), removals
        if not members:
            raise RuntimeError("Empty chromosome unexpectedly failed production feasibility")

        def removal_key(client: str) -> tuple[float, float, float, float, str]:
            observation = observations.clients[client]
            price = float(prices[client])
            upload = observation.reserved_upload_seconds
            density = price / upload if upload > 0 else (math.inf if price > 0 else 0.0)
            return (
                density,
                price,
                -upload,
                -observation.predicted_compute_seconds,
                client,
            )

        members.remove(min(members, key=removal_key))
        removals += 1


def score_group(group: Sequence[str], prices: Mapping[str, float]) -> float:
    score = sum(float(prices[client]) for client in group)
    if not math.isfinite(score) or score < 0:
        raise ValueError("Group score must be finite and nonnegative")
    return score


def exhaustive_best_group(
    gene_clients: Sequence[str],
    prices: Mapping[str, float],
    observations: PublicRoundObservations,
    *,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
    safe_client_threshold: int,
) -> ExhaustiveSubsetResult:
    genes = _ordered_genes(gene_clients)
    if len(genes) > safe_client_threshold:
        raise ValueError("Exact subset enumeration exceeds its safe client threshold")
    feasible = tuple(sorted(
        group for group, _ in iter_feasible_groups(
            genes,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
    ))
    negative_score, best_group = min((-score_group(group, prices), group) for group in feasible)
    return ExhaustiveSubsetResult(feasible, best_group, -negative_score)


def run_bounded_ga(
    gene_clients: Sequence[str],
    prices: Mapping[str, float],
    observations: PublicRoundObservations,
    initial_groups: Sequence[Sequence[str]],
    *,
    clients_per_round: int,
    upload_window_seconds: float,
    round_period_seconds: float,
    config: GAConfig,
    seed: int,
    fitness_request_budget: int,
) -> GASearchResult:
    config.validate()
    genes = _ordered_genes(gene_clients)
    if fitness_request_budget < 1:
        raise ValueError("GA pass requires a positive fitness-request budget")
    effective_size = 1 if not genes else min(config.population_size, fitness_request_budget)
    initialization_rng = np.random.default_rng(keyed_seed("phase5-ga-init", seed))
    operations_rng = np.random.default_rng(keyed_seed("phase5-ga-ops", seed))
    cache: dict[Chromosome, float] = {}
    requests = 0
    repaired_candidates = 0

    def evaluate(chromosome: Chromosome) -> None:
        nonlocal requests
        if requests >= fitness_request_budget:
            raise RuntimeError("fitness_budget_exhausted")
        requests += 1
        if chromosome in cache:
            return
        group = decode_chromosome(chromosome, genes)
        feasibility = evaluate_group_feasibility(
            group,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not feasibility.feasible:
            raise RuntimeError("GA attempted to score an unrepaired infeasible chromosome")
        cache[chromosome] = score_group(group, prices)

    seeds: list[Chromosome] = []
    for group in initial_groups:
        if all(client in genes for client in group):
            chromosome = encode_group(group, genes)
            if chromosome not in seeds:
                seeds.append(chromosome)
    seeds.sort(key=lambda chromosome: (-score_group(decode_chromosome(chromosome, genes), prices), chromosome))
    population = seeds[:effective_size]
    while len(population) < effective_size:
        raw = tuple(int(value) for value in initialization_rng.integers(0, 2, size=len(genes)))
        repaired, removals = repair_chromosome(
            raw,
            genes,
            prices,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        repaired_candidates += int(removals > 0)
        population.append(repaired)

    stopped_reason = "generation_limit"
    for chromosome in population:
        evaluate(chromosome)

    def ranking(chromosome: Chromosome) -> tuple[float, Chromosome]:
        return (-cache[chromosome], chromosome)

    best_by_generation = [max(cache[chromosome] for chromosome in population)]
    diversity_by_generation = [len(set(population))]
    generations_completed = 0
    mutation_probability = min(1.0, config.mutation_rate_scale / len(genes)) if genes else 0.0

    for _generation in range(config.generations):
        if requests >= fitness_request_budget:
            stopped_reason = "fitness_budget"
            break
        ranked = sorted(population, key=ranking)
        elite_count = min(config.elites, len(ranked), effective_size)
        next_population = ranked[:elite_count]

        def tournament() -> Chromosome:
            size = min(config.tournament_size, len(ranked))
            indices = operations_rng.integers(0, len(ranked), size=size)
            candidates = [ranked[int(index)] for index in indices]
            return min(candidates, key=ranking)

        budget_hit = False
        while len(next_population) < effective_size:
            left, right = tournament(), tournament()
            children = uniform_crossover(
                left,
                right,
                operations_rng,
                probability=config.crossover_probability,
            )
            for child in children:
                mutated = mutate_bits(child, operations_rng, probability=mutation_probability)
                repaired, removals = repair_chromosome(
                    mutated,
                    genes,
                    prices,
                    observations,
                    clients_per_round=clients_per_round,
                    upload_window_seconds=upload_window_seconds,
                    round_period_seconds=round_period_seconds,
                )
                repaired_candidates += int(removals > 0)
                try:
                    evaluate(repaired)
                except RuntimeError as error:
                    if str(error) != "fitness_budget_exhausted":
                        raise
                    stopped_reason = "fitness_budget"
                    budget_hit = True
                    break
                next_population.append(repaired)
                if len(next_population) >= effective_size:
                    break
            if budget_hit:
                break
        if budget_hit:
            break
        population = next_population
        generations_completed += 1
        best_by_generation.append(max(cache[chromosome] for chromosome in population))
        diversity_by_generation.append(len(set(population)))

    best = min(cache, key=ranking)
    return GASearchResult(
        chromosomes=tuple(sorted(cache)),
        scores=dict(cache),
        best_chromosome=best,
        best_score=cache[best],
        best_score_by_generation=tuple(best_by_generation),
        population_unique_by_generation=tuple(diversity_by_generation),
        effective_population_size=effective_size,
        generations_completed=generations_completed,
        fitness_requests=requests,
        uncached_evaluations=len(cache),
        repaired_candidates=repaired_candidates,
        seed=seed,
        stopped_reason=stopped_reason,
    )


class GAArchiveMixturePlanner:
    """Archive mixture planning with bounded pricing-based enrichment."""

    def __init__(
        self,
        *,
        planner_config: PlannerConfig,
        ga_config: GAConfig,
        archive_root_seed: int,
        execution_root_seed: int,
        ga_root_seed: int,
    ) -> None:
        planner_config.validate()
        ga_config.validate()
        self.planner_config = planner_config
        self.ga_config = ga_config
        self.ga_root_seed = ga_root_seed
        self.archive_planner = ArchiveMixturePlanner(
            config=planner_config,
            archive_root_seed=archive_root_seed,
            execution_root_seed=execution_root_seed,
        )

    def plan_round(
        self,
        round_id: int,
        observations: PublicRoundObservations,
        prepared: PreparedAccountingRound,
        *,
        clients_per_round: int,
        upload_window_seconds: float,
        round_period_seconds: float,
    ) -> GAPlannedGroup:
        initial = self.archive_planner.plan_round(
            round_id,
            observations,
            prepared,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not self.ga_config.enabled:
            return GAPlannedGroup(
                **initial.__dict__,
                ga_enrichment={
                    "enabled": False,
                    "initial_archive_size": len(initial.archive.groups),
                    "final_archive_size": len(initial.archive.groups),
                    "initial_objective": initial.solver.final_objective,
                    "final_objective": initial.solver.final_objective,
                    "retained_objective_improvement": 0.0,
                    "passes": [],
                    "total_fitness_requests": 0,
                    "total_uncached_score_evaluations": 0,
                    "stop_reason": "ga_disabled",
                },
                ga_runtime_seconds=0.0,
            )

        population = tuple(observations.client_ids)
        genes = initial.archive.feasible_singletons
        current_groups = list(initial.archive.groups)
        current_solver = initial.solver
        current_exploration = initial.exploration_distribution.copy()
        estimates = initial.acceptance_estimates
        deficits = initial.deficits
        passes: list[dict[str, Any]] = []
        total_requests = 0
        total_uncached = 0
        ga_search_runtime_total = 0.0
        stop_reason = "pass_limit"

        for pass_index in range(self.ga_config.enrichment_passes):
            remaining = self.ga_config.max_fitness_requests_per_round - total_requests
            if remaining < 1:
                stop_reason = "round_fitness_budget"
                break
            service = current_solver.predicted_service
            shortfall = np.maximum(deficits - service, 0.0)
            prices_array = estimates * (
                2.0 * shortfall + self.planner_config.lambda_service
            ) / len(population)
            prices = {client: float(prices_array[index]) for index, client in enumerate(population)}
            group_scores = np.asarray(
                [score_group(group.client_ids, prices) for group in current_groups],
                dtype=np.float64,
            )
            reference_score = float(np.dot(current_solver.optimized_weights, group_scores))
            pass_seed = keyed_seed("phase5-ga-pass", self.ga_root_seed, round_id, pass_index)
            search_started = time.perf_counter()
            search = run_bounded_ga(
                genes,
                prices,
                observations,
                [group.client_ids for group in current_groups],
                clients_per_round=clients_per_round,
                upload_window_seconds=upload_window_seconds,
                round_period_seconds=round_period_seconds,
                config=self.ga_config,
                seed=pass_seed,
                fitness_request_budget=remaining,
            )
            search_runtime = time.perf_counter() - search_started
            ga_search_runtime_total += search_runtime
            total_requests += search.fitness_requests
            total_uncached += search.uncached_evaluations
            existing = {group.client_ids for group in current_groups}
            candidates: list[tuple[float, float, tuple[str, ...], Chromosome]] = []
            rejected = {
                "duplicate": 0,
                "nonpositive_gain": 0,
                "archive_capacity": 0,
                "per_pass_addition_limit": 0,
            }
            candidate_records: list[dict[str, Any]] = []
            for chromosome in search.chromosomes:
                group = decode_chromosome(chromosome, genes)
                score = search.scores[chromosome]
                gain = (1.0 - self.planner_config.epsilon) * (score - reference_score)
                reason = None
                if group in existing:
                    reason = "already_archived"
                    rejected["duplicate"] += 1
                elif gain <= self.ga_config.pricing_gain_tolerance:
                    reason = "nonpositive_pricing_gain"
                    rejected["nonpositive_gain"] += 1
                else:
                    candidates.append((gain, score, group, chromosome))
                candidate_records.append({
                    "client_ids": list(group),
                    "score": score,
                    "pricing_gain": gain,
                    "disposition": reason or "eligible_for_addition",
                })
            candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
            room = self.planner_config.max_archive_size - len(current_groups)
            add_count = min(self.ga_config.new_groups_per_pass, max(0, room), len(candidates))
            chosen = candidates[:add_count]
            chosen_groups = {item[2] for item in chosen}
            for record in candidate_records:
                if record["disposition"] != "eligible_for_addition":
                    continue
                group = tuple(record["client_ids"])
                if group in chosen_groups:
                    record["disposition"] = "added"
                elif room <= 0 or len(chosen_groups) >= max(0, room):
                    record["disposition"] = "archive_capacity"
                    rejected["archive_capacity"] += 1
                else:
                    record["disposition"] = "per_pass_addition_limit"
                    rejected["per_pass_addition_limit"] += 1

            pass_record: dict[str, Any] = {
                "pass_index": pass_index,
                "prices": prices,
                "reference_score": reference_score,
                "search": search.to_dict(genes, self.ga_config),
                "ga_search_runtime_seconds": search_runtime,
                "candidate_groups": candidate_records,
                "rejected_counts": rejected,
                "groups_added": [list(item[2]) for item in chosen],
                "predicted_pricing_gains": [item[0] for item in chosen],
                "objective_before": current_solver.final_objective,
            }
            if not chosen:
                pass_record["objective_after"] = current_solver.final_objective
                pass_record["actual_objective_improvement"] = 0.0
                pass_record["solver_converged"] = current_solver.converged
                pass_record["added_groups_positive_execution_probability"] = []
                passes.append(pass_record)
                stop_reason = "archive_capacity" if room <= 0 else "no_positive_missing_candidate"
                break

            old_count = len(current_groups)
            for _, _, group, _ in chosen:
                feasibility = evaluate_group_feasibility(
                    group,
                    observations,
                    clients_per_round=clients_per_round,
                    upload_window_seconds=upload_window_seconds,
                    round_period_seconds=round_period_seconds,
                )
                if not feasibility.feasible:
                    raise RuntimeError("GA enrichment attempted to add an infeasible group")
                current_groups.append(ArchiveGroup.from_feasibility(
                    group, (f"phase5_ga_pass_{pass_index}",), feasibility
                ))
            expanded_exploration = np.pad(
                current_exploration,
                (0, len(current_groups) - old_count),
                constant_values=0.0,
            )
            warm_weights = np.pad(
                current_solver.optimized_weights,
                (0, len(current_groups) - old_count),
                constant_values=0.0,
            )
            matrix = group_membership(population, current_groups) * estimates[:, None]
            solver_started = time.perf_counter()
            expanded_solver = solve_archive_mixture(
                matrix,
                deficits,
                expanded_exploration,
                self.planner_config,
                initial_weights=warm_weights,
            )
            reoptimization_runtime = time.perf_counter() - solver_started
            improvement = current_solver.final_objective - expanded_solver.final_objective
            if improvement < -self.ga_config.objective_retention_tolerance:
                raise RuntimeError("Expanded archive lost the previous feasible objective")
            pass_record.update({
                "objective_after": expanded_solver.final_objective,
                "actual_objective_improvement": improvement,
                "solver_iterations": expanded_solver.iterations,
                "solver_converged": expanded_solver.converged,
                "solver_optimality_gap": expanded_solver.optimality_gap,
                "reoptimization_runtime_seconds": reoptimization_runtime,
                "added_groups_positive_execution_probability": [
                    bool(expanded_solver.final_probabilities[index] > 1e-12)
                    for index in range(old_count, len(current_groups))
                ],
            })
            passes.append(pass_record)
            current_solver = expanded_solver
            current_exploration = expanded_exploration

        final_archive = GroupArchive(
            groups=tuple(current_groups),
            feasible_singletons=initial.archive.feasible_singletons,
            archive_seed=initial.archive.archive_seed,
            truncated_optional_groups=initial.archive.truncated_optional_groups,
        )
        execution_seed = initial.execution_seed
        sampled_index = int(np.random.default_rng(execution_seed).choice(
            len(current_groups), p=current_solver.final_probabilities
        ))
        selected = current_groups[sampled_index].client_ids
        feasibility = evaluate_group_feasibility(
            selected,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not feasibility.feasible:
            raise RuntimeError("Final GA-enriched sample failed production revalidation")
        return GAPlannedGroup(
            archive=final_archive,
            client_ids=selected,
            exploration_distribution=current_exploration,
            solver=current_solver,
            deficits=deficits,
            acceptance_estimates=estimates,
            sampled_group_index=sampled_index,
            execution_seed=execution_seed,
            solver_runtime_seconds=initial.solver_runtime_seconds + sum(
                float(record.get("reoptimization_runtime_seconds", 0.0)) for record in passes
            ),
            ga_enrichment={
                "enabled": True,
                "ga_root_seed": self.ga_root_seed,
                "initial_archive_identity": [list(group.client_ids) for group in initial.archive.groups],
                "initial_archive_size": len(initial.archive.groups),
                "final_archive_size": len(final_archive.groups),
                "initial_objective": initial.solver.final_objective,
                "final_objective": current_solver.final_objective,
                "retained_objective_improvement": initial.solver.final_objective - current_solver.final_objective,
                "passes": passes,
                "total_fitness_requests": total_requests,
                "total_uncached_score_evaluations": total_uncached,
                "stop_reason": stop_reason,
            },
            ga_runtime_seconds=ga_search_runtime_total,
            archive_runtime_seconds=initial.archive_runtime_seconds,
        )