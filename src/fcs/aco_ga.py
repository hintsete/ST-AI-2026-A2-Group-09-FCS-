"""Bounded constructive ACO--GA adaptation for the post-study pilot."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from .reproducibility import keyed_seed
from .direct_ga import (
    TOLERANCE, ArchiveEntry, Chromosome, DirectGAResult, Group, GroupScore,
    PersistentParetoArchive, RevisionFitnessState, RevisionGAConfig, _decode, _encode,
    _rank, greedy_incumbent, is_feasible, repair_group, score_group,
)


@dataclass(frozen=True)
class ACOGAConfig:
    """The only two experimental switches; all numeric settings are frozen."""

    constructive_enabled: bool = False
    pheromone_enabled: bool = False
    uniform_mixture: float = 0.1
    tau_initial: float = 0.5
    tau_min: float = 0.1
    tau_max: float = 1.0
    evaporation: float = 0.8
    reinforcement: float = 0.2
    reinforced_groups: int = 3

    def validate(self) -> None:
        if self.pheromone_enabled and not self.constructive_enabled:
            raise ValueError("pheromones require constructive offspring")
        values = (self.uniform_mixture, self.tau_initial, self.tau_min, self.tau_max,
                  self.evaporation, self.reinforcement)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("ACO settings must be finite")
        if not 0 <= self.uniform_mixture <= 1 or not 0 < self.tau_min <= self.tau_initial <= self.tau_max:
            raise ValueError("invalid ACO mixture or pheromone bounds")
        if not 0 <= self.evaporation <= 1 or not 0 <= self.reinforcement <= 1:
            raise ValueError("invalid evaporation or reinforcement")
        if self.reinforced_groups < 1:
            raise ValueError("reinforced_groups must be positive")


def pair_key(left: str, right: str) -> tuple[str, str]:
    if left == right:
        raise ValueError("pheromone pairs require distinct clients")
    return tuple(sorted((left, right)))


def initialize_pheromones(genes: Group, value: float = 0.5) -> dict[tuple[str, str], float]:
    return {pair_key(genes[i], genes[j]): float(value)
            for i in range(len(genes)) for j in range(i + 1, len(genes))}


def construction_probabilities(
    *, state: RevisionFitnessState, prefix: Group, candidates: tuple[str, ...],
    marginals: Mapping[str, float], pheromones: Mapping[tuple[str, str], float],
    pheromone_enabled: bool, uniform_mixture: float = 0.1,
) -> dict[str, float]:
    """Return finite mixed probabilities, with an explicit zero-cost limit."""
    positive = tuple(client for client in candidates if marginals[client] > TOLERANCE)
    if not positive:
        return {}
    raw: dict[str, float] = {}
    infinite: list[str] = []
    k = state.deadline.client_count_limit
    for client in positive:
        resource = state.resources[client]
        raw_cost = resource.upload_seconds + resource.compute_seconds / k
        if not math.isfinite(raw_cost) or raw_cost < 0:
            raise ValueError("constructive resource cost must be finite and nonnegative")
        # Deterministic limiting case: all zero-cost positive-gain additions share
        # the entire weighted component; the uniform mixture still covers all.
        eta = math.inf if raw_cost <= TOLERANCE else marginals[client] / (raw_cost + 1e-12)
        factor = 1.0
        if prefix and pheromone_enabled:
            factor = float(np.mean([pheromones[pair_key(client, member)] for member in prefix]))
        value = factor * eta
        if math.isinf(value):
            infinite.append(client)
        elif not math.isfinite(value) or value < 0:
            raise ValueError("invalid constructive weight")
        raw[client] = value
    weighted = {client: 0.0 for client in positive}
    if infinite:
        for client in infinite:
            weighted[client] = 1.0 / len(infinite)
    else:
        total = math.fsum(raw.values())
        if total <= 0 or not math.isfinite(total):
            weighted = {client: 1.0 / len(positive) for client in positive}
        else:
            weighted = {client: raw[client] / total for client in positive}
    uniform = 1.0 / len(positive)
    result = {client: (1 - uniform_mixture) * weighted[client] + uniform_mixture * uniform
              for client in positive}
    total = math.fsum(result.values())
    result = {client: value / total for client, value in result.items()}
    if not all(math.isfinite(value) and value >= 0 for value in result.values()):
        raise ValueError("constructive probability vector is invalid")
    return result


def reinforce_pheromones(
    pheromones: Mapping[tuple[str, str], float], ranked: tuple[GroupScore, ...],
    state: RevisionFitnessState, config: ACOGAConfig,
) -> dict[tuple[str, str], float]:
    distinct = []
    for score in ranked:
        if score.group not in [item.group for item in distinct]:
            distinct.append(score)
        if len(distinct) == config.reinforced_groups:
            break
    queue_terms = sorted((float(state.queues[c]) * float(state.acceptance[c])
                          for c in state.client_ids), reverse=True)
    upper = state.coverage_weight + sum(queue_terms[:state.deadline.client_count_limit])
    deposits: dict[tuple[str, str], list[float]] = {pair: [] for pair in pheromones}
    if upper > 0:
        for scored in distinct:
            normalized = min(1.0, max(0.0, scored.fitness / upper))
            members = set(scored.group)
            for pair in pheromones:
                deposits[pair].append(normalized if set(pair) <= members else 0.0)
    updated = {}
    for pair, old in pheromones.items():
        deposit = float(np.mean(deposits[pair])) if deposits[pair] else 0.0
        value = config.evaporation * old + config.reinforcement * deposit
        updated[pair] = min(config.tau_max, max(config.tau_min, value))
    return updated


def run_aco_ga(
    state: RevisionFitnessState, ga_config: RevisionGAConfig, aco_config: ACOGAConfig,
    *, seed: int, round_id: int, archive: PersistentParetoArchive | None = None,
    memory_enabled: bool = False, watchdog_seconds: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> DirectGAResult:
    """Run the fixed 11-GA/11-constructive offspring hybrid."""
    ga_config.validate(); aco_config.validate()
    if not aco_config.constructive_enabled:
        from .direct_ga import run_direct_ga
        return run_direct_ga(state, ga_config, seed=seed, round_id=round_id, archive=archive,
                             memory_enabled=memory_enabled, watchdog_seconds=watchdog_seconds, clock=clock)
    if (ga_config.population_size, ga_config.elites) != (24, 2):
        raise ValueError("pilot hybrid requires population 24 and two elites")
    started = clock(); genes = state.client_ids
    incumbent = greedy_incumbent(state)
    historical: tuple[ArchiveEntry, ...] = archive.revalidate(
        state, round_id=round_id, repair_enabled=ga_config.repair_enabled
    ) if memory_enabled and archive is not None else ()
    ranked_history = sorted(historical, key=lambda e: (-e.fitness, e.duration_seconds, e.group))
    history = [ranked_history[i % len(ranked_history)].group
               for i in range(ga_config.population_size // 2)] if ranked_history else []
    init_rng = np.random.default_rng(keyed_seed("revision-phase2c-ga-init", seed, round_id))
    ops_rng = np.random.default_rng(keyed_seed("revision-phase2c-ga-operators", seed, round_id))
    ant_rng = np.random.default_rng(keyed_seed("revision-aco-ga-construction", seed, round_id))
    fresh = [incumbent.group]
    while len(fresh) < ga_config.population_size - len(history):
        fresh.append(tuple(client for client in genes if init_rng.integers(0, 2)))
    population = [_encode(group, genes) for group in (*history, *fresh)]
    pheromones = initialize_pheromones(genes, aco_config.tau_initial)
    requests = cache_hits = feasibility_checks = repair_removals = 0
    constructive_requests = constructive_cache_hits = constructive_steps = 0
    constructive_finished = pheromone_updates = 0
    construction_seconds = pheromone_seconds = 0.0
    raw_ids: set[Chromosome] = set(); repaired_ids: set[Group] = set()
    cache: dict[Group, GroupScore] = {incumbent.group: incumbent}
    all_scores: dict[Group, GroupScore] = {incumbent.group: incumbent}
    stop_reason = "generation_limit"

    class BudgetStop(Exception): pass

    def guard() -> None:
        nonlocal stop_reason
        if requests >= ga_config.max_fitness_requests:
            stop_reason = "fitness_request_budget"; raise BudgetStop
        if watchdog_seconds is not None and clock() - started >= watchdog_seconds:
            stop_reason = "watchdog"; raise BudgetStop

    def evaluate_group(group: Group, *, constructive: bool = False) -> GroupScore:
        nonlocal requests, cache_hits, constructive_requests, constructive_cache_hits
        guard(); requests += 1
        if constructive: constructive_requests += 1
        group = tuple(sorted(group)); repaired_ids.add(group)
        if group in cache:
            cache_hits += 1
            if constructive: constructive_cache_hits += 1
            result = cache[group]
        else:
            result = score_group(state, group); cache[group] = result
        all_scores[group] = result
        return result

    def evaluate(bits: Chromosome) -> GroupScore | None:
        nonlocal repair_removals, feasibility_checks, requests
        guard(); raw_ids.add(bits); raw = _decode(bits, genes)
        feasibility_checks += 1
        if ga_config.repair_enabled:
            group, removed = repair_group(state, raw); repair_removals += removed
        elif not is_feasible(state, raw):
            # Rejected proposals still consume one declared request.
            requests += 1
            return None
        return evaluate_group(group)

    def construct() -> Chromosome:
        nonlocal feasibility_checks, constructive_steps, constructive_finished, construction_seconds
        one = clock(); prefix: Group = (); current = evaluate_group(prefix, constructive=True)
        try:
            while len(prefix) < state.deadline.client_count_limit:
                admissible = []
                marginals = {}
                for client in genes:
                    if client in prefix: continue
                    guard(); feasibility_checks += 1
                    proposal = tuple(sorted((*prefix, client)))
                    if not is_feasible(state, proposal): continue
                    scored = evaluate_group(proposal, constructive=True)
                    marginal = scored.fitness - current.fitness
                    if marginal > TOLERANCE:
                        admissible.append(client); marginals[client] = marginal
                if not admissible: break
                probabilities = construction_probabilities(
                    state=state, prefix=prefix, candidates=tuple(admissible), marginals=marginals,
                    pheromones=pheromones, pheromone_enabled=aco_config.pheromone_enabled,
                    uniform_mixture=aco_config.uniform_mixture)
                ordered = tuple(probabilities)
                chosen = str(ant_rng.choice(ordered, p=[probabilities[c] for c in ordered]))
                prefix = tuple(sorted((*prefix, chosen)))
                current = cache[prefix]; constructive_steps += 1
            evaluate_group(prefix, constructive=True)  # declared final-score request
            constructive_finished += 1
            return _encode(prefix, genes)
        finally:
            construction_seconds += clock() - one

    initial_best = incumbent; generations_completed = 0
    try:
        if len(genes) < 2:
            stop_reason = "pair_pheromone_inapplicable_tiny_space"
            if genes: evaluate(_encode((genes[0],), genes))
        else:
            for bits in population: evaluate(bits)
            initial_best = min(all_scores.values(), key=_rank)
            for generation in range(ga_config.generations):
                scored = [(bits, evaluate(bits)) for bits in population]
                feasible = [(bits, score) for bits, score in scored if score is not None]
                feasible.sort(key=lambda item: _rank(item[1]))
                if not feasible: feasible = [(_encode(incumbent.group, genes), incumbent)]
                next_population = [bits for bits, _ in feasible[:ga_config.elites]]
                def tournament() -> Chromosome:
                    picks = ops_rng.integers(0, len(feasible), size=ga_config.tournament_size)
                    return min((feasible[int(i)] for i in picks), key=lambda item: _rank(item[1]))[0]
                mutation = 1.0 / len(genes)
                ga_children = []
                while len(ga_children) < 11:
                    left, right = tournament(), tournament()
                    if ops_rng.random() < ga_config.crossover_probability:
                        mask = ops_rng.random(len(genes)) < .5
                        child = tuple(right[i] if mask[i] else left[i] for i in range(len(genes)))
                    else: child = left
                    ga_children.append(tuple(1-bit if ops_rng.random() < mutation else bit for bit in child))
                next_population.extend(ga_children)
                next_population.extend(construct() for _ in range(11))
                population = next_population; generations_completed = generation + 1
                if aco_config.pheromone_enabled:
                    one = clock()
                    generation_ranked = tuple(sorted(
                        {score.group: score for _, score in feasible}.values(), key=_rank))
                    pheromones = reinforce_pheromones(pheromones, generation_ranked, state, aco_config)
                    pheromone_seconds += clock() - one; pheromone_updates += 1
    except BudgetStop: pass
    best = min(all_scores.values(), key=_rank)
    if _rank(best) > _rank(incumbent): best = incumbent
    ranked = tuple(sorted(all_scores.values(), key=_rank))
    audit: dict[str, Any] = {
        "search_arm": "ACO_GA" if aco_config.pheromone_enabled else "CONSTRUCTIVE_NO_PHEROMONE",
        "seed": seed, "round": round_id, "fitness_requests": requests,
        "cache_hits": cache_hits, "uncached_evaluations": requests-cache_hits,
        "constructive_fitness_requests": constructive_requests,
        "constructive_cache_hits": constructive_cache_hits,
        "feasibility_checks": feasibility_checks, "constructive_steps": constructive_steps,
        "completed_constructions": constructive_finished, "pheromone_updates": pheromone_updates,
        "pheromone_influenced": bool(aco_config.pheromone_enabled and pheromone_updates),
        "pheromone_seconds": pheromone_seconds, "construction_seconds": construction_seconds,
        "pheromone_bounds_observed": ([min(pheromones.values()), max(pheromones.values())]
                                      if pheromones else None),
        "raw_proposal_identities": len(raw_ids), "unique_repaired_groups": len(repaired_ids),
        "feasible_proposal_requests": requests, "infeasible_proposal_requests": 0,
        "repair_removals": repair_removals, "generations_completed": generations_completed,
        "stop_reason": stop_reason, "runtime_seconds": clock()-started,
        "historical_slots": len(history), "unique_historical_groups": len(set(history)),
        "historical_repeats": len(history)-len(set(history)),
        "historical_shortage": 12-min(12, len(ranked_history)) if memory_enabled else 0,
        "operator_settings": {**ga_config.__dict__, "ga_offspring_per_generation": 11,
                              "constructive_offspring_per_generation": 11,
                              "aco": aco_config.__dict__},
        "incumbent_fitness": incumbent.fitness,
        "initial_best_population_fitness": initial_best.fitness,
        "initial_best_population_gain_over_incumbent": (initial_best.fitness-incumbent.fitness)/max(abs(incumbent.fitness), TOLERANCE),
        "final_fitness": best.fitness, "improvement_over_incumbent": best.fitness-incumbent.fitness,
    }
    return DirectGAResult(best, incumbent, ranked, tuple(score.group for score in ranked), audit)
