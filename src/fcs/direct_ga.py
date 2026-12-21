"""Direct nonlinear GA and persistent Pareto memory for revision Phase 2C."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .gradient_coverage import SimilarityMatrix, coverage, marginal_gain
from .reproducibility import keyed_seed
from .deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group


TOLERANCE = 1e-12
Group = tuple[str, ...]
Chromosome = tuple[int, ...]


@dataclass(frozen=True)
class GroupScore:
    group: Group
    coverage: float
    queue_service: float
    fitness: float
    duration_seconds: float


@dataclass(frozen=True)
class RevisionFitnessState:
    similarity: SimilarityMatrix
    queues: Mapping[str, float]
    acceptance: Mapping[str, float]
    resources: Mapping[str, ResourceReservation]
    deadline: DeadlineConfig
    metadata_seconds: float
    coverage_weight: float = 1.0

    def __post_init__(self) -> None:
        clients = self.similarity.client_ids
        if clients != tuple(sorted(clients)):
            raise ValueError("fitness client IDs must use canonical sorted order")
        if set(self.queues) != set(clients) or set(self.acceptance) != set(clients):
            raise ValueError("queue and acceptance maps must exactly cover candidates")
        if not set(clients) <= set(self.resources):
            raise ValueError("resource map does not cover candidates")
        values = [self.coverage_weight, self.metadata_seconds, *self.queues.values(), *self.acceptance.values()]
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("fitness inputs must be finite")
        if self.coverage_weight < 0 or self.metadata_seconds < 0 or any(float(q) < 0 for q in self.queues.values()):
            raise ValueError("fitness weights, metadata time, and queues must be nonnegative")
        if any(not 0 <= float(p) <= 1 for p in self.acceptance.values()):
            raise ValueError("acceptance estimates must be probabilities")
        self.deadline.validate()
        for client in clients:
            self.resources[client].validate()
            if not self.resources[client].candidate:
                raise ValueError("fitness resources must mark every current client as a candidate")

    @property
    def client_ids(self) -> Group:
        return self.similarity.client_ids


def canonical_group(group: Iterable[str], state: RevisionFitnessState) -> Group:
    members = tuple(sorted(group))
    if len(members) != len(set(members)) or not set(members) <= set(state.client_ids):
        raise ValueError("group must contain unique current candidate IDs")
    return members


def score_group(state: RevisionFitnessState, group: Iterable[str]) -> GroupScore:
    members = canonical_group(group, state)
    fit = evaluate_deadline_group(
        members, state.resources, state.deadline, metadata_seconds=state.metadata_seconds
    )
    cov = coverage(state.similarity, members)
    queue = sum(float(state.queues[client]) * float(state.acceptance[client]) for client in members)
    value = state.coverage_weight * cov + queue
    if not all(math.isfinite(value_) for value_ in (cov, queue, value, fit.service_seconds)):
        raise ValueError("group score is nonfinite")
    return GroupScore(members, cov, queue, value, fit.service_seconds)


def fitness_marginal(state: RevisionFitnessState, group: Iterable[str], client: str) -> float:
    members = canonical_group(group, state)
    if client in members or client not in state.client_ids:
        raise ValueError("marginal client must be a new current candidate")
    value = (
        state.coverage_weight * marginal_gain(state.similarity, members, client)
        + float(state.queues[client]) * float(state.acceptance[client])
    )
    if not math.isfinite(value):
        raise ValueError("marginal gain is nonfinite")
    return value


def is_feasible(state: RevisionFitnessState, group: Iterable[str]) -> bool:
    members = canonical_group(group, state)
    return evaluate_deadline_group(
        members, state.resources, state.deadline, metadata_seconds=state.metadata_seconds
    ).feasible


def greedy_incumbent(state: RevisionFitnessState) -> GroupScore:
    group: Group = ()
    while len(group) < state.deadline.client_count_limit:
        choices: list[tuple[float, float, str]] = []
        for client in state.client_ids:
            if client in group or not is_feasible(state, (*group, client)):
                continue
            gain = fitness_marginal(state, group, client)
            if gain > TOLERANCE:
                duration = score_group(state, (*group, client)).duration_seconds
                choices.append((-gain, duration, client))
        if not choices:
            break
        chosen = min(choices)[2]
        group = tuple(sorted((*group, chosen)))
    return score_group(state, group)


def repair_group(state: RevisionFitnessState, group: Iterable[str]) -> tuple[Group, int]:
    members = list(canonical_group(group, state))
    priorities: dict[str, tuple[float, float, float, float, str]] = {}
    divisor_k = state.deadline.client_count_limit
    for client in state.client_ids:
        singleton = score_group(state, (client,))
        resource = state.resources[client]
        density = singleton.fitness / (
            resource.upload_seconds + resource.compute_seconds / divisor_k + 1e-12
        )
        priorities[client] = (
            density, singleton.fitness, -resource.upload_seconds,
            -resource.compute_seconds, client,
        )
    order = sorted(members, key=lambda client: priorities[client])
    removals = 0
    while not is_feasible(state, members):
        if not members:
            raise RuntimeError("empty group unexpectedly infeasible")
        remove = next(client for client in order if client in members)
        members.remove(remove)
        removals += 1
    return tuple(sorted(members)), removals


@dataclass(frozen=True)
class RevisionGAConfig:
    population_size: int = 24
    generations: int = 20
    tournament_size: int = 3
    crossover_probability: float = 0.9
    elites: int = 2
    max_fitness_requests: int = 1500
    repair_enabled: bool = True

    def validate(self) -> None:
        counts = (self.population_size, self.generations, self.tournament_size, self.elites, self.max_fitness_requests)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
            raise ValueError("GA count settings must be integers")
        if self.population_size < 1 or self.generations < 0 or self.tournament_size < 1:
            raise ValueError("invalid GA population, generation, or tournament setting")
        if not 0 <= self.elites <= self.population_size or self.max_fitness_requests < 1:
            raise ValueError("invalid GA elite or request setting")
        if not math.isfinite(self.crossover_probability) or not 0 <= self.crossover_probability <= 1:
            raise ValueError("crossover probability must be in [0,1]")


@dataclass(frozen=True)
class ArchiveEntry:
    group: Group
    origin_round: int
    last_valid_round: int
    coverage: float
    queue_service: float
    fitness: float
    duration_seconds: float
    resource_identity: tuple[tuple[str, float, float], ...]


def _dominates(left: ArchiveEntry, right: ArchiveEntry) -> bool:
    weak = (
        left.coverage >= right.coverage - TOLERANCE
        and left.queue_service >= right.queue_service - TOLERANCE
        and left.duration_seconds <= right.duration_seconds + TOLERANCE
    )
    strict = (
        left.coverage > right.coverage + TOLERANCE
        or left.queue_service > right.queue_service + TOLERANCE
        or left.duration_seconds < right.duration_seconds - TOLERANCE
    )
    return weak and strict


def _entry(state: RevisionFitnessState, group: Group, origin: int, round_id: int) -> ArchiveEntry:
    scored = score_group(state, group)
    identity = tuple(
        (client, state.resources[client].compute_seconds, state.resources[client].upload_seconds)
        for client in group
    )
    return ArchiveEntry(group, origin, round_id, scored.coverage, scored.queue_service,
                        scored.fitness, scored.duration_seconds, identity)


def retain_pareto(entries: Sequence[ArchiveEntry], cap: int = 128) -> tuple[ArchiveEntry, ...]:
    if cap < 1:
        raise ValueError("archive cap must be positive")
    unique: dict[Group, ArchiveEntry] = {}
    for entry in entries:
        prior = unique.get(entry.group)
        if prior is None or entry.origin_round < prior.origin_round:
            unique[entry.group] = entry
    front = [entry for entry in unique.values() if not any(
        other.group != entry.group and _dominates(other, entry) for other in unique.values()
    )]
    if len(front) <= cap:
        return tuple(sorted(front, key=lambda e: (-e.fitness, e.duration_seconds, e.group)))
    distances = {entry.group: 0.0 for entry in front}
    objectives = (
        (lambda e: e.coverage), (lambda e: e.queue_service),
        (lambda e: -e.duration_seconds),
    )
    for objective in objectives:
        ordered = sorted(front, key=lambda e: (objective(e), e.group))
        low, high = objective(ordered[0]), objective(ordered[-1])
        if high - low <= TOLERANCE:
            continue
        distances[ordered[0].group] = math.inf
        distances[ordered[-1].group] = math.inf
        for index in range(1, len(ordered) - 1):
            if not math.isinf(distances[ordered[index].group]):
                distances[ordered[index].group] += (
                    objective(ordered[index + 1]) - objective(ordered[index - 1])
                ) / (high - low)
    ranked = sorted(front, key=lambda e: (-distances[e.group], -e.fitness, e.duration_seconds, e.group))
    return tuple(ranked[:cap])


@dataclass
class PersistentParetoArchive:
    cap: int = 128
    entries: tuple[ArchiveEntry, ...] = ()

    def revalidate(
        self, state: RevisionFitnessState, *, round_id: int, repair_enabled: bool
    ) -> tuple[ArchiveEntry, ...]:
        current: dict[Group, ArchiveEntry] = {}
        candidates = set(state.client_ids)
        for old in self.entries:
            group = tuple(client for client in old.group if client in candidates)
            if repair_enabled:
                group, _ = repair_group(state, group)
            elif not is_feasible(state, group):
                continue
            candidate = _entry(state, group, old.origin_round, round_id)
            previous = current.get(group)
            if previous is None or candidate.origin_round < previous.origin_round:
                current[group] = candidate
        return retain_pareto(tuple(current.values()), self.cap)

    def update(
        self, state: RevisionFitnessState, groups: Iterable[Group], *, round_id: int,
        revalidated: Sequence[ArchiveEntry] = (),
    ) -> None:
        origins = {entry.group: entry.origin_round for entry in revalidated}
        combined = list(revalidated)
        for group in set(groups):
            if not is_feasible(state, group):
                continue
            combined.append(_entry(state, group, origins.get(group, round_id), round_id))
        self.entries = retain_pareto(combined, self.cap)


@dataclass(frozen=True)
class DirectGAResult:
    selected: GroupScore
    incumbent: GroupScore
    evaluated_best_first: tuple[GroupScore, ...]
    feasible_groups: tuple[Group, ...]
    audit: Mapping[str, Any]


def _encode(group: Group, genes: Group) -> Chromosome:
    members = set(group)
    return tuple(int(client in members) for client in genes)


def _decode(bits: Chromosome, genes: Group) -> Group:
    if len(bits) != len(genes) or any(bit not in (0, 1) for bit in bits):
        raise ValueError("invalid chromosome")
    return tuple(client for bit, client in zip(bits, genes) if bit)


def _rank(score: GroupScore) -> tuple[float, float, Group]:
    return (-score.fitness, score.duration_seconds, score.group)


def run_direct_ga(
    state: RevisionFitnessState,
    config: RevisionGAConfig,
    *,
    seed: int,
    round_id: int,
    archive: PersistentParetoArchive | None = None,
    memory_enabled: bool = False,
    watchdog_seconds: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> DirectGAResult:
    config.validate()
    if watchdog_seconds is not None and (not math.isfinite(watchdog_seconds) or watchdog_seconds < 0):
        raise ValueError("watchdog must be finite and nonnegative")
    started = clock()
    genes = state.client_ids
    component_started = clock()
    incumbent = greedy_incumbent(state)
    greedy_seconds = clock() - component_started
    component_started = clock()
    historical = archive.revalidate(
        state, round_id=round_id, repair_enabled=config.repair_enabled
    ) if memory_enabled and archive is not None else ()
    archive_revalidation_seconds = clock() - component_started
    component_started = clock()
    historical_ranked = sorted(historical, key=lambda e: (-e.fitness, e.duration_seconds, e.group))
    historical_slots: list[Group] = []
    if historical_ranked:
        for index in range(config.population_size // 2):
            historical_slots.append(historical_ranked[index % len(historical_ranked)].group)
    fresh_target = config.population_size - len(historical_slots)
    init_rng = np.random.default_rng(keyed_seed("revision-phase2c-ga-init", seed, round_id))
    ops_rng = np.random.default_rng(keyed_seed("revision-phase2c-ga-operators", seed, round_id))
    fresh: list[Group] = [incumbent.group]
    while len(fresh) < fresh_target:
        fresh.append(tuple(client for client in genes if init_rng.integers(0, 2)))
    population = [_encode(group, genes) for group in (*historical_slots, *fresh)]
    population_initialization_seconds = clock() - component_started
    requests = cache_hits = repair_removals = feasible_requests = infeasible_requests = 0
    raw_identities: set[Chromosome] = set()
    repaired_identities: set[Group] = set()
    score_cache: dict[Group, GroupScore] = {incumbent.group: incumbent}
    all_scores: dict[Group, GroupScore] = {incumbent.group: incumbent}
    stop_reason = "generation_limit"

    class BudgetStop(Exception):
        pass

    def evaluate(bits: Chromosome) -> GroupScore | None:
        nonlocal requests, cache_hits, repair_removals, feasible_requests, infeasible_requests, stop_reason
        if requests >= config.max_fitness_requests:
            stop_reason = "fitness_request_budget"
            raise BudgetStop
        if watchdog_seconds is not None and clock() - started >= watchdog_seconds:
            stop_reason = "watchdog"
            raise BudgetStop
        requests += 1
        raw_identities.add(bits)
        raw = _decode(bits, genes)
        if config.repair_enabled:
            group, removed = repair_group(state, raw)
            repair_removals += removed
        else:
            if not is_feasible(state, raw):
                infeasible_requests += 1
                return None
            group = raw
        feasible_requests += 1
        repaired_identities.add(group)
        if group in score_cache:
            cache_hits += 1
            score = score_cache[group]
        else:
            score = score_group(state, group)
            score_cache[group] = score
        all_scores[group] = score
        return score

    generations_completed = 0
    initial_best = incumbent
    evolution_started = clock()
    try:
        if not genes:
            stop_reason = "empty_candidate_bypass"
        elif len(genes) == 1:
            evaluate(_encode((genes[0],), genes))
            stop_reason = "one_candidate_bypass"
        else:
            for bits in population:
                evaluate(bits)
            initial_best = min(all_scores.values(), key=_rank)
            for generation in range(config.generations):
                scored_population = [(bits, evaluate(bits)) for bits in population]
                feasible_population = [(bits, score) for bits, score in scored_population if score is not None]
                if not feasible_population:
                    feasible_population = [(_encode(incumbent.group, genes), incumbent)]
                feasible_population.sort(key=lambda pair: _rank(pair[1]))
                next_population = [bits for bits, _ in feasible_population[:config.elites]]

                def tournament() -> Chromosome:
                    picks = ops_rng.integers(0, len(feasible_population), size=config.tournament_size)
                    return min((feasible_population[int(index)] for index in picks), key=lambda pair: _rank(pair[1]))[0]

                mutation_probability = 1.0 / len(genes)
                while len(next_population) < config.population_size:
                    left, right = tournament(), tournament()
                    if ops_rng.random() < config.crossover_probability:
                        mask = ops_rng.random(len(genes)) < 0.5
                        children = (
                            tuple(right[i] if mask[i] else left[i] for i in range(len(genes))),
                            tuple(left[i] if mask[i] else right[i] for i in range(len(genes))),
                        )
                    else:
                        children = (left, right)
                    for child in children:
                        mutated = tuple(1 - bit if ops_rng.random() < mutation_probability else bit for bit in child)
                        next_population.append(mutated)
                        if len(next_population) == config.population_size:
                            break
                population = next_population
                generations_completed = generation + 1
    except BudgetStop:
        pass
    evolution_seconds = clock() - evolution_started
    best = min(all_scores.values(), key=_rank)
    if _rank(best) > _rank(incumbent):
        best = incumbent
    ranked = tuple(sorted(all_scores.values(), key=_rank))
    audit = {
        "seed": seed,
        "round": round_id,
        "fitness_requests": requests,
        "raw_proposal_identities": len(raw_identities),
        "unique_raw_proposals": ["".join(str(bit) for bit in bits) for bits in sorted(raw_identities)],
        "cache_hits": cache_hits,
        "unique_repaired_groups": len(repaired_identities),
        "repaired_group_ids": [list(group) for group in sorted(repaired_identities)],
        "feasible_proposal_requests": feasible_requests,
        "infeasible_proposal_requests": infeasible_requests,
        "repair_removals": repair_removals,
        "generations_completed": generations_completed,
        "stop_reason": stop_reason,
        "runtime_seconds": clock() - started,
        "component_seconds": {
            "greedy_incumbent": greedy_seconds,
            "archive_revalidation_and_rescoring": archive_revalidation_seconds,
            "population_initialization": population_initialization_seconds,
            "evolution_repair_and_scoring": evolution_seconds,
        },
        "historical_slots": len(historical_slots),
        "unique_historical_groups": len({*historical_slots}),
        "historical_repeats": len(historical_slots) - len({*historical_slots}),
        "historical_shortage": (
            config.population_size // 2 - min(config.population_size // 2, len(historical_ranked))
            if memory_enabled else 0
        ),
        "operator_settings": {
            **config.__dict__,
            "mutation_probability": 0.0 if not genes else 1.0 / len(genes),
        },
        "incumbent_fitness": incumbent.fitness,
        "initial_best_population_fitness": initial_best.fitness,
        "initial_best_population_gain_over_incumbent": (
            initial_best.fitness - incumbent.fitness
        ) / max(abs(incumbent.fitness), TOLERANCE),
        "final_fitness": best.fitness,
        "improvement_over_incumbent": best.fitness - incumbent.fitness,
    }
    return DirectGAResult(best, incumbent, ranked, tuple(score.group for score in ranked), audit)


def exact_best_group(state: RevisionFitnessState, *, safe_limit: int = 18) -> GroupScore:
    if len(state.client_ids) > safe_limit:
        raise ValueError("exact enumeration exceeds safe limit")
    best = score_group(state, ())
    for mask in range(1, 1 << len(state.client_ids)):
        group = tuple(client for index, client in enumerate(state.client_ids) if mask & (1 << index))
        if is_feasible(state, group):
            candidate = score_group(state, group)
            if _rank(candidate) < _rank(best):
                best = candidate
    return best
