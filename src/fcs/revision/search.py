"""Array implementation of the coverage-plus-queue group search.

Same objective, constraints, greedy start, repair rule, archive and genetic
operators as ``fcs.direct_ga``, with per-round quantities precomputed so that it
is usable at 100-500 clients. With ``score_last_generation=False`` it returns the
same group as ``run_direct_ga`` (checked in ``tests/test_revision_search.py``).

One defect of the published search is corrected by default: its final generation
of children was created but never scored, while the initial population was scored
twice.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..deadlines import DeadlineConfig
from ..reproducibility import keyed_seed
from .mutation import GuidedSwap, validate_mutation

TOLERANCE = 1e-12
CROSSOVER_MODES = ("uniform", "feasible")
OPERATOR_TOTALS = (
    "crossover_operations", "crossover_offspring", "infeasible_after_crossover", "mutated_offspring",
    "infeasible_after_mutation", "repair_calls", "crossover_seconds", "repair_seconds",
    "mutation_attempts", "swap_proposals", "successful_swaps", "rejected_swaps", "mutation_seconds",
    "repair_required_requests",
)
Group = tuple[int, ...]


@dataclass(frozen=True)
class Scored:
    group: Group
    coverage: float
    queue: float
    fitness: float
    duration: float

    @property
    def rank(self) -> tuple[float, float, Group]:
        return (-self.fitness, self.duration, self.group)


class GroupProblem:
    """One round's candidates. Indices follow sorted client IDs."""

    def __init__(self, client_ids: Sequence[str], similarity: np.ndarray, queues: Sequence[float],
                 acceptance: Sequence[float], compute: Sequence[float], upload: Sequence[float],
                 deadline: DeadlineConfig, metadata_seconds: float, coverage_weight: float = 1.0) -> None:
        if tuple(client_ids) != tuple(sorted(client_ids)):
            raise ValueError("candidates must be in sorted order")
        self.ids = tuple(client_ids)
        self.n = len(self.ids)
        self.similarity = np.asarray(similarity, dtype=np.float64).reshape(self.n, self.n)
        self._by_candidate = np.ascontiguousarray(self.similarity.T)
        self.queue_service = [float(q) * float(p) for q, p in zip(queues, acceptance, strict=True)]
        self.compute = [float(value) for value in compute]
        self.upload = [float(value) for value in upload]
        values = [*self.queue_service, *self.compute, *self.upload, metadata_seconds, coverage_weight]
        if not all(math.isfinite(v) and v >= 0 for v in values) or not np.all(np.isfinite(self.similarity)):
            raise ValueError("search inputs must be finite and nonnegative")
        self.limit = deadline.client_count_limit
        self.window = deadline.upload_window_seconds
        self.fixed = float(metadata_seconds) + deadline.scheduler_reserve_seconds
        self.deadline = deadline.service_deadline_seconds
        self.weight = float(coverage_weight)
        self._scores: dict[Group, Scored] = {}
        self._priority: list[tuple] | None = None
        self.repair_count = 0
        self.repair_removals = 0
        self.track_repair = False
        self.repair_calls = 0
        self.repair_seconds = 0.0

    @property
    def objective_evaluations(self) -> int:
        """Number of group objective cache misses across the round."""
        return len(self._scores)

    def feasible(self, group: Iterable[int]) -> bool:
        members = list(group)
        if len(members) > self.limit:
            return False
        upload = sum(self.upload[i] for i in members)
        if upload > self.window + TOLERANCE:
            return False
        completion = self.completion_seconds(upload, max((self.compute[i] for i in members), default=0.0))
        return completion <= self.deadline + TOLERANCE

    def completion_seconds(self, upload: float, max_compute: float) -> float:
        return self.fixed + (max_compute + upload)

    def score(self, group: Group) -> Scored:
        found = self._scores.get(group)
        if found is None:
            coverage = (float(np.max(self.similarity[:, list(group)], axis=1).mean())
                        if group and self.n else 0.0)
            queue = sum(self.queue_service[i] for i in group)
            duration = (max((self.compute[i] for i in group), default=0.0)
                        + sum(self.upload[i] for i in group))
            found = Scored(group, coverage, queue, self.weight * coverage + queue, duration)
            self._scores[group] = found
        return found

    @property
    def priority(self) -> list[tuple]:
        """Repair removes the lowest fitness-per-second client first."""
        if self._priority is None:
            self._priority = []
            for i in range(self.n):
                single = self.score((i,)).fitness
                density = single / (self.upload[i] + self.compute[i] / self.limit + 1e-12)
                self._priority.append((density, single, -self.upload[i], -self.compute[i], self.ids[i]))
        return self._priority

    def repair(self, group: Group) -> tuple[Group, int]:
        if self.track_repair:
            started = time.perf_counter()
        members = list(group)
        order = sorted(members, key=self.priority.__getitem__)
        removed = 0
        while not self.feasible(members):
            members.remove(order[removed])
            removed += 1
        self.repair_count += int(removed > 0)
        self.repair_removals += removed
        if self.track_repair:
            self.repair_calls += 1
            self.repair_seconds += time.perf_counter() - started
        return tuple(members), removed

    def greedy(self, per_second: bool = False) -> Scored:
        """Largest gain first; ``per_second`` divides each gain by the client's upload time."""
        group: Group = ()
        covered = np.zeros(self.n)
        while len(group) < self.limit:
            base = float(covered.mean()) if self.n else 0.0
            gains = np.maximum(covered, self._by_candidate).mean(axis=1) if self.n else np.zeros(0)
            best = None
            for i in range(self.n):
                if i in group:
                    continue
                gain = self.weight * (float(gains[i]) - base) + self.queue_service[i]
                if gain <= TOLERANCE:
                    continue
                if per_second:
                    gain /= self.upload[i] + 1e-12
                if best is not None and -gain > best[0]:
                    continue
                candidate = tuple(sorted((*group, i)))
                if not self.feasible(candidate):
                    continue
                key = (-gain, self.score(candidate).duration, i)
                if best is None or key < best:
                    best = key
            if best is None:
                break
            group = tuple(sorted((*group, best[2])))
            covered = np.maximum(covered, self._by_candidate[best[2]])
        return self.score(group)

    def exact(self, safe_limit: int = 18) -> Scored:
        if self.n > safe_limit:
            raise ValueError("exact enumeration exceeds safe limit")
        best = self.score(())
        for mask in range(1, 1 << self.n):
            group = tuple(i for i in range(self.n) if mask >> i & 1)
            if self.feasible(group):
                best = min(best, self.score(group), key=lambda s: s.rank)
        return best


@dataclass(frozen=True)
class SearchConfig:
    population_size: int = 24
    generations: int = 20
    tournament_size: int = 3
    crossover_probability: float = 0.9
    elites: int = 2
    max_fitness_requests: int = 1500
    repair_enabled: bool = True
    memory_enabled: bool = True
    score_last_generation: bool = True
    crossover_mode: str = "uniform"
    track_operator_metrics: bool = False
    mutation_mode: str = "bitflip"
    mutation_exploration: float = 0.10
    track_generation_metrics: bool = False

    def __post_init__(self) -> None:
        validate_generations(self.generations)
        if self.crossover_mode not in CROSSOVER_MODES:
            raise ValueError(f"crossover_mode must be one of {CROSSOVER_MODES}")
        validate_mutation(self.mutation_mode, self.mutation_exploration)


def validate_generations(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("GA generations must be a positive integer")


def feasible_crossover(problem: GroupProblem, left: Group, right: Group,
                       rng: np.random.Generator) -> tuple[Group, Group]:
    """Build two cohorts from the same feasible parents in opposite random orders."""
    a, b = set(left), set(right)
    if any(i < 0 or i >= problem.n for i in a | b):
        raise ValueError("crossover parent contains an unknown candidate")
    shared = tuple(sorted(a & b))
    if not problem.feasible(shared):
        raise ValueError("crossover parent intersection is infeasible")
    # Uniform crossover draws one value per gene. Keep that draw cadence for the
    # shared operator RNG, including crossover between identical parents.
    priorities = rng.random(problem.n)
    difference = sorted(a ^ b, key=lambda i: (priorities[i], i))
    if not difference:
        return shared, shared

    shared_upload = sum(problem.upload[i] for i in shared)
    shared_compute = max((problem.compute[i] for i in shared), default=0.0)
    window, deadline = problem.window + TOLERANCE, problem.deadline + TOLERANCE
    window_guard = (problem.limit + 2) * math.ulp(window)
    deadline_guard = (problem.limit + 2) * math.ulp(deadline)

    def build(order: Iterable[int]) -> Group:
        members = list(shared)
        upload, compute = shared_upload, shared_compute
        for i in order:
            if len(members) == problem.limit:
                break
            next_upload = upload + problem.upload[i]
            next_compute = max(compute, problem.compute[i])
            completion = problem.completion_seconds(next_upload, next_compute)
            if abs(next_upload - window) <= window_guard or abs(completion - deadline) <= deadline_guard:
                # Sum in canonical order when roundoff could affect admission at the boundary.
                fits = problem.feasible(tuple(sorted((*members, i))))
            else:
                fits = next_upload <= window and completion <= deadline
            if fits:
                members.append(i)
                upload, compute = next_upload, next_compute
        group = tuple(sorted(members))
        return group if problem.feasible(group) else problem.repair(group)[0]

    return build(difference), build(reversed(difference))


class GroupArchive:
    """Pareto memory of earlier groups (coverage, queue service, duration)."""

    def __init__(self, cap: int = 128) -> None:
        self.cap = cap
        self.entries: tuple[tuple[tuple[str, ...], int], ...] = ()  # (client IDs, origin round)

    def _retain(self, problem: GroupProblem, origins: Mapping[Group, int]) -> list[Group]:
        groups = list(origins)
        if not groups:
            return []
        scored = [problem.score(group) for group in groups]
        objective = np.array([[s.coverage, s.queue, -s.duration] for s in scored])
        weak = np.all(objective[:, None, :] >= objective[None, :, :] - TOLERANCE, axis=2)
        strict = np.any(objective[:, None, :] > objective[None, :, :] + TOLERANCE, axis=2)
        front = np.flatnonzero(~np.any(weak & strict, axis=0)).tolist()
        if len(front) <= self.cap:
            return [groups[i] for i in sorted(front, key=lambda i: scored[i].rank)]
        distance = {i: 0.0 for i in front}
        for axis in range(3):
            ordered = sorted(front, key=lambda i: (objective[i, axis], groups[i]))
            low, high = objective[ordered[0], axis], objective[ordered[-1], axis]
            if high - low <= TOLERANCE:
                continue
            distance[ordered[0]] = distance[ordered[-1]] = math.inf
            for position in range(1, len(ordered) - 1):
                if not math.isinf(distance[ordered[position]]):
                    distance[ordered[position]] += float(
                        objective[ordered[position + 1], axis] - objective[ordered[position - 1], axis]
                    ) / float(high - low)
        ranked = sorted(front, key=lambda i: (-distance[i], *scored[i].rank))
        return [groups[i] for i in ranked[:self.cap]]

    def revalidate(self, problem: GroupProblem, *, repair: bool) -> dict[Group, int]:
        position = {client: i for i, client in enumerate(problem.ids)}
        current: dict[Group, int] = {}
        for members, origin in self.entries:
            group = tuple(position[client] for client in members if client in position)
            if repair:
                group, _ = problem.repair(group)
            elif not problem.feasible(group):
                continue
            if group not in current or origin < current[group]:
                current[group] = origin
        return {group: current[group] for group in self._retain(problem, current)}

    def update(self, problem: GroupProblem, historical: Mapping[Group, int],
               evaluated: Iterable[Group], round_id: int) -> None:
        origins = dict(historical)
        for group in evaluated:
            origins.setdefault(group, round_id)
        self.entries = tuple(
            (tuple(problem.ids[i] for i in group), origins[group])
            for group in self._retain(problem, origins)
        )


@dataclass(frozen=True)
class SearchResult:
    selected: Scored
    incumbent: Scored
    audit: dict = field(default_factory=dict)


def genetic_search(problem: GroupProblem, config: SearchConfig, *, seed: int, round_id: int,
                   archive: GroupArchive | None = None, scheduler_started: float | None = None) -> SearchResult:
    trace = [] if config.track_generation_metrics else None
    if trace is not None and scheduler_started is None:
        scheduler_started = time.perf_counter()
    previous_repairs = problem.repair_count
    previous_evaluations = problem.objective_evaluations
    guided = config.mutation_mode == "guided-swap"
    measure = config.track_operator_metrics or config.crossover_mode == "feasible" or guided
    problem.track_repair = measure
    repair_calls_before, repair_seconds_before = problem.repair_calls, problem.repair_seconds
    incumbent = problem.greedy()
    n, size = problem.n, config.population_size
    historical = (archive.revalidate(problem, repair=config.repair_enabled)
                  if archive is not None and config.memory_enabled else {})
    remembered = sorted((problem.score(group) for group in historical), key=lambda s: s.rank)
    slots = [remembered[i % len(remembered)].group for i in range(size // 2)] if remembered else []
    init = np.random.default_rng(keyed_seed("revision-phase2c-ga-init", seed, round_id))
    rng = np.random.default_rng(keyed_seed("revision-phase2c-ga-operators", seed, round_id))
    swap_rng = np.random.default_rng(keyed_seed("revision-guided-swap", seed, round_id)) if guided else None
    guide = None
    fresh: list[Group] = [incumbent.group]
    while len(fresh) < size - len(slots):
        fresh.append(tuple(i for i in range(n) if init.integers(0, 2)))

    def encode(group: Group) -> np.ndarray:
        bits = np.zeros(n, dtype=bool)
        bits[list(group)] = True
        return bits

    evaluated: dict[Group, Scored] = {incumbent.group: incumbent}
    decoded: dict[bytes, tuple[Scored | None, bool]] = {}
    counts = {"requests": 0, "raw_feasible": 0, "usable": 0}
    operators = dict.fromkeys(OPERATOR_TOTALS, 0) if measure else {}
    diversity = []
    inspected: dict[bytes, tuple[Group, bool]] = {}

    def inspect(bits: np.ndarray, key: bytes) -> tuple[Group, bool]:
        found = inspected.get(key) if measure else None
        if found is None:
            raw = tuple(np.flatnonzero(bits).tolist())
            found = (raw, problem.feasible(raw))
            if measure:
                inspected[key] = found
        return found

    def raw_feasible(bits: np.ndarray) -> bool:
        key = bits.tobytes()
        found = decoded.get(key)
        return found[1] if found is not None else inspect(bits, key)[1]

    def evaluate(bits: np.ndarray) -> Scored | None:
        if counts["requests"] >= config.max_fitness_requests:
            raise StopIteration
        counts["requests"] += 1
        key = bits.tobytes()
        if key not in decoded:
            raw, feasible = inspect(bits, key)
            if feasible:
                score = problem.score(raw)
            elif config.repair_enabled:
                score = problem.score(problem.repair(raw)[0])
            else:
                score = None
            decoded[key] = (score, feasible)
            if score is not None:
                evaluated[score.group] = score
        score, feasible = decoded[key]
        counts["raw_feasible"] += feasible
        counts["usable"] += score is not None
        return score

    def record_generation(generation: int, population: list[np.ndarray],
                          pool: list[tuple[np.ndarray, Scored]]) -> None:
        nonlocal previous_repairs, previous_evaluations
        repairs, evaluations = problem.repair_count, problem.objective_evaluations
        best = max((score.fitness for _, score in pool), default=None)
        previous_best = trace[-1]["best_objective"] if trace else None
        used = len(pool)
        trace.append({
            "generation": generation,
            "best_objective": best,
            "mean_objective": sum(score.fitness for _, score in pool) / used if used else None,
            "objective_improvement": best - previous_best if best is not None and previous_best is not None else None,
            "best_gain_over_greedy": best - incumbent.fitness if best is not None else None,
            "population_diversity": len({bits.tobytes() for bits in population}) / len(population),
            "repair_count": repairs - previous_repairs,
            "objective_evaluations": evaluations - previous_evaluations,
            "cumulative_scheduler_runtime_ms": 1000 * (time.perf_counter() - scheduler_started),
        })
        previous_repairs, previous_evaluations = repairs, evaluations

    generations = 0
    if n == 1:
        evaluate(encode((0,)))
    elif n > 1:
        population = [encode(group) for group in (*slots, *fresh)]
        try:
            if not config.score_last_generation:
                for bits in population:
                    evaluate(bits)
            for _ in range(config.generations):
                pool = [(bits, score) for bits in population if (score := evaluate(bits)) is not None]
                if trace is not None:
                    record_generation(generations, population, pool)
                pool = pool or [(encode(incumbent.group), incumbent)]
                pool.sort(key=lambda pair: pair[1].rank)
                following = [bits for bits, _ in pool[:config.elites]]
                while len(following) < size:
                    (left, left_score), (right, right_score) = (
                        pool[min(rng.integers(0, len(pool), size=config.tournament_size).tolist(),
                                 key=lambda index: pool[index][1].rank)]
                        for _ in range(2)
                    )
                    crossed = rng.random() < config.crossover_probability
                    if crossed:
                        groups = None
                        if measure:
                            crossover_started = time.perf_counter()
                        if config.crossover_mode == "uniform":
                            mask = rng.random(n) < 0.5
                            children = (np.where(mask, right, left), np.where(mask, left, right))
                        else:
                            groups = feasible_crossover(problem, left_score.group, right_score.group, rng)
                            children = tuple(encode(group) for group in groups)
                        if measure:
                            operators["crossover_seconds"] += time.perf_counter() - crossover_started
                            operators["crossover_operations"] += 1
                        if groups is not None:
                            # The constructor already checked each completed child with the exact predicate.
                            for bits, group in zip(children, groups, strict=True):
                                inspected[bits.tobytes()] = (group, True)
                    else:
                        children = (left, right)
                    for child in children:
                        if measure and crossed:
                            operators["crossover_offspring"] += 1
                            operators["infeasible_after_crossover"] += not raw_feasible(child)
                        if measure:
                            mutation_started = time.perf_counter()
                        flips = rng.random(n) < 1.0 / n
                        attempted = bool(flips.any()) if measure else False
                        if swap_rng is None:
                            mutated = child ^ flips
                        else:
                            # Use the original random mask as the chromosome-level gate.
                            # Its chance of at least one flip is 1 - (1 - 1/n)**n.
                            mutated = child
                            if attempted:
                                if guide is None:
                                    guide = GuidedSwap(problem)
                                group, feasible = inspect(child, child.tobytes())
                                result = guide.mutate(group, feasible, swap_rng, config.mutation_exploration)
                                swapped = result.group != group
                                operators["swap_proposals"] += result.proposals
                                operators["successful_swaps"] += swapped
                                operators["rejected_swaps"] += result.proposals - swapped
                                if swapped:
                                    mutated = encode(result.group)
                                    inspected[mutated.tobytes()] = (result.group, True)
                        if measure:
                            operators["mutation_seconds"] += time.perf_counter() - mutation_started
                            operators["mutation_attempts"] += attempted
                            operators["mutated_offspring"] += 1
                            operators["infeasible_after_mutation"] += not raw_feasible(mutated)
                        following.append(mutated)
                        if len(following) == size:
                            break
                population = following
                generations += 1
                if measure:
                    diversity.append(len({bits.tobytes() for bits in population}) / len(population))
            if config.score_last_generation:
                if trace is not None:
                    pool = [(bits, score) for bits in population if (score := evaluate(bits)) is not None]
                    record_generation(generations, population, pool)
                else:
                    for bits in population:
                        evaluate(bits)
        except StopIteration:
            pass
    best = min(evaluated.values(), key=lambda s: s.rank)
    if archive is not None and config.memory_enabled:
        archive.update(problem, historical, evaluated, round_id)
    telemetry = {}
    if measure:
        operators["repair_required_requests"] = (counts["requests"] - counts["raw_feasible"]
                                                if config.repair_enabled else 0)
        telemetry = {**operators, "repair_calls": problem.repair_calls - repair_calls_before,
                     "repair_seconds": problem.repair_seconds - repair_seconds_before,
                     "population_unique_fraction_mean": sum(diversity) / len(diversity) if diversity else None,
                     "population_unique_fraction_final": diversity[-1] if diversity else None}
    problem.track_repair = False
    return SearchResult(best, incumbent, {
        **telemetry,
        **({"generation_trace": trace} if trace is not None else {}),
        "fitness_requests": counts["requests"],
        "raw_feasible_requests": counts["raw_feasible"],
        "usable_requests": counts["usable"],
        "distinct_groups": len(evaluated),
        "generations": generations,
        "incumbent_fitness": incumbent.fitness,
        "final_fitness": best.fitness,
        "gain_over_greedy": best.fitness - incumbent.fitness,
        "remembered_groups": len(remembered),
    })
