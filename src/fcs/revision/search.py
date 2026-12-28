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
from dataclasses import dataclass, field
from numbers import Real
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..deadlines import DeadlineConfig
from ..reproducibility import keyed_seed
from .loss_utility import validate_loss_weight

TOLERANCE = 1e-12
Group = tuple[int, ...]


def validate_objective_weights(coverage_weight: float, queue_weight: float) -> None:
    weights = (coverage_weight, queue_weight)
    if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("objective weights must be finite non-negative numbers")
    if coverage_weight == queue_weight == 0:
        raise ValueError("objective weights must not both be zero")


@dataclass(frozen=True)
class Scored:
    group: Group
    coverage: float
    queue: float
    fitness: float
    duration: float
    loss_utility: float = 0.0

    @property
    def rank(self) -> tuple[float, float, Group]:
        return (-self.fitness, self.duration, self.group)


class GroupProblem:
    """One round's candidates. Indices follow sorted client IDs."""

    def __init__(self, client_ids: Sequence[str], similarity: np.ndarray, queues: Sequence[float],
                 acceptance: Sequence[float], compute: Sequence[float], upload: Sequence[float],
                 deadline: DeadlineConfig, metadata_seconds: float, coverage_weight: float = 1.0,
                 queue_weight: float = 1.0, *, loss_weight: float = 0.0,
                 normalized_losses: Sequence[float] | None = None) -> None:
        validate_objective_weights(coverage_weight, queue_weight)
        validate_loss_weight(loss_weight)
        if tuple(client_ids) != tuple(sorted(client_ids)):
            raise ValueError("candidates must be in sorted order")
        self.ids = tuple(client_ids)
        self.n = len(self.ids)
        self.similarity = np.asarray(similarity, dtype=np.float64).reshape(self.n, self.n)
        self._by_candidate = np.ascontiguousarray(self.similarity.T)
        self.queue_service = [float(q) * float(p) for q, p in zip(queues, acceptance, strict=True)]
        self.compute = [float(value) for value in compute]
        self.upload = [float(value) for value in upload]
        values = [*self.queue_service, *self.compute, *self.upload, metadata_seconds]
        if not all(math.isfinite(v) and v >= 0 for v in values) or not np.all(np.isfinite(self.similarity)):
            raise ValueError("search inputs must be finite and nonnegative")
        self.limit = deadline.client_count_limit
        self.window = deadline.upload_window_seconds
        self.fixed = float(metadata_seconds) + deadline.scheduler_reserve_seconds
        self.deadline = deadline.service_deadline_seconds
        self.coverage_weight = float(coverage_weight)
        self.queue_weight = float(queue_weight)
        self.loss_weight = float(loss_weight)
        self.loss_service = None
        if self.loss_weight and normalized_losses is not None:
            if any(not 0 <= loss <= 1 for loss in normalized_losses):
                raise ValueError("normalized losses must be finite and in [0, 1]")
            self.loss_service = [float(loss) * float(p) for loss, p in zip(normalized_losses, acceptance, strict=True)]
        self._scores: dict[Group, Scored] = {}
        self._priority: list[tuple] | None = None
        self.repair_count = 0
        self.repair_removals = 0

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
        service = max((self.compute[i] for i in members), default=0.0) + upload
        return self.fixed + service <= self.deadline + TOLERANCE

    def score(self, group: Group) -> Scored:
        found = self._scores.get(group)
        if found is None:
            coverage = (float(np.max(self.similarity[:, list(group)], axis=1).mean())
                        if group and self.n else 0.0)
            queue = sum(self.queue_service[i] for i in group)
            duration = (max((self.compute[i] for i in group), default=0.0)
                        + sum(self.upload[i] for i in group))
            fitness = self.coverage_weight * coverage + self.queue_weight * queue
            loss_utility = 0.0
            if self.loss_service is not None:
                loss_utility = sum(self.loss_service[i] for i in group)
                fitness += self.loss_weight * loss_utility
            found = Scored(group, coverage, queue, fitness, duration, loss_utility)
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
        members = list(group)
        order = sorted(members, key=self.priority.__getitem__)
        removed = 0
        while not self.feasible(members):
            members.remove(order[removed])
            removed += 1
        self.repair_count += int(removed > 0)
        self.repair_removals += removed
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
                gain = (self.coverage_weight * (float(gains[i]) - base)
                        + self.queue_weight * self.queue_service[i])
                if self.loss_service is not None:
                    gain += self.loss_weight * self.loss_service[i]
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
                   archive: GroupArchive | None = None) -> SearchResult:
    incumbent = problem.greedy()
    n, size = problem.n, config.population_size
    historical = (archive.revalidate(problem, repair=config.repair_enabled)
                  if archive is not None and config.memory_enabled else {})
    remembered = sorted((problem.score(group) for group in historical), key=lambda s: s.rank)
    slots = [remembered[i % len(remembered)].group for i in range(size // 2)] if remembered else []
    init = np.random.default_rng(keyed_seed("revision-phase2c-ga-init", seed, round_id))
    rng = np.random.default_rng(keyed_seed("revision-phase2c-ga-operators", seed, round_id))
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

    def evaluate(bits: np.ndarray) -> Scored | None:
        if counts["requests"] >= config.max_fitness_requests:
            raise StopIteration
        counts["requests"] += 1
        key = bits.tobytes()
        if key not in decoded:
            raw = tuple(np.flatnonzero(bits).tolist())
            feasible = problem.feasible(raw)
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
                pool = pool or [(encode(incumbent.group), incumbent)]
                pool.sort(key=lambda pair: pair[1].rank)
                following = [bits for bits, _ in pool[:config.elites]]
                while len(following) < size:
                    left, right = (
                        pool[min(rng.integers(0, len(pool), size=config.tournament_size).tolist(),
                                 key=lambda index: pool[index][1].rank)][0]
                        for _ in range(2)
                    )
                    if rng.random() < config.crossover_probability:
                        mask = rng.random(n) < 0.5
                        children = (np.where(mask, right, left), np.where(mask, left, right))
                    else:
                        children = (left, right)
                    for child in children:
                        following.append(child ^ (rng.random(n) < 1.0 / n))
                        if len(following) == size:
                            break
                population = following
                generations += 1
            if config.score_last_generation:
                for bits in population:
                    evaluate(bits)
        except StopIteration:
            pass
    best = min(evaluated.values(), key=lambda s: s.rank)
    if archive is not None and config.memory_enabled:
        archive.update(problem, historical, evaluated, round_id)
    return SearchResult(best, incumbent, {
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
