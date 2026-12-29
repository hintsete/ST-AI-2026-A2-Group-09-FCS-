"""Bounded, feasibility-checked one-for-one mutation for AUSR chromosomes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import islice, zip_longest
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from ..deadlines import TOLERANCE

if TYPE_CHECKING:
    from .search import Group, GroupProblem


MUTATION_MODES = ("bitflip", "guided-swap")
MAX_SWAP_PROPOSALS = 8


def validate_mutation(mode: str, exploration: float) -> None:
    if mode not in MUTATION_MODES:
        raise ValueError(f"mutation_mode must be one of {MUTATION_MODES}")
    if (isinstance(exploration, bool) or not isinstance(exploration, Real)
            or not math.isfinite(exploration) or not 0 <= exploration <= 1):
        raise ValueError("mutation_exploration must be finite and in [0, 1]")


@dataclass(frozen=True)
class SwapResult:
    group: Group
    proposals: int = 0


class GuidedSwap:
    """Precompute round-wide shortlists and evaluate a bounded number of exchanges."""

    def __init__(self, problem: GroupProblem) -> None:
        self.problem = problem
        self.queue = np.asarray(problem.queue_service)
        upload = np.asarray(problem.upload)
        self.cost = upload + np.asarray(problem.compute) / problem.limit + TOLERANCE
        singleton = (problem.weight * problem.similarity.mean(axis=0) + self.queue) / self.cost
        indices = np.arange(problem.n)
        self.incoming_orders = tuple(order.tolist() for order in (
            np.lexsort((indices, upload, -self.queue)),
            np.lexsort((indices, -self.queue, upload)),
            np.lexsort((indices, upload, -singleton)),
        ))

    def mutate(self, group: Group, source_feasible: bool, rng: np.random.Generator, exploration: float) -> SwapResult:
        size = len(group)
        if size == 0 or size == self.problem.n or size > self.problem.limit:
            return SwapResult(group)
        members = set(group)
        if rng.random() < exploration:
            return self._explore(group, members, rng)

        # The best and second-best cover for each candidate give all leave-one-out
        # coverage losses in one pass, including equal maxima.
        similarity = self.problem.similarity
        active = similarity[:, group]
        owner = active.argmax(axis=1)
        covered = active.max(axis=1)
        second = np.partition(active, -2, axis=1)[:, -2] if size > 1 else np.zeros_like(covered)
        positions = np.asarray(group)
        coverage_loss = np.bincount(owner, weights=covered - second, minlength=size) / self.problem.n
        density = (self.problem.weight * coverage_loss + self.queue[positions]) / self.cost[positions]
        outgoing = sorted(range(size), key=lambda j: (density[j], group[j]))[:2]
        without = {j: np.where(owner == j, second, covered) for j in outgoing}
        original_coverage = float(covered.mean())

        ranked = (filter(lambda i: i not in members, order) for order in self.incoming_orders)
        incoming = dict.fromkeys(i for row in islice(zip_longest(*ranked), MAX_SWAP_PROPOSALS)
                                 for i in row if i is not None)
        pairs = islice(((j, added) for added in incoming for j in outgoing), MAX_SWAP_PROPOSALS)
        proposals, best = 0, None
        for j, added in pairs:
            candidate = tuple(sorted((*group[:j], *group[j + 1:], added)))
            proposals += 1
            if not self.problem.feasible(candidate):
                continue
            coverage = float(np.maximum(without[j], similarity[:, added]).mean())
            gain = self.problem.weight * (coverage - original_coverage) + self.queue[added] - self.queue[group[j]]
            if source_feasible and gain <= TOLERANCE:
                continue
            rank = (-gain, candidate)
            if best is None or rank < best:
                best = rank
        return SwapResult(best[1] if best is not None else group, proposals)

    def _explore(self, group: Group, members: set[int], rng: np.random.Generator) -> SwapResult:
        excluded = tuple(i for i in range(self.problem.n) if i not in members)
        possibilities = len(group) * len(excluded)
        draws = rng.choice(possibilities, size=min(MAX_SWAP_PROPOSALS, possibilities), replace=False)
        for proposals, draw in enumerate(draws.tolist(), 1):
            drop, add = divmod(draw, len(excluded))
            candidate = tuple(sorted((*group[:drop], *group[drop + 1:], excluded[add])))
            if self.problem.feasible(candidate):
                return SwapResult(candidate, proposals)
        return SwapResult(group, len(draws))
