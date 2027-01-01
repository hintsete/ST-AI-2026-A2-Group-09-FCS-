"""Bounded discrete ABC adaptation; original AUSR score, feasibility and repair.

Source: Karaboga & Basturk (2008), doi:10.1016/j.asoc.2007.05.007;
authors' pseudocode: https://abc.erciyes.edu.tr/pub/PsuedoCode.pdf.
The subset neighbourhood is our discrete adaptation, not the numerical ABC rule.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from ..baselines import BaselineDecision
from ..reproducibility import keyed_seed
from .policies import AcceptedQueuePolicy, similarity_matrix
from .search import GroupProblem

ABC_DOMAIN = "ausr-discrete-abc-search-v1"


@dataclass(frozen=True)
class BeeConfig:
    sources: int = 8
    cycles: int = 6
    onlookers: int = 8
    abandonment: int = 3
    scouts_per_cycle: int = 1
    max_requests: int = 128

    def validate(self):
        if not (1 <= self.sources <= 8 and 0 <= self.cycles <= 6 and 0 <= self.onlookers <= 8
                and self.abandonment >= 1 and self.scouts_per_cycle in (0, 1) and 1 <= self.max_requests <= 128):
            raise ValueError("invalid bounded bee-search configuration")


class ScoreLimit(Exception):
    pass


class CountedProblem(GroupProblem):
    """Counts EVERY native score call, including repair's lazy singleton priorities."""
    def __init__(self, *args, max_requests=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_requests = max_requests
        self.phase = "greedy"
        self.calls = {p: dict(score_requests=0, cache_misses=0, feasibility_checks=0,
                             repair_calls=0, removed=0, incomplete_repairs=0)
                      for p in ("greedy", "initialization", "employed", "onlooker", "scout")}

    @property
    def abc_requests(self):
        return sum(v["score_requests"] for p, v in self.calls.items() if p != "greedy")

    def score(self, group):
        if self.phase != "greedy" and self.abc_requests >= self.max_requests:
            raise ScoreLimit
        count = self.calls[self.phase]
        count["score_requests"] += 1
        count["cache_misses"] += group not in self._scores
        return super().score(group)

    def feasible(self, group):
        self.calls[self.phase]["feasibility_checks"] += 1
        return super().feasible(group)

    def repair(self, group):
        count = self.calls[self.phase]
        count["repair_calls"] += 1
        try:
            repaired, removed = super().repair(group)
        except ScoreLimit:
            count["incomplete_repairs"] += 1
            raise
        count["removed"] += removed
        return repaired, removed


def recruitment(sources):
    """Positive monotone quality 1+F; uniform if all fitnesses are zero."""
    weight = np.array([1.0 + s.fitness for s in sources], dtype=np.float64)
    weight /= weight.max()
    return weight / weight.sum()


def neighbour(group, peer, n, rng):
    """Equal add/remove/swap chances; finite cyclic fallback, peer difference first."""
    own, other = set(group), set(peer)
    outside = set(range(n)) - own
    add = sorted((other - own) or outside)
    remove = sorted((own - other) or own)
    first = int(rng.integers(3))
    for offset in range(3):
        move = (first + offset) % 3
        if move == 0 and add:
            return tuple(sorted(own | {add[int(rng.integers(len(add)))]})), "add"
        if move == 1 and remove:
            return tuple(sorted(own - {remove[int(rng.integers(len(remove)))]})), "remove"
        if move == 2 and add and remove:
            taken = remove[int(rng.integers(len(remove)))]
            given = add[int(rng.integers(len(add)))]
            return tuple(sorted((own - {taken}) | {given})), "swap"
    return tuple(group), "unchanged"


def bee_search(problem: CountedProblem, config: BeeConfig, *, seed, round_id, enabled=True):
    config.validate()
    clock = time.perf_counter()
    greedy = problem.greedy()
    greedy_seconds = time.perf_counter() - clock
    clock = time.perf_counter()
    best, sources, trials = greedy, [greedy], [0]
    rng_seed = keyed_seed(ABC_DOMAIN, seed, round_id)
    rng = np.random.default_rng(rng_seed)
    events, cycles, termination = [], 0, "cycle_limit"
    initial_sources = None
    attempted = {p: 0 for p in ("initialization", "employed", "onlooker", "scout")}
    source_count = min(config.sources, 2 ** problem.n)

    def evaluate(group, phase):
        attempted[phase] += 1
        problem.phase = phase
        group = tuple(sorted(group))
        if not problem.feasible(group):
            group, _ = problem.repair(group)
        return problem.score(group)

    def random_group():
        # One Bernoulli draw per candidate, no uniqueness retry/refill loop.
        return tuple(i for i in range(problem.n) if rng.integers(2))

    def propose(index, phase):
        nonlocal best
        peers = [i for i in range(len(sources)) if i != index]
        peer_index = peers[int(rng.integers(len(peers)))] if peers else index
        proposal, move = neighbour(sources[index].group, sources[peer_index].group, problem.n, rng)
        scored = evaluate(proposal, phase)
        improved = scored.rank < sources[index].rank
        fitness_improved = scored.fitness > sources[index].fitness
        if improved:
            sources[index], trials[index] = scored, 0
        else:
            trials[index] += 1
        best = min(best, scored, key=lambda s: s.rank)
        events.append(dict(phase=phase, source=index, peer=peer_index, move=move,
                           group=list(scored.group), fitness=scored.fitness, improved=improved,
                           fitness_improved=fitness_improved, trials=list(trials)))

    if not enabled:
        termination = "plain_greedy"
    elif problem.n == 0:
        termination = "empty_candidates"
    else:
        try:
            for _ in range(source_count - 1):
                scored = evaluate(random_group(), "initialization")
                sources.append(scored)
                trials.append(0)
                best = min(best, scored, key=lambda s: s.rank)
            initial_sources = [list(s.group) for s in sources]
            for cycle in range(config.cycles):
                for i in range(len(sources)):
                    propose(i, "employed")
                probability = recruitment(sources)
                events.append(dict(phase="recruitment", cycle=cycle + 1,
                                   probabilities=probability.tolist(),
                                   source_fitness=[s.fitness for s in sources]))
                for _ in range(min(config.onlookers, len(sources))):
                    propose(int(rng.choice(len(sources), p=probability)), "onlooker")
                abandoned = [i for i, trial in enumerate(trials) if trial >= config.abandonment]
                if abandoned and config.scouts_per_cycle:
                    i = max(abandoned, key=lambda i: (trials[i], sources[i].rank, -i))
                    old_trial = trials[i]
                    scored = evaluate(random_group(), "scout")
                    sources[i], trials[i] = scored, 0
                    best = min(best, scored, key=lambda s: s.rank)
                    events.append(dict(phase="scout", source=i, old_trial=old_trial,
                                       group=list(scored.group), fitness=scored.fitness, trials=list(trials)))
                cycles += 1
                events.append(dict(phase="cycle", cycle=cycles, best=best.fitness,
                                   distinct_sources=len({s.group for s in sources}), trials=list(trials)))
        except ScoreLimit:
            termination = "score_request_cap"
    if best.rank > greedy.rank:
        raise RuntimeError("bee search lost its greedy incumbent")
    return best, dict(
        greedy_group=[problem.ids[i] for i in greedy.group], greedy_fitness=greedy.fitness,
        final_group=[problem.ids[i] for i in best.group], final_fitness=best.fitness,
        improvement_over_greedy=best.fitness - greedy.fitness, initial_to_final_changed=best.group != greedy.group,
        greedy_seconds=greedy_seconds, abc_seconds=time.perf_counter() - clock if enabled else 0.0,
        abc_score_requests=problem.abc_requests,
        total_score_requests=sum(v["score_requests"] for v in problem.calls.values()),
        total_cache_misses=sum(v["cache_misses"] for v in problem.calls.values()),
        accounting=problem.calls, events=events, completed_cycles=cycles,
        attempted_proposals=attempted,
        initial_sources=initial_sources if initial_sources is not None else [list(s.group) for s in sources],
        completed_proposals={p: sum(e["phase"] == p for e in events)
                             for p in ("employed", "onlooker", "scout")},
        final_sources=[list(s.group) for s in sources], final_trials=trials,
        distinct_final_sources=len({s.group for s in sources}), termination=termination,
        rng_domain=ABC_DOMAIN, rng_seed=rng_seed, configuration=asdict(config),
        persistent_search_memory=False)


class BeePolicy(AcceptedQueuePolicy):
    """Separate exploratory policy. Inherited reports, arrivals, feedback and queues."""
    def __init__(self, population, seed, *, enabled, config=None, **kwargs):
        super().__init__(population, seed, search="greedy", memory=False, **kwargs)
        self.enabled, self.bee_config = enabled, config or BeeConfig()
        self.policy_name = "AUSR_GREEDY_ABC" if enabled else "AUSR_MATCHED_PLAIN_GREEDY"

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        ids = tuple(sorted(candidates))
        clock = time.perf_counter()
        self.arrivals = self.capacity_limited_arrivals(round_id, ids, candidates, deadline, metadata_seconds)
        reference_seconds = time.perf_counter() - clock
        if getattr(self, "_queue_audit_snapshot", None) is not None:
            self._queue_audit_snapshot["arrivals"] = self.arrivals
        at = [self.position[c] for c in ids]
        vectors = np.stack([reports[c] for c in ids]) if ids else np.zeros((0, 1))
        problem = CountedProblem(ids, similarity_matrix(vectors), self.queue[at], self.acceptance[at],
            [candidates[c].compute_seconds for c in ids], [candidates[c].upload_seconds for c in ids],
            deadline, metadata_seconds, self.coverage_weight, max_requests=self.bee_config.max_requests)
        chosen, audit = bee_search(problem, self.bee_config, seed=self.seed, round_id=round_id, enabled=self.enabled)
        group = tuple(ids[i] for i in chosen.group)
        audit.update(reference_seconds=reference_seconds, coverage=chosen.coverage,
                     reference_timer_scope="archive construction plus solver; solver-only time unavailable",
                     queue_service=chosen.queue, queue_total=float(self.queue.sum()),
                     dispatch_fallback="none in reused run_one; feasible group dispatched with fixed reserve")
        return BaselineDecision(self.policy_name, group, group, {}, audit)
