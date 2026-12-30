"""Policies compared in the revision experiments, behind one interface.

Every policy returns a priority order over the current candidates. The shared
adapter walks that order once and admits each client that still fits K, the
upload window and the deadline. A policy's own first choices come first; the
remaining candidates follow by its own score. Every method therefore gets the
same chance to use the available capacity.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from ..baselines import (
    BaselineDecision, BaselinePolicy, FedCSPolicy, FedFair3SelectionPolicy, OortPolicy,
    PowerOfChoicePolicy, RandomFeasiblePolicy, ReportRequest, adapt_native_proposal,
)
from ..capacity_reference import build_reference_archive
from ..deadlines import ResourceReservation
from ..planner import PlannerConfig, solve_archive_mixture
from ..reproducibility import keyed_seed
from .search import (
    LOCAL_SEARCH_DEFAULT_BUDGET, GroupArchive, GroupProblem, SearchConfig, genetic_search,
    local_search, validate_swap_budget,
)
from .upload_admission import UPLOAD_QUANTILES

SEARCH_MODES = ("greedy", "ga", "local-search")


def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Nonnegative cosine similarity, as in ``gradient_coverage.build_similarity``."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.shape[0] == 0:
        return np.zeros((0, 0))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    values = np.clip(unit @ unit.T, 0.0, 1.0)
    return np.maximum(values, values.T)


def distance_matrix(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    squares = np.einsum("ij,ij->i", vectors, vectors)
    values = np.sqrt(np.maximum(squares[:, None] + squares[None, :] - 2 * vectors @ vectors.T, 0.0))
    np.fill_diagonal(values, 0.0)
    return values


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class CorrectedOort(OortPolicy):
    """Scores every explored client and ranks beyond the first K."""
    policy_name = "OORT_CORRECTED"
    require_positive_reward = False

    def _complete_proposal(self, native, scores, init_scores):
        chosen = set(native)
        rest = sorted((k for k in scores if k not in chosen), key=lambda k: (-scores[k], k))
        new = sorted((k for k in init_scores if k not in chosen), key=lambda k: (-init_scores[k], k))
        return (*native, *rest, *new)


class RefilledPowerOfChoice(PowerOfChoicePolicy):
    """All d polled clients stay in the ranking instead of only the first K."""
    policy_name = "POWER_OF_CHOICE_REFILLED"

    def _proposal_limit(self, deadline):
        return max(len(self.population), 1)


class FedFair3Prose(FedFair3SelectionPolicy):
    """Resource priority for clients not chosen yet, as the source text describes."""
    policy_name = "FEDFAIR3_SELECTION_UNSELECTED_FIRST"
    gamma_resolution = "one iff the client has never been invited"

    def _prioritised(self, client):
        return self.invitations[client] == 0

    def _proposal_size(self, deadline, candidate_count):
        return candidate_count


class FedFair3Equation(FedFair3SelectionPolicy):
    """The published study's literal Eq. 5 reading, kept as a sensitivity check."""
    policy_name = "FEDFAIR3_SELECTION_EQUATION_5"

    def _proposal_size(self, deadline, candidate_count):
        return candidate_count


class ResourceReportPolicy(BaselinePolicy):
    def declare_reports(self, round_id, available, k):
        return ReportRequest("resource", tuple(sorted(available)), 16, False,
                             "two float64 current compute/upload values")


class FedCSGAPolicy(ResourceReportPolicy):
    """FedCSGA (Haider et al., 2026), after github.com/nclabteam/FedCSGA (MIT)."""
    policy_name = "FEDCSGA"

    def __init__(self, population, seed, *, population_size=30, generations=30, parent_fraction=0.5,
                 tournament_size=3, gamma=0.03, lambda_stat=0.5, lambda_sys=0.5, initial_loss=20.0):
        super().__init__(population, seed)
        self.population_size, self.generations = population_size, generations
        self.parent_fraction, self.tournament_size = parent_fraction, tournament_size
        self.gamma, self.lambda_stat, self.lambda_sys = gamma, lambda_stat, lambda_sys
        self.loss = {key: float(initial_loss) for key in self.population}
        self.selected = {key: 0 for key in self.population}

    def resource_scores(self, candidates) -> dict[str, float]:
        stat = {k: c.num_examples * self.loss[k] for k, c in candidates.items()}
        system = {k: 1.0 / max(c.compute_seconds, 1e-12) for k, c in candidates.items()}
        top_stat, top_system = max(stat.values()) or 1.0, max(system.values()) or 1.0
        return {k: self.lambda_stat * stat[k] / top_stat + self.lambda_sys * system[k] / top_system
                for k in candidates}

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        ids = sorted(candidates)
        evidence = {"subset_size": 0}
        order: list[str] = []
        if ids:
            rng = np.random.default_rng(keyed_seed("revision-fedcsga", self.seed, round_id))
            score = self.resource_scores(candidates)
            resource = np.array([score[k] for k in ids])
            history = np.array([math.exp(-self.gamma * self.selected[k]) for k in ids])
            size = min(deadline.client_count_limit, len(ids))
            best, value = self._evolve(rng, resource, history, size)
            value_of = resource * history
            native = sorted(best, key=lambda i: (-value_of[i], i))
            rest = sorted(set(range(len(ids))) - set(best), key=lambda i: (-value_of[i], i))
            order = [ids[i] for i in (*native, *rest)]
            evidence = {"subset_size": size, "native_subset": [ids[i] for i in native], "fitness": value}
        return adapt_native_proposal(self.policy_name, order, candidates, deadline, metadata_seconds, evidence)

    def _evolve(self, rng, resource, history, size):
        count = len(resource)
        cache: dict[tuple, float] = {}

        def fitness(subset) -> float:
            key = tuple(sorted(subset))
            if key not in cache:
                index = list(key)
                cache[key] = float(resource[index].sum() * history[index].mean())
            return cache[key]

        parents_kept = max(2, int(self.parent_fraction * self.population_size))
        children_made = self.population_size - parents_kept
        population = [rng.permutation(count)[:size].tolist() for _ in range(self.population_size)]
        for _ in range(self.generations):
            parents = sorted(population, key=fitness, reverse=True)[:parents_kept]

            def tournament():
                picks = rng.choice(len(parents), size=min(self.tournament_size, len(parents)), replace=False)
                return max((parents[int(i)] for i in picks), key=fitness)

            children: list[list[int]] = []
            while len(children) < children_made:
                one, two = tournament(), tournament()
                if size < 2:
                    children += [list(one), list(two)]
                    continue
                point = int(rng.integers(1, size))
                for first, second in ((one, two), (two, one)):
                    prefix = first[:point]
                    children.append(prefix + [i for i in second if i not in prefix][:size - point])
            children = children[:children_made]
            for child in children:
                for slot in range(len(child)):
                    if rng.random() < 1.0 / len(child):
                        outside = [i for i in range(count) if i not in child]
                        if outside:
                            child[slot] = outside[int(rng.integers(0, len(outside)))]
            population = parents + children
        best = max(population, key=fitness)
        return best, fitness(best)

    def receive_feedback(self, round_id, feedback):
        for item in feedback:
            self.selected[item.client_id] += int(item.invited)
            if item.accepted and item.mean_loss is not None:
                self.loss[item.client_id] = float(item.mean_loss)
        super().receive_feedback(round_id, feedback)


class RBCSFPolicy(ResourceReportPolicy):
    """RBCS-F (Huang et al., TPDS 2021), Algorithms 1 and 2.

    Queue credit is given for selection, whether or not the update arrives.
    """
    policy_name = "RBCS_F"

    def __init__(self, population, seed, *, rate, tradeoff=20.0, exploration=0.1):
        super().__init__(population, seed)
        if not 0 <= rate <= 1:
            raise ValueError("guaranteed participation rate must be a probability")
        self.rate, self.tradeoff, self.exploration = rate, tradeoff, exploration
        self.queue = {key: 0.0 for key in self.population}
        self.gram = {key: np.eye(3) for key in self.population}
        self.target = {key: np.zeros(3) for key in self.population}
        self.last_selected: set[str] = set()

    def _context(self, key) -> np.ndarray:
        client = self.population[key]
        return np.array([client.computation_multiplier, float(key not in self.last_selected),
                         client.upload_seconds])

    def estimate(self, key) -> float:
        context = self._context(key)
        inverse = np.linalg.inv(self.gram[key])
        mean = float(context @ inverse @ self.target[key])
        return max(mean - self.exploration * math.sqrt(float(context @ inverse @ context)), 0.0)

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        ids = sorted(candidates)
        time = {key: self.estimate(key) for key in ids}
        by_queue = sorted(ids, key=lambda k: (-self.queue[k], time[k], k))
        size = min(deadline.client_count_limit, len(ids))
        best: tuple[float, list[str]] | None = None
        for bound in sorted(set(time.values())):
            subset = [k for k in by_queue if time[k] <= bound][:size]
            if len(subset) == size and size:
                value = (self.tradeoff * max(time[k] for k in subset)
                         - sum(self.queue[k] for k in subset))
                if best is None or value < best[0]:
                    best = (value, subset)
        native = best[1] if best else []
        order = [*native, *(k for k in by_queue if k not in set(native))]
        return adapt_native_proposal(self.policy_name, order, candidates, deadline, metadata_seconds, {
            "objective": best[0] if best else None, "native_subset": native})

    def receive_feedback(self, round_id, feedback):
        selected = {item.client_id for item in feedback if item.invited}
        for item in feedback:
            if item.accepted:  # a failed client's exchange time is never observed
                context = self._context(item.client_id)
                self.gram[item.client_id] += np.outer(context, context)
                self.target[item.client_id] += item.duration_seconds * context
        for key in self.queue:
            self.queue[key] = max(self.queue[key] + self.rate - (key in selected), 0.0)
        self.last_selected = selected
        super().receive_feedback(round_id, feedback)


class GradientPolicy(BaselinePolicy):
    def declare_reports(self, round_id, available, k):
        return ReportRequest("gradient_probe", tuple(sorted(available)), 0, True,
                             "final-layer gradient on a fixed training probe")


class DivFLPolicy(GradientPolicy):
    """DivFL (Balakrishnan et al., ICLR 2022): greedy facility location."""
    policy_name = "DIVFL"

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        ids = sorted(candidates)
        order: list[str] = []
        if ids:
            distance = distance_matrix(np.stack([reports[k] for k in ids]))
            order = [ids[i] for i in _facility_order(distance, np.zeros(len(ids)))]
        return adapt_native_proposal(self.policy_name, order, candidates, deadline, metadata_seconds,
                                     {"algorithm": "greedy facility location on gradient distance"})


def _facility_order(distance: np.ndarray, linear: np.ndarray) -> list[int]:
    """Greedy minimiser of sum_i min_{j in S} d_ij + sum_{j in S} linear_j."""
    remaining = list(range(len(distance)))
    nearest: np.ndarray | None = None
    order = []
    while remaining:
        reach = distance[:, remaining] if nearest is None else np.minimum(nearest[:, None], distance[:, remaining])
        cost = reach.sum(axis=0) + linear[remaining]
        position = int(np.argmin(cost))
        nearest = reach[:, position]
        order.append(remaining.pop(position))
    return order


class LongFedPolicy(GradientPolicy):
    """LongFed (Li et al., arXiv:2405.13584), Algorithms 1 and 2.

    Settings are the source's recommended V=0.8, epsilon=0.3 and delta=0.01.
    epsilon bounds a squared distance between *full* gradients. ``unit_similarity``
    applies it to unit-length gradients instead (0.3 is then cosine >= 0.85); use it
    only if the pilot shows that the literal reading switches the fairness term off.
    """
    policy_name = "LONGFED"

    def __init__(self, population, seed, *, tradeoff=0.8, similarity_threshold=0.3, gap=0.01,
                 unit_similarity=False):
        super().__init__(population, seed)
        self.tradeoff, self.threshold, self.gap = tradeoff, similarity_threshold, gap
        self.upper = {key: 0.0 for key in self.population}
        self.lower = {key: 0.0 for key in self.population}
        self.selected = {key: 0 for key in self.population}
        self._reference: dict[str, str] = {}
        self.unit_similarity = unit_similarity
        self._last: tuple[np.ndarray, np.ndarray] | None = None

    def diagnostics(self) -> dict[str, float]:
        """How many clients count as similar. Called outside the scheduler timer."""
        if self._last is None or len(self._last[0]) < 2:
            return {}
        vectors, reference = self._last
        others = ~np.eye(len(vectors), dtype=bool)
        result = {"clients_with_a_reference": float(np.mean(reference != np.arange(len(reference))))}
        for name, values in (("raw", vectors), ("unit", _unit(vectors))):
            squared = distance_matrix(values)[others] ** 2
            result[f"similar_pairs_{name}"] = float(np.mean(squared <= self.threshold))
            result[f"median_squared_distance_{name}"] = float(np.median(squared))
        return result

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        ids = sorted(candidates)
        order: list[str] = []
        self._reference, self._last = {}, None
        if ids:
            vectors = np.stack([reports[k] for k in ids])
            distance = distance_matrix(vectors)
            closeness = distance_matrix(_unit(vectors)) if self.unit_similarity else distance
            rate = np.array([self.selected[k] for k in ids]) / max(round_id - 1, 1)
            difference = np.where(closeness ** 2 <= self.threshold, np.abs(rate[:, None] - rate[None, :]), -1.0)
            reference = np.argmax(difference, axis=1)
            pressure = np.array([self.upper[k] - self.lower[k] for k in ids])
            # x_i appears once for client i and once for every client that uses i as its reference.
            linear = pressure - np.bincount(reference, weights=pressure, minlength=len(ids))
            order = [ids[i] for i in _facility_order(self.tradeoff * distance, (1 - self.tradeoff) * linear)]
            self._last = (vectors, reference)
            self._reference = {k: ids[int(r)] for k, r in zip(ids, reference)}
        return adapt_native_proposal(self.policy_name, order, candidates, deadline, metadata_seconds,
                                     {"algorithm": "LongFed Algorithm 1"})

    def receive_feedback(self, round_id, feedback):
        chosen = {item.client_id for item in feedback if item.invited}
        for key, other in self._reference.items():
            step = (key in chosen) - (other in chosen)
            self.upper[key] = max(self.upper[key] + step - self.gap, 0.0)
            self.lower[key] = max(self.lower[key] - step - self.gap, 0.0)
        for key in chosen:
            self.selected[key] += 1
        super().receive_feedback(round_id, feedback)


class AcceptedQueuePolicy(GradientPolicy):
    """The proposed scheduler: capacity-limited queues plus gradient coverage.

    ``search`` is "greedy" (the start group only), "greedy_per_second" (gain per
    second of upload), "ga" or "local-search" (bounded one-for-one exchanges).
    Every other part is shared, so these arms differ in nothing else.
    """
    policy_name = "ACCEPTED_QUEUE_COVERAGE"

    def __init__(self, population, seed, *, search="ga", credit="accepted", repair=True, memory=True,
                 request_rate=0.1, coverage_weight=1.0, reference_seed=0, estimator_p0=0.5,
                 estimator_alpha=0.2, search_config: SearchConfig | None = None, archive_cap=128,
                 local_search_budget: int = LOCAL_SEARCH_DEFAULT_BUDGET,
                 upload_quantile: float = 0.50, ga_generations: int | None = None):
        super().__init__(population, seed)
        if search not in (*SEARCH_MODES, "greedy_per_second") or credit not in ("accepted", "selection"):
            raise ValueError("unknown search or credit mode")
        validate_swap_budget(local_search_budget)
        if upload_quantile not in UPLOAD_QUANTILES:
            raise ValueError(f"upload_quantile must be one of {UPLOAD_QUANTILES}")
        if ga_generations is not None and (type(ga_generations) is not int or ga_generations < 1):
            raise ValueError("ga_generations must be a positive integer")
        self.search, self.credit = search, credit
        self.local_search_budget = local_search_budget
        self.upload_quantile = upload_quantile
        base = search_config or SearchConfig()
        settings = {**base.__dict__, "repair_enabled": repair, "memory_enabled": memory}
        if ga_generations is not None:
            settings["generations"] = ga_generations
        self.search_config = SearchConfig(**settings)
        self.request_rate, self.coverage_weight = request_rate, coverage_weight
        self.reference_seed, self.alpha = reference_seed, estimator_alpha
        self.ids = tuple(sorted(self.population))
        self.position = {key: i for i, key in enumerate(self.ids)}
        self.queue = np.zeros(len(self.ids))
        self.acceptance = np.full(len(self.ids), float(estimator_p0))
        self.arrivals = np.zeros(len(self.ids))
        self.archive = GroupArchive(archive_cap) if search == "ga" and memory else None
        self._online: tuple[str, ...] = ()

    def declare_reports(self, round_id, available, k):
        self._online = tuple(sorted(available))
        return super().declare_reports(round_id, available, k)

    def capacity_limited_arrivals(self, round_id, ids, candidates, deadline, metadata_seconds) -> np.ndarray:
        """Requests cut to what some mixture of feasible groups could serve."""
        arrivals = np.zeros(len(self.ids))
        if not ids:
            return arrivals
        reservations = {k: ResourceReservation(k, True, candidates[k].compute_seconds,
                                               candidates[k].upload_seconds) for k in ids}
        groups = build_reference_archive(
            population=ids, reservations=reservations, deadline=deadline,
            metadata_seconds=metadata_seconds, construction_seed=self.reference_seed + round_id,
        ).groups
        service = np.zeros((len(self.ids), len(groups)))
        for column, group in enumerate(groups):
            for key in group.client_ids:
                service[self.position[key], column] = self.acceptance[self.position[key]]
        requests = np.zeros(len(self.ids))
        requests[[self.position[k] for k in self._online]] = self.request_rate
        solution = solve_archive_mixture(service, requests, np.eye(1, len(groups))[0], PlannerConfig(
            lambda_service=0.0, epsilon=0.0, random_greedy_passes=0, max_archive_size=len(groups),
            max_iterations=1000, tolerance=1e-8, initial_step=100.0, backtracking_shrink=0.5,
            armijo_coefficient=1e-4, minimum_step=1e-14))
        served = np.minimum(requests, solution.predicted_service)
        members = [self.position[k] for k in ids]
        arrivals[members] = served[members]
        return arrivals

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        ids = tuple(sorted(candidates))
        self.arrivals = self.capacity_limited_arrivals(round_id, ids, candidates, deadline, metadata_seconds)
        at = [self.position[k] for k in ids]
        vectors = np.stack([reports[k] for k in ids]) if ids else np.zeros((0, 1))
        problem = GroupProblem(
            ids, similarity_matrix(vectors), self.queue[at], self.acceptance[at],
            [candidates[k].compute_seconds for k in ids], [candidates[k].upload_seconds for k in ids],
            deadline, metadata_seconds, self.coverage_weight)
        if self.search == "ga":
            result = genetic_search(problem, self.search_config, seed=self.seed, round_id=round_id,
                                    archive=self.archive)
            chosen, audit = result.selected, result.audit
        elif self.search == "local-search":
            result = local_search(problem, self.local_search_budget, seed=self.seed, round_id=round_id)
            chosen, audit = result.selected, result.audit
        else:
            chosen = problem.greedy(per_second=self.search == "greedy_per_second")
            audit = {"final_fitness": chosen.fitness}
            if self.search == "greedy":
                audit.update(incumbent_fitness=chosen.fitness, gain_over_greedy=0.0)
        group = tuple(ids[i] for i in chosen.group)
        audit = {**audit, "search_mode": self.search, "coverage": chosen.coverage, "queue_service": chosen.queue,
                 "queue_total": float(self.queue.sum()), "objective_evaluations": problem.objective_evaluations,
                 "repair_count": problem.repair_count, "repair_removals": problem.repair_removals}
        return BaselineDecision(self.policy_name, group, group, {}, audit)

    def receive_feedback(self, round_id, feedback):
        credit = np.zeros(len(self.ids))
        for item in feedback:
            i = self.position[item.client_id]
            credit[i] = float(item.invited if self.credit == "selection" else item.accepted)
            self.acceptance[i] = (1 - self.alpha) * self.acceptance[i] + self.alpha * float(item.accepted)
        self.queue = np.maximum(self.queue + self.arrivals - credit, 0.0)
        super().receive_feedback(round_id, feedback)


LABELS = {
    "random": "Random", "fedcs": "FedCS", "oort": "Oort", "powd": "Pow-d",
    "fedfair3": "FedFair3-S", "fedfair3_eq5": "FedFair3-S (Eq. 5)", "fedcsga": "FedCSGA",
    "rbcsf": "RBCS-F", "longfed": "LongFed", "divfl": "DivFL",
    "greedy": "Greedy only (ours, no GA)", "ga": "Full method (ours, GA + archive)",
    "row_a": "GA, invitation credit", "row_b": "GA, accepted credit", "row_c": "GA + repair",
    "greedy_cost": "Greedy by gain per upload second",
    "b0_greedy": "Greedy",
    "b0_ga20": "Original GA, 20 generations",
    "b0_ga_optimized5": "Feasible crossover + guided swap, 5 generations",
    "b0": "Archive-free AUSR (B0)",
    "b0_ga5": "Archive-free AUSR, 5 generations",
    "ausr_combined": "Combined AUSR",
    "combined_no_cache": "Combined, fresh reports",
    "combined_median": "Combined, median prediction",
    "combined_ga20": "Combined, 20 generations",
    "combined_archive": "Combined, archive restored",
}
OWN = {
    "b0": dict(search="ga", memory=False),
    "b0_ga5": dict(search="ga", memory=False, ga_generations=5),
    "b0_greedy": dict(search="greedy", memory=False),
    "b0_ga20": dict(search="ga", memory=False),
    "b0_ga_optimized5": dict(search="ga", memory=False, search_config=SearchConfig(
        generations=5, crossover_mode="feasible", mutation_mode="guided-swap")),
    "greedy": dict(search="greedy"),
    "ga": dict(search="ga"),
    "row_a": dict(search="ga", credit="selection", repair=False, memory=False),
    "row_b": dict(search="ga", repair=False, memory=False),
    "row_c": dict(search="ga", memory=False),
    "greedy_cost": dict(search="greedy_per_second"),
}
for method in ("ausr_combined", "combined_no_cache", "combined_median", "combined_ga20", "combined_archive"):
    OWN[method] = dict(search="ga", memory=False)
for budget in (10, 30, 50):
    LABELS[f"b0_local{budget}"] = f"Local search, {budget} swaps"
    OWN[f"b0_local{budget}"] = dict(search="local-search", memory=False, local_search_budget=budget)
SIMPLE = {
    "random": RandomFeasiblePolicy, "fedcs": FedCSPolicy, "oort": CorrectedOort,
    "powd": RefilledPowerOfChoice, "fedfair3": FedFair3Prose, "fedfair3_eq5": FedFair3Equation,
    "fedcsga": FedCSGAPolicy, "longfed": LongFedPolicy, "divfl": DivFLPolicy,
}


def create_policy(name: str, population: Sequence, seed: int, *, clients_per_round: int,
                  request_rate: float, coverage_weight: float = 1.0, reference_seed: int = 0,
                  options: Mapping | None = None) -> BaselinePolicy:
    options = dict(options or {})
    if name in OWN:
        return AcceptedQueuePolicy(population, seed, request_rate=request_rate, reference_seed=reference_seed,
                                   coverage_weight=coverage_weight, **{**OWN[name], **options})
    if name == "rbcsf":
        # The source uses rate 0.15 with 8 of 40 clients, i.e. 0.75 of the average selection rate.
        options.setdefault("rate", 0.75 * min(1.0, clients_per_round / len(population)))
        return RBCSFPolicy(population, seed, **options)
    if name not in SIMPLE:
        raise ValueError(f"unknown method: {name}")
    return SIMPLE[name](population, seed, **options)
