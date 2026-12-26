"""Source-based client-selection adapters for the shared-uplink study."""

from __future__ import annotations

import random

import numpy as np

from .baselines import BaselinePolicy, ReportRequest, adapt_native_proposal
from .reproducibility import keyed_seed


class FedCSGAPolicy(BaselinePolicy):
    """Retain the upstream resource score and fixed-cardinality genetic search."""

    policy_name = "FEDCSGA_SHARED_UPLINK"
    population_size = 30
    generations = 30
    gamma = 0.03

    def __init__(self, population, seed):
        super().__init__(population, seed)
        self.loss = dict.fromkeys(self.population, 20.0)
        self.invitations = dict.fromkeys(self.population, 0)

    def declare_reports(self, round_id, available, k):
        return ReportRequest("fedcsga_resources", tuple(sorted(available)), 24, False,
                             "sample count, previous training loss, and compute time")

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        clients = sorted(candidates)
        k = min(len(clients), deadline.client_count_limit)
        evidence = {"population_size": self.population_size, "generations": 0, "gamma": self.gamma}
        proposal = ()
        if k:
            stat = {key: candidates[key].num_examples * self.loss[key] for key in clients}
            system = {key: 1 / max(candidates[key].compute_seconds, 1e-12) for key in clients}
            max_stat, max_sys = max(stat.values()) or 1.0, max(system.values())
            resource = {key: 0.5 * stat[key] / max_stat + 0.5 * system[key] / max_sys for key in clients}
            history = {key: np.exp(-self.gamma * self.invitations[key]) for key in clients}
            rng = random.Random(keyed_seed("fedcsga", self.seed, round_id))
            fitness_cache = {}

            def fitness(group):
                members = frozenset(group)
                if members not in fitness_cache:
                    ordered = sorted(members)
                    fitness_cache[members] = (
                        sum(resource[key] for key in ordered) * sum(history[key] for key in ordered) / k
                    )
                return fitness_cache[members]

            population = [rng.sample(clients, k) for _ in range(self.population_size)]
            for _ in range(self.generations):
                parents = sorted(population, key=fitness, reverse=True)[:self.population_size // 2]
                children = []
                while len(children) < self.population_size - len(parents):
                    a, b = (max(rng.sample(parents, 3), key=fitness) for _ in range(2))
                    point = rng.randrange(1, k) if k > 1 else k
                    for first, second in ((a, b), (b, a)):
                        prefix = first[:point]
                        child = (prefix + [key for key in second if key not in prefix])[:k]
                        children.append(child)
                children = children[:self.population_size - len(parents)]
                for child in children:
                    for index in range(k):
                        if rng.random() < 1 / k:
                            outside = [key for key in clients if key not in child]
                            if outside:
                                child[index] = rng.choice(outside)
                population = parents + children
            proposal = tuple(max(population, key=fitness))
            evidence.update(generations=self.generations, fitness=float(fitness(proposal)),
                            distinct_subsets_scored=len(fitness_cache), resource_scores=resource,
                            invitations_before_selection=dict(self.invitations))
        return adapt_native_proposal(self.policy_name, proposal, candidates, deadline, metadata_seconds, evidence)

    def receive_feedback(self, round_id, feedback):
        for item in feedback:
            self.invitations[item.client_id] += int(item.invited)
            if item.accepted:
                if item.training_loss is None:
                    raise ValueError("FedCSGA requires the accepted client's mean training loss")
                self.loss[item.client_id] = item.training_loss
        super().receive_feedback(round_id, feedback)

    def _extra_state(self):
        return {"loss": dict(self.loss), "invitations": dict(self.invitations)}

    def _load_extra_state(self, state):
        self.loss = dict(state["loss"])
        self.invitations = dict(state["invitations"])


class RBCSFPolicy(BaselinePolicy):
    """Contextual ridge lower bounds and the paper's timing-threshold search."""

    policy_name = "RBCS_F_SHARED_UPLINK"
    exploration = 0.1
    timing_weight = 1.0

    def __init__(self, population, seed):
        super().__init__(population, seed)
        self.queues = dict.fromkeys(self.population, 0.0)
        self.previous = set()
        self.design = {client: np.eye(3) for client in self.population}
        self.response = {client: np.zeros(3) for client in self.population}
        self.context = {}
        self.target = 0.0

    def declare_reports(self, round_id, available, k):
        self.target = 0.5 * k / len(self.population)
        return ReportRequest("rbcsf_context", tuple(sorted(available)), 8, False,
                             "one float64 inverse CPU-capacity proxy; upload time is known from replay")

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self.context = {
            key: np.array([item.computation_multiplier, float(key not in self.previous), item.upload_seconds])
            for key, item in candidates.items()
        }
        lower = {}
        for key, context in self.context.items():
            solved = np.linalg.solve(self.design[key], context)
            lower[key] = max(0.0, float(solved @ self.response[key]
                                       - self.exploration * np.sqrt(context @ solved)))
        k = min(len(lower), deadline.client_count_limit)
        priority = sorted(lower, key=lambda key: (-self.queues[key], lower[key], key))
        ranked = []
        for threshold in sorted(set(lower.values())):
            group = tuple(key for key in priority if lower[key] <= threshold)[:k]
            if len(group) == k:
                cost = self.timing_weight * max(lower[key] for key in group) - sum(self.queues[key] for key in group)
                ranked.append((cost, group))
        proposal = min(ranked)[1] if ranked else ()
        return adapt_native_proposal(self.policy_name, proposal, candidates, deadline, metadata_seconds,
                                     {"optimistic_exchange_seconds": lower, "target": self.target,
                                      "queues_before_selection": dict(self.queues)})

    def receive_feedback(self, round_id, feedback):
        self.previous = {item.client_id for item in feedback if item.invited}
        self.queues = {key: max(0.0, queue + self.target - int(key in self.previous))
                       for key, queue in self.queues.items()}
        for item in feedback:
            if item.accepted:
                key = item.client_id
                context = self.context[key]
                self.design[key] += np.outer(context, context)
                self.response[key] += item.duration_seconds * context
        super().receive_feedback(round_id, feedback)

    def _extra_state(self):
        return {"queues": dict(self.queues), "previous": sorted(self.previous), "target": self.target,
                "design": {key: value.tolist() for key, value in self.design.items()},
                "response": {key: value.tolist() for key, value in self.response.items()}}

    def _load_extra_state(self, state):
        self.queues = dict(state["queues"])
        self.previous = set(state["previous"])
        self.target = float(state["target"])
        self.design = {key: np.asarray(value, dtype=float) for key, value in state["design"].items()}
        self.response = {key: np.asarray(value, dtype=float) for key, value in state["response"].items()}
        self.context = {}


def _distances(vectors, others, *, squared):
    left, right = np.stack(vectors).astype(np.float64), np.stack(others).astype(np.float64)
    result = np.maximum((left * left).sum(1)[:, None] + (right * right).sum(1) - 2 * (left @ right.T), 0)
    return result if squared else np.sqrt(result)


def _coverage_order(clients, distances, k):
    nearest = np.full(len(clients), np.inf)
    remaining = list(range(len(clients)))
    order = []
    for _ in range(min(k, len(clients))):
        chosen = min(remaining, key=lambda index: (np.minimum(nearest, distances[:, index]).sum(), index))
        nearest = np.minimum(nearest, distances[:, chosen])
        order.append(clients[chosen])
        remaining.remove(chosen)
    return tuple(order)


class DivFLPolicy(BaselinePolicy):
    """Upstream Euclidean facility-location objective on cached gradient proxies."""

    policy_name = "DIVFL_SHARED_UPLINK"

    def __init__(self, population, seed):
        super().__init__(population, seed)
        self.gradients = {}

    def declare_reports(self, round_id, available, k):
        missing = tuple(sorted(set(available) - self.gradients.keys()))
        return ReportRequest("gradient_probe", missing, 0, True, "cold-start final-layer gradient proxy")

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self.gradients.update(reports)
        clients = sorted(candidates.keys() & self.gradients.keys())
        proposal = ()
        if clients:
            gradients = [self.gradients[key] for key in clients]
            distances = _distances(gradients, gradients, squared=False)
            proposal = _coverage_order(clients, distances, deadline.client_count_limit)
        return adapt_native_proposal(self.policy_name, proposal, candidates, deadline, metadata_seconds,
                                     {"objective": "sum of nearest Euclidean gradient distances",
                                      "cached_candidates": len(clients)})

    def receive_feedback(self, round_id, feedback):
        self.gradients.update({item.client_id: item.gradient for item in feedback if item.gradient is not None})
        super().receive_feedback(round_id, feedback)

    def _extra_state(self):
        return {"gradients": {key: value.tolist() for key, value in self.gradients.items()}}

    def _load_extra_state(self, state):
        self.gradients = {key: np.asarray(value, dtype=np.float32) for key, value in state["gradients"].items()}


class LongFedPolicy(DivFLPolicy):
    """LongFed paired-invitation queues with cached pairwise gradient distances."""

    policy_name = "LONGFED_SHARED_UPLINK"
    epsilon = 0.3
    delta = 0.01
    coverage_weight = 0.8

    def __init__(self, population, seed):
        super().__init__(population, seed)
        self.indices = {key: index for index, key in enumerate(sorted(self.population))}
        self.distances = np.zeros((len(self.population), len(self.population)))
        self.invitations = dict.fromkeys(self.population, 0)
        self.excess = dict.fromkeys(self.population, 0.0)
        self.deficit = dict.fromkeys(self.population, 0.0)
        self.references = {}

    def _refresh(self, gradients, peers):
        if gradients:
            incoming = list(gradients)
            rows = [self.indices[key] for key in incoming]
            columns = [self.indices[key] for key in peers]
            values = _distances(list(gradients.values()), list(peers.values()), squared=True)
            self.distances[np.ix_(rows, columns)] = values
            self.distances[np.ix_(columns, rows)] = values.T
            self.gradients.update(gradients)

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self._refresh(reports, self.gradients | reports)
        clients = sorted(candidates.keys() & self.gradients.keys())
        indices = [self.indices[key] for key in clients]
        distance = self.distances[np.ix_(indices, indices)]
        self.references = {
            key: max((other for other, cost in zip(clients, distance[index], strict=True)
                      if cost <= self.epsilon),
                     key=lambda other: (abs(self.invitations[key] - self.invitations[other]), other))
            for index, key in enumerate(clients)
        }
        proposal = []
        nearest = np.full(len(clients), np.inf)
        remaining = list(range(len(clients)))
        queue_weights = dict.fromkeys(clients, 0.0)
        for key, ref in self.references.items():
            weight = self.excess[key] - self.deficit[key]
            queue_weights[key] += weight
            queue_weights[ref] -= weight
        for _ in range(min(deadline.client_count_limit, len(clients))):
            chosen = min(remaining, key=lambda index: (
                self.coverage_weight * np.minimum(nearest, distance[:, index]).sum()
                + (1 - self.coverage_weight) * queue_weights[clients[index]], index))
            nearest = np.minimum(nearest, distance[:, chosen])
            proposal.append(clients[chosen])
            remaining.remove(chosen)
        return adapt_native_proposal(self.policy_name, proposal, candidates, deadline, metadata_seconds,
                                     {"reference_clients": dict(self.references), "queue_cost": queue_weights,
                                      "epsilon": self.epsilon, "delta": self.delta,
                                      "coverage_weight": self.coverage_weight})

    def receive_feedback(self, round_id, feedback):
        invited = {item.client_id for item in feedback if item.invited}
        for key, ref in self.references.items():
            difference = int(key in invited) - int(ref in invited)
            self.excess[key] = max(0.0, self.excess[key] + difference - self.delta)
            self.deficit[key] = max(0.0, self.deficit[key] - difference - self.delta)
        for key in invited:
            self.invitations[key] += 1
        gradients = {item.client_id: item.gradient for item in feedback if item.gradient is not None}
        self._refresh(gradients, gradients)
        BaselinePolicy.receive_feedback(self, round_id, feedback)

    def _extra_state(self):
        return {**super()._extra_state(), "distances": self.distances.tolist(),
                "invitations": dict(self.invitations), "excess": dict(self.excess), "deficit": dict(self.deficit)}

    def _load_extra_state(self, state):
        super()._load_extra_state(state)
        self.distances = np.asarray(state["distances"], dtype=float)
        self.invitations = dict(state["invitations"])
        self.excess, self.deficit = dict(state["excess"]), dict(state["deficit"])
        self.references = {}


EXTENDED_POLICIES = {"fedcsga": FedCSGAPolicy, "divfl": DivFLPolicy, "rbcsf": RBCSFPolicy, "longfed": LongFedPolicy}
