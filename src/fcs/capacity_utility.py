"""Joint learning and system utility with witnessed operational targets."""

from dataclasses import dataclass, replace
from math import comb, isfinite
from time import perf_counter

import numpy as np

from .ga import decode_chromosome, run_bounded_ga
from .rounds import evaluate_group_feasibility, iter_feasible_groups
from .planner import ArchiveGroup, GroupArchive, build_group_archive, group_membership, solve_archive_mixture
from .reproducibility import keyed_seed


@dataclass(frozen=True)
class CapacityUtilityPlan:
    client_ids: tuple[str, ...]
    record: dict

    def to_dict(self, population):
        return dict(self.record)


class CapacityUtilityScheduler:
    policy_name = "capacity_utility"
    objective_description = "Blend a raw-target capacity solution with accepted-shortfall and learning-duration optimization"

    def __init__(self, config, archive_root_seed, execution_root_seed, *,
                 candidate_ga_config=None, capacity_share=0.75, learning_weight=0.1,
                 duration_weight=0.02, loss_decay_rounds=12, exact_group_limit=160,
                 fixed_acceptance=None, history="accepted", class_count=62):
        if not 0 < capacity_share < 1 or loss_decay_rounds < 1 or exact_group_limit < 1:
            raise ValueError("Invalid capacity blend, loss history horizon or exact-search limit")
        if any(not isfinite(value) or value < 0 for value in (learning_weight, duration_weight)):
            raise ValueError("Utility weights must be finite and nonnegative")
        if fixed_acceptance is not None and not 0 < fixed_acceptance <= 1:
            raise ValueError("Fixed acceptance must be in (0, 1]")
        if history not in {"accepted", "invited"}:
            raise ValueError("Expected accepted or invited participation history")
        if type(class_count) is not int or class_count < 2:
            raise ValueError("Utility normalization requires at least two output classes")
        self.config = config
        self.archive_root_seed = archive_root_seed
        self.execution_root_seed = execution_root_seed
        self.candidate_ga_config = candidate_ga_config
        self.capacity_share = capacity_share
        self.learning_weight = learning_weight
        self.duration_weight = duration_weight
        self.loss_decay_rounds = loss_decay_rounds
        self.exact_group_limit = exact_group_limit
        self.fixed_acceptance = fixed_acceptance
        self.history = history
        self.loss_normalizer = np.log(class_count)
        self.operational_requests = {}
        self.loss_history = {}
        self.last_round = 0

    def _archive(self, round_id, observations, prepared, estimates, limits):
        seed = keyed_seed("revised-archive", self.archive_root_seed, round_id)
        feasible = tuple(sorted(client for client in observations.client_ids
                                if observations.clients[client].individually_feasible))
        max_size = min(len(feasible), limits["clients_per_round"])
        if sum(comb(len(feasible), size) for size in range(max_size + 1)) <= self.exact_group_limit:
            groups = tuple(
                ArchiveGroup.from_feasibility(group, ("exact",), feasibility)
                for group, feasibility in iter_feasible_groups(feasible, observations, **limits)
            )
            return GroupArchive(groups, feasible, seed, 0), "exact", 0
        archive = build_group_archive(
            observations, prepared, **limits, archive_seed=seed, estimate_overrides=estimates,
            random_greedy_passes=self.config.random_greedy_passes,
            max_archive_size=self.config.max_archive_size,
        )
        ga = self.candidate_ga_config
        if ga is None or not ga.enabled or len(archive.groups) >= self.config.max_archive_size:
            return archive, "greedy_candidates", 0
        prices = {client: estimates[client] * (1 + self._learning_value(client, round_id))
                  for client in feasible}
        ga_seed = keyed_seed("revised-candidate-ga", seed)
        result = run_bounded_ga(
            feasible, prices, observations, [group.client_ids for group in archive.groups],
            config=ga, seed=ga_seed, fitness_request_budget=ga.max_fitness_requests_per_round, **limits,
        )
        retained = {group.client_ids for group in archive.groups}
        additions = []
        for chromosome in sorted(result.chromosomes, key=lambda bits: (-result.scores[bits], bits)):
            group = decode_chromosome(chromosome, feasible)
            if group in retained:
                continue
            if len(additions) >= min(ga.new_groups_per_pass, self.config.max_archive_size - len(retained)):
                break
            fit = evaluate_group_feasibility(group, observations, **limits)
            if not fit.feasible:
                raise RuntimeError("Candidate GA proposed an infeasible group")
            additions.append(ArchiveGroup.from_feasibility(group, ("candidate_ga",), fit))
        return replace(archive, groups=(*archive.groups, *additions)), "ga_candidates", result.fitness_requests

    def _learning_value(self, client, round_id):
        if client not in self.loss_history:
            return 1.0
        observed_round, loss = self.loss_history[client]
        reliability = 2 ** (-(round_id - observed_round) / self.loss_decay_rounds)
        # Regress stale training-only observations toward the common cold-start prior.
        return 1 + reliability * (np.clip(loss / self.loss_normalizer, 0, 2) - 1)

    def plan_round(self, round_id, observations, prepared, **limits):
        if round_id != self.last_round + 1 or prepared.round_id != round_id:
            raise ValueError("Revised planner requires consecutive committed outcomes")
        clients = observations.client_ids
        estimates = {
            client: float(self.fixed_acceptance if self.fixed_acceptance is not None else
                          prepared.clients[client]["prior_acceptance_estimator"]["ewma_acceptance_estimate"])
            for client in clients
        }
        archive, search, requests = self._archive(round_id, observations, prepared, estimates, limits)
        membership = group_membership(clients, archive.groups)
        exploration = archive.exploration_distribution()
        duration = np.asarray([group.reserved_completion_seconds for group in archive.groups])
        service = np.asarray(list(estimates.values()))[:, None] * membership
        raw = np.asarray([prepared.clients[client]["current_request"] for client in clients])
        capacity_started = perf_counter()
        capacity = solve_archive_mixture(service, raw, exploration, replace(self.config, lambda_service=0))
        capacity_seconds = perf_counter() - capacity_started
        reference_targets = np.minimum(raw, capacity.predicted_service)
        credit_field = "accepted_contributions" if self.history == "accepted" else "invitations"
        deficit = np.asarray([
            self.operational_requests.get(client, 0.0) + reference_targets[i]
            - prepared.clients[client]["prior_counters"][credit_field]
            for i, client in enumerate(clients)
        ])
        utility = np.asarray([self._learning_value(client, round_id) for client in clients])
        rewards = (
            self.learning_weight * (utility @ service)
            - self.duration_weight * duration / max(limits["upload_window_seconds"], 1e-12)
        ) / len(clients)
        if self.history == "invited":
            rewards += self.config.lambda_service * service.sum(axis=0) / len(clients)
        utility_started = perf_counter()
        learning = solve_archive_mixture(
            membership if self.history == "invited" else service, deficit, exploration,
            replace(self.config, lambda_service=0) if self.history == "invited" else self.config,
            initial_weights=capacity.optimized_weights, group_rewards=rewards,
        )
        utility_seconds = perf_counter() - utility_started
        utility_service = service @ learning.final_probabilities
        protected = self.capacity_share * reference_targets
        constrained = utility_service < protected
        learning_share = 1.0
        if np.any(constrained):
            capacity_service = capacity.predicted_service[constrained]
            allowable = (capacity_service - protected[constrained]) / (capacity_service - utility_service[constrained])
            learning_share = float(np.clip(allowable.min(), 0.0, 1.0))
        q = (1 - learning_share) * capacity.final_probabilities + learning_share * learning.final_probabilities
        expected = service @ q
        targets = np.minimum(raw, expected)
        if np.any(targets + 1e-10 < self.capacity_share * reference_targets):
            raise RuntimeError("Executed mixture violates the reserved capacity share")
        execution_seed = keyed_seed("revised-execution", self.execution_root_seed, round_id)
        selected = archive.groups[int(np.random.default_rng(execution_seed).choice(len(q), p=q))].client_ids
        return CapacityUtilityPlan(selected, {
            "policy_name": self.policy_name, "candidate_search": search, "archive": archive.to_dict(),
            "candidate_ga_fitness_requests": requests,
            "learning_mixture_share": learning_share,
            "execution_seed": execution_seed, "final_execution_probabilities": q.tolist(),
            "capacity_reference_probabilities": capacity.final_probabilities.tolist(),
            "capacity_solver_converged": capacity.converged, "utility_solver_converged": learning.converged,
            "capacity_solver_runtime_seconds": capacity_seconds, "utility_solver_runtime_seconds": utility_seconds,
            "solver_runtime_seconds": capacity_seconds + utility_seconds,
            "history": self.history, "estimated_acceptance": estimates,
            "learning_value": dict(zip(clients, utility.tolist(), strict=True)),
            "raw_request": dict(zip(clients, raw.tolist(), strict=True)),
            "capacity_reference_target": dict(zip(clients, reference_targets.tolist(), strict=True)),
            "protected_operational_target": dict(zip(clients, protected.tolist(), strict=True)),
            "operational_request": dict(zip(clients, targets.tolist(), strict=True)),
            "withheld_request": dict(zip(clients, (raw - targets).tolist(), strict=True)),
            "estimated_service": dict(zip(clients, expected.tolist(), strict=True)),
            "utility_group_reward": rewards.tolist(),
        })

    def observe_result(self, round_id, plan, accepted):
        if round_id != self.last_round + 1:
            raise ValueError("Revised planner outcome has already been committed or is out of order")
        for client, request in plan.record["operational_request"].items():
            self.operational_requests[client] = self.operational_requests.get(client, 0.0) + request
        for update in accepted:
            self.loss_history[update.client_id] = (round_id, update.mean_training_loss)
        self.last_round = round_id
