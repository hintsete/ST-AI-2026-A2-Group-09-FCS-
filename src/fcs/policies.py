"""Reference scheduling policies and reproducible completion stress."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .accounting import PreparedAccountingRound
from .reproducibility import keyed_seed
from .rounds import PublicRoundObservations, RandomOrderFeasibleAdmission, evaluate_group_feasibility


@dataclass(frozen=True)
class GreedyPlan:
    client_ids: tuple[str, ...]

    def to_dict(self, population):
        return {"policy_name": "fedcs_greedy", "sampled_group_client_ids": list(self.client_ids)}


class FedCSGreedyPlanner:
    """Adapt minimum incremental round duration to the shared simulator constraints."""

    policy_name = "fedcs_greedy"
    objective_description = "Greedily minimize incremental modeled completion time"

    def plan_round(self, round_id, observations, prepared, **limits):
        group = []
        candidates = [client for client in observations.client_ids if observations.clients[client].individually_feasible]
        while candidates and len(group) < limits["clients_per_round"]:
            options = []
            for client in candidates:
                result = evaluate_group_feasibility(tuple(sorted([*group, client])), observations, **limits)
                if result.feasible:
                    options.append((result.reserved_completion_seconds, client))
            if not options:
                break
            _, selected = min(options)
            group.append(selected)
            candidates.remove(selected)
        return GreedyPlan(tuple(sorted(group)))


@dataclass(frozen=True)
class RandomFeasiblePlan:
    client_ids: tuple[str, ...]
    scan_order: tuple[str, ...]
    seed: int
    deficits: np.ndarray
    estimates: np.ndarray

    def to_dict(self, population: Sequence[str]) -> dict[str, Any]:
        return {
            "policy_name": "RANDOM_FEASIBLE",
            "canonical_upload_order": "sorted_client_ids",
            "random_scan_order": list(self.scan_order),
            "sampled_group_client_ids": list(self.client_ids),
            "execution_seed": self.seed,
            "deficits_including_current_request": {
                client: float(self.deficits[index]) for index, client in enumerate(population)
            },
            "pre_decision_acceptance_estimates": {
                client: float(self.estimates[index]) for index, client in enumerate(population)
            },
            "archive": None,
            "initial_objective": None,
            "final_objective": None,
            "solver_converged": None,
            "archive_restricted_optimality_gap": None,
            "planner_runtime_seconds": 0.0,
        }


class RandomFeasiblePlanner:
    """Random feasible selection with canonical execution order."""

    def __init__(self, root_seed: int) -> None:
        self.root_seed = root_seed

    def plan_round(
        self,
        round_id: int,
        observations: PublicRoundObservations,
        prepared: PreparedAccountingRound,
        *,
        clients_per_round: int,
        upload_window_seconds: float,
        round_period_seconds: float,
    ) -> RandomFeasiblePlan:
        seed = keyed_seed("phase6-random-feasible", self.root_seed, round_id)
        eligible = [
            client for client in observations.client_ids if observations.clients[client].eligible
        ]
        result = RandomOrderFeasibleAdmission(seed).admit(
            eligible,
            {client: observations.clients[client].reserved_upload_seconds for client in eligible},
            count_limit=clients_per_round,
            upload_window_seconds=upload_window_seconds,
        )
        selected = tuple(sorted(result.admitted))
        feasibility = evaluate_group_feasibility(
            selected,
            observations,
            clients_per_round=clients_per_round,
            upload_window_seconds=upload_window_seconds,
            round_period_seconds=round_period_seconds,
        )
        if not feasibility.feasible:
            raise RuntimeError("Canonical random-feasible group failed timing revalidation")
        deficits = np.asarray([
            prepared.clients[client]["balance_including_request_before_outcome"]
            for client in observations.client_ids
        ], dtype=np.float64)
        estimates = np.asarray([
            prepared.clients[client]["prior_acceptance_estimator"]["ewma_acceptance_estimate"]
            for client in observations.client_ids
        ], dtype=np.float64)
        return RandomFeasiblePlan(selected, result.scan_order, seed, deficits, estimates)


class CompletionStress:
    """Synthetic completion failures keyed to client and opportunity."""

    profile_values = (0.95, 0.60, 0.25)

    def __init__(self, client_ids: Sequence[str], seed: int) -> None:
        self.seed = int(seed)
        shuffled = list(client_ids)
        np.random.default_rng(keyed_seed("phase6-controlled-profile-map", seed)).shuffle(shuffled)
        self._hidden = {
            client: self.profile_values[index % len(self.profile_values)]
            for index, client in enumerate(shuffled)
        }
        self.identity = {
            "provider_kind": "artificial_controlled_completion_stress",
            "measured_trace": False,
            "profile_values": list(self.profile_values),
        }

    def outcome(self, client_id: str, opportunity: int) -> bool:
        draw_seed = keyed_seed(
            "phase6-controlled-outcome", self.seed, client_id, int(opportunity)
        )
        return bool(np.random.default_rng(draw_seed).random() < self._hidden[client_id])

    def mapping_record(self) -> dict[str, Any]:
        return {
            "mapping_seed": self.seed,
            "assignment_rule": "seeded permutation then cyclic (0.95,0.60,0.25)",
            "hidden_profile_assignment": dict(self._hidden),
        }