"""Source-audited Revision Phase 3A baseline policy adapters."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .reproducibility import keyed_seed
from .deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group


@dataclass(frozen=True)
class BaselineClient:
    client_id: str
    num_examples: int
    compute_seconds: float
    upload_seconds: float
    computation_multiplier: float = 1.0

    @property
    def duration(self) -> float:
        return self.compute_seconds + self.upload_seconds

    def validate(self) -> None:
        if not self.client_id or self.num_examples <= 0:
            raise ValueError("client identity and examples must be positive")
        values = (self.compute_seconds, self.upload_seconds, self.computation_multiplier)
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("client resource values must be finite and nonnegative")
        if self.computation_multiplier == 0:
            raise ValueError("computation multiplier must be positive")


@dataclass(frozen=True)
class ReportRequest:
    kind: str
    client_ids: tuple[str, ...]
    payload_bytes_each: int
    requires_current_model: bool
    detail: str


@dataclass(frozen=True)
class PolicyFeedback:
    client_id: str
    invited: bool
    accepted: bool
    status: str
    duration_seconds: float
    loss_squared_sum: float | None = None
    loss_observations: int = 0
    mean_loss: float | None = None

    @property
    def rms_loss(self) -> float | None:
        if self.loss_squared_sum is None or self.loss_observations <= 0:
            return None
        value = self.loss_squared_sum / self.loss_observations
        return math.sqrt(value) if math.isfinite(value) and value >= 0 else None


@dataclass(frozen=True)
class BaselineDecision:
    policy_name: str
    native_proposal: tuple[str, ...]
    final_group: tuple[str, ...]
    excluded: Mapping[str, tuple[str, ...]]
    evidence: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "native_proposal": list(self.native_proposal),
            "final_group": list(self.final_group),
            "canonical_upload_order": "sorted_client_ids",
            "excluded": {client: list(reasons) for client, reasons in self.excluded.items()},
            "evidence": dict(self.evidence),
        }


def adapt_native_proposal(
    policy_name: str,
    proposal: Sequence[str],
    clients: Mapping[str, BaselineClient],
    deadline: DeadlineConfig,
    metadata_seconds: float,
    evidence: Mapping[str, Any],
) -> BaselineDecision:
    """One deterministic priority-preserving feasibility scan; never random repair."""
    accepted: list[str] = []
    excluded: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    resources = {
        key: ResourceReservation(key, True, value.compute_seconds, value.upload_seconds)
        for key, value in clients.items()
    }
    for client in proposal:
        if client in seen:
            excluded[client] = ("duplicate_native_proposal",)
            continue
        seen.add(client)
        if client not in clients:
            excluded[client] = ("not_current_candidate",)
            continue
        candidate = tuple(sorted((*accepted, client)))
        fit = evaluate_deadline_group(
            candidate, resources, deadline, metadata_seconds=metadata_seconds
        )
        if fit.feasible:
            accepted.append(client)
        else:
            excluded[client] = fit.reasons
    final = tuple(sorted(accepted))
    final_fit = evaluate_deadline_group(final, resources, deadline, metadata_seconds=metadata_seconds)
    if not final_fit.feasible:
        raise RuntimeError("baseline adapter emitted an infeasible group")
    return BaselineDecision(policy_name, tuple(proposal), final, excluded, evidence)


class BaselinePolicy:
    policy_name = "BASELINE"

    def __init__(self, population: Sequence[BaselineClient], seed: int) -> None:
        if len({client.client_id for client in population}) != len(population):
            raise ValueError("baseline population IDs must be unique")
        for client in population:
            client.validate()
        self.population = {client.client_id: client for client in population}
        self.seed = int(seed)
        self.decision_count = 0

    def declare_reports(self, round_id: int, available: Sequence[str], k: int) -> ReportRequest:
        return ReportRequest("none", (), 0, False, "no pre-decision reports")

    def prepare_selection(
        self,
        round_id: int,
        candidates: Mapping[str, BaselineClient],
        reports: Mapping[str, float],
        deadline: DeadlineConfig,
        metadata_seconds: float,
    ) -> BaselineDecision:
        raise NotImplementedError

    def receive_feedback(self, round_id: int, feedback: Sequence[PolicyFeedback]) -> None:
        self.decision_count += 1

    def _extra_state(self) -> dict[str, Any]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "policy_name": self.policy_name,
            "seed": self.seed,
            "decision_count": self.decision_count,
            "population": [asdict(self.population[key]) for key in sorted(self.population)],
            "extra": self._extra_state(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("policy_name") != self.policy_name or int(state.get("seed")) != self.seed:
            raise ValueError("policy state identity mismatch")
        self.decision_count = int(state["decision_count"])
        self._load_extra_state(state.get("extra", {}))

    def _load_extra_state(self, state: Mapping[str, Any]) -> None:
        if state:
            raise ValueError("unexpected policy state")


class RandomFeasiblePolicy(BaselinePolicy):
    policy_name = "RANDOM_FEASIBLE"

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        rng = np.random.default_rng(keyed_seed("revision-phase3a-random", self.seed, round_id))
        order = list(sorted(candidates))
        rng.shuffle(order)
        return adapt_native_proposal(
            self.policy_name, order, candidates, deadline, metadata_seconds,
            {"selection": "seeded random feasible scan", "seed_domain_round": round_id},
        )


class FedCSPolicy(BaselinePolicy):
    policy_name = "FEDCS_SOURCE_ADAPTATION"

    def declare_reports(self, round_id, available, k):
        return ReportRequest(
            "fedcs_resource", tuple(sorted(available)), 16, False,
            "two float64 current compute/upload values; common header added by runner",
        )

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        remaining = set(candidates)
        order: list[str] = []
        theta = 0.0
        steps = []
        while remaining:
            ranked = []
            for client in remaining:
                item = candidates[client]
                # T_ud is zero because this replay has no downstream profile.
                incremental = item.upload_seconds + max(0.0, item.compute_seconds - theta)
                ranked.append((incremental, client))
            incremental, chosen = min(ranked)
            item = candidates[chosen]
            order.append(chosen)
            theta = max(theta, item.compute_seconds)
            steps.append({"client": chosen, "incremental_seconds": incremental, "theta": theta})
            remaining.remove(chosen)
        return adapt_native_proposal(
            self.policy_name, order, candidates, deadline, metadata_seconds,
            {"algorithm": "FedCS Algorithm 3", "distribution_seconds": 0.0,
             "aggregation_seconds": 0.0, "steps": steps},
        )


@dataclass
class OortArm:
    reward: float
    duration: float
    time_stamp: int = 0
    count: int = 0
    status: bool = True


class OortPolicy(BaselinePolicy):
    policy_name = "OORT_FEDSCALE_PORT"
    # The published study skipped explored clients whose stored reward was zero, so
    # a client whose whole round failed could never be exploited again. FedScale
    # scores every client with count > 0; the revision subclass turns this off.
    require_positive_reward = True

    def __init__(self, population, seed, *, exploration=0.9, exploration_decay=0.98,
                 exploration_min=0.3, round_threshold=30.0, round_penalty=2.0,
                 clip_bound=0.9, cut_off_util=0.05, sample_window=5,
                 pacer_step=20, pacer_delta=5.0):
        super().__init__(population, seed)
        self.exploration = exploration
        self.exploration_decay = exploration_decay
        self.exploration_min = exploration_min
        self.round_threshold = round_threshold
        self.round_penalty = round_penalty
        self.clip_bound = clip_bound
        self.cut_off_util = cut_off_util
        self.sample_window = sample_window
        self.pacer_step = pacer_step
        self.pacer_delta = pacer_delta
        self.arms = {key: OortArm(float(value.num_examples), value.duration) for key, value in self.population.items()}
        self.unexplored = set(self.population)
        self.exploit_history: list[float] = []
        self.explore_history: list[float] = []
        self._last_exploit: tuple[str, ...] = ()
        self._last_explore: tuple[str, ...] = ()
        self.successful_clients: set[str] = set()

    @staticmethod
    def statistical_utility(num_examples: int, loss_squared_sum: float, observations: int) -> float:
        if num_examples <= 0 or observations <= 0 or not math.isfinite(loss_squared_sum) or loss_squared_sum < 0:
            raise ValueError("invalid Oort loss second moment")
        return num_examples * math.sqrt(loss_squared_sum / observations)

    def _pacer(self, round_id: int) -> None:
        exploit_values = [self.arms[key].reward for key in self._last_exploit
                          if key in self.successful_clients]
        explore_values = [self.arms[key].reward for key in self._last_explore
                          if key in self.successful_clients]
        exploit = sum(exploit_values) / (1e-4 + len(exploit_values))
        explore = sum(explore_values) / (1e-4 + len(explore_values))
        self.exploit_history.append(exploit)
        self.explore_history.append(explore)
        self.successful_clients = set()
        if round_id >= 2 * self.pacer_step and round_id % self.pacer_step == 0:
            older = sum(self.exploit_history[-2*self.pacer_step:-self.pacer_step])
            current = sum(self.exploit_history[-self.pacer_step:])
            if abs(current - older) <= older * .1:
                self.round_threshold = min(100.0, self.round_threshold + self.pacer_delta)
            elif abs(current - older) >= older * 5:
                self.round_threshold = max(self.pacer_delta, self.round_threshold - self.pacer_delta)

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self._pacer(round_id)
        # FedScale's explicit feasible-client path filters by the supplied live
        # set, not by the stored status flag.  Preserve that behavior here.
        ids = sorted(candidates)
        if not ids:
            return adapt_native_proposal(self.policy_name, (), candidates, deadline, metadata_seconds,
                                         {"exploration": self.exploration, "empty": True})
        durations = sorted(arm.duration for arm in self.arms.values())
        index = min(int(len(durations) * self.round_threshold / 100), len(durations) - 1)
        preferred = durations[index] if self.round_threshold < 100 else math.inf
        played = [key for key in ids if self.arms[key].count > 0
                  and (self.arms[key].reward > 0 or not self.require_positive_reward)]
        rewards = sorted(self.arms[key].reward for key in played)
        clip = rewards[min(int(len(rewards) * self.clip_bound), len(rewards)-1)] if rewards else 1.0
        low = rewards[0] * .999 if rewards else 0.0
        span = max((rewards[-1] - low) if rewards else 0.0, 1e-4)
        scores: dict[str, float] = {}
        for key in played:
            arm = self.arms[key]
            timestamp = max(arm.time_stamp, 1)
            score = (min(arm.reward, clip) - low) / span + math.sqrt(.1 * math.log(max(round_id, 1)) / timestamp)
            if arm.duration > preferred:
                score *= (preferred / max(1e-4, arm.duration)) ** self.round_penalty
            scores[key] = abs(score)
        self.exploration = max(self.exploration * self.exploration_decay, self.exploration_min)
        k = deadline.client_count_limit
        explore_len = min(int(k * self.exploration), len([key for key in ids if key in self.unexplored]))
        exploit_len = min(k - explore_len, len(scores))
        rng = np.random.default_rng(keyed_seed("revision-phase3a-oort", self.seed, round_id))
        exploit: list[str] = []
        if exploit_len:
            ranked = sorted(scores, key=lambda key: (-scores[key], key))
            cutoff_index = min(exploit_len, len(ranked)-1)
            cutoff = scores[ranked[cutoff_index]] * self.cut_off_util
            pool = [key for key in ranked if scores[key] >= cutoff]
            weights = np.asarray([scores[key] for key in pool], dtype=np.float64)
            if not self.require_positive_reward:
                weights = np.maximum(weights, 1e-12)
            weights = weights / weights.sum()
            exploit = list(rng.choice(pool, size=exploit_len, replace=False, p=weights))
        unexplored = [key for key in ids if key in self.unexplored and key not in exploit]
        init_scores = {}
        for key in unexplored:
            value = self.arms[key].reward
            if self.arms[key].duration > preferred:
                value *= (preferred / max(1e-4, self.arms[key].duration)) ** self.round_penalty
            init_scores[key] = value
        window = sorted(init_scores, key=lambda key: (-init_scores[key], key))[:self.sample_window * max(explore_len, 1)]
        explore: list[str] = []
        if explore_len and window:
            weights = np.asarray([init_scores[key] for key in window], dtype=np.float64)
            weights = weights / weights.sum()
            explore = list(rng.choice(window, size=min(explore_len, len(window)), replace=False, p=weights))
        # The pinned author selector returns exploration clients first.
        proposal = self._complete_proposal(tuple(explore + exploit), scores, init_scores)
        self._last_exploit, self._last_explore = tuple(exploit), tuple(explore)
        return adapt_native_proposal(
            self.policy_name, proposal, candidates, deadline, metadata_seconds,
            {"scores": scores, "preferred_duration": preferred,
             "exploration": self.exploration, "exploit": exploit, "explore": explore,
             "round_threshold": self.round_threshold},
        )

    def _complete_proposal(self, native, scores, init_scores):
        return native

    def receive_feedback(self, round_id, feedback):
        accepted_rewards = []
        for item in feedback:
            if item.invited and item.accepted:
                if item.rms_loss is None:
                    raise ValueError("accepted Oort feedback requires a genuine loss second moment")
                accepted_rewards.append(item.rms_loss * self.population[item.client_id].num_examples)
        round_mean_reward = sum(accepted_rewards) / max(1, len(accepted_rewards))
        for item in feedback:
            if not item.invited:
                continue
            arm = self.arms[item.client_id]
            arm.status = True
            if item.accepted:
                arm.reward = item.rms_loss * self.population[item.client_id].num_examples
            else:
                arm.reward = round_mean_reward
            arm.duration = item.duration_seconds
            arm.time_stamp = round_id
            arm.count += 1
            self.unexplored.discard(item.client_id)
            self.successful_clients.add(item.client_id)
        super().receive_feedback(round_id, feedback)

    def _extra_state(self):
        return {"exploration": self.exploration, "round_threshold": self.round_threshold,
                "arms": {key: asdict(value) for key, value in self.arms.items()},
                "unexplored": sorted(self.unexplored), "exploit_history": self.exploit_history,
                "explore_history": self.explore_history,
                "last_exploit": list(self._last_exploit), "last_explore": list(self._last_explore),
                "successful_clients": sorted(self.successful_clients)}

    def _load_extra_state(self, state):
        self.exploration = float(state["exploration"])
        self.round_threshold = float(state["round_threshold"])
        self.arms = {key: OortArm(**value) for key, value in state["arms"].items()}
        self.unexplored = set(state["unexplored"])
        self.exploit_history = list(state["exploit_history"])
        self.explore_history = list(state["explore_history"])
        self._last_exploit = tuple(state["last_exploit"])
        self._last_explore = tuple(state["last_explore"])
        self.successful_clients = set(state["successful_clients"])


class PowerOfChoicePolicy(BaselinePolicy):
    policy_name = "POWER_OF_CHOICE_POW_D"

    def __init__(self, population, seed, d_multiplier: int = 2):
        super().__init__(population, seed)
        if d_multiplier <= 0:
            raise ValueError("d multiplier must be positive")
        self.d_multiplier = d_multiplier
        self._report_targets: dict[int, tuple[str, ...]] = {}

    def _proposal_limit(self, deadline):
        return deadline.client_count_limit

    def declare_reports(self, round_id, available, k):
        ids = sorted(set(available))
        d = min(self.d_multiplier * k, len(ids))
        if d:
            weights = np.asarray([self.population[key].num_examples for key in ids], dtype=np.float64)
            weights /= weights.sum()
            rng = np.random.default_rng(keyed_seed("revision-phase3a-powd-candidates", self.seed, round_id))
            selected = tuple(rng.choice(ids, size=d, replace=False, p=weights))
        else:
            selected = ()
        self._report_targets[round_id] = selected
        return ReportRequest("current_full_loss", selected, 8, True,
                             "one float64 full empirical current loss; common header added by runner")

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        targets = self._report_targets.get(round_id, ())
        valid = []
        for position, key in enumerate(targets):
            value = reports.get(key)
            if key in candidates and value is not None and math.isfinite(value) and value >= 0:
                valid.append((-float(value), position, key))
        valid.sort()
        proposal = tuple(key for _, _, key in valid[:self._proposal_limit(deadline)])
        return adapt_native_proposal(
            self.policy_name, proposal, candidates, deadline, metadata_seconds,
            {"d": len(targets), "candidate_sample": list(targets),
             "current_losses": {key: reports[key] for key in proposal}},
        )

    def _extra_state(self):
        return {"d_multiplier": self.d_multiplier,
                "report_targets": {str(key): list(value) for key, value in self._report_targets.items()}}

    def _load_extra_state(self, state):
        self.d_multiplier = int(state["d_multiplier"])
        self._report_targets = {int(key): tuple(value) for key, value in state["report_targets"].items()}


class FedFair3SelectionPolicy(BaselinePolicy):
    policy_name = "FEDFAIR3_SELECTION_ADAPTATION"

    def __init__(self, population, seed, beta: float = 2.0, cold_start_rms: float = 1.0):
        super().__init__(population, seed)
        self.beta = beta
        self.rms_loss = {key: cold_start_rms for key in self.population}
        self.invitations = {key: 0 for key in self.population}

    gamma_resolution = "one iff client has a prior dispatched invitation"

    def _prioritised(self, client):
        return self.invitations[client] > 0

    def _proposal_size(self, deadline, candidate_count):
        return min(deadline.client_count_limit, candidate_count)

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        utility = {}
        preferred = deadline.service_deadline_seconds
        for key, item in candidates.items():
            base = item.num_examples * self.rms_loss[key]
            if item.duration > preferred:
                factor = (preferred / item.duration) ** self.beta
            else:
                compute_power = 1.0 / item.computation_multiplier
                energy_proxy = 1.0
                round_duration = max(item.duration, 1e-12)
                resource_priority = compute_power * item.num_examples / (energy_proxy * round_duration)
                factor = resource_priority if self._prioritised(key) else 1.0
            utility[key] = base * factor
        ids = sorted(utility)
        k = self._proposal_size(deadline, len(ids))
        proposal: tuple[str, ...] = ()
        probabilities = {}
        if k:
            weights = np.asarray([utility[key] for key in ids], dtype=np.float64)
            if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
                raise ValueError("invalid FedFair3 utility")
            weights /= weights.sum()
            probabilities = {key: float(value) for key, value in zip(ids, weights)}
            rng = np.random.default_rng(keyed_seed("revision-phase3a-fedfair3", self.seed, round_id))
            proposal = tuple(rng.choice(ids, size=k, replace=False, p=weights))
        return adapt_native_proposal(
            self.policy_name, proposal, candidates, deadline, metadata_seconds,
            {"utility": utility, "probability": probabilities, "beta": self.beta,
             "aggregation_deviation": "paper q-fair weights omitted; shared accepted-only FedAvg retained",
             "gamma_resolution": self.gamma_resolution},
        )

    def receive_feedback(self, round_id, feedback):
        for item in feedback:
            if item.invited:
                self.invitations[item.client_id] += 1
            if item.accepted:
                if item.rms_loss is None:
                    raise ValueError("accepted FedFair3 feedback requires genuine loss second moment")
                self.rms_loss[item.client_id] = item.rms_loss
        super().receive_feedback(round_id, feedback)

    def _extra_state(self):
        return {"beta": self.beta, "rms_loss": self.rms_loss, "invitations": self.invitations}

    def _load_extra_state(self, state):
        self.beta = float(state["beta"])
        self.rms_loss = {key: float(value) for key, value in state["rms_loss"].items()}
        self.invitations = {key: int(value) for key, value in state["invitations"].items()}


POLICIES = {
    "random": RandomFeasiblePolicy,
    "fedcs": FedCSPolicy,
    "oort": OortPolicy,
    "powd": PowerOfChoicePolicy,
    "fedfair3": FedFair3SelectionPolicy,
}


def create_baseline_policy(name: str, population: Sequence[BaselineClient], seed: int) -> BaselinePolicy:
    try:
        return POLICIES[name](population, seed)
    except KeyError as error:
        raise ValueError(f"unknown baseline policy: {name}") from error
