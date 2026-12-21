"""Participation participation accounting and conditional acceptance estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .rounds import PublicRoundObservations

VALID_ESTIMATOR_STATUSES = (
    "success",
    "availability_failed",
    "controlled_completion_failed",
    "deadline_missed",
    "dropout",
)
ATTEMPT_STATUSES = (
    "success",
    "availability_failed",
    "controlled_completion_failed",
    "deadline_missed",
    "dropout",
    "training_failed",
)
NON_ATTEMPT_STATUSES = (
    "not_eligible",
    "trace_exhausted",
    "capacity_rejected",
    "planner_not_selected",
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _validate_probability(name: str, value: float, *, positive: bool = False) -> float:
    value = float(value)
    lower_ok = value > 0 if positive else value >= 0
    if not math.isfinite(value) or not lower_ok or value > 1:
        interval = "(0,1]" if positive else "[0,1]"
        raise ValueError(f"{name} must be in {interval}")
    return value


@dataclass(frozen=True)
class PreparedAccountingRound:
    round_id: int
    clients: Mapping[str, Mapping[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_id,
            "clients": {client: _plain(record) for client, record in self.clients.items()},
        }


def _initial_client_state(p0: float) -> dict[str, Any]:
    return {
        "available_opportunities": 0,
        "individually_feasible_opportunities": 0,
        "invitations": 0,
        "accepted_contributions": 0,
        "unsuccessful_attempts": 0,
        "unsuccessful_attempts_by_reason": {},
        "accumulated_requests": 0.0,
        "signed_balance": 0.0,
        "estimator_observation_count": 0,
        "estimator_accepted_observations": 0,
        "estimator_unsuccessful_observations": 0,
        "empirical_acceptance_rate": None,
        "ewma_acceptance_estimate": p0,
        "last_estimator_observation_round": None,
        "estimator_excluded_attempts_by_reason": {},
    }


class ParticipationLedger:
    """Atomic completed-round accounting over a fixed client population."""

    def __init__(
        self,
        client_ids: Sequence[str],
        *,
        request_rate: float,
        estimator_p0: float = 0.5,
        estimator_alpha: float = 0.2,
    ) -> None:
        if not client_ids or len(set(client_ids)) != len(client_ids):
            raise ValueError("client_ids must be non-empty and unique")
        self.client_ids = tuple(client_ids)
        self.request_rate = _validate_probability("request_rate", request_rate)
        self.estimator_p0 = _validate_probability("estimator_p0", estimator_p0)
        self.estimator_alpha = _validate_probability(
            "estimator_alpha", estimator_alpha, positive=True
        )
        self.last_completed_round = 0
        self._clients = {
            client_id: _initial_client_state(self.estimator_p0)
            for client_id in self.client_ids
        }

    def prepare_round(
        self, round_id: int, observations: PublicRoundObservations
    ) -> PreparedAccountingRound:
        expected = self.last_completed_round + 1
        if round_id != expected:
            raise ValueError(f"Expected round {expected}, got {round_id}")
        if tuple(observations.client_ids) != self.client_ids:
            raise ValueError("Accounting observations do not match fixed client population/order")
        if set(observations.clients) != set(self.client_ids):
            raise ValueError("Accounting observations do not cover fixed client population")

        prepared: dict[str, Mapping[str, Any]] = {}
        for client_id in self.client_ids:
            observation = observations.clients[client_id]
            state = self._clients[client_id]
            available = int(observation.eligible)
            feasible = int(observation.individually_feasible)
            if feasible > available:
                raise ValueError("Individual feasibility requires current availability")
            current_request = self.request_rate * available
            record = {
                "prior_counters": {
                    "available_opportunities": state["available_opportunities"],
                    "individually_feasible_opportunities": state[
                        "individually_feasible_opportunities"
                    ],
                    "invitations": state["invitations"],
                    "accepted_contributions": state["accepted_contributions"],
                },
                "prior_accumulated_requests": state["accumulated_requests"],
                "prior_signed_balance": state["signed_balance"],
                "available": available,
                "individually_feasible": feasible,
                "individual_infeasibility_reasons": list(
                    observation.individual_infeasibility_reasons
                ),
                "current_request": current_request,
                "request_currently_serviceable": bool(not current_request or feasible),
                "balance_including_request_before_outcome": (
                    state["accumulated_requests"]
                    + current_request
                    - state["accepted_contributions"]
                ),
                "prior_acceptance_estimator": {
                    "empirical_acceptance_rate": state["empirical_acceptance_rate"],
                    "ewma_acceptance_estimate": state["ewma_acceptance_estimate"],
                    "observation_count": state["estimator_observation_count"],
                    "last_observation_round": state["last_estimator_observation_round"],
                },
            }
            prepared[client_id] = _freeze(record)
        return PreparedAccountingRound(
            round_id=round_id,
            clients=MappingProxyType(prepared),
        )

    def commit_round(
        self,
        prepared: PreparedAccountingRound,
        *,
        admitted_client_ids: Sequence[str],
        accepted_client_ids: Sequence[str],
        terminal_statuses: Mapping[str, str],
    ) -> dict[str, Any]:
        expected = self.last_completed_round + 1
        if prepared.round_id != expected:
            raise ValueError(f"Expected prepared round {expected}, got {prepared.round_id}")
        if set(prepared.clients) != set(self.client_ids):
            raise ValueError("Prepared round does not cover the fixed population")
        if set(terminal_statuses) != set(self.client_ids):
            raise ValueError("Terminal statuses do not cover the fixed population")
        admitted = tuple(admitted_client_ids)
        accepted = tuple(accepted_client_ids)
        if len(set(admitted)) != len(admitted) or not set(admitted) <= set(self.client_ids):
            raise ValueError("Admitted client IDs are invalid")
        if len(set(accepted)) != len(accepted) or not set(accepted) <= set(admitted):
            raise ValueError("Accepted clients must be unique admitted clients")

        validated: dict[str, dict[str, Any]] = {}
        for client_id in self.client_ids:
            pre = prepared.clients[client_id]
            prior = self._clients[client_id]
            expected_prior_counters = {
                "available_opportunities": prior["available_opportunities"],
                "individually_feasible_opportunities": prior[
                    "individually_feasible_opportunities"
                ],
                "invitations": prior["invitations"],
                "accepted_contributions": prior["accepted_contributions"],
            }
            if dict(pre["prior_counters"]) != expected_prior_counters:
                raise ValueError("Prepared prior counters do not match ledger state")
            if not math.isclose(
                float(pre["prior_accumulated_requests"]),
                float(prior["accumulated_requests"]),
                abs_tol=1e-12,
            ) or not math.isclose(
                float(pre["prior_signed_balance"]),
                float(prior["signed_balance"]),
                abs_tol=1e-12,
            ):
                raise ValueError("Prepared prior request state does not match ledger state")
            available = int(pre["available"])
            feasible = int(pre["individually_feasible"])
            if pre["available"] not in (0, 1) or pre["individually_feasible"] not in (0, 1):
                raise ValueError("Prepared availability indicators must be binary")
            expected_request = self.request_rate * available
            if not math.isclose(
                float(pre["current_request"]), expected_request, abs_tol=1e-12
            ) or not math.isclose(
                float(pre["balance_including_request_before_outcome"]),
                prior["accumulated_requests"]
                + expected_request
                - prior["accepted_contributions"],
                abs_tol=1e-12,
            ):
                raise ValueError("Prepared current request or pre-outcome balance is invalid")
            selected = int(client_id in admitted)
            accepted_indicator = int(client_id in accepted)
            status = terminal_statuses[client_id]
            if accepted_indicator != int(status == "success"):
                raise ValueError("Accepted IDs and success statuses disagree")
            if selected and status not in ATTEMPT_STATUSES:
                raise ValueError("Selected client lacks a valid attempt status")
            if not selected and status not in NON_ATTEMPT_STATUSES:
                raise ValueError("Unselected client has an attempted status")
            if status in ("not_eligible", "trace_exhausted") and available:
                raise ValueError("Unavailable status conflicts with current availability")
            if status in ("capacity_rejected", "planner_not_selected") and not available:
                raise ValueError("Unselected eligible status requires current availability")
            if not (accepted_indicator <= selected <= available and selected <= feasible):
                raise ValueError("Accounting indicator invariant violated")
            validated[client_id] = {
                "available": available,
                "individually_feasible": feasible,
                "selected": selected,
                "accepted": accepted_indicator,
                "terminal_status": status,
            }

        next_states: dict[str, dict[str, Any]] = {}
        post_clients: dict[str, dict[str, Any]] = {}
        for client_id in self.client_ids:
            indicators = validated[client_id]
            prior = self._clients[client_id]
            state = {
                key: (dict(value) if isinstance(value, dict) else value)
                for key, value in prior.items()
            }
            state["available_opportunities"] += indicators["available"]
            state["individually_feasible_opportunities"] += indicators[
                "individually_feasible"
            ]
            state["invitations"] += indicators["selected"]
            state["accepted_contributions"] += indicators["accepted"]
            state["accumulated_requests"] += float(
                prepared.clients[client_id]["current_request"]
            )
            state["signed_balance"] = (
                state["accumulated_requests"] - state["accepted_contributions"]
            )

            status = indicators["terminal_status"]
            estimator_observation: int | None = None
            estimator_exclusion_reason: str | None = None
            if indicators["selected"] and not indicators["accepted"]:
                state["unsuccessful_attempts"] += 1
                reasons = state["unsuccessful_attempts_by_reason"]
                reasons[status] = reasons.get(status, 0) + 1
            if status in VALID_ESTIMATOR_STATUSES:
                estimator_observation = int(status == "success")
                state["estimator_observation_count"] += 1
                if estimator_observation:
                    state["estimator_accepted_observations"] += 1
                else:
                    state["estimator_unsuccessful_observations"] += 1
                state["ewma_acceptance_estimate"] = (
                    (1 - self.estimator_alpha) * state["ewma_acceptance_estimate"]
                    + self.estimator_alpha * estimator_observation
                )
                state["last_estimator_observation_round"] = prepared.round_id
                state["empirical_acceptance_rate"] = (
                    state["estimator_accepted_observations"]
                    / state["estimator_observation_count"]
                )
            elif indicators["selected"]:
                estimator_exclusion_reason = f"{status}_not_valid_acceptance_observation"
                exclusions = state["estimator_excluded_attempts_by_reason"]
                exclusions[estimator_exclusion_reason] = (
                    exclusions.get(estimator_exclusion_reason, 0) + 1
                )

            if not math.isclose(
                state["signed_balance"],
                state["accumulated_requests"] - state["accepted_contributions"],
                abs_tol=1e-12,
            ):
                raise RuntimeError("Signed-balance identity violated")
            next_states[client_id] = state
            post_clients[client_id] = {
                **indicators,
                "estimator_observation": estimator_observation,
                "estimator_exclusion_reason": estimator_exclusion_reason,
                "post_round_state": {
                    key: (dict(value) if isinstance(value, dict) else value)
                    for key, value in state.items()
                },
            }

        self._clients = next_states
        self.last_completed_round = prepared.round_id
        return {"round": prepared.round_id, "clients": post_clients}

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "configuration": {
                "request_rate": self.request_rate,
                "request_semantics": "rho * current availability per completed opportunity",
                "estimator_type": "per-client EWMA conditional on valid attempted outcomes",
                "estimator_p0": self.estimator_p0,
                "estimator_alpha": self.estimator_alpha,
                "valid_estimator_observation_statuses": list(VALID_ESTIMATOR_STATUSES),
                "excluded_attempt_statuses": ["training_failed"],
            },
            "last_completed_round": self.last_completed_round,
            "client_ids": list(self.client_ids),
            "clients": {
                client_id: {
                    key: (dict(value) if isinstance(value, dict) else value)
                    for key, value in state.items()
                }
                for client_id, state in self._clients.items()
            },
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ParticipationLedger:
        if document.get("format_version") != 1:
            raise ValueError("Unsupported accounting format version")
        configuration = document["configuration"]
        ledger = cls(
            document["client_ids"],
            request_rate=configuration["request_rate"],
            estimator_p0=configuration["estimator_p0"],
            estimator_alpha=configuration["estimator_alpha"],
        )
        if set(document["clients"]) != set(ledger.client_ids):
            raise ValueError("Serialized accounting clients do not match client IDs")
        last_round = int(document["last_completed_round"])
        if last_round < 0:
            raise ValueError("last_completed_round must be nonnegative")
        restored: dict[str, dict[str, Any]] = {}
        expected_keys = set(_initial_client_state(ledger.estimator_p0))
        for client_id in ledger.client_ids:
            state = document["clients"][client_id]
            if set(state) != expected_keys:
                raise ValueError("Serialized client accounting fields are invalid")
            restored_state = {
                key: (dict(value) if isinstance(value, dict) else value)
                for key, value in state.items()
            }
            counter_names = (
                "available_opportunities",
                "individually_feasible_opportunities",
                "invitations",
                "accepted_contributions",
                "unsuccessful_attempts",
                "estimator_observation_count",
                "estimator_accepted_observations",
                "estimator_unsuccessful_observations",
            )
            if any(
                not isinstance(restored_state[name], int) or restored_state[name] < 0
                for name in counter_names
            ):
                raise ValueError("Serialized accounting counters must be nonnegative integers")
            available = restored_state["available_opportunities"]
            feasible = restored_state["individually_feasible_opportunities"]
            invitations = restored_state["invitations"]
            contributions = restored_state["accepted_contributions"]
            if not (contributions <= invitations <= feasible <= available):
                raise ValueError("Serialized participation counters violate indicator totals")
            if restored_state["unsuccessful_attempts"] != invitations - contributions:
                raise ValueError("Serialized unsuccessful-attempt total is inconsistent")
            if any(
                not isinstance(count, int) or count < 0
                for field in (
                    "unsuccessful_attempts_by_reason",
                    "estimator_excluded_attempts_by_reason",
                )
                for count in restored_state[field].values()
            ):
                raise ValueError("Serialized reason counters are invalid")
            if sum(restored_state["unsuccessful_attempts_by_reason"].values()) != restored_state[
                "unsuccessful_attempts"
            ]:
                raise ValueError("Serialized unsuccessful-attempt reasons are inconsistent")
            requests = float(restored_state["accumulated_requests"])
            estimate = float(restored_state["ewma_acceptance_estimate"])
            if not math.isfinite(requests) or requests < 0 or not 0 <= estimate <= 1:
                raise ValueError("Serialized request or estimator value is invalid")
            if not math.isclose(
                float(restored_state["signed_balance"]),
                requests - contributions,
                abs_tol=1e-12,
            ):
                raise ValueError("Serialized signed-balance identity is invalid")
            observations = int(restored_state["estimator_observation_count"])
            accepted = int(restored_state["estimator_accepted_observations"])
            unsuccessful = int(restored_state["estimator_unsuccessful_observations"])
            if observations != accepted + unsuccessful:
                raise ValueError("Serialized estimator counts are inconsistent")
            excluded = sum(restored_state["estimator_excluded_attempts_by_reason"].values())
            if observations + excluded != invitations:
                raise ValueError("Serialized estimator observations/exclusions are inconsistent")
            if accepted != contributions or unsuccessful > restored_state["unsuccessful_attempts"]:
                raise ValueError("Serialized estimator outcomes conflict with participation")
            expected_rate = accepted / observations if observations else None
            if expected_rate is None:
                if restored_state["empirical_acceptance_rate"] is not None:
                    raise ValueError("Empirical rate must be null without observations")
            elif not math.isclose(
                float(restored_state["empirical_acceptance_rate"]), expected_rate,
                abs_tol=1e-12,
            ):
                raise ValueError("Serialized empirical acceptance rate is inconsistent")
            last_observation = restored_state["last_estimator_observation_round"]
            if observations == 0:
                if last_observation is not None:
                    raise ValueError("Last observation round must be null without observations")
            elif (
                not isinstance(last_observation, int)
                or last_observation < 1
                or last_observation > last_round
            ):
                raise ValueError("Serialized last observation round is invalid")
            restored[client_id] = restored_state
        ledger._clients = restored
        ledger.last_completed_round = last_round
        return ledger
