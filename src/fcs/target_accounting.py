"""Atomic raw participation plus operational virtual-queue accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .accounting import ParticipationLedger, PreparedAccountingRound
from .capacity_reference import OperationalArrivals
from .rounds import PublicRoundObservations


VALID_CREDIT_MODES = ("accepted", "selection")


@dataclass(frozen=True)
class PreparedRevisionRound:
    round_id: int
    raw: PreparedAccountingRound
    operational_arrivals: Mapping[str, float]
    raw_requests: Mapping[str, float]
    withheld: Mapping[str, float]
    prior_virtual_queues: Mapping[str, float]
    prior_operational_requests: Mapping[str, float]
    prior_operational_balances: Mapping[str, float]
    prior_acceptance_estimates: Mapping[str, float]
    witness_valid_at_freeze: bool


class RevisionAccountingLedger:
    def __init__(
        self, client_ids: Sequence[str], *, request_rate: float,
        credit_mode: str, estimator_p0: float = 0.5, estimator_alpha: float = 0.2,
    ) -> None:
        if credit_mode not in VALID_CREDIT_MODES:
            raise ValueError(f"credit_mode must be one of {VALID_CREDIT_MODES}")
        self.client_ids = tuple(client_ids)
        self.credit_mode = credit_mode
        self.participation = ParticipationLedger(
            self.client_ids, request_rate=request_rate,
            estimator_p0=estimator_p0, estimator_alpha=estimator_alpha,
        )
        self.virtual_queues = {client: 0.0 for client in self.client_ids}
        self.cumulative_operational_requests = {client: 0.0 for client in self.client_ids}
        self.operational_signed_balances = {client: 0.0 for client in self.client_ids}

    @property
    def last_completed_round(self) -> int:
        return self.participation.last_completed_round

    def prepare_round(
        self, round_id: int, observations: PublicRoundObservations,
        arrivals: OperationalArrivals,
    ) -> PreparedRevisionRound:
        if arrivals.client_ids != self.client_ids:
            raise ValueError("operational arrivals do not match ledger population/order")
        raw = self.participation.prepare_round(round_id, observations)
        operational = {client: float(arrivals.arrivals[index]) for index, client in enumerate(self.client_ids)}
        raw_requests = {client: float(arrivals.raw_requests[index]) for index, client in enumerate(self.client_ids)}
        withheld = {client: float(arrivals.withheld[index]) for index, client in enumerate(self.client_ids)}
        for client in self.client_ids:
            if not math.isclose(raw_requests[client], float(raw.clients[client]["current_request"]), abs_tol=1e-12):
                raise ValueError("capacity raw request disagrees with participation request")
            if not (0 <= operational[client] <= raw_requests[client] + 1e-12):
                raise ValueError("operational arrival bounds are invalid")
            if not math.isclose(withheld[client], raw_requests[client] - operational[client], abs_tol=1e-12):
                raise ValueError("withheld demand identity is invalid")
        estimates = {
            client: float(raw.clients[client]["prior_acceptance_estimator"]["ewma_acceptance_estimate"])
            for client in self.client_ids
        }
        return PreparedRevisionRound(
            round_id, raw, MappingProxyType(operational), MappingProxyType(raw_requests),
            MappingProxyType(withheld), MappingProxyType(dict(self.virtual_queues)),
            MappingProxyType(dict(self.cumulative_operational_requests)),
            MappingProxyType(dict(self.operational_signed_balances)),
            MappingProxyType(estimates), arrivals.witness_valid_at_freeze,
        )

    def commit_round(
        self,
        prepared: PreparedRevisionRound,
        *,
        invited_client_ids: Sequence[str],
        accepted_client_ids: Sequence[str],
        terminal_statuses: Mapping[str, str],
        invitation_feasible: Mapping[str, bool],
        witness_valid_at_dispatch: bool,
    ) -> dict[str, Any]:
        expected = self.last_completed_round + 1
        if prepared.round_id != expected or prepared.raw.round_id != expected:
            raise ValueError(f"expected prepared round {expected}")
        if set(prepared.operational_arrivals) != set(self.client_ids):
            raise ValueError("prepared operational state does not cover population")
        if dict(prepared.prior_virtual_queues) != self.virtual_queues:
            raise ValueError("prepared queue snapshot is stale")
        if dict(prepared.prior_operational_requests) != self.cumulative_operational_requests:
            raise ValueError("prepared operational-request snapshot is stale")
        if dict(prepared.prior_operational_balances) != self.operational_signed_balances:
            raise ValueError("prepared operational-balance snapshot is stale")
        invited = tuple(invited_client_ids)
        accepted = tuple(accepted_client_ids)
        if len(set(invited)) != len(invited) or not set(invited) <= set(self.client_ids):
            raise ValueError("invited IDs are invalid")
        if len(set(accepted)) != len(accepted) or not set(accepted) <= set(invited):
            raise ValueError("accepted IDs must be unique invited IDs")
        if set(invitation_feasible) != set(invited) or not all(invitation_feasible.values()):
            raise ValueError("every invitation needs explicit validated feasibility")

        # Validate the historical ledger on a clone. State is swapped only after every
        # operational calculation below has succeeded.
        next_participation = ParticipationLedger.from_dict(self.participation.to_dict())
        raw_post = next_participation.commit_round(
            prepared.raw, admitted_client_ids=invited,
            accepted_client_ids=accepted, terminal_statuses=terminal_statuses,
        )
        next_queues: dict[str, float] = {}
        next_requests: dict[str, float] = {}
        next_balances: dict[str, float] = {}
        post_clients: dict[str, Any] = {}
        for client in self.client_ids:
            arrival = float(prepared.operational_arrivals[client])
            selected = int(client in invited)
            accepted_indicator = int(client in accepted)
            credit = accepted_indicator if self.credit_mode == "accepted" else selected
            queue = max(0.0, self.virtual_queues[client] + arrival - credit)
            cumulative = self.cumulative_operational_requests[client] + arrival
            accepted_total = raw_post["clients"][client]["post_round_state"]["accepted_contributions"]
            balance = cumulative - accepted_total
            if not all(math.isfinite(value) for value in (queue, cumulative, balance)):
                raise ValueError("operational accounting produced nonfinite state")
            next_queues[client] = queue
            next_requests[client] = cumulative
            next_balances[client] = balance
            post_clients[client] = {
                "raw_request": prepared.raw_requests[client],
                "operational_arrival": arrival,
                "withheld_demand": prepared.withheld[client],
                "selected_credit": selected,
                "accepted_credit": accepted_indicator,
                "applied_queue_credit": credit,
                "virtual_queue": queue,
                "cumulative_operational_requests": cumulative,
                "operational_signed_balance": balance,
                "raw_signed_balance": raw_post["clients"][client]["post_round_state"]["signed_balance"],
            }
        self.participation = next_participation
        self.virtual_queues = next_queues
        self.cumulative_operational_requests = next_requests
        self.operational_signed_balances = next_balances
        return {
            "round": prepared.round_id,
            "credit_mode": self.credit_mode,
            "witness_valid_at_freeze": prepared.witness_valid_at_freeze,
            "witness_valid_at_dispatch": bool(witness_valid_at_dispatch),
            "arrival_retained_after_witness_invalidation": bool(
                prepared.witness_valid_at_freeze and not witness_valid_at_dispatch
            ),
            "clients": post_clients,
            "raw_participation": raw_post,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "credit_mode": self.credit_mode,
            "client_ids": list(self.client_ids),
            "participation": self.participation.to_dict(),
            "virtual_queues": dict(self.virtual_queues),
            "cumulative_operational_requests": dict(self.cumulative_operational_requests),
            "operational_signed_balances": dict(self.operational_signed_balances),
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "RevisionAccountingLedger":
        if document.get("format_version") != 1:
            raise ValueError("unsupported revision accounting format")
        participation = ParticipationLedger.from_dict(document["participation"])
        ledger = cls(
            document["client_ids"],
            request_rate=participation.request_rate,
            credit_mode=document["credit_mode"],
            estimator_p0=participation.estimator_p0,
            estimator_alpha=participation.estimator_alpha,
        )
        if participation.client_ids != ledger.client_ids:
            raise ValueError("serialized populations disagree")
        fields = (
            "virtual_queues", "cumulative_operational_requests", "operational_signed_balances"
        )
        restored: list[dict[str, float]] = []
        for field in fields:
            values = document[field]
            if set(values) != set(ledger.client_ids):
                raise ValueError(f"serialized {field} does not cover population")
            parsed = {client: float(values[client]) for client in ledger.client_ids}
            if not all(math.isfinite(value) for value in parsed.values()):
                raise ValueError(f"serialized {field} contains nonfinite values")
            restored.append(parsed)
        if any(value < 0 for value in restored[0].values()) or any(value < 0 for value in restored[1].values()):
            raise ValueError("queues and cumulative operational requests must be nonnegative")
        for client in ledger.client_ids:
            accepted = participation.to_dict()["clients"][client]["accepted_contributions"]
            if not math.isclose(restored[2][client], restored[1][client] - accepted, abs_tol=1e-12):
                raise ValueError("serialized operational signed-balance identity is invalid")
        ledger.participation = participation
        ledger.virtual_queues, ledger.cumulative_operational_requests, ledger.operational_signed_balances = restored
        return ledger
