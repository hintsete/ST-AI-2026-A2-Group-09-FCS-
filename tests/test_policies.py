from __future__ import annotations

import math
from types import MappingProxyType

from fcs.accounting import ParticipationLedger
from fcs.policies import CompletionStress, RandomFeasiblePlanner
from fcs.rounds import ClientPublicObservation, PublicRoundObservations


def test_controlled_outcomes_are_keyed_not_selection_order_or_policy() -> None:
    clients = ("a", "b", "c", "d")
    first = CompletionStress(clients, 123)
    # A fixed population order is part of the fixture mapping; repeated queries and
    # policy order cannot consume an RNG stream or change an outcome.
    expected = first.outcome("b", 7)
    assert first.outcome("b", 7) == expected
    assert first.outcome("a", 7) == first.outcome("a", 7)
    assert "hidden_profile_assignment" not in first.identity
    second = CompletionStress(clients, 123)
    assert second.outcome("b", 7) == expected


def test_controlled_failure_is_expected_estimator_evidence() -> None:
    observation = ClientPublicObservation(
        current_status="eligible", eligible=True, individually_feasible=True,
        individual_infeasibility_reasons=(), training_examples=10,
        predicted_compute_seconds=0.05, reserved_upload_seconds=0.2,
    )
    public = PublicRoundObservations(
        client_ids=("a",), clients=MappingProxyType({"a": observation})
    )
    ledger = ParticipationLedger(["a"], request_rate=0.1, estimator_p0=0.5, estimator_alpha=0.2)
    prepared = ledger.prepare_round(1, public)
    post = ledger.commit_round(
        prepared,
        admitted_client_ids=["a"],
        accepted_client_ids=[],
        terminal_statuses={"a": "controlled_completion_failed"},
    )
    state = post["clients"]["a"]["post_round_state"]
    assert state["estimator_observation_count"] == 1
    assert state["estimator_unsuccessful_observations"] == 1
    assert math.isclose(state["ewma_acceptance_estimate"], 0.4)


def test_random_feasible_baseline_constructs_then_canonicalizes_group() -> None:
    clients = ("c", "a", "b")
    public = PublicRoundObservations(
        client_ids=clients,
        clients=MappingProxyType({
            client: ClientPublicObservation(
                current_status="eligible", eligible=True, individually_feasible=True,
                individual_infeasibility_reasons=(), training_examples=10,
                predicted_compute_seconds=0.05,
                reserved_upload_seconds=0.6 if client == "c" else 0.4,
            )
            for client in clients
        }),
    )
    ledger = ParticipationLedger(clients, request_rate=0.1)
    prepared = ledger.prepare_round(1, public)
    plan = RandomFeasiblePlanner(99).plan_round(
        1, public, prepared,
        clients_per_round=2, upload_window_seconds=0.8, round_period_seconds=10.0,
    )
    assert plan.client_ids == tuple(sorted(plan.client_ids))
    assert len(plan.client_ids) <= 2
    assert sum(public.clients[client].reserved_upload_seconds for client in plan.client_ids) <= 0.8
    assert set(plan.client_ids).issubset(plan.scan_order)