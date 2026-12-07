from __future__ import annotations

import copy

import pytest
import torch
from torch.utils.data import TensorDataset

from fcs.accounting import ParticipationLedger
from fcs.environment import ClientEnvironment, FixtureEnvironment
from fcs.federation import ClientUpdate, clone_state
from fcs.rounds import (
    ClientPublicObservation,
    EnvironmentFedAvgCoordinator,
    PublicRoundObservations,
    RandomOrderFeasibleAdmission,
)


def _observations(
    *, available: bool, feasible: bool, reasons: tuple[str, ...] = ()
) -> PublicRoundObservations:
    return PublicRoundObservations(
        client_ids=("c",),
        clients={
            "c": ClientPublicObservation(
                current_status="eligible" if available else "not_eligible",
                eligible=available,
                individually_feasible=feasible,
                individual_infeasibility_reasons=reasons,
                training_examples=10,
                predicted_compute_seconds=0.1,
                reserved_upload_seconds=0.1,
            )
        },
    )


def _commit(
    ledger: ParticipationLedger,
    round_id: int,
    *,
    available: bool,
    feasible: bool,
    selected: bool,
    status: str,
    reasons: tuple[str, ...] = (),
):
    prepared = ledger.prepare_round(
        round_id, _observations(available=available, feasible=feasible, reasons=reasons)
    )
    accepted = selected and status == "success"
    post = ledger.commit_round(
        prepared,
        admitted_client_ids=["c"] if selected else [],
        accepted_client_ids=["c"] if accepted else [],
        terminal_statuses={"c": status},
    )
    return prepared, post


def test_hand_calculated_signed_balance_and_ewma_example() -> None:
    ledger = ParticipationLedger(
        ["c"], request_rate=0.5, estimator_p0=0.5, estimator_alpha=0.2
    )
    round1, _ = _commit(
        ledger, 1, available=True, feasible=True, selected=True, status="success"
    )
    assert "accepted" not in round1.clients["c"]
    assert ledger.to_dict()["clients"]["c"]["signed_balance"] == pytest.approx(-0.5)
    _commit(
        ledger, 2, available=True, feasible=True, selected=True,
        status="availability_failed",
    )
    _commit(
        ledger, 3, available=False, feasible=False, selected=False,
        status="not_eligible",
    )
    _commit(
        ledger, 4, available=True, feasible=True, selected=False,
        status="capacity_rejected",
    )

    state = ledger.to_dict()["clients"]["c"]
    assert state["available_opportunities"] == 3
    assert state["individually_feasible_opportunities"] == 3
    assert state["invitations"] == 2
    assert state["accepted_contributions"] == 1
    assert state["unsuccessful_attempts"] == 1
    assert state["accumulated_requests"] == pytest.approx(1.5)
    assert state["signed_balance"] == pytest.approx(0.5)
    assert state["empirical_acceptance_rate"] == pytest.approx(0.5)
    assert state["ewma_acceptance_estimate"] == pytest.approx(0.48)
    assert state["estimator_observation_count"] == 2
    assert state["last_estimator_observation_round"] == 2


def test_available_individually_infeasible_request_accumulates_without_observation() -> None:
    ledger = ParticipationLedger(["c"], request_rate=0.5)
    prepared, _ = _commit(
        ledger, 1, available=True, feasible=False, selected=False,
        status="capacity_rejected", reasons=("upload_capacity",),
    )
    assert prepared.clients["c"]["current_request"] == 0.5
    assert prepared.clients["c"]["request_currently_serviceable"] is False
    state = ledger.to_dict()["clients"]["c"]
    assert state["available_opportunities"] == 1
    assert state["individually_feasible_opportunities"] == 0
    assert state["invitations"] == 0
    assert state["accumulated_requests"] == 0.5
    assert state["signed_balance"] == 0.5
    assert state["empirical_acceptance_rate"] is None
    assert state["ewma_acceptance_estimate"] == 0.5


def test_training_failure_is_unsuccessful_but_excluded_from_estimator() -> None:
    ledger = ParticipationLedger(["c"], request_rate=0.0)
    _commit(
        ledger, 1, available=True, feasible=True, selected=True,
        status="training_failed",
    )
    state = ledger.to_dict()["clients"]["c"]
    assert state["unsuccessful_attempts_by_reason"] == {"training_failed": 1}
    assert state["estimator_observation_count"] == 0
    assert state["empirical_acceptance_rate"] is None
    assert state["estimator_excluded_attempts_by_reason"] == {
        "training_failed_not_valid_acceptance_observation": 1
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"request_rate": -0.1}, "request_rate"),
        ({"request_rate": 1.1}, "request_rate"),
        ({"request_rate": 0.1, "estimator_p0": -0.1}, "estimator_p0"),
        ({"request_rate": 0.1, "estimator_alpha": 0.0}, "estimator_alpha"),
        ({"request_rate": 0.1, "estimator_alpha": 1.1}, "estimator_alpha"),
    ],
)
def test_estimator_configuration_boundaries(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        ParticipationLedger(["c"], **kwargs)
    boundary = ParticipationLedger(
        ["c"], request_rate=1.0, estimator_p0=0.0, estimator_alpha=1.0
    )
    _commit(
        boundary, 1, available=True, feasible=True, selected=True, status="success"
    )
    assert boundary.to_dict()["clients"]["c"]["ewma_acceptance_estimate"] == 1.0
    _commit(
        boundary, 2, available=True, feasible=True, selected=True,
        status="availability_failed",
    )
    assert boundary.to_dict()["clients"]["c"]["ewma_acceptance_estimate"] == 0.0


def test_duplicate_out_of_order_and_indicator_invariants_are_rejected_atomically() -> None:
    ledger = ParticipationLedger(["c"], request_rate=0.1)
    with pytest.raises(ValueError, match="Expected round 1"):
        ledger.prepare_round(2, _observations(available=True, feasible=True))
    prepared = ledger.prepare_round(1, _observations(available=True, feasible=False))
    before = ledger.to_dict()
    with pytest.raises(ValueError, match="indicator invariant"):
        ledger.commit_round(
            prepared,
            admitted_client_ids=["c"],
            accepted_client_ids=[],
            terminal_statuses={"c": "availability_failed"},
        )
    assert ledger.to_dict() == before
    valid = ledger.prepare_round(1, _observations(available=False, feasible=False))
    ledger.commit_round(
        valid, admitted_client_ids=[], accepted_client_ids=[],
        terminal_statuses={"c": "not_eligible"},
    )
    with pytest.raises(ValueError, match="round 2"):
        ledger.commit_round(
            valid, admitted_client_ids=[], accepted_client_ids=[],
            terminal_statuses={"c": "not_eligible"},
        )


def test_invalid_feasibility_and_invalid_observation_status_are_rejected() -> None:
    ledger = ParticipationLedger(["c"], request_rate=0.1)
    with pytest.raises(ValueError, match="requires current availability"):
        ledger.prepare_round(1, _observations(available=False, feasible=True))
    prepared = ledger.prepare_round(1, _observations(available=True, feasible=True))
    with pytest.raises(ValueError, match="valid attempt status"):
        ledger.commit_round(
            prepared, admitted_client_ids=["c"], accepted_client_ids=[],
            terminal_statuses={"c": "implementation_error"},
        )


def test_accounting_serialization_round_trip_and_identity_validation() -> None:
    ledger = ParticipationLedger(["c"], request_rate=0.5)
    _commit(
        ledger, 1, available=True, feasible=True, selected=True, status="success"
    )
    document = ledger.to_dict()
    restored = ParticipationLedger.from_dict(document)
    assert restored.to_dict() == document
    corrupted = copy.deepcopy(document)
    corrupted["clients"]["c"]["signed_balance"] = 999
    with pytest.raises(ValueError, match="signed-balance identity"):
        ParticipationLedger.from_dict(corrupted)


def _profile(client_id: str, *, ready_end: float = 100.0) -> ClientEnvironment:
    return ClientEnvironment(
        client_id=client_id,
        availability_source_id=f"trace-{client_id}",
        trace_start_seconds=0.0,
        trace_end_seconds=100.0,
        ready_intervals_seconds=((0.0, ready_end),),
        phase_seconds=0.0,
        upload_source_id=f"upload-{client_id}",
        upload_kib_per_second=1_000_000.0,
        computation_source_id=f"compute-{client_id}",
        computation_phone_model="fixture",
        computation_multiplier=1.0,
    )


def _coordinator(seed: int) -> EnvironmentFedAvgCoordinator:
    profiles = {client: _profile(client) for client in ("a", "b", "c")}
    datasets = {
        client: TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))
        for client in profiles
    }

    def unchanged_trainer(client_id, dataset, initial_state, **kwargs):
        del kwargs
        return ClientUpdate(client_id, clone_state(initial_state), len(dataset), 0.0)

    return EnvironmentFedAvgCoordinator(
        client_ids=list(profiles),
        train_datasets=datasets,
        environment=FixtureEnvironment(profiles),
        admission=RandomOrderFeasibleAdmission(seed),
        device=torch.device("cpu"),
        learning_rate=0.01,
        batch_size=1,
        local_epochs=1,
        run_seed=7,
        reference_batch_seconds=0.1,
        client_trainer=unchanged_trainer,
    )


def test_accounting_hook_does_not_change_selection() -> None:
    plain = _coordinator(19)
    accounted = _coordinator(19)
    plain_result = plain.run_round(
        1, simulated_round_start_seconds=0, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=10.0,
    )
    ledger = ParticipationLedger(["a", "b", "c"], request_rate=0.1)
    prepared = None

    def prepare(observations):
        nonlocal prepared
        prepared = ledger.prepare_round(1, observations)

    accounted_result = accounted.run_round(
        1, simulated_round_start_seconds=0, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=10.0,
        pre_admission_callback=prepare,
    )
    assert accounted_result.admission.scan_order == plain_result.admission.scan_order
    assert accounted_result.admission.admitted == plain_result.admission.admitted
    assert [u.client_id for u in accounted_result.accepted_updates] == [
        u.client_id for u in plain_result.accepted_updates
    ]
    assert prepared is not None
    ledger.commit_round(
        prepared,
        admitted_client_ids=accounted_result.admission.admitted,
        accepted_client_ids=[u.client_id for u in accounted_result.accepted_updates],
        terminal_statuses={
            client: record["status"]
            for client, record in accounted_result.client_records.items()
        },
    )


def test_accounted_zero_acceptance_round_preserves_model_and_records_failure() -> None:
    profile = _profile("c", ready_end=0.05)
    dataset = TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))

    def unchanged_trainer(client_id, local_dataset, initial_state, **kwargs):
        del kwargs
        return ClientUpdate(client_id, clone_state(initial_state), len(local_dataset), 0.0)

    coordinator = EnvironmentFedAvgCoordinator(
        client_ids=["c"],
        train_datasets={"c": dataset},
        environment=FixtureEnvironment({"c": profile}),
        admission=RandomOrderFeasibleAdmission(2),
        device=torch.device("cpu"),
        learning_rate=0.01,
        batch_size=1,
        local_epochs=1,
        run_seed=7,
        reference_batch_seconds=0.1,
        client_trainer=unchanged_trainer,
    )
    ledger = ParticipationLedger(["c"], request_rate=0.1)
    prepared = None

    def prepare(observations):
        nonlocal prepared
        prepared = ledger.prepare_round(1, observations)

    before = clone_state(coordinator.model.state_dict())
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0, clients_per_round=1,
        upload_window_seconds=1.0, round_period_seconds=10.0,
        pre_admission_callback=prepare,
    )
    assert result.accepted_updates == ()
    assert result.client_records["c"]["status"] == "availability_failed"
    assert all(
        torch.equal(value, coordinator.model.state_dict()[key].cpu())
        for key, value in before.items()
    )
    assert prepared is not None
    ledger.commit_round(
        prepared,
        admitted_client_ids=["c"],
        accepted_client_ids=[],
        terminal_statuses={"c": "availability_failed"},
    )
    state = ledger.to_dict()["clients"]["c"]
    assert state["invitations"] == 1
    assert state["accepted_contributions"] == 0
    assert state["unsuccessful_attempts_by_reason"] == {"availability_failed": 1}
    assert state["estimator_observation_count"] == 1
    assert state["ewma_acceptance_estimate"] == pytest.approx(0.4)