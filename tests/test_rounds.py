from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

from fcs.environment import ClientEnvironment, FixtureEnvironment
from fcs.federation import ClientUpdate, clone_state, weighted_average
import pytest

from fcs.rounds import (
    EnvironmentFedAvgCoordinator,
    RandomOrderFeasibleAdmission,
    synchronous_round_timing,
    validate_round_capacity,
)


def test_random_order_admission_enforces_both_constraints_and_can_skip_large() -> None:
    scheduler = RandomOrderFeasibleAdmission(seed=3)
    result = scheduler.admit(
        ["large", "small-a", "small-b"],
        {"large": 9.0, "small-a": 2.0, "small-b": 2.0},
        count_limit=2, upload_window_seconds=4.0,
    )
    assert len(result.admitted) <= 2
    assert result.reserved_upload_seconds <= 4.0
    assert set(result.scan_order) == {"large", "small-a", "small-b"}
    assert set(result.admitted) | set(result.rejected) == set(result.scan_order)


def test_no_feasible_candidate_is_not_forced() -> None:
    result = RandomOrderFeasibleAdmission(seed=1).admit(
        ["a", "b"], {"a": 2.0, "b": 3.0}, count_limit=2, upload_window_seconds=1.0
    )
    assert result.admitted == ()
    assert set(result.rejected) == {"a", "b"}
    assert all(result.rejection_reasons[client] == ("upload_capacity",) for client in result.rejected)


def test_count_limit_rejection_has_exact_reason() -> None:
    result = RandomOrderFeasibleAdmission(seed=1).admit(
        ["a", "b"], {"a": 0.4, "b": 0.4}, count_limit=1,
        upload_window_seconds=1.0,
    )
    assert len(result.admitted) == 1
    assert len(result.rejected) == 1
    assert result.rejection_reasons[result.rejected[0]] == ("client_count",)


def test_synchronous_completion_strictly_before_next_round() -> None:
    timing = synchronous_round_timing(
        ["a", "b"], {"a": 2.0, "b": 3.0}, {"a": 1.0, "b": 1.0},
        round_period_seconds=6.0,
    )
    assert timing.reserved_completion_seconds == 5.0
    assert timing.scheduled_idle_seconds == 1.0


def test_synchronous_completion_exactly_at_boundary() -> None:
    timing = synchronous_round_timing(
        ["a"], {"a": 3.0}, {"a": 2.0}, round_period_seconds=5.0
    )
    assert timing.reserved_completion_seconds == 5.0
    assert timing.scheduled_idle_seconds == 0.0


def test_round_capacity_rejects_candidate_set_that_can_overrun() -> None:
    with pytest.raises(ValueError, match="overruns next round start"):
        validate_round_capacity(
            {"a": 4.1, "b": 2.0}, upload_window_seconds=1.0,
            round_period_seconds=5.0,
        )


def test_empty_admission_reserves_nothing_and_leaves_full_idle_period() -> None:
    timing = synchronous_round_timing(
        [], {}, {}, round_period_seconds=3600.0
    )
    assert timing.max_compute_seconds == 0.0
    assert timing.reserved_upload_seconds == 0.0
    assert timing.reserved_completion_seconds == 0.0
    assert timing.scheduled_idle_seconds == 3600.0


def _profile(client_id: str, *, ready_end: float = 100.0, phase: float = 0.0) -> ClientEnvironment:
    return ClientEnvironment(
        client_id=client_id, availability_source_id=f"trace-{client_id}",
        trace_start_seconds=0.0, trace_end_seconds=100.0,
        ready_intervals_seconds=((0.0, ready_end),), phase_seconds=phase,
        upload_source_id=f"upload-{client_id}", upload_kib_per_second=1_000_000.0,
        computation_source_id=f"compute-{client_id}", computation_phone_model="fixture",
        computation_multiplier=1.0,
    )


def _dataset() -> TensorDataset:
    return TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))


def _coordinator(profiles, trainer, *, seed=4):
    clients = list(profiles)
    return EnvironmentFedAvgCoordinator(
        client_ids=clients, train_datasets={client: _dataset() for client in clients},
        environment=FixtureEnvironment(profiles),
        admission=RandomOrderFeasibleAdmission(seed), device=torch.device("cpu"),
        learning_rate=0.01, batch_size=1, local_epochs=1, run_seed=7,
        reference_batch_seconds=0.1, client_trainer=trainer,
    )


def _update_trainer(client_id, dataset, initial_state, **kwargs):
    del dataset, kwargs
    state = clone_state(initial_state)
    first_float = next(value for value in state.values() if torch.is_floating_point(value))
    first_float.add_(1.0 if client_id == "a" else 3.0)
    return ClientUpdate(client_id, state, 1, 0.5)


def test_no_eligible_and_zero_acceptance_preserve_model() -> None:
    coordinator = _coordinator({"a": _profile("a", ready_end=10.0, phase=50.0)}, _update_trainer)
    before = clone_state(coordinator.model.state_dict())
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0.0, clients_per_round=1,
        upload_window_seconds=1.0, round_period_seconds=10.0,
    )
    assert result.eligible_client_ids == ()
    assert result.client_records["a"]["status"] == "not_eligible"
    assert all(torch.equal(value, coordinator.model.state_dict()[key].cpu()) for key, value in before.items())


def test_all_training_failures_preserve_model_and_have_precedence() -> None:
    def failing_trainer(*args, **kwargs):
        raise RuntimeError("fixture failure")

    coordinator = _coordinator({"a": _profile("a", ready_end=0.05)}, failing_trainer)
    before = clone_state(coordinator.model.state_dict())
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0.0, clients_per_round=1,
        upload_window_seconds=1.0, round_period_seconds=10.0,
    )
    assert result.client_records["a"]["status"] == "training_failed"
    assert result.accepted_updates == ()
    assert all(torch.equal(value, coordinator.model.state_dict()[key].cpu()) for key, value in before.items())


def test_mixed_outcomes_aggregate_accepted_only_from_same_snapshot() -> None:
    profiles = {"a": _profile("a"), "b": _profile("b", ready_end=0.05)}
    coordinator = _coordinator(profiles, _update_trainer, seed=0)
    initial = clone_state(coordinator.model.state_dict())
    expected_a = _update_trainer("a", _dataset(), clone_state(initial))
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0.0, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=10.0,
    )
    assert result.client_records["a"]["status"] == "success"
    assert result.client_records["b"]["status"] == "availability_failed"
    assert [update.client_id for update in result.accepted_updates] == ["a"]
    expected = weighted_average([expected_a])
    assert all(torch.equal(value, coordinator.model.state_dict()[key].cpu()) for key, value in expected.items())


def test_all_success_matches_accepted_only_fedavg() -> None:
    profiles = {"a": _profile("a"), "b": _profile("b")}
    coordinator = _coordinator(profiles, _update_trainer)
    initial = clone_state(coordinator.model.state_dict())
    expected = weighted_average([
        _update_trainer(client, _dataset(), clone_state(initial)) for client in ("a", "b")
    ])
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0.0, clients_per_round=2,
        upload_window_seconds=1.0, round_period_seconds=10.0,
    )
    assert {update.client_id for update in result.accepted_updates} == {"a", "b"}
    assert all(torch.equal(value, coordinator.model.state_dict()[key].cpu()) for key, value in expected.items())


def test_scheduler_cannot_observe_future_availability() -> None:
    trained = False

    class GuardedEnvironment(FixtureEnvironment):
        def interval_available(self, client_id, start_seconds, end_seconds):
            assert trained, "future interval was queried before local execution"
            return super().interval_available(client_id, start_seconds, end_seconds)

    def trainer(client_id, dataset, initial_state, **kwargs):
        nonlocal trained
        trained = True
        return ClientUpdate(client_id, clone_state(initial_state), len(dataset), 0.0)

    profile = _profile("a")
    coordinator = EnvironmentFedAvgCoordinator(
        client_ids=["a"], train_datasets={"a": _dataset()},
        environment=GuardedEnvironment({"a": profile}), admission=RandomOrderFeasibleAdmission(1),
        device=torch.device("cpu"), learning_rate=0.01, batch_size=1, local_epochs=1,
        run_seed=1, reference_batch_seconds=0.1, client_trainer=trainer,
    )
    result = coordinator.run_round(
        1, simulated_round_start_seconds=0.0, clients_per_round=1,
        upload_window_seconds=1.0, round_period_seconds=10.0,
    )
    assert result.client_records["a"]["status"] == "success"
