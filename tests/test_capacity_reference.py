from __future__ import annotations

import math

import numpy as np
import pytest

from fcs.target_accounting import RevisionAccountingLedger
from fcs.capacity_reference import (
    OperationalArrivals,
    build_reference_archive,
    freeze_operational_arrivals,
    solve_capacity_reference,
)
from fcs.deadlines import (
    DeadlineConfig,
    ResourceReservation,
    calibrate_probe,
    dispatch_with_fallback,
    evaluate_deadline_group,
    evaluate_metadata_phase,
    evaluate_update_outcomes,
    report_upload_seconds,
    summarize_deadline_metrics,
)
from fcs.rounds import ClientPublicObservation, PublicRoundObservations


def _deadline(**overrides: object) -> DeadlineConfig:
    values = dict(
        opportunity_period_seconds=100.0,
        service_deadline_seconds=10.0,
        upload_window_seconds=4.0,
        scheduler_reserve_seconds=1.0,
        client_count_limit=2,
        report_header_bytes=0,
    )
    values.update(overrides)
    return DeadlineConfig(**values)


def _resources() -> dict[str, ResourceReservation]:
    return {
        "A": ResourceReservation("A", True, 3.0, 2.0),
        "B": ResourceReservation("B", True, 4.0, 2.0),
        "C": ResourceReservation("C", False, 1.0, 0.5),
    }


def test_deadline_exact_boundary_serial_upload_and_rejections() -> None:
    fit = evaluate_deadline_group(("A", "B"), _resources(), _deadline(), metadata_seconds=1.0)
    assert fit.feasible and fit.completion_from_round_start_seconds == 10.0
    assert fit.service_seconds == 8.0  # max compute 4 + serial uploads 2+2, not max upload.
    assert "client_count" in evaluate_deadline_group(("A", "B"), _resources(), _deadline(client_count_limit=1), metadata_seconds=1).reasons
    assert "upload_window" in evaluate_deadline_group(("A", "B"), _resources(), _deadline(upload_window_seconds=3), metadata_seconds=1).reasons
    assert "service_deadline" in evaluate_deadline_group(("A", "B"), _resources(), _deadline(service_deadline_seconds=9), metadata_seconds=1).reasons
    assert evaluate_deadline_group((), _resources(), _deadline(), metadata_seconds=1).feasible
    assert "candidate_membership" in evaluate_deadline_group(("C",), _resources(), _deadline(), metadata_seconds=1).reasons


def test_payload_conversion_and_calibration_provenance() -> None:
    assert report_upload_seconds(1024, 2.0) == 0.5
    with pytest.raises(ValueError):
        report_upload_seconds(1024, 0)
    calls = 0

    def collect() -> tuple[float, str, int, int]:
        nonlocal calls
        calls += 1
        return (0.001 * calls, "model", 7998, 31992)

    result = calibrate_probe("A", collect)
    assert calls == 7 and result.warmup_count == 2
    assert result.raw_timing_seconds == pytest.approx((0.003, 0.004, 0.005, 0.006, 0.007))
    assert result.median_host_seconds == pytest.approx(0.005)
    assert "not phone time" in result.semantics


def test_metadata_cutoff_availability_and_status_separation() -> None:
    statuses = {"A": "eligible", "B": "eligible", "C": "not_eligible"}

    def current(client: str, when: float) -> str:
        return "not_eligible" if client == "B" and when >= 2 else statuses[client]

    result = evaluate_metadata_phase(
        client_ids=("A", "B", "C"), round_start_status=statuses,
        compute_seconds={"A": 1.0, "B": 1.0, "C": 1.0},
        upload_seconds={"A": 0.5, "B": 2.0, "C": 0.5}, cutoff_seconds=2.0,
        scheduler_reserve_seconds=1.0, current_status_at=current,
        interval_available=lambda client, start, end: client != "A" or end <= 2,
    )
    assert result.attempted_client_ids == ("A", "B")
    assert result.client_results["A"].receipt_status == "valid_report_received"
    assert result.client_results["B"].receipt_status == "metadata_cutoff_missed"
    assert result.client_results["C"].receipt_status == "not_attempted_round_start_unavailable"
    assert result.valid_report_client_ids == ("A",)


def test_scheduler_overrun_fallback_and_empty_keeps_overrun() -> None:
    resources = _resources()
    decision = dispatch_with_fallback(
        preferred_group=("A", "B"), evaluated_incumbents_best_first=(("A",),),
        reservations=resources, config=_deadline(scheduler_reserve_seconds=0.5),
        metadata_seconds=1, measured_scheduler_seconds=2,
    )
    assert decision.scheduler_reserve_exceeded and decision.used_fallback
    assert decision.selected_group == ("A",)
    empty = dispatch_with_fallback(
        preferred_group=("A", "B"), evaluated_incumbents_best_first=(),
        reservations=resources, config=_deadline(service_deadline_seconds=2, scheduler_reserve_seconds=0.5),
        metadata_seconds=1, measured_scheduler_seconds=2,
    )
    assert empty.selected_group == () and empty.empty_after_overrun and empty.metadata_scheduler_overrun
    zero_metrics = summarize_deadline_metrics(
        planned_preferred_feasible=False, dispatch=empty, outcomes=(), deadline_seconds=2
    )
    assert zero_metrics.invited_updates == 0 and zero_metrics.deadline_miss_rate is None
    assert zero_metrics.attempted_nonempty_rounds == 0 and zero_metrics.nonempty_round_overrun_rate is None


def test_update_outcome_categories_and_round_overrun_denominators() -> None:
    resources = _resources()
    dispatch = dispatch_with_fallback(
        preferred_group=("A",), evaluated_incumbents_best_first=(), reservations=resources,
        config=_deadline(), metadata_seconds=1, measured_scheduler_seconds=1,
    )
    outcomes = evaluate_update_outcomes(
        group=("A",), reservations=resources, metadata_seconds=7,
        scheduler_seconds=1, deadline_seconds=10, dropped={"A": False},
        interval_available=lambda client, start, end: True,
    )
    assert outcomes[0].status == "late_return"
    assert outcomes[0].unconstrained_completion_seconds == 13
    assert outcomes[0].cutoff_enforced_completion_seconds is None
    metrics = summarize_deadline_metrics(
        planned_preferred_feasible=True, dispatch=dispatch, outcomes=outcomes, deadline_seconds=10
    )
    assert metrics.invited_deadline_misses == 1 and metrics.deadline_miss_rate == 1
    assert metrics.nonempty_attempted_round_overruns == 1 and metrics.nonempty_round_overrun_rate == 1
    dropped = evaluate_update_outcomes(
        group=("A",), reservations=resources, metadata_seconds=0,
        scheduler_seconds=0, deadline_seconds=10, dropped={"A": True},
        interval_available=lambda client, start, end: True,
    )
    unavailable = evaluate_update_outcomes(
        group=("A",), reservations=resources, metadata_seconds=0,
        scheduler_seconds=0, deadline_seconds=10, dropped={"A": False},
        interval_available=lambda client, start, end: False,
    )
    assert dropped[0].status == "dropout"
    assert unavailable[0].status == "availability_failed"


def _analytical_archive(seed: int = 4):
    config = _deadline(service_deadline_seconds=10, upload_window_seconds=1, client_count_limit=1,
                       scheduler_reserve_seconds=0)
    resources = {
        "A": ResourceReservation("A", True, 0, 1),
        "B": ResourceReservation("B", True, 0, 1),
    }
    return build_reference_archive(population=("A", "B"), reservations=resources, deadline=config,
                                   metadata_seconds=0, construction_seed=seed)


def test_capacity_analytical_fixture_simplex_and_arrivals() -> None:
    archive = _analytical_archive()
    assert [group.client_ids for group in archive.groups] == [(), ("A",), ("B",)]
    solved = solve_capacity_reference(archive=archive, requests=(0.5, 0.5), acceptance_estimates=(0.8, 0.4))
    assert solved.probabilities == pytest.approx((0, 0.45, 0.55), abs=2e-7)
    assert solved.predicted_service == pytest.approx((0.36, 0.22), abs=2e-7)
    assert solved.objective == pytest.approx(0.049, abs=1e-10)
    assert solved.converged and solved.first_order_residual <= 1e-8
    arrivals = freeze_operational_arrivals(raw_requests=(0.5, 0.5), reference=solved)
    assert arrivals.arrivals == pytest.approx((0.36, 0.22))
    assert arrivals.withheld == pytest.approx((0.14, 0.28))


def test_capacity_determinism_empty_only_nonconvergence_and_invalid() -> None:
    assert _analytical_archive(8).groups == _analytical_archive(8).groups
    config = _deadline(client_count_limit=1)
    resources = {"A": ResourceReservation("A", False, 0, 0)}
    archive = build_reference_archive(population=("A",), reservations=resources, deadline=config,
                                      metadata_seconds=0, construction_seed=1)
    assert [group.client_ids for group in archive.groups] == [()]
    empty = solve_capacity_reference(archive=archive, requests=(0,), acceptance_estimates=(0.5,))
    assert empty.probabilities.tolist() == [1.0] and empty.predicted_service.tolist() == [0.0]
    finite = solve_capacity_reference(archive=_analytical_archive(), requests=(0.5, 0.5),
                                      acceptance_estimates=(0.8, 0.4), max_iterations=1, tolerance=1e-15)
    assert not finite.converged and math.isfinite(finite.objective) and finite.first_order_residual > 0
    with pytest.raises(ValueError):
        solve_capacity_reference(archive=_analytical_archive(), requests=(np.nan, 0), acceptance_estimates=(0.5, 0.5))


def test_reference_is_identical_across_noninput_ablation_and_credit_switches() -> None:
    outputs = []
    for repair_enabled in (False, True):
        for memory_enabled in (False, True):
            for credit_mode in ("accepted", "selection"):
                # These switches deliberately are not arguments to either resource-only function.
                assert isinstance(repair_enabled, bool) and isinstance(memory_enabled, bool) and credit_mode
                archive = _analytical_archive(seed=99)
                result = solve_capacity_reference(
                    archive=archive, requests=(0.5, 0.5), acceptance_estimates=(0.8, 0.4)
                )
                outputs.append((tuple(group.client_ids for group in archive.groups),
                                result.probabilities.copy(), result.predicted_service.copy()))
    assert all(output[0] == outputs[0][0] for output in outputs)
    assert all(np.array_equal(output[1], outputs[0][1]) for output in outputs)
    assert all(np.array_equal(output[2], outputs[0][2]) for output in outputs)


def _observations(available: tuple[bool, ...]) -> PublicRoundObservations:
    ids = tuple(chr(ord("A") + index) for index in range(len(available)))
    return PublicRoundObservations(ids, {
        client: ClientPublicObservation(
            "eligible" if available[index] else "not_eligible", available[index], available[index], (),
            10, 1.0, 0.1,
        )
        for index, client in enumerate(ids)
    })


def _arrivals(values: tuple[float, ...], *, witness: bool = True) -> OperationalArrivals:
    ids = tuple(chr(ord("A") + index) for index in range(len(values)))
    raw = np.array([0.1] * len(values))
    arrival = np.array(values)
    return OperationalArrivals(ids, raw, arrival, raw - arrival, {}, witness)


def test_accounting_credit_modes_failure_negative_credit_and_atomicity() -> None:
    accepted = RevisionAccountingLedger(("A",), request_rate=0.1, credit_mode="accepted")
    selection = RevisionAccountingLedger(("A",), request_rate=0.1, credit_mode="selection")
    for ledger in (accepted, selection):
        prepared = ledger.prepare_round(1, _observations((True,)), _arrivals((0.1,)))
        ledger.commit_round(prepared, invited_client_ids=("A",), accepted_client_ids=(),
                            terminal_statuses={"A": "availability_failed"},
                            invitation_feasible={"A": True}, witness_valid_at_dispatch=True)
    assert accepted.virtual_queues["A"] == pytest.approx(0.1)
    assert selection.virtual_queues["A"] == 0

    success = RevisionAccountingLedger(("A",), request_rate=0.1, credit_mode="accepted")
    prepared = success.prepare_round(1, _observations((True,)), _arrivals((0.1,)))
    before = success.to_dict()
    with pytest.raises(ValueError):
        success.commit_round(prepared, invited_client_ids=("A",), accepted_client_ids=("A",),
                             terminal_statuses={"A": "success"}, invitation_feasible={"A": False},
                             witness_valid_at_dispatch=True)
    assert success.to_dict() == before
    success.commit_round(prepared, invited_client_ids=("A",), accepted_client_ids=("A",),
                         terminal_statuses={"A": "success"}, invitation_feasible={"A": True},
                         witness_valid_at_dispatch=True)
    assert success.participation.to_dict()["clients"]["A"]["signed_balance"] == pytest.approx(-0.9)
    with pytest.raises(ValueError):
        success.commit_round(prepared, invited_client_ids=(), accepted_client_ids=(),
                             terminal_statuses={"A": "planner_not_selected"}, invitation_feasible={},
                             witness_valid_at_dispatch=True)


def test_worked_queue_update_witness_retention_and_serialization() -> None:
    ledger = RevisionAccountingLedger(("A", "B", "C"), request_rate=0.1, credit_mode="accepted")
    ledger.virtual_queues = {"A": 0.0, "B": 0.2, "C": 0.8}
    prepared = ledger.prepare_round(1, _observations((True, True, True)), _arrivals((0.1, 0.1, 0.1)))
    result = ledger.commit_round(
        prepared, invited_client_ids=("A",), accepted_client_ids=("A",),
        terminal_statuses={"A": "success", "B": "planner_not_selected", "C": "planner_not_selected"},
        invitation_feasible={"A": True}, witness_valid_at_dispatch=False,
    )
    assert ledger.virtual_queues == pytest.approx({"A": 0, "B": 0.3, "C": 0.9})
    assert result["arrival_retained_after_witness_invalidation"]
    restored = RevisionAccountingLedger.from_dict(ledger.to_dict())
    assert restored.to_dict() == ledger.to_dict()
    # One-step quadratic drift is bounded by the direct recurrence expansion.
    prior = np.array([0.0, 0.2, 0.8])
    delta = np.array([0.1, 0.1, 0.1]) - np.array([1, 0, 0])
    next_q = np.array([0.0, 0.3, 0.9])
    assert 0.5 * np.dot(next_q, next_q) <= 0.5 * np.dot(prior + delta, prior + delta) + 0.5 * np.dot(delta, delta)


def test_unavailable_unselected_opportunity_has_no_request_or_credit() -> None:
    ledger = RevisionAccountingLedger(("A",), request_rate=0.1, credit_mode="accepted")
    arrivals = OperationalArrivals(
        ("A",), np.array([0.0]), np.array([0.0]), np.array([0.0]), {"A": "not_eligible"}, True
    )
    prepared = ledger.prepare_round(1, _observations((False,)), arrivals)
    result = ledger.commit_round(
        prepared, invited_client_ids=(), accepted_client_ids=(),
        terminal_statuses={"A": "not_eligible"}, invitation_feasible={},
        witness_valid_at_dispatch=True,
    )
    assert result["clients"]["A"]["raw_request"] == 0
    assert ledger.virtual_queues["A"] == 0
