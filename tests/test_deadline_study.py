from pathlib import Path

import pytest
import yaml

from fcs.deadline_study import build_plan, fairness_from_logs
from fcs.deadlines import DeadlineConfig, PostDispatchTiming, ResourceReservation, evaluate_update_outcomes
from fcs.evaluation_methods import _post_dispatch
from fcs.femnist_evaluation import _phase3_config, load_config


def test_deadline_plan_pairs_nominal_and_error_with_the_same_inputs():
    study = yaml.safe_load(Path("configs/deadline_pressure.yaml").read_text())
    base = load_config(Path(study["workloads"]["femnist"]))
    plan = build_plan(study, base, smoke=True)
    assert len(plan) == 20 and len({spec["run_id"] for spec in plan}) == 20
    group = [spec for spec in plan if spec["method"] == "greedy_accepted"]
    assert len({str(spec["seeds"]) for spec in group}) == 1
    assert len({spec["deadline_pressure"]["timing"]["seed"] for spec in group}) == 1
    stressed = next(spec for spec in group if spec["deadline_pressure"]["mode"] == "reservation_error")
    config = _phase3_config(base, stressed)
    assert config.provisional_service_deadline_seconds == 2.5
    assert config.upload_window_seconds == 0.75
    assert "greedy_accepted" in config.method_policy_seeds


def test_realized_timing_can_make_a_reserved_feasible_update_late():
    deadline = DeadlineConfig(10.0, 2.5, 0.75, 0.74, 3)
    resources = {"a": ResourceReservation("a", True, 0.2, 0.65)}
    actual, dispatch, audit = _post_dispatch(
        PostDispatchTiming(17, (3., 3.), (3., 3.)), 1, ("a",), ("a",),
        resources, resources, deadline, 0.0, 0.74, 0.1, False,
    )
    assert audit["planned"]["feasible"] and audit["rechecked"]["feasible"]
    assert audit["realized"]["reasons"] == ["upload_window", "service_deadline"]
    assert resources["a"].upload_seconds == 0.65
    outcome, = evaluate_update_outcomes(
        group=("a",), reservations=actual, metadata_seconds=0,
        scheduler_seconds=dispatch, deadline_seconds=2.5,
        dropped={"a": False}, interval_available=lambda *_: True,
    )
    assert outcome.late_return and not outcome.accepted
    assert outcome.unconstrained_completion_seconds == pytest.approx(audit["realized"]["serial_upload_end_seconds"])


def test_fairness_uses_round_start_counts_including_eligible_unserved_clients():
    rounds = [
        {"nominal_available_ids": ["a", "b", "c"], "accepted_ids": ["a", "b"]},
        {"nominal_available_ids": ["a", "c"], "accepted_ids": ["a"]},
    ]
    result = fairness_from_logs(rounds, dict(a=2, b=1, c=0, d=0))
    assert result["jain_accepted_count"] == pytest.approx(9 / 20)
    assert result["jain_accepted_per_eligible_opportunity"] == pytest.approx(2 / 3)
    assert result["clients_with_zero_eligible_opportunities"] == 1
    assert result["total_accepted_updates"] == 3
