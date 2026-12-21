from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import pytest

from fcs.accounting import ParticipationLedger
from fcs.rounds import ClientPublicObservation, PublicRoundObservations
from fcs.configuration import planner_config_from_mapping
from fcs.configuration import ga_config_from_mapping
from fcs.configuration import load_benchmark_config
from fcs.capacity_utility import CapacityUtilityScheduler


def test_witness_preserves_raw_demand_and_uses_only_prior_accepted_losses():
    base = load_benchmark_config(Path("configs/benchmark_cpu.yaml"))
    planner = CapacityUtilityScheduler(planner_config_from_mapping(base), 1, 2, fixed_acceptance=0.5)
    writers = ("a", "b", "blocked")
    observations = PublicRoundObservations(writers, {
        writer: ClientPublicObservation("eligible", True, writer != "blocked", (), 100, .2,
                                        1.1 if writer == "blocked" else .75)
        for writer in writers
    })
    limits = {"clients_per_round": 1, "upload_window_seconds": 1.0, "round_period_seconds": 5}
    ledger = ParticipationLedger(writers, request_rate=.5, estimator_p0=.5, estimator_alpha=.2)
    prepared = ledger.prepare_round(1, observations)
    plan = planner.plan_round(1, observations, prepared, **limits)
    record = plan.record
    assert sum(record["final_execution_probabilities"]) == pytest.approx(1)
    assert sum(record["operational_request"].values()) <= .5
    assert record["raw_request"]["blocked"] == .5
    assert record["operational_request"]["blocked"] == 0
    for writer in writers:
        groups = record["archive"]["groups"]
        implied = sum(probability for group, probability in zip(groups, record["final_execution_probabilities"], strict=True)
                      if writer in group["client_ids"]) * .5
        assert record["estimated_service"][writer] == pytest.approx(implied)
        assert record["operational_request"][writer] <= implied + 1e-10
        assert record["operational_request"][writer] >= record["protected_operational_target"][writer] - 1e-10
    assert set(record["learning_value"].values()) == {1}

    actual = plan.client_ids
    assert len(actual) == 1
    ledger.commit_round(prepared, admitted_client_ids=actual, accepted_client_ids=actual,
                        terminal_statuses={writer: "success" if writer in actual else "planner_not_selected"
                                           for writer in writers})
    planner.observe_result(1, plan, [SimpleNamespace(client_id=actual[0], mean_training_loss=7)])
    next_plan = planner.plan_round(2, observations, ledger.prepare_round(2, observations), **limits)
    assert next_plan.record["learning_value"][actual[0]] > 1
    assert set(next_plan.record["estimated_acceptance"].values()) == {.5}
    with pytest.raises(ValueError, match="already been committed"):
        planner.observe_result(1, plan, [])


def test_large_candidate_fallback_uses_bounded_ga():
    base = load_benchmark_config(Path("configs/benchmark_cpu.yaml"))
    ga = replace(ga_config_from_mapping(base), max_fitness_requests_per_round=32)
    planner = CapacityUtilityScheduler(planner_config_from_mapping(base), 1, 2,
                               candidate_ga_config=ga, exact_group_limit=1)
    clients = ("a", "b", "c")
    observations = PublicRoundObservations(clients, {
        client: ClientPublicObservation("eligible", True, True, (), 100, .1, .45)
        for client in clients
    })
    ledger = ParticipationLedger(clients, request_rate=.5, estimator_p0=.5, estimator_alpha=.2)
    plan = planner.plan_round(1, observations, ledger.prepare_round(1, observations),
                             clients_per_round=2, upload_window_seconds=1, round_period_seconds=5)
    assert plan.record["candidate_search"] == "ga_candidates"
    assert 0 < plan.record["candidate_ga_fitness_requests"] <= 32
    assert all(group["reserved_upload_seconds"] <= 1 for group in plan.record["archive"]["groups"])


def test_learning_can_use_the_whole_mixture_when_capacity_needs_are_met():
    base = load_benchmark_config(Path("configs/benchmark_cpu.yaml"))
    planner = CapacityUtilityScheduler(planner_config_from_mapping(base), 1, 2, fixed_acceptance=.5)
    clients = ("a", "b")
    observations = PublicRoundObservations(clients, {
        client: ClientPublicObservation("eligible", True, True, (), 100, .1, .2)
        for client in clients
    })
    ledger = ParticipationLedger(clients, request_rate=.05, estimator_p0=.5, estimator_alpha=.2)
    plan = planner.plan_round(1, observations, ledger.prepare_round(1, observations),
                             clients_per_round=2, upload_window_seconds=1, round_period_seconds=5)
    assert plan.record["learning_mixture_share"] == pytest.approx(1)
    assert plan.record["operational_request"] == pytest.approx({"a": .05, "b": .05})
