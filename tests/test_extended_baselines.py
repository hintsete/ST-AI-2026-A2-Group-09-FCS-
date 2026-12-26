import numpy as np
import pytest

from fcs.baselines import BaselineClient, PolicyFeedback, adapt_native_proposal, create_baseline_policy
from fcs.deadlines import DeadlineConfig


def test_fedcsga_native_chromosome_and_admission():
    clients = [BaselineClient(key, n, 0.1, 0.6) for key, n in (("a", 30), ("b", 20), ("c", 10))]
    policy = create_baseline_policy("fedcsga", clients, seed=123)
    decision = policy.prepare_selection(1, policy.population, {}, DeadlineConfig(10, 5, 1, 0, 2), 0)
    assert set(decision.native_proposal) == {"a", "b"}
    assert len(decision.final_group) == 1
    assert decision.excluded[next(iter(decision.excluded))] == ("upload_window",)
    assert decision.evidence["fitness"] == pytest.approx(1 + (0.5 + 0.5 * 2 / 3))
    admitted = decision.final_group[0]
    policy.receive_feedback(1, [PolicyFeedback(admitted, True, True, "success", 0.7, training_loss=2)])
    assert policy.invitations[admitted] == 1
    assert sum(policy.invitations.values()) == 1
    assert policy.loss[admitted] == 2


def test_expired_dispatch_budget_rejects_proposal_without_training():
    clients = {"a": BaselineClient("a", 30, 0.1, 0.1)}
    decision = adapt_native_proposal("test", ("a",), clients, DeadlineConfig(10, 5, 1, 0, 1),
                                     4.5, {}, scheduler_seconds=0.6)
    assert decision.final_group == ()
    assert decision.excluded == {"a": ("service_deadline",)}


def test_gradient_adapters_bootstrap_and_keep_their_distinct_refresh_rules():
    clients = [BaselineClient(key, 10, 0.1, 0.1) for key in ("a", "b", "c")]
    divfl = create_baseline_policy("divfl", clients, seed=123)
    longfed = create_baseline_policy("longfed", clients, seed=123)
    deadline = DeadlineConfig(10, 5, 1, 0, 1)
    reports = {key: np.array([value], dtype=np.float32)
               for key, value in (("a", 0.0), ("b", 0.25), ("c", 0.5))}
    for policy in (divfl, longfed):
        assert policy.declare_reports(1, policy.population, 1).client_ids == ("a", "b", "c")
        assert policy.prepare_selection(1, policy.population, reports, deadline, 0).native_proposal == ("b",)
        assert policy.declare_reports(2, policy.population, 1).client_ids == ()
        policy.receive_feedback(1, [PolicyFeedback("b", True, True, "success", 0.2, gradient=np.array([10.0]))])
    assert longfed.distances[0, 1] == 0.25**2
    assert longfed.invitations["b"] == 1
    assert divfl.prepare_selection(2, divfl.population, {}, deadline, 0).native_proposal == ("c",)


def test_rbcsf_feedback_updates_invitation_queue_and_timing_separately():
    clients = [BaselineClient(key, 10, 0.1, 0.1) for key in ("a", "b")]
    policy = create_baseline_policy("rbcsf", clients, seed=123)
    deadline = DeadlineConfig(10, 5, 1, 0, 1)
    policy.declare_reports(1, policy.population, 1)
    decision = policy.prepare_selection(1, policy.population, {}, deadline, 0)
    assert decision.native_proposal == ("a",)
    policy.receive_feedback(1, [PolicyFeedback("a", True, False, "dropout", 0.2)])
    assert policy.queues == {"a": 0, "b": 0.25}
    np.testing.assert_array_equal(policy.design["a"], np.eye(3))
    policy.declare_reports(2, policy.population, 1)
    decision = policy.prepare_selection(2, policy.population, {}, deadline, 0)
    assert decision.native_proposal == ("b",)
    policy.receive_feedback(2, [PolicyFeedback("b", True, True, "success", 0.2)])
    assert policy.response["b"][0] > 0
