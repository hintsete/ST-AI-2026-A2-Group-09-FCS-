import math

import numpy as np
import pytest

from fcs.baselines import (
    BaselineClient, FedCSPolicy, FedFair3SelectionPolicy, OortPolicy,
    PolicyFeedback, PowerOfChoicePolicy, RandomFeasiblePolicy,
)
from fcs.deadlines import DeadlineConfig


def clients():
    return (
        BaselineClient("A", 10, 1.0, .2, 1.0),
        BaselineClient("B", 20, 2.0, .1, 2.0),
        BaselineClient("C", 30, .5, .8, .5),
        BaselineClient("D", 40, .2, 2.0, 1.5),
    )


def deadline(k=2, window=1.0, duration=5.0):
    return DeadlineConfig(10, duration, window, .05, k)


def candidates(*ids):
    source = {client.client_id: client for client in clients()}
    return {key: source[key] for key in ids}


def test_random_scan_is_deterministic_feasible_and_serializable():
    first = RandomFeasiblePolicy(clients(), 7)
    second = RandomFeasiblePolicy(clients(), 7)
    a = first.prepare_selection(1, candidates("A", "B", "C"), {}, deadline(), 0)
    b = second.prepare_selection(1, candidates("A", "B", "C"), {}, deadline(), 0)
    assert a == b and len(a.final_group) <= 2
    assert sum(candidates("A", "B", "C")[key].upload_seconds for key in a.final_group) <= 1
    second.load_state_dict(first.state_dict())
    assert second.state_dict() == first.state_dict()


def test_fedcs_published_incremental_step_and_old_heuristic_not_reused():
    policy = FedCSPolicy(clients(), 1)
    request = policy.declare_reports(1, ("A", "B", "C"), 2)
    assert request.kind == "fedcs_resource" and request.payload_bytes_each == 16
    decision = policy.prepare_selection(1, candidates("A", "B", "C"), {}, deadline(), 0)
    # A: .2+1, B: .1+2, C: .8+.5 => A is the hand-computed first step.
    assert decision.native_proposal[0] == "A"
    # With theta=1 after A, C's next increment .8 is below B's 1.1.
    assert decision.final_group == ("A", "C")
    assert decision.evidence["algorithm"] == "FedCS Algorithm 3"


def test_oort_statistical_utility_cold_start_success_failure_and_replay():
    assert OortPolicy.statistical_utility(2, 25, 2) == pytest.approx(2 * math.sqrt(12.5))
    policy = OortPolicy(clients(), 3, exploration=1, exploration_decay=1, exploration_min=1)
    cold = policy.prepare_selection(1, candidates("A", "B", "C"), {}, deadline(), 0)
    assert cold.evidence["explore"] and not cold.evidence["exploit"]
    policy.receive_feedback(1, [PolicyFeedback("A", True, True, "success", 1.2, 8, 2)])
    assert policy.arms["A"].reward == pytest.approx(20)
    assert "A" not in policy.unexplored and policy.arms["A"].count == 1
    old = policy.arms["B"].reward
    policy.receive_feedback(2, [PolicyFeedback("B", True, False, "dropout", 2.1)])
    assert old > 0 and policy.arms["B"].reward == 0
    assert policy.arms["B"].status is True and policy.arms["B"].count == 1
    assert "B" not in policy.unexplored
    restored = OortPolicy(clients(), 3, exploration=1, exploration_decay=1, exploration_min=1)
    restored.load_state_dict(policy.state_dict())
    assert restored.state_dict() == policy.state_dict()
    with pytest.raises(ValueError):
        policy.receive_feedback(3, [PolicyFeedback("C", True, True, "success", 1)])


def test_oort_pacer_transition_is_source_equation_driven():
    policy = OortPolicy(clients(), 3, pacer_step=1, pacer_delta=5)
    policy._last_exploit = ("A",)
    policy.successful_clients = {"A"}
    policy._pacer(1)
    before = policy.round_threshold
    policy._last_exploit = ("A",)
    policy.successful_clients = {"A"}
    policy._pacer(2)
    assert policy.round_threshold == before + 5


def test_powd_weighted_candidate_report_and_current_loss_ranking():
    first = PowerOfChoicePolicy(clients(), 4)
    second = PowerOfChoicePolicy(clients(), 4)
    report = first.declare_reports(1, ("A", "B", "C", "D"), 2)
    assert report == second.declare_reports(1, ("A", "B", "C", "D"), 2)
    assert len(report.client_ids) == 4 and report.requires_current_model
    values = {key: float(i) for i, key in enumerate(report.client_ids, 1)}
    decision = first.prepare_selection(1, candidates(*report.client_ids), values, deadline(), 0)
    expected = sorted(report.client_ids, key=lambda key: (-values[key], report.client_ids.index(key)))[:2]
    assert list(decision.native_proposal) == expected
    empty = first.declare_reports(2, (), 2)
    assert empty.client_ids == ()


def test_fedfair3_equation_probability_participation_and_feedback():
    policy = FedFair3SelectionPolicy(clients(), 5)
    decision = policy.prepare_selection(1, candidates("A", "B"), {}, deadline(), 0)
    # Cold start lambda is not circularly applied: utility is n * RMS(=1).
    assert decision.evidence["probability"] == pytest.approx({"A": 1/3, "B": 2/3})
    selected = decision.native_proposal[0]
    policy.receive_feedback(1, [PolicyFeedback(selected, True, True, "success", 1, 18, 2)])
    assert policy.invitations[selected] == 1 and policy.rms_loss[selected] == 3
    state = policy.state_dict()
    restored = FedFair3SelectionPolicy(clients(), 5)
    restored.load_state_dict(state)
    assert restored.state_dict() == state


def test_empty_ties_invalid_and_adapter_exclusions():
    policy = RandomFeasiblePolicy(clients(), 1)
    assert policy.prepare_selection(1, {}, {}, deadline(), 0).final_group == ()
    with pytest.raises(ValueError):
        OortPolicy.statistical_utility(1, float("nan"), 1)
    with pytest.raises(ValueError):
        BaselineClient("X", 0, 1, 1).validate()
    fedcs = FedCSPolicy(clients(), 1)
    result = fedcs.prepare_selection(1, candidates("A", "C", "D"), {}, deadline(k=1), 0)
    assert len(result.final_group) == 1 and result.excluded


def test_optional_loss_moment_is_observational(monkeypatch):
    import torch
    from torch.utils.data import TensorDataset
    from fcs.federation import train_client
    from fcs.model import create_model
    from fcs.reproducibility import seed_global

    seed_global(9)
    state = create_model().state_dict()
    dataset = TensorDataset(torch.rand(4, 1, 28, 28), torch.tensor([0, 1, 2, 3]))
    plain = train_client("A", dataset, state, device=torch.device("cpu"), learning_rate=.1,
                         batch_size=2, local_epochs=1, shuffle_seed=8)
    observed = train_client("A", dataset, state, device=torch.device("cpu"), learning_rate=.1,
                            batch_size=2, local_epochs=1, shuffle_seed=8,
                            collect_loss_second_moment=True)
    assert plain.mean_training_loss == observed.mean_training_loss
    assert all(torch.equal(plain.state[key], observed.state[key]) for key in plain.state)
    assert observed.loss_squared_sum > 0 and observed.loss_observations == 4
