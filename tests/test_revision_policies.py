import itertools

import numpy as np
import pytest

from fcs.baselines import BaselineClient, OortPolicy, PolicyFeedback
from fcs.deadlines import DeadlineConfig
from fcs.revision import policies
from fcs.revision.metrics import fairness, jain
from fcs.revision.policies import (
    LABELS, OWN, SIMPLE, CorrectedOort, FedCSGAPolicy, FedFair3Equation, FedFair3Prose, LongFedPolicy,
    RBCSFPolicy, _facility_order, create_policy, distance_matrix,
)

WIDE = DeadlineConfig(3600, 1000.0, 900.0, 0.74, 3)


def clients(n=8):
    return tuple(BaselineClient(f"c{i}", 20 + i, 0.1 + 0.01 * i, 0.2 + 0.02 * i, 1.0 + i) for i in range(n))


def by_id(items):
    return {c.client_id: c for c in items}


def won(c, loss=1.0):
    return PolicyFeedback(c, True, True, "success", 0.5, loss ** 2 * 5, 5, loss)


def lost(c):
    return PolicyFeedback(c, True, False, "dropout", 0.5)


@pytest.mark.parametrize("name", [*SIMPLE, *OWN, "rbcsf"])
def test_every_method_is_feasible_and_deterministic(name):
    people = clients()
    vectors = {c.client_id: np.random.default_rng(i).normal(size=5) for i, c in enumerate(people)}
    histories = []
    for _ in range(2):
        policy = create_policy(name, people, 3, clients_per_round=3, request_rate=0.3)
        groups = []
        for r in range(1, 7):
            online = tuple(c.client_id for c in people if (int(c.client_id[1]) + r) % 4)
            request = policy.declare_reports(r, online, 3)
            assert set(request.client_ids) <= set(online)
            reports = vectors if request.kind == "gradient_probe" else {c: 1.0 for c in request.client_ids}
            chosen = policy.prepare_selection(r, {c: by_id(people)[c] for c in online}, reports, WIDE, 0.1).final_group
            assert len(chosen) == len(set(chosen)) <= 3 and set(chosen) <= set(online)
            if name not in OWN:
                assert len(chosen) == 3  # spare capacity is always filled
            policy.receive_feedback(r, [won(c) if i else lost(c) for i, c in enumerate(chosen)])
            groups.append(chosen)
        assert policy.prepare_selection(7, {}, {}, WIDE, 0.0).final_group == ()
        histories.append(groups)
    assert histories[0] == histories[1]
    assert name in LABELS


def test_no_archive_policy_skips_construction_and_preserves_accepted_service(monkeypatch):
    people = clients(6)
    candidates = by_id(people)
    reports = {c: np.eye(len(people))[i] for i, c in enumerate(candidates)}
    original = create_policy("ga", people, 7, clients_per_round=3, request_rate=0.1)

    def unexpected(*args, **kwargs):
        pytest.fail("archive allocated for an archive-free policy")

    monkeypatch.setattr(policies, "GroupArchive", unexpected)
    variant = create_policy("ga_no_archive", people, 7, clients_per_round=3, request_rate=0.1)
    configured = create_policy("ga", people, 7, clients_per_round=3, request_rate=0.1, options={"memory": False})
    for policy in (original, variant, configured):
        policy.queue[:] = 1.5
        policy.declare_reports(1, candidates, 3)
        policy.prepare_selection(1, candidates, reports, WIDE, 0.0)
        policy.receive_feedback(1, [won("c0"), lost("c1")])
        assert policy.queue == pytest.approx(1.5 + policy.arrivals - np.array([1, 0, 0, 0, 0, 0]))
        assert policy.acceptance == pytest.approx([0.6, 0.4, 0.5, 0.5, 0.5, 0.5])
    assert original.arrivals == pytest.approx(variant.arrivals)
    assert original.archive.entries
    assert variant.archive is configured.archive is None
    for policy in (original, variant, configured):
        policy.declare_reports(2, candidates, 3)
    baseline_decision = original.prepare_selection(2, candidates, reports, WIDE, 0.0)
    archive_free_decision = variant.prepare_selection(2, candidates, reports, WIDE, 0.0)
    assert baseline_decision.evidence["remembered_groups"] > 0
    assert archive_free_decision.evidence["remembered_groups"] == 0
    assert archive_free_decision == configured.prepare_selection(2, candidates, reports, WIDE, 0.0)


def test_corrected_oort_recovers_clients_from_a_round_where_everyone_failed():
    people = clients(4)
    for kind, expected in ((OortPolicy, False), (CorrectedOort, True)):
        policy = kind(people, 1)
        policy.declare_reports(1, tuple(by_id(people)), 3)
        policy.prepare_selection(1, by_id(people), {}, WIDE, 0.0)
        policy.receive_feedback(1, [lost("c0"), lost("c1"), lost("c2")])
        seen = set()
        for r in range(2, 30):
            policy.declare_reports(r, tuple(by_id(people)), 3)
            group = policy.prepare_selection(r, by_id(people), {}, WIDE, 0.0).final_group
            seen |= set(group)
            policy.receive_feedback(r, [won(c) for c in group])
        assert ({"c0", "c1", "c2"} <= seen) is expected
        assert bool({"c0", "c1", "c2"} & seen) is expected


def test_fedfair3_variants_prioritise_opposite_clients():
    people = clients(4)
    prose, equation = FedFair3Prose(people, 1), FedFair3Equation(people, 1)
    for policy in (prose, equation):
        policy.receive_feedback(1, [won("c0")])
    assert (prose._prioritised("c0"), prose._prioritised("c1")) == (False, True)
    assert (equation._prioritised("c0"), equation._prioritised("c1")) == (True, False)


def test_fedcsga_finds_the_best_subset_and_uses_loss():
    people = clients(8)
    policy = FedCSGAPolicy(people, 5)
    policy.selected = {c: i % 5 for i, c in enumerate(policy.population)}
    score = policy.resource_scores(policy.population)
    ids = sorted(score)
    resource = np.array([score[c] for c in ids])
    history = np.exp(-0.03 * np.array([policy.selected[c] for c in ids]))
    _, found = policy._evolve(np.random.default_rng(0), resource, history, 3)
    best = max(resource[list(s)].sum() * history[list(s)].mean() for s in itertools.combinations(range(8), 3))
    assert found == pytest.approx(best)
    policy.receive_feedback(1, [won("c1", 0.25), lost("c2")])
    assert policy.loss["c1"] == 0.25 and policy.loss["c2"] == 20.0


def test_rbcsf_queue_and_bandit():
    policy = RBCSFPolicy(clients(4), 1, rate=0.25)
    policy.receive_feedback(1, [won("c0"), lost("c1")])
    assert policy.queue == {"c0": 0.0, "c1": 0.0, "c2": 0.25, "c3": 0.25}  # credit for selection
    assert np.any(policy.target["c0"]) and not np.any(policy.target["c1"])
    context = np.array([1.0, 1.0, 0.2])
    expected = np.eye(3) + np.outer(context, context)
    assert np.allclose(policy.gram["c0"], expected)
    policy = RBCSFPolicy(clients(6), 1, rate=0.25, tradeoff=2.0)
    policy.queue = {f"c{i}": q for i, q in enumerate((0.1, 3, 0.5, 2, 0.2, 1))}
    times = {f"c{i}": t for i, t in enumerate((0.1, 2, 0.3, 1, 0.2, 0.9))}
    policy.estimate = times.__getitem__
    native = policy.prepare_selection(1, policy.population, {}, WIDE, 0.0).evidence["native_subset"]
    cost = lambda s: 2 * max(times[c] for c in s) - sum(policy.queue[c] for c in s)
    assert cost(native) == pytest.approx(min(cost(s) for s in itertools.combinations(times, 3)))


def test_facility_order_and_longfed_queues():
    points = np.array([[0.0], [0.1], [5.0], [5.1], [5.2]])
    order = _facility_order(distance_matrix(points), np.zeros(5))
    assert {order[0], order[1]} & {0, 1} and {order[0], order[1]} & {2, 3, 4}
    policy = LongFedPolicy(clients(2), 1)
    policy._reference = {"c0": "c1", "c1": "c0"}
    policy.receive_feedback(1, [won("c0")])
    assert policy.upper == {"c0": pytest.approx(0.99), "c1": 0.0}
    assert policy.lower == {"c0": 0.0, "c1": pytest.approx(0.99)}
    same = {"c0": np.zeros(3), "c1": np.zeros(3)}
    assert policy.prepare_selection(2, policy.population, same, WIDE, 0.0).native_proposal[0] == "c1"


def test_fairness_metric():
    result = fairness({"a": 2, "b": 1, "c": 0}, {"a": 4, "b": 2, "c": 0})
    assert result["jain_eligibility_normalised"] == pytest.approx(1.0)
    assert result["jain_accepted"] == pytest.approx(9 / 15)
    assert result["never_eligible_clients"] == 1
    assert jain([0, 0]) is None
    with pytest.raises(ValueError):
        fairness({"a": 2}, {"a": 1})


def test_longfed_threshold_diagnostics():
    people = clients(3)
    vectors = {"c0": np.array([10.0, 0.0]), "c1": np.array([20.0, 0.1]), "c2": np.array([0.0, 10.0])}
    for unit, expected in ((False, 0.0), (True, 2 / 3)):
        policy = LongFedPolicy(people, 1, unit_similarity=unit)
        policy.receive_feedback(1, [won("c0")])
        policy.prepare_selection(2, by_id(people), vectors, WIDE, 0.0)
        found = policy.diagnostics()
        assert found["similar_pairs_raw"] == 0.0 and found["similar_pairs_unit"] == pytest.approx(1 / 3)
        assert found["clients_with_a_reference"] == pytest.approx(expected)
