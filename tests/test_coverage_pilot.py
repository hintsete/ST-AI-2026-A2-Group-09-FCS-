"""Synthetic arrays/policies/fake learner only; no genuine model or data work."""
import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from fcs.baselines import BaselineClient, PolicyFeedback
from fcs.deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group, evaluate_update_outcomes
from fcs.reproducibility import keyed_seed
from fcs.revision import coverage_pilot as pilot, bee_replication as rep, run, policies
from fcs.revision.bee_search import BeePolicy
from fcs.revision.coverage_information import (
    ARMS, POLICY_DOMAIN, GradientCache, InformationPolicy, Pipeline, adjusted_clients, make_policy)
from fcs.revision.reference_timing import validate_timings
from fcs.revision.tasks import LocalResult, Partition


def config():
    return yaml.safe_load(pilot.DEFAULT.read_text())


def people():
    return tuple(BaselineClient(f"c{i}", 20, .1, .1, 1.) for i in range(3))


def policy(mode):
    return make_policy(mode, people(), 24, clients_per_round=2, request_rate=.1,
                       coverage_weight=1, reference_seed=7, options=None)


def pending(round_id=1):
    return {"c0": dict(vector=np.array([1., 0.], np.float32), client="c0", computed_round=round_id,
                       model_round=round_id - 1, model_sha256="synthetic", probe_indices_sha256="synthetic",
                       probe_examples=2, dimension=2, dtype="float32", bytes=8, computation_charge_seconds=.02)}


def test_exact_twelve_run_plan_and_fresh_paired_domains():
    settings = config()
    specs = pilot.grid(settings)
    assert len(specs) == len({s["run_id"] for s in specs}) == 12
    assert {s["partition"] for s in specs} == {29004}
    for task in ("cifar10", "femnist"):
        assert {s["arm"] for s in specs if s["task"] == task} == set(ARMS)
    assert [s["arm"] for s in specs[:6]] == ["abc_fresh", "random", "abc_cached", "fedcsga", "abc_no_coverage", "rbcsf"]
    assert [s["arm"] for s in specs[6:]] == list(reversed([s["arm"] for s in specs[:6]]))
    roots = settings["blocks"][0]["seeds"]
    assert len(set(roots.values())) == len(roots)
    for old in (29001, 29002, 29003):
        assert not set(roots.values()) & set(rep.seed_record(20261224, old)["seeds"].values())
    root = keyed_seed(roots["policy"], "policy")
    assert len({keyed_seed(POLICY_DOMAIN, root, a) for a in ARMS}) == 6
    bad = copy.deepcopy(settings)
    bad["blocks"][0]["partition"] = 29003
    with pytest.raises(ValueError):
        pilot.grid(bad)
    bad = copy.deepcopy(settings)
    bad["blocks"][0]["seeds"]["probe"] += 1
    with pytest.raises(ValueError, match="seed"):
        pilot.grid(bad)


def test_cache_empty_partial_full_and_causal_receipt():
    cache = GradientCache()
    ids = ("c0", "c1", "c2")
    assert not cache.entries and not np.stack(list(cache.vectors(ids).values())).any()
    cache.receive(pending(), [], 1)
    assert not cache.entries  # dropout/late/unaccepted do not update
    cache.receive(pending(), ["c0"], 1)
    with pytest.raises(RuntimeError, match="decision"):
        cache.before(1)
    assert cache.before(2)["c0"]["received_round"] == 1
    vectors = cache.vectors(ids)
    sim = policies.similarity_matrix(np.stack([vectors[c] for c in ids]))
    assert np.array_equal(sim, np.diag([1., 0., 0.]))
    # One known selected vector covers 1/3, not 1/1 (fixed candidate denominator).
    from fcs.revision.search import GroupProblem
    deadline = DeadlineConfig(600, 10, 2, .74, 3)
    problem = GroupProblem(ids, sim, [0, 2, 0], [.5] * 3, [.1] * 3, [.1] * 3, deadline, 0)
    assert problem.score((0,)).coverage == pytest.approx(1/3)
    assert problem.score((1,)).coverage == 0 and problem.score((1,)).queue == 1
    for c in ids[1:]:
        value = pending()["c0"]
        cache.receive({c: {**value, "client": c}}, [c], 1)
    vectors = cache.vectors(ids)
    assert np.all(policies.similarity_matrix(np.stack([vectors[c] for c in ids])) == 1)
    with pytest.raises(RuntimeError, match="lacks"):
        cache.receive({}, ["c1"], 2)


@pytest.mark.parametrize("mode", ARMS[:3])
def test_native_abc_budget_queue_weight_credit_and_incumbent(mode):
    p = policy(mode)
    deadline = DeadlineConfig(600, 10, 2, .74, 2)
    candidates = {c.client_id: c for c in people()}
    vectors = {c: np.eye(3, dtype=np.float32)[i] for i, c in enumerate(candidates)}
    for r in (1, 2, 3):
        request = p.declare_reports(r, tuple(candidates), 2)
        assert request.kind == ("gradient_probe" if mode == "abc_fresh" else "resource")
        before, prob = p.queue.copy(), p.acceptance.copy()
        p._queue_audit_snapshot = {}
        d = p.prepare_selection(r, candidates, vectors if mode == "abc_fresh" else {}, deadline, 0)
        a = d.evidence
        assert a["abc_score_requests"] <= 128 and a["completed_cycles"] <= 6
        assert a["final_fitness"] >= a["greedy_fitness"] - 1e-12
        assert a["queue_service"] == pytest.approx(sum(before[p.position[c]] * prob[p.position[c]] for c in d.final_group))
        if mode == "abc_no_coverage":
            assert a["coverage"] == 0
        validate_timings(p._reference_timing)
        accepted = d.final_group[:1]
        if mode == "abc_cached":
            p.pending = {c: {**pending(r)["c0"], "client": c} for c in d.final_group}
        feedback = [PolicyFeedback(c, True, c in accepted, "success" if c in accepted else "dropout", .2) for c in d.final_group]
        arrivals = p.arrivals.copy()
        p.receive_feedback(r, feedback)
        credit = np.array([c in accepted for c in p.ids])
        assert np.array_equal(p.queue, np.maximum(0, before + arrivals - credit))
        assert set(p.cache.entries) <= set(c for c in candidates)


def test_fresh_body_exactly_matches_existing_abc():
    fresh = policy("abc_fresh")
    old = BeePolicy(people(), fresh.seed, enabled=True, request_rate=.1, reference_seed=7)
    reports = {c.client_id: np.eye(3)[i] for i, c in enumerate(people())}
    deadline = DeadlineConfig(600, 10, 2, .74, 2)
    candidates = {c.client_id: c for c in people()}
    for p in (fresh, old):
        p.queue[:] = [.2, .4, .6]
        p.declare_reports(1, tuple(candidates), 2)
    a, b = [p.prepare_selection(1, candidates, reports, deadline, 0) for p in (fresh, old)]
    assert a.final_group == b.final_group
    for k in ("final_fitness", "greedy_fitness", "abc_score_requests", "completed_cycles", "events", "accounting"):
        assert a.evidence[k] == b.evidence[k]
    assert np.array_equal(fresh.arrivals, old.arrivals)


def test_cache_feedback_acceptance_only_and_unknown_still_selectable():
    p = policy("abc_cached")
    p.queue[:] = [0, 3, 0]
    deadline = DeadlineConfig(600, 10, 2, .74, 1)
    candidates = {c.client_id: c for c in people()}
    p.declare_reports(1, tuple(candidates), 1)
    d = p.prepare_selection(1, candidates, {}, deadline, 0)
    assert "c1" in d.final_group and not p.cache.entries
    p.pending = {"c1": {**pending()["c0"], "client": "c1"}}
    p.receive_feedback(1, [PolicyFeedback("c1", True, False, "dropout", .2)])
    assert not p.cache.entries
    p.declare_reports(2, tuple(candidates), 1)
    p.prepare_selection(2, candidates, {}, deadline, 0)
    p.pending = {"c1": {**pending(2)["c0"], "client": "c1"}}
    p.receive_feedback(2, [PolicyFeedback("c1", True, True, "success", .2)])
    assert p.cache.entries["c1"]["received_round"] == 2


def test_combined_payload_charged_once_in_plan_and_actual_completion():
    clients = {c.client_id: c for c in people()}
    env = SimpleNamespace(upload_seconds=lambda c, b: b / 100.)
    block = SimpleNamespace(clients=clients, payload=10, head_payload=8, environment=env)
    combined = adjusted_clients(block, SimpleNamespace(probe_seconds=.05), "abc_cached")
    assert combined["c0"].compute_seconds == pytest.approx(.15)
    assert combined["c0"].upload_seconds == pytest.approx(.18)
    assert adjusted_clients(block, None, "abc_fresh") is clients
    assert adjusted_clients(block, None, "abc_no_coverage") is clients
    deadline = DeadlineConfig(600, 2, .15, .74, 1)
    base_r = {c: ResourceReservation(c, True, v.compute_seconds, v.upload_seconds) for c, v in clients.items()}
    new_r = {c: ResourceReservation(c, True, v.compute_seconds, v.upload_seconds) for c, v in combined.items()}
    assert evaluate_deadline_group(("c0",), base_r, deadline, metadata_seconds=0).feasible
    assert not evaluate_deadline_group(("c0",), new_r, deadline, metadata_seconds=0).feasible
    realised = {c: replace(r, upload_seconds=r.upload_seconds * 2) for c, r in new_r.items()}
    o = evaluate_update_outcomes(group=("c0",), reservations=realised, metadata_seconds=.1, scheduler_seconds=.74,
        deadline_seconds=2, dropped={"c0": False}, interval_available=lambda *a: True)[0]
    assert o.unconstrained_completion_seconds == pytest.approx(.1 + .74 + .15 + .36)


def synthetic_block():
    clients = {c.client_id: c for c in people()}
    env = SimpleNamespace(clients={c: SimpleNamespace(computation_multiplier=1., upload_kib_per_second=1000.) for c in clients},
        current_status=lambda *a: "eligible", interval_available=lambda *a: True,
        upload_slowdown=lambda *a: 1., upload_seconds=lambda c, n: n / 80., mapping_record=lambda: {"synthetic": True})
    dropout = SimpleNamespace(tiers={c: "low" if c == "c0" else "high" if c == "c1" else "medium" for c in clients},
        probability=lambda c: .15 if c == "c0" else .45 if c == "c1" else .3,
        uniform=lambda r, c: .01 if c == "c1" else .9,
        dropped=lambda r, c: c == "c1")
    partition = Partition(tuple(clients), {c: np.arange(2*i, 2*i+2, dtype=np.int64) for i, c in enumerate(clients)}, 0, "synthetic")
    seeds = {k: i + 1 for i, k in enumerate(rep.DOMAINS)}
    return run.Block(env, dropout, partition, clients, DeadlineConfig(600, 10, 2, .74, 2), {c: 3 for c in clients}, seeds, 8, 8)


class FakeLearner:
    """No neural net. Synthetic dictionary arithmetic, scripted probe vectors."""
    instances = []
    def __init__(self, data, partition, **kwargs):
        self.data = data
        self.probes = {c: torch.tensor(v) for c, v in partition.indices.items()}
        self.probe_calls, self.train_calls, self.evaluations, self.events = [], [], [], []
        self.instances.append(self)

    def state(self):
        return {"synthetic": torch.tensor([0.])}

    def head_gradients(self, clients, state):
        self.probe_calls.append((tuple(clients), float(state["synthetic"][0])))
        self.events.append(("probe", tuple(clients), float(state["synthetic"][0])))
        return {c: np.array([1., i], np.float32) for i, c in enumerate(clients)}

    def train(self, client, start, shuffle_seed):
        self.train_calls.append((client, float(start["synthetic"][0])))
        self.events.append(("train", client, float(start["synthetic"][0])))
        return LocalResult({"synthetic": start["synthetic"] + 1}, 20, .5, 5., 20)

    def evaluate(self, state, split):
        assert split == "val"
        self.evaluations.append(split)
        return {"accuracy": .1, "loss": 2.}


@pytest.mark.parametrize("arm", ARMS)
def test_fake_only_pipeline_logs_causality_costs_pairing_and_no_test(monkeypatch, tmp_path, arm):
    monkeypatch.setattr(run, "Learner", FakeLearner)
    block = synthetic_block()
    data = SimpleNamespace(spec=SimpleNamespace(name="cifar10", probe_seconds=.01), labels=np.arange(6),
                           y={"val": torch.tensor([0, 1])}, device=torch.device("cpu"))
    study = run.Study("synthetic", str(tmp_path), {"cifar10": {"learning_rate": .1}}, [arm], [.1], [29004],
                      clients=3, clients_per_round=2, rounds=3, test_last_rounds=1)
    spec = {"task": "cifar10", "block": 1, "arm": arm, "method": arm, "partition": 29004,
            "run_id": f"synthetic-{arm}", "alpha": .1, "pressure": "moderate"}
    settings = config()
    manifest = {"identity_sha256": "synthetic", "identity": {"source_files": {}, "config_sha256": "synthetic"}}
    folder = tmp_path / arm
    folder.mkdir()
    context = Pipeline(arm, block)
    context.task = data.spec
    context.actual_clients = adjusted_clients(block, data.spec, arm)
    obs = pilot.Observer(folder, settings, tmp_path, manifest, context)
    # Force all clients' queues positive only to exercise scripted accepted/failed
    # probes in this SYNTHETIC fixture, never in the genuine pilot.
    original_factory = context.factory
    def factory(*a, **kw):
        p = original_factory(*a, **kw)
        if isinstance(p, InformationPolicy):
            p.queue[:] = [2, 3, 1]
        return p
    context.factory = factory
    original = run.run_one
    n, _ = context.execute(study, spec, data, block=replace(block, clients=context.actual_clients), observer=obs)
    assert run.run_one is original
    assert n["test_rounds_averaged"] == 0 and n["final_test"] is None
    result = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(x) for x in (folder / "rounds.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and result["invariants_passed"]
    assert all(isinstance(r["fallback_occurred"], bool) for r in rows)
    assert all(r["queue"] is None for r in rows) if arm in ARMS[3:] else all(r["queue"] is not None for r in rows)
    fake = FakeLearner.instances[-1]
    assert not any(c == "c1" for c, _ in fake.train_calls)
    if arm in ("abc_no_coverage", "random", "fedcsga", "rbcsf"):
        assert fake.probe_calls == []
        assert all(r["costs"]["probe_modeled_client_compute_seconds"] == 0 for r in rows)
    if arm == "abc_cached":
        assert rows[0]["coverage_cache"]["available_before"] == {}
        assert all(c not in r["coverage_cache"]["newly_received"] for r in rows for c in r["selected"] if c not in r["accepted"])
        assert all("c1" not in r["coverage_cache"]["available_before"] for r in rows)
        assert any("c1" in clients for clients, _ in fake.probe_calls)
        assert all(len(clients) == len(r["selected"]) for (clients, _), r in zip(fake.probe_calls, rows))
        assert all(r["costs"]["piggyback_reserved_bytes"] == 8 * len(r["selected"]) for r in rows)
        assert all(r["costs"]["piggyback_received_bytes"] == 8 * len(r["accepted"]) for r in rows)
        for r in rows[1:]:
            assert all(v["received_round"] < r["round"] for v in r["coverage_cache"]["available_before"].values())
        assert all(r["report_kind"] == "resource" for r in rows)
        last_probe = None
        for kind, clients, state in fake.events:
            if kind == "probe":
                last_probe = (clients, state)
            else:
                assert clients in last_probe[0] and state == last_probe[1]
    if arm == "abc_fresh":
        assert all(r["costs"]["piggyback_reserved_bytes"] == 0 for r in rows)
        assert all(r["report_kind"] == "gradient_probe" for r in rows)
    assert len(fake.evaluations) == 4


def test_plan_read_only_no_array_loading_generation_models_or_output(monkeypatch, tmp_path):
    settings = config()
    settings.update(output_root=str(tmp_path / "out"), partition_root=str(tmp_path / "partitions"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    base = run.load_study(Path(settings["base_config"]))
    old = replace(base, tasks={t: {**v, "alphas": [.1]} for t, v in base.tasks.items()})
    prior = {"study": asdict(old), "audit": {"bee": settings["bee"]}}
    monkeypatch.setattr(pilot, "previous_evidence", lambda s: (prior, {"verified": True}))
    monkeypatch.setattr(pilot, "baseline_evidence", lambda s: {"selected": "rbcsf"})
    monkeypatch.setattr(rep, "reject_artifact_seed_collisions", lambda s: None)
    monkeypatch.setattr(rep, "data_id", lambda *a: {"train_examples": 60})
    monkeypatch.setattr(run, "verify_traces", lambda *a: {})
    monkeypatch.setattr(qa := pilot.qa, "source_identity", lambda: {"behavior_files_sha256": {}})
    def forbidden(*a, **kw):
        raise AssertionError("plan must not load arrays, prepare data, construct models or probe")
    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(rep, "dirichlet_partition", forbidden)
    monkeypatch.setattr(run, "Learner", forbidden)
    _, _, manifest = pilot.build_plan(path)
    assert len(manifest["specs"]) == 12 and len(manifest["missing_partitions"]) == 2
    assert not Path(settings["output_root"]).exists() and not Path(settings["partition_root"]).exists()


def test_progress_reports_twelve_and_null_eta_before_timings(tmp_path):
    manifest = {"specs": pilot.grid(config())}
    result = pilot.progress(tmp_path, manifest)
    assert result["total"] == result["pending"] == 12
    assert result["completed"] == 0 and result["approximate_remaining_seconds_range"] is None


def test_resume_rejects_changed_identity_and_preserves_attempts(tmp_path):
    manifest = {"identity_sha256": "original", "specs": pilot.grid(config())}
    rep.write(tmp_path / "manifest.json", manifest)
    states = rep.validate_resume(tmp_path, manifest)
    assert len(states) == 12
    with pytest.raises(RuntimeError, match="incompatible"):
        rep.validate_resume(tmp_path, {**manifest, "identity_sha256": "changed"})
    folder = tmp_path / "runs" / manifest["specs"][0]["run_id"] / "attempt-001"
    folder.mkdir(parents=True)
    rep.write(folder / "status.json", {"state": "failed", "rounds_complete": 2})
    (folder / "rounds.jsonl").write_text("preserve partial synthetic artifact")
    rep.validate_resume(tmp_path, manifest)
    assert (folder / "rounds.jsonl").read_text() == "preserve partial synthetic artifact"


def test_missing_values_and_cost_units():
    assert pilot.nullable_difference(None, .2) is None
    assert pilot.nullable_difference(.2, .3) == pytest.approx(.1)
    assert pilot.qa.ratio(0, 0) is None and pilot.qa.ratio(2, 4) == .5
    a = pilot.search_activity([])
    assert a["abc_rounds"] == 0 and a["incumbent_retained_all_rounds"] is None


def test_extraction_never_overwrites_historical_or_previous_analysis(tmp_path):
    root = tmp_path / "history"
    root.mkdir()
    settings = {"completed_replication": str(root)}
    with pytest.raises(ValueError, match="outside"):
        pilot.extract_replication(settings, root / "new")
    dest = tmp_path / "old-analysis"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        pilot.extract_replication(settings, dest)


@pytest.mark.parametrize("reason", ["dropout", "late_return", "availability_failed"])
def test_no_cache_receipt_for_any_unaccepted_terminal_status(reason):
    p = policy("abc_cached")
    p.pending = pending()
    before = p.acceptance.copy()
    p.receive_feedback(1, [PolicyFeedback("c0", True, False, reason, .2)])
    assert not p.cache.entries and p.pending == {} and p.last_receipt["received"] == []
    assert p.acceptance[0] == pytest.approx(.8 * before[0])
