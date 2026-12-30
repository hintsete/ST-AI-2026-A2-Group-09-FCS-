"""Synthetic fixtures only: fake learner, scripted vectors and temporary artifacts."""
import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from fcs.revision import cached_replication as new, coverage_pilot as old
from fcs.revision import cache_reporting as reporting, cache_audit as audit
from fcs.revision import bee_replication as rep, run
import test_coverage_pilot as fixtures


def settings():
    return yaml.safe_load(new.DEFAULT.read_text())


def synthetic_record(t, before=None, selected=(), accepted=()):
    before = before or {}
    return dict(round=t, independently_feasible_ids=["a", "b", "c"], candidate_ids=["a", "b"],
                selected=list(selected), accepted=list(accepted), coverage_cache=dict(
                    available_before=before, newly_received=list(accepted),
                    first_time_entries=[c for c in accepted if c not in before],
                    receipt_provenance={c: dict(client=c, computed_round=t, received_round=t, model_round=t-1) for c in accepted}))


def test_exact_grid_fresh_domains_and_dispersed_order():
    s = settings()
    specs = new.grid(s)
    assert len(specs) == len({x["run_id"] for x in specs}) == 8
    assert [(x["task"], x["arm"]) for x in specs] == list(new.ORDER)
    for task in ("cifar10", "femnist"):
        group = [x for x in specs if x["task"] == task]
        assert {x["arm"] for x in group} == set(new.ARMS)
        assert len({x["policy_seed"] for x in group}) == 4
    assert {x["partition"] for x in specs} == {29005}
    for key in ("partition", "seeds"):
        bad = copy.deepcopy(s)
        if key == "partition":
            bad["blocks"][0][key] = 29004
        else:
            bad["blocks"][0][key]["dropout"] += 1
        with pytest.raises(ValueError):
            new.grid(bad)
    bad = copy.deepcopy(s)
    bad["execution_order"].reverse()
    with pytest.raises(ValueError, match="order"):
        new.grid(bad)


def test_unknown_event_counters_are_not_final_uncached_cohort():
    first = synthetic_record(1, selected=("a", "b"), accepted=("a",))
    before = audit.after_cache({}, first)
    second = synthetic_record(2, before, selected=("a", "b"), accepted=())
    x = reporting.corrected_summary([first, second], ["a", "b", "c", "d"], True)
    c = x["cache_summary"]
    assert c["unknown_at_decision_invitations"] == 3
    assert c["unknown_at_decision_acceptances"] == 1
    assert c["final_never_cached_clients"] == 3
    assert c["final_never_cached_clients_invitations"] == 2
    assert c["final_never_cached_clients_acceptances"] == 0
    assert c["never_cached_client_invitations"] == 3
    e = x["eligibility_context"]
    assert e["never_independently_feasible"]["client_ids"] == ["d"]
    assert e["ever_feasible_never_candidate"]["client_ids"] == ["c"]
    assert e["ever_candidate_never_invited"]["count"] == 0
    assert e["invited_never_accepted"]["client_ids"] == ["b"]
    assert e["ever_feasible_never_cached"]["client_ids"] == ["b", "c"]


def test_age_clocks_missing_values_and_observation_weighting():
    entry = dict(computed_round=1, received_round=2, model_round=0)
    d = reporting.round_details(5, {"a": entry}, ["a", "b"], ["b"], [], {1: 0, 5: 2})
    stats = d["age_statistics"]
    assert stats["candidate"]["computation_round_age"]["mean"] == 4
    assert stats["candidate"]["receipt_round_age"]["mean"] == 3
    assert stats["candidate"]["global_aggregation_version_age"]["mean"] == 2
    assert stats["selected"]["computation_round_age"]["count"] == 0
    assert stats["selected"]["computation_round_age"]["p95"] is None
    assert "client-round" in d["age_convention"]["weighting"]
    assert reporting.round_details(1, {}, [], [], [], {}, False) is None
    baseline = reporting.corrected_summary([synthetic_record(1)], ["a", "b"], False)
    assert baseline["cache_summary"]["final_never_cached_clients"] is None
    assert baseline["cache_summary"]["age_statistics"] is None
    assert baseline["eligibility_context"]["ever_feasible_never_cached"] is None


def test_future_round_reporting_is_reconciled_not_trusted():
    r = synthetic_record(1, selected=("a",), accepted=("a",))
    r["cache_reporting"] = reporting.round_details(1, {}, r["candidate_ids"], r["selected"], r["accepted"], {1:0})
    reporting.corrected_summary([r], ["a", "b", "c"], True)
    r["cache_reporting"]["unknown_at_decision_invitations"] += 1
    with pytest.raises(ValueError, match="reconstructed"):
        reporting.corrected_summary([r], ["a", "b", "c"], True)


@pytest.mark.parametrize("arm", new.ARMS)
def test_reporting_overlay_keeps_synthetic_decisions_costs_and_rng(monkeypatch, tmp_path, arm):
    # Existing integration fixture uses ONLY a fake arithmetic learner and scripted
    # probe vectors; no neural network, real dataset or model evaluation is used.
    a, b = tmp_path / "old", tmp_path / "new"
    a.mkdir(); b.mkdir()
    fixtures.test_fake_only_pipeline_logs_causality_costs_pairing_and_no_test(monkeypatch, a, arm)
    monkeypatch.setattr(old, "Observer", new.Observer)
    rng = np.random.get_state()
    fixtures.test_fake_only_pipeline_logs_causality_costs_pairing_and_no_test(monkeypatch, b, arm)
    assert all(np.array_equal(x, y) for x, y in zip(rng, np.random.get_state()))
    left = [json.loads(x) for x in (a / arm / "rounds.jsonl").read_text().splitlines()]
    right = [json.loads(x) for x in (b / arm / "rounds.jsonl").read_text().splitlines()]
    for x, y in zip(left, right):
        for field in ("selected", "accepted", "accepted_examples", "candidate_ids", "online_ids",
                      "keyed_dropout_uniform_after_feedback", "accepted_credit", "seed_domains"):
            assert x[field] == y[field]
        for field in ("update_reserved_payload_bytes", "update_received_payload_bytes", "piggyback_reserved_bytes",
                      "piggyback_received_bytes", "probe_modeled_client_compute_seconds", "report_phase_seconds"):
            assert x["costs"][field] == y["costs"][field]
        if arm == "abc_cached":
            for field in ("before", "after", "arrivals", "acceptance_before", "objective", "coverage", "queue_service"):
                assert x["queue"][field] == y["queue"][field]
            assert y["cache_reporting"] is not None
            assert y["search_module"]["abc_score_requests"] <= 128
        else:
            assert y["cache_reporting"] is None
    result = json.loads((b / arm / "summary.json").read_text())
    c = reporting.corrected_summary(right, result["native_summary"]["accepted_counts"], arm == "abc_cached")
    assert result["eligibility_context"] == c["eligibility_context"]
    for k, v in c["cache_summary"].items():
        assert result["cache_summary"][k] == v
    # Exercise new completion reconciliation on this short synthetic horizon;
    # the unchanged lower layer's 300-round check is independently tested.
    with monkeypatch.context() as patch:
        patch.setattr(old, "verify_rounds", lambda *a: right)
        assert new.verify_rounds(b / arm, result) == right
        right[0]["costs"]["update_reserved_payload_bytes"] += 1
        with pytest.raises(RuntimeError, match="payload accounting"):
            new.verify_rounds(b / arm, result)


def test_plan_never_loads_samples_generates_partitions_or_constructs_models(monkeypatch, tmp_path):
    s = settings()
    s.update(output_root=str(tmp_path / "outputs"), partition_root=str(tmp_path / "partitions"), completed_pilot=str(tmp_path / "prior"))
    (tmp_path / "prior").mkdir()
    rep.write(tmp_path / "prior/manifest.json", {"baseline": {}, "software": {
        "python": old.sys.version, "torch": rep.torch.__version__, "numpy": np.__version__, "device": "cpu"}})
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(s))
    base = run.load_study(Path(s["base_config"]))
    prior = replace(base, tasks={t: {**v, "alphas": [.1]} for t, v in base.tasks.items()})
    monkeypatch.setattr(new, "compatibility", lambda s: ({"study": asdict(prior)}, {"executed_source_files": {}}))
    monkeypatch.setattr(new, "collision_check", lambda *a: {})
    monkeypatch.setattr(rep, "data_id", lambda *a: {"train_examples": 60})
    monkeypatch.setattr(run, "verify_traces", lambda *a: {})
    monkeypatch.setattr(new.qa, "source_identity", lambda: {})
    def forbidden(*a, **kw):
        raise AssertionError("plan may not access samples, construct/evaluate a model, probe or generate data")
    for module, name in ((np, "load"), (rep, "dirichlet_partition"), (run, "Learner")):
        monkeypatch.setattr(module, name, forbidden)
    _, _, plan = new.build_plan(config)
    assert len(plan["specs"]) == 8 and len(plan["missing_partitions"]) == 2
    assert not Path(s["output_root"]).exists() and not Path(s["partition_root"]).exists()


def test_collision_check_scans_local_metadata_not_own_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs/history").mkdir(parents=True)
    s = settings_from_repository()
    s.update(output_root="outputs/own", partition_root="parts/own", protocol="own.md")
    new.collision_check(s, "own.yaml")
    rep.write(tmp_path / "outputs/history/manifest.json", {"partition": 29005})
    with pytest.raises(ValueError, match="partition"):
        new.collision_check(s, "own.yaml")


def settings_from_repository():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / new.DEFAULT).read_text())


def test_pending_progress_and_strict_resume_no_overwrite(tmp_path):
    m = {"identity_sha256": "synthetic", "specs": new.grid(settings())}
    p = old.progress(tmp_path, m)
    assert p["pending"] == p["total"] == 8 and p["completed"] == 0
    assert p["approximate_remaining_seconds_range"] is None
    rep.write(tmp_path / "manifest.json", m)
    assert len(rep.validate_resume(tmp_path, m)) == 8
    with pytest.raises(RuntimeError, match="incompatible"):
        rep.validate_resume(tmp_path, {**m, "identity_sha256": "changed"})
    with pytest.raises(ValueError, match="fresh"):
        reporting.extract(tmp_path, tmp_path, tmp_path)


def test_signed_differences_and_ratios_have_unambiguous_direction(monkeypatch):
    monkeypatch.setattr(old, "observations", lambda x: x)
    a = dict(accepted=10, accepted_examples=100, scheduler_seconds=2, host_seconds=10,
             validation_accuracy_percent=40., jain_accepted=.5, missing=None)
    b = dict(accepted=9, accepted_examples=95, scheduler_seconds=1, host_seconds=8,
             validation_accuracy_percent=41., jain_accepted=.4, missing=None)
    d = new.differences(a, b)
    assert d["signed_differences"]["accepted"] == -1
    assert d["signed_differences"]["validation_accuracy_percent"] == 1
    assert d["accepted_update_retention_ratio"] == .9
    assert d["scheduler_time_ratio"] == .5
    assert d["signed_differences"]["missing"] is None


def test_external_aggregation_refuses_active_writer(monkeypatch, tmp_path):
    rep.write(tmp_path / "execution.lock", {"synthetic": True})
    monkeypatch.setattr(rep, "alive", lambda _: True)
    with pytest.raises(RuntimeError, match="active writer"):
        new.aggregate(tmp_path, {})


def test_partial_aggregation_retains_all_missing_cells_and_internal_parent_lock(monkeypatch, tmp_path):
    specs = new.grid(settings())
    identity = {"specs": specs}
    m = {"specs": specs, "identity": identity, "identity_sha256": new.bp.digest(identity)}
    rep.write(tmp_path / "plan.json", specs)
    rep.write(tmp_path / "execution.lock", {"synthetic": True})
    monkeypatch.setattr(rep, "alive", lambda _: True)
    result = new.aggregate(tmp_path, m, internal=True)
    assert result["counts"]["pending"] == 8
    assert len(result["runs"]) == 8 and len(result["comparisons"]) == 6
    assert all(c["state"] == "unavailable-until-pair-complete" for c in result["comparisons"])
    assert not any("metrics" in e for e in result["runs"])
    with pytest.raises(RuntimeError, match="identity"):
        new.aggregate(tmp_path, {**m, "identity_sha256":"wrong"}, internal=True)


def test_source_compatibility_rejects_a_changed_executed_file(monkeypatch, tmp_path):
    behavior = tmp_path / "policy.py"
    behavior.write_text("synthetic unchanged behavior")
    identity = {"source_files": {str(behavior): new.sha256_file(behavior)}, "config_sha256": "not-reached"}
    manifest = {"identity": identity, "identity_sha256": new.bp.digest(identity)}
    rep.write(tmp_path / "manifest.json", manifest)
    cfg = tmp_path / "old.yaml"
    cfg.write_text("settings: synthetic")
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump({"settings": {"settings":"synthetic"}}))
    identity["config_sha256"] = new.sha256_file(cfg)
    manifest["identity_sha256"] = new.bp.digest(identity)
    rep.write(tmp_path / "manifest.json", manifest)
    behavior.write_text("accidentally changed behavior")
    with pytest.raises(ValueError, match="executed source differs"):
        new.compatibility({"completed_pilot": str(tmp_path), "completed_pilot_config": str(cfg)})
