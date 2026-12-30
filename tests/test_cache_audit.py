"""Small synthetic audit fixtures. No training/model modules or genuine inputs."""
import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from fcs.revision import cache_audit as audit


def entry(t=1):
    return dict(client="a", computed_round=t, received_round=t, model_round=t-1,
                representation_sha256="synthetic", dimension=2, dtype="float32", bytes=8)


def record(t=1, before=None, accepted=()):
    return dict(round=t, accepted=list(accepted), coverage_cache=dict(available_before=before or {},
        newly_received=list(accepted), first_time_entries=[c for c in accepted if c not in (before or {})],
        receipt_provenance={c: {**entry(t), "client":c} for c in accepted}))


def test_before_decision_reconstruction_never_reads_current_receipts():
    first = record(1, accepted=("a",))
    assert audit.before_cache({}, first) == {}
    after = audit.after_cache({}, first)
    assert audit.before_cache(after, record(2, before=after)) == after
    with pytest.raises(ValueError, match="discontinuity"):
        audit.before_cache({}, record(1, before=after))
    with pytest.raises(ValueError, match="current/future"):
        audit.before_cache(after, record(1, before=after))


@pytest.mark.parametrize("unaccepted_reason", ["dropout", "availability_failed", "late_return"])
def test_unaccepted_payloads_do_not_receive_or_replace_cache(unaccepted_reason):
    before = {"a":entry()}
    r = record(2, before=before)
    r["outcomes"] = [{"client_id":"a", "status":unaccepted_reason, "accepted":False}]
    saved = copy.deepcopy(before)
    assert audit.after_cache(before,r) == saved and before == saved
    r["coverage_cache"]["receipt_provenance"] = {"a":entry(2)}
    with pytest.raises(ValueError, match="accepted"):
        audit.after_cache(before,r)


def test_receipt_provenance_and_first_time_round_validation():
    r = record(2, accepted=("a",))
    assert audit.after_cache({},r)["a"]["computed_round"] == 2
    r["coverage_cache"]["receipt_provenance"]["a"]["model_round"] = 2
    with pytest.raises(ValueError, match="provenance"):
        audit.after_cache({},r)


def test_exhaustive_opportunity_denominators_and_never_eligible_clients():
    ids = {"offline","slow","notcandidate","unknown","known"}
    online, feasible, candidates, cache = ids-{"offline"}, {"notcandidate","unknown","known"}, {"unknown","known"}, {"known":entry()}
    categories = {c:audit.classify(c,online,feasible,candidates,cache) for c in ids}
    assert set(categories.values()) == set(audit.CATEGORIES)
    assert categories["slow"] == "online_independently_infeasible"  # not cache starvation
    events = [dict(invited=True,accepted=True),dict(invited=False,accepted=False),dict(invited=True,accepted=False)]
    rates = audit.opportunity_rates(events)
    assert rates["candidate_opportunities"] == 3 and rates["invitations"] == 2 and rates["accepted"] == 1
    assert rates["invitation_per_candidate"] == pytest.approx(2/3)
    assert rates["accepted_per_candidate"] == pytest.approx(1/3)
    assert rates["accepted_per_invitation"] == .5
    assert audit.opportunity_rates([])["accepted_per_invitation"] is None


def test_age_clocks_and_observation_weighting_are_distinct():
    p = {**entry(1), "received_round":2}
    ages = audit.ages(5,p,{1:0,5:2})
    assert ages == dict(computation_round_age=4,receipt_round_age=3,global_model_round_label_age=4,global_aggregation_version_age=2)
    # A repeated candidate observation contributes repeatedly, not once/vector.
    assert audit.distribution([1,1,10])["mean"] == 4
    assert audit.distribution([1,10])["mean"] == 5.5


def test_empty_partial_full_cache_formulas_and_unknown_addition():
    sim = np.eye(2)
    assert audit.masked_formula(np.zeros((0,0)),set(),[]) == 0
    assert audit.masked_formula(sim,set(),[0]) == 0
    assert audit.masked_formula(sim,{0},[0]) == .5
    assert audit.masked_formula(sim,{0},[1]) == 0
    assert audit.masked_formula(sim,{0},[0,1]) == .5
    assert audit.masked_formula(sim,{0,1},[0,1]) == 1
    assert audit.masked_formula(np.eye(3),{0},[0]) == pytest.approx(1/3)


def test_missing_data_and_fixed_strata():
    assert audit.distribution([None,None]) == dict(count=0,mean=None,median=None,p90=None,p95=None,maximum=None)
    assert audit.optional_equal(None,None)
    assert not audit.optional_equal(None,0.)
    assert audit.optional_equal(.2,.2)
    assert audit.ratio(0,0) is None
    assert [audit.segment(t) for t in (1,100,101,200,201,300)] == ["001-100"]*2+["101-200"]*2+["201-300"]*2
    assert [audit.band(n) for n in (0,1,2,3,4,31,32,300)] == ["0","1","2-3","2-3","4-7","16-31","32-63","256-300"]
    with pytest.raises(ValueError, match="not recorded"):
        audit.before_cache({},dict(round=1,coverage_cache={}))


def test_static_logged_resource_transfer_and_no_double_charge():
    pair = dict(payload_bytes=10,head_payload_bytes=4)
    def fixture(arm,compute,upload,charge=None):
        return dict(spec=dict(task="synthetic",arm=arm,run_id=arm),pair=pair,records=[dict(round=1,selected=["a"],
            costs=dict(selected_planned_compute_seconds={"a":compute},selected_planned_upload_seconds={"a":upload},
                       probe_modeled_computation_charges=charge or {}))])
    samples = [fixture("abc_fresh",1.,2.,{"a":.2}),fixture("abc_cached",1.2,2.8)]
    result,probes = audit.resource_catalog(samples,"synthetic")
    assert result["a"][:2] == (1.2,2.8) and probes == {"a":.2}
    assert "never_observed" not in result
    samples[1]["records"][0]["costs"]["selected_planned_upload_seconds"]["a"] = 3.6
    with pytest.raises(ValueError,match="exactly once"):
        audit.resource_catalog(samples,"synthetic")


def test_completion_hashes_detect_mutation_and_missing_seals(tmp_path):
    for name in audit.COMPLETION_FILES:
        (tmp_path/name).write_text("synthetic sealed bytes")
    done = dict(artifact_hashes={name:audit.sha(tmp_path/name) for name in audit.COMPLETION_FILES})
    audit.check_seal(tmp_path,done)
    (tmp_path/"summary.json").write_text("tampered synthetic bytes")
    with pytest.raises(ValueError,match="hash mismatch"):
        audit.check_seal(tmp_path,done)
    with pytest.raises(ValueError,match="missing sealed"):
        audit.check_seal(tmp_path,dict(artifact_hashes={}))


def test_audit_io_preserves_input_and_refuses_overwrite(monkeypatch,tmp_path):
    root,output = tmp_path/"history",tmp_path/"new-audit"
    root.mkdir()
    (root/"manifest.json").write_text('{"synthetic":true}')
    before = audit.tree_hashes(root)
    cases = [dict(spec=dict(task=t,arm="abc_cached")) for t in ("cifar10","femnist")]
    fake_manifest = dict(identity_sha256="synthetic",source={},software={})
    monkeypatch.setattr(audit,"verify",lambda r:(fake_manifest,{}, {}, cases,[]))
    monkeypatch.setattr(audit,"resource_catalog",lambda *a:({},{}))
    monkeypatch.setattr(audit,"analyse_cache",lambda x,*a:dict(summary=dict(task=x["spec"]["task"]),clients=[],events=[],ages=[],search=[],client_rounds=[],receipts=[]))
    monkeypatch.setattr(audit,"context_row",lambda x:dict(task=x["spec"]["task"]))
    monkeypatch.setattr(audit,"findings",lambda *a:[])
    monkeypatch.setattr(audit,"render_report",lambda *a:"synthetic IO fixture, not genuine evidence")
    # Empty synthetic client table for optional cross-arm export.
    for c in cases:
        c["clients"] = []
    result = audit.audit(root,output)
    assert result["historical_files_unchanged"] and audit.tree_hashes(root) == before
    assert json.loads((output/"audit_manifest.json").read_text())["historical_files_unchanged"]
    with pytest.raises(FileExistsError):
        audit.audit(root,output)
    with pytest.raises(ValueError,match="separate"):
        audit.audit(root,root/"inside")


def test_audit_refuses_conclusions_if_input_changes(monkeypatch,tmp_path):
    root,output = tmp_path/"history",tmp_path/"audit"
    root.mkdir()
    (root/"manifest.json").write_text('{}')
    cases = [dict(spec=dict(task=t,arm="abc_cached"),clients=[]) for t in ("cifar10","femnist")]
    def changed(_):
        (root/"manifest.json").write_text('{"synthetic_change":true}')
        return dict(identity_sha256="synthetic",source={},software={}),{}, {}, cases,[]
    monkeypatch.setattr(audit,"verify",changed)
    monkeypatch.setattr(audit,"resource_catalog",lambda *a:({},{}))
    monkeypatch.setattr(audit,"analyse_cache",lambda x,*a:dict(summary=dict(task=x["spec"]["task"]),clients=[],events=[],ages=[],search=[],client_rounds=[],receipts=[]))
    monkeypatch.setattr(audit,"context_row",lambda x:dict(task=x["spec"]["task"]))
    with pytest.raises(ValueError,match="changed during"):
        audit.audit(root,output)
    assert not output.exists()


def test_utility_imports_no_training_or_model_modules():
    tree = ast.parse(Path(audit.__file__).read_text())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            imported.extend(n.name for n in node.names)
        if isinstance(node,ast.ImportFrom):
            imported.append(node.module or "")
    assert not set(imported) & {"torch","tasks","run","policies","coverage_information","bee_search"}
