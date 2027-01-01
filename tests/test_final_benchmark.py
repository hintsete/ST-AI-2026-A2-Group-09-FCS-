"""Training-free final preparation tests; fake learner only, no genuine inputs."""
import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

from fcs.revision import final_design as d, final_analysis as stats, final_benchmark as runner
from fcs.revision import final_execution as execution, final_methods as methods, run
from fcs.revision.coverage_information import Pipeline, adjusted_clients, make_policy
from fcs.revision.bee_search import CountedProblem
from fcs.revision.reference_timing import validate_timings
from fcs.deadlines import DeadlineConfig
import test_coverage_pilot as fixtures


def test_complete_design_pairing_and_seed_exclusions():
    main,ab=d.plan("main"),d.plan("ablation")
    assert len(main)==1200 and len(ab)==600
    assert len({s["run_id"] for s in main+ab})==1800
    assert len({(s["task"],s["alpha"],s["block"]) for s in main})==120
    assert not {s["partition"] for s in main}&set(range(29001,29006))
    for task in d.TASKS:
        a=d.domains(task,.1,1,.3);b=d.domains(task,.1,1,.3)
        for k in ("partition","model","traces","upload","shuffle","probe","reference","policy"):assert a[k]==b[k]
        assert a["dropout"]==b["dropout"] and a["dropout_tiers"]==b["dropout_tiers"]
        assert a["dropout"]!=a["dropout_tiers"]
    assert {s["dropout"] for s in main+ab}=={.3}
    with pytest.raises(ValueError):d.domains("cifar10",.1,1,.1)
    assert d.domains("cifar10",.1,1,.3)["partition"]!=d.domains("femnist",.1,1,.3)["partition"]
    for phase in ("main","ablation"):
        specs=d.plan(phase)
        groups=[{s["run_id"] for s in d.shard(specs,i,120)} for i in range(120)]
        assert sum(map(len,groups))==len(set.union(*groups))==len(specs)
        assert all(len(g)==(10 if phase=="main" else 5) for g in groups)


def test_frozen_methods_exist_and_candidate_decisions_unchanged():
    population=fixtures.people();candidates={c.client_id:c for c in population};deadline=DeadlineConfig(600,10,2,.74,2)
    root=12
    original=make_policy("abc_cached",population,root,clients_per_round=2,request_rate=.1,coverage_weight=1,reference_seed=7)
    candidate=methods.policy_factory("abc_cached",population,root,clients_per_round=2,request_rate=.1,coverage_weight=1,reference_seed=7)
    for p in (original,candidate):
        p.queue[:]=[1,2,3];p.declare_reports(1,tuple(candidates),2)
    a,b=[p.prepare_selection(1,candidates,{},deadline,0) for p in (original,candidate)]
    assert a.final_group==b.final_group
    for k in ("final_fitness","greedy_fitness","events","abc_score_requests"):assert a.evidence[k]==b.evidence[k]
    for arm in d.ABLATIONS:
        p=methods.policy_factory(arm,population,root,clients_per_round=2,request_rate=.1,coverage_weight=1,reference_seed=7)
        assert p.seed==candidate.seed  # isolated objects, matched search start


@pytest.mark.parametrize("method",d.MAIN+d.ABLATIONS)
def test_every_final_arm_fake_learner_no_test_and_payload_integrity(monkeypatch,tmp_path,method):
    class Fake(fixtures.FakeLearner):
        def losses(self,clients,state):return {c:1. for c in clients}
    monkeypatch.setattr(run,"Learner",Fake)
    base=fixtures.synthetic_block()
    base.dropout.mapping_record=lambda:{"synthetic":True}
    data=SimpleNamespace(spec=SimpleNamespace(name="cifar10",probe_seconds=.01,forward_seconds=.01),labels=np.arange(6),
        y={"val":torch.tensor([0,1])},device=torch.device("cpu"))
    study=run.Study(study_id="synthetic",output_root=str(tmp_path),tasks={"cifar10":{"learning_rate":.1}},
        methods=[method],alphas=[.1],partitions=[42001],rounds=3,clients=3,clients_per_round=2,test_last_rounds=1)
    spec=dict(task="cifar10",alpha=.1,block=1,dropout=.3,partition=42001,method=method,arm=method,phase="synthetic",pressure="moderate",seeds=base.seeds,run_id="synthetic-"+method)
    context=methods.pipeline(method,base);context.task=data.spec
    context.actual_clients=adjusted_clients(base,data.spec,context.arm)
    # Only synthetic queues are scripted to exercise nonempty cached outcomes.
    factory=context.factory
    def scripted(*a,**kw):
        p=factory(*a,**kw)
        if hasattr(p,"acceptance"):p.queue[:]=[2,3,1]
        return p
    context.factory=scripted
    obs=execution.Observer(tmp_path,context,base,{"synthetic":True})
    native,rows=context.execute(study,spec,data,block=replace(base,clients=context.actual_clients),observer=obs)
    assert native["final_test"] is None and native["test_rounds_averaged"]==0
    summary=d.read(tmp_path/"summary.json")
    assert summary["test_evaluations"]==0 and summary["invariants_passed"]
    assert len(rows)==3 and len(Fake.instances[-1].evaluations)==4
    assert all(r["costs"]["update_reserved_payload_bytes"]==8*len(r["selected"]) for r in rows)
    if context.arm=="abc_cached":
        assert all(r["costs"]["piggyback_reserved_bytes"]==8*len(r["selected"]) for r in rows)
        for r in rows:
            assert all(p["received_round"]<r["round"] for p in r["coverage_cache"]["available_before"].values())
            assert set(r["coverage_cache"]["newly_received"])==set(r["accepted"])
    if method=="abc_zero_coverage":
        assert all(r["queue"]["coverage"]==0 for r in rows)
        assert any(r["costs"]["piggyback_reserved_bytes"]>0 for r in rows)
    if method=="cached_invitation":assert all(r["queue"]["credit_mode"]=="invited" for r in rows)
    if method=="cached_greedy":assert all(r["search_module"]["abc_score_requests"]==0 for r in rows)
    if isinstance(context.policy,execution.AcceptedQueuePolicy):
        for r in rows:validate_timings(r["reference_timing"])


def test_rejection_is_not_density_repair_and_has_safe_empty_fallback():
    p=methods.RejectingProblem(("a","b"),np.eye(2),[1,1],[.5,.5],[.1,.1],[1,1],DeadlineConfig(600,4,1,.74,1),0)
    assert not p.feasible((0,1))
    assert p.repair((0,1))==((),0)
    assert p.feasible(()) and p.rejected_proposals==1
    assert sum(x["removed"] for x in p.calls.values())==0


def test_exact_statistics_ties_zeros_30_pairs_and_holm_family():
    assert stats.paired([1]*30,[1]*30,direction=1,key="allzero")["p_raw"]==1
    a=stats.paired([0]*30,[1]*30,direction=-1,key="lower")
    assert a["losses"]==30 and a["wins"]==0 and a["p_raw"]==pytest.approx(2/2**30)
    assert a["ci95"]==[1.,1.]
    assert stats.paired([0]*29,[1]*29,direction=1,key="partial")["p_raw"] is None
    rows=[dict(p_raw=.01,effect=1,direction=1),dict(p_raw=.04,effect=-1,direction=1),dict(p_raw=None,effect=None,direction=1)]
    stats.holm(rows)
    assert rows[0]["p_holm"]==.03 and rows[1]["p_holm"]==.08 and rows[2]["p_holm"] is None
    # Dynamic convolution handles equal magnitudes without 2**30 enumeration.
    x=stats.paired([0]*30,[1]*15+[-1]*15,direction=1,key="tied")
    assert x["p_raw"]==1 and x["wins"]==x["losses"]==15


def test_fixed_families_and_target_censoring():
    counts={f:sum(v[0]==f for v in stats.ENDPOINTS.values()) for f in {v[0] for v in stats.ENDPOINTS.values()}}
    assert {k:v*9*2 for k,v in counts.items()}==dict(participation=36,accuracy=18,contributions=54,deadlines=36,overhead=18)
    assert {k:v*5*2 for k,v in counts.items()}==dict(participation=20,accuracy=10,contributions=30,deadlines=20,overhead=10)
    assert all(v is None for v in stats.target([.9]*300,"cifar10").values())


def test_safe_zip_paths_hashes_and_no_implicit_resume_overwrite(tmp_path):
    root=tmp_path/"source";root.mkdir();(root/"x.json").write_text('{"a":1}')
    result=d.pack(root,tmp_path/"good.zip",kind="synthetic",identity="test")
    assert d.zip_inventory(result["path"])["identity"]=="test"
    for name in ("../escape","/absolute","x/../escape","C:/drive","x\\bad"):
        with pytest.raises(ValueError):d.safe_name(name)
    with zipfile.ZipFile(tmp_path/"bad.zip","w") as z:z.writestr("../escape","x")
    with pytest.raises(ValueError):d.zip_inventory(tmp_path/"bad.zip")
    with pytest.raises(FileExistsError):runner.restore(result["path"],root)


def test_notebook_schema_and_default_execution_off():
    n=json.loads(Path("notebooks/cached_abc_final.ipynb").read_text())
    assert n["nbformat"]==4 and n["nbformat_minor"]==5
    for cell in n["cells"]:
        assert isinstance(cell["id"],str) and isinstance(cell["source"],list)
        if cell["cell_type"]=="code":
            assert cell["execution_count"] is None and cell["outputs"]==[]
            compile("".join(cell["source"]),"<notebook>","exec")
    text="\n".join("".join(c["source"]) for c in n["cells"])
    assert "RUN_EXPERIMENTS = False" in text and "if RUN_EXPERIMENTS:" in text
    assert "RUN_ABLATIONS = False" in text and 'PHASE == "main" or RUN_ABLATIONS' in text
    assert "--enable-execution" in text and "NUM_SHARDS = 120" in text


def test_completion_missing_seal_and_execution_guard(tmp_path):
    d.write(tmp_path/"status.json",{"state":"incomplete","rounds_complete":1})
    with pytest.raises(ValueError):runner.validate_completion(tmp_path)
    with pytest.raises(RuntimeError,match="explicit"):
        runner.execute(SimpleNamespace(enable_execution=False,num_shards=120))


def test_input_hash_verification_and_planning_does_not_construct_model(tmp_path,monkeypatch):
    (tmp_path/"payload").write_text("fixed synthetic input")
    files={"payload":d.sha(tmp_path/"payload")}
    identity=d.digest({"files":files,"version":d.VERSION,"main":1200,"ablation":600})
    d.write(tmp_path/"bundle_manifest.json",{"status":"FROZEN","version":d.VERSION,"identity":identity,"files":files})
    def forbidden(*a,**kw):raise AssertionError("no model/data/probe during planning")
    monkeypatch.setattr(run,"Learner",forbidden)
    monkeypatch.setattr(run,"load_task",forbidden)
    d.verify_bundle(tmp_path);assert len(d.plan("main"))==1200
    (tmp_path/"payload").write_text("changed")
    with pytest.raises(ValueError,match="hash"):d.verify_bundle(tmp_path)


def test_new_observer_retains_executed_cached_synthetic_decisions(monkeypatch,tmp_path):
    old,new=tmp_path/"old",tmp_path/"new";old.mkdir();new.mkdir()
    fixtures.test_fake_only_pipeline_logs_causality_costs_pairing_and_no_test(monkeypatch,old,"abc_cached")
    test_every_final_arm_fake_learner_no_test_and_payload_integrity(monkeypatch,new,"abc_cached")
    a=[json.loads(x) for x in (old/"abc_cached/rounds.jsonl").read_text().splitlines()]
    b=[json.loads(x) for x in (new/"rounds.jsonl").read_text().splitlines()]
    for x,y in zip(a,b):
        for field in ("selected","accepted","accepted_examples","candidate_ids","independently_feasible_ids"):
            assert x[field]==y[field]
        for field in ("before","after","arrivals","acceptance_before","queue_service","objective"):
            assert x["queue"][field]==y["queue"][field]
        for field in ("report_phase_seconds","probe_modeled_client_compute_seconds","piggyback_reserved_bytes","piggyback_received_bytes"):
            assert x["costs"][field]==y["costs"][field]


def synthetic_output(root,accuracy=.5):
    specs=d.shard(d.plan("main"),0,120);spec=next(s for s in specs if s["method"]=="random")
    d.write(root/"study_manifest.json",dict(bundle_identity="synthetic",phase="main",shard_index=0,num_shards=120,specs=specs))
    folder=root/"runs"/spec["run_id"]/"attempt-001";folder.mkdir(parents=True)
    environment={k:"synthetic" for k in ("python","torch","numpy","cuda","cudnn","driver","device","device_name","platform","cpu_count","cpu_model","packages","threads","interop_threads","amp","tf32")}
    d.write(folder/"environment.json",environment)
    d.write(folder/"identity.json",dict(bundle_identity="synthetic",run=spec))
    d.write(folder/"pairing.json",{"synthetic":"matched"})
    rows=[dict(round=t,run_id=spec["run_id"],selected=[],accepted=[],accepted_examples=0,outcomes=[],queue=None,val={"accuracy":.2,"loss":1.}) for t in range(1,301)]
    (folder/"rounds.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    n=dict(test_rounds_averaged=0,final_test=None,invited=0,accepted=0,accepted_examples=0,deadline_misses=0,
        jain_accepted=None,jain_eligibility_normalised=None,clients_with_an_accepted_update=0,
        eligible_counts={f"client_{i:03d}":0 for i in range(300)},accepted_counts={f"client_{i:03d}":0 for i in range(300)},
        deadline_miss_rate=None,rounds_with_a_miss_rate=None,scheduler_seconds_total=.1,final_val={"accuracy":.2,"loss":1.})
    d.write(folder/"summary.json",dict(run=spec,native_summary=n,test_evaluations=1,final_test={"accuracy":accuracy,"loss":1.},
        invariants_passed=True,training_rounds_complete=300,end_to_end_host_seconds=1.,exclusive_failures={"dropout":0,"availability_failed":0,"late_return":0}))
    d.write(folder/"test_access.json",dict(attempted=1,completed=1))
    for name in ("client_summary.csv","tier_summary.csv"):(folder/name).write_text("synthetic\n")
    d.write(folder/"status.json",dict(state="completed",rounds_complete=300,artifact_hashes=d.hashes(folder,exclude=("status.json",))))
    return folder


def test_export_restore_merge_dedup_conflicts_and_partial_aggregation(tmp_path,monkeypatch):
    root=tmp_path/"run";folder=synthetic_output(root)
    runner.validate_completion(folder,"synthetic")
    archive=runner.export(root,tmp_path/"result.zip")
    restored=runner.restore(archive["path"],tmp_path/"restored")
    assert restored["completed"]==1 and restored["pending"]==9
    merged=runner.import_results([archive["path"],archive["path"]],tmp_path/"merged",expected="synthetic")
    assert merged["completed"]==1 and merged["missing"]==1799 and not merged["complete"]
    inventory=d.read(tmp_path/"merged/merged_inventory.json")
    assert len(inventory["identical_duplicate_completions"])==1
    monkeypatch.setattr(stats,"figures",lambda *a:None)
    result=stats.aggregate(tmp_path/"merged")
    assert not result["complete"] and result["completed"]==1
    analysis=d.read(tmp_path/"merged/analysis/comparison.json")
    assert all(r["p_raw"] is None for r in analysis["paired"])
    other=tmp_path/"other";synthetic_output(other,accuracy=.8)
    runner.export(other,tmp_path/"conflict.zip")
    with pytest.raises(ValueError,match="conflicting"):
        runner.import_results([archive["path"],tmp_path/"conflict.zip"],tmp_path/"conflict-import",expected="synthetic")
    assert Path(archive["path"]).is_file()


def test_completion_rejects_mutation_and_writer_lock_not_exported(tmp_path):
    root=tmp_path/"run";folder=synthetic_output(root)
    (root/"execution.lock").write_text("synthetic active writer")
    with pytest.raises(RuntimeError,match="writer lock"):runner.export(root,tmp_path/"blocked.zip")
    exported=runner.export(root,tmp_path/"parent.zip",internal=True)
    assert "execution.lock" not in d.zip_inventory(exported["path"])["files"]
    (folder/"summary.json").write_text("changed")
    with pytest.raises(ValueError,match="changed"):runner.validate_completion(folder)


def test_parent_seals_only_clean_finalizing_single_test_attempt(tmp_path):
    folder=synthetic_output(tmp_path/"run")
    with pytest.raises(ValueError,match="cleanly"):runner.seal_attempt(folder,2.)
    d.write(folder/"status.json",{"state":"finalizing","rounds_complete":300})
    d.write(folder/"test_access.json",{"attempted":2,"completed":1})
    with pytest.raises(ValueError,match="incomplete"):runner.seal_attempt(folder,2.)
    assert d.read(folder/"status.json")["state"]=="finalizing"
    d.write(folder/"test_access.json",{"attempted":1,"completed":1})
    runner.seal_attempt(folder,2.)
    assert runner.validate_completion(folder)["end_to_end_host_seconds"]==2.


def test_active_writer_lock_is_exclusive_and_preserved_before_any_child(monkeypatch,tmp_path):
    root=tmp_path/"output";root.mkdir();bundle=tmp_path/"bundle";bundle.mkdir()
    specs=d.shard(d.plan("main"),0,120)
    environment={k:"synthetic" for k in ("python","torch","numpy","cuda","cudnn","driver","device","device_name","platform","cpu_count","cpu_model","packages","threads","interop_threads","amp","tf32")}
    who=dict(bundle_identity="synthetic",phase="main",shard_index=0,num_shards=120,specs=specs,environment_key=runner.environment_key(environment))
    d.write(root/"study_manifest.json",who);(root/"execution.lock").write_text("preserve existing owner")
    monkeypatch.setattr(d,"verify_bundle",lambda _: {"identity":"synthetic"})
    monkeypatch.setattr(runner,"preflight",lambda *a:{"environment":environment})
    def forbidden(*a,**kw):raise AssertionError("must not launch a child with another writer")
    monkeypatch.setattr(runner.subprocess,"Popen",forbidden)
    args=SimpleNamespace(enable_execution=True,num_shards=120,bundle=bundle,device="cpu",phase="main",shard_index=0,output=root,hours=3)
    with pytest.raises(RuntimeError,match="writer lock"):runner.execute(args)
    assert (root/"execution.lock").read_text()=="preserve existing owner"
    assert not (root/"frozen_inputs").exists()
