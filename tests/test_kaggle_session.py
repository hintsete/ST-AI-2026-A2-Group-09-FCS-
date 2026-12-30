"""Synthetic I/O/controller/bootstrap tests only. Never execute a real learner."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from fcs.revision import final_design as d, kaggle_io as io, kaggle_session as session
from fcs.revision import final_benchmark as old, final_analysis as stats
from fcs.revision.kaggle_release import notebook
from test_final_benchmark import synthetic_output


def bootstrap_module():
    spec=importlib.util.spec_from_file_location("kaggle_runtime",Path("scripts/kaggle_runtime.py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def tiny_bundle(root):
    root.mkdir(parents=True)
    for name in ("src/fcs/__init__.py","data/payload","partitions/x"):
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("synthetic")
    files=d.hashes(root)
    identity=d.digest(dict(files=files,version=d.VERSION,main=1200,ablation=600))
    d.write(root/"cached_abc_kaggle.ipynb",notebook(identity))
    files=d.hashes(root)
    d.write(root/"bundle_manifest.json",dict(status="FROZEN",version=d.VERSION,identity=identity,files=files))
    return identity


def session_output(root):
    folder=synthetic_output(root)
    d.write(root/"study_manifest.json",session.expected_manifest("synthetic"))
    return folder


def test_py313_kernel_provisions_isolated_py312_and_pinned_cuda_not_system(tmp_path):
    bootstrap=bootstrap_module();calls=[]
    report=dict(python=bootstrap.PYTHON,packages=bootstrap.PINS,cuda="12.4",cuda_available=True,executable=str(tmp_path/"runtime/bin/python"))
    def call(args,**kw):
        calls.append((args,kw))
        return SimpleNamespace(stdout=json.dumps(report) if "-c" in args else "numpy==1.26.4\n")
    python=bootstrap.setup(tmp_path,call=call,kernel="/opt/py313/bin/python")
    assert python==tmp_path/"runtime/bin/python"
    assert calls[0][0][:3]==["/opt/py313/bin/python","-m","pip"]
    assert "--target" in calls[0][0] and "uv==0.9.18" in calls[0][0]
    assert any("3.12.12" in args and "venv" in args for args,_ in calls)
    assert any("torch==2.6.0+cu124" in args and "https://download.pytorch.org/whl/cu124" in args for args,_ in calls)
    assert all("--system" not in args for args,_ in calls)
    assert bootstrap.compatible(report)
    assert not bootstrap.compatible({**report,"python":"3.13.0"})
    assert not bootstrap.compatible({**report,"cuda_available":False})


def test_runtime_network_failure_does_not_launch_models(tmp_path):
    def fail(*a,**kw):raise RuntimeError("offline")
    with pytest.raises(RuntimeError,match="offline"):bootstrap_module().setup(tmp_path,call=fail,kernel="python3.13")
    assert not (tmp_path/"runtime_metadata.json").exists()


def test_existing_wrong_runtime_is_rejected_without_reinstall(tmp_path):
    b=bootstrap_module();p=tmp_path/"runtime/bin/python";p.parent.mkdir(parents=True);p.touch();calls=[]
    def call(args,**kw):
        calls.append(args);return SimpleNamespace(stdout=json.dumps(dict(python="3.13.0",packages={},cuda=None,cuda_available=False)))
    with pytest.raises(RuntimeError,match="differs"):b.setup(tmp_path,call=call)
    assert len(calls)==1 and "install" not in calls[0]


@pytest.mark.parametrize("zipped",[False,True])
def test_discover_verify_copy_extracted_or_zipped_bundle(tmp_path,zipped):
    source=tmp_path/"source";identity=tiny_bundle(source)
    inputs=tmp_path/"inputs";inputs.mkdir()
    if zipped:d.pack(source,inputs/"renamed.zip",kind="kaggle-input",identity=identity)
    else:
        import shutil
        shutil.copytree(source,inputs/"dataset")
    work=io.discover_bundle(inputs,tmp_path/"working",identity)
    assert io.verify_input(work,identity)["identity"]==identity
    assert d.verify_bundle(work)["identity"]==identity
    assert io.discover_bundle(inputs,work,identity)==work


def test_identical_zip_and_extracted_input_dedup_wrong_bundle_rejected(tmp_path):
    inputs=tmp_path/"inputs";identity=tiny_bundle(inputs/"dataset")
    d.pack(inputs/"dataset",inputs/"dataset.zip",kind="kaggle-input",identity=identity)
    io.discover_bundle(inputs,tmp_path/"work",identity)
    with pytest.raises(ValueError,match="incompatible"):io.discover_bundle(inputs,tmp_path/"other","wrong")
    (inputs/"dataset/data/payload").write_text("corrupt")
    with pytest.raises(ValueError,match="checksum"):io.discover_bundle(inputs,tmp_path/"corrupt",identity)


def test_notebook_pins_identity_five_cells_no_shard_controls_and_interpreter():
    n=notebook("expected-identity");codes=[c for c in n["cells"] if c["cell_type"]=="code"]
    assert len(codes)==5
    text="\n".join("".join(c["source"]) for c in n["cells"])
    assert "expected-identity" in text and "Internet ON" in text
    assert "START_MAIN = False" in text
    assert "SHARD_INDEX" not in text and "NUM_SHARDS" not in text and "RUN_ABLATIONS" not in text
    for c in codes:
        compile("".join(c["source"]),"<synthetic-notebook>","exec")
        assert c["execution_count"] is None and not c["outputs"]
    assert 'str(PYTHON), "-m"' in text
    argv=session.command("/private/py312",Path("/bundle"),Path("/output"),d.plan("main")[0])
    assert argv[0]=="/private/py312" and "--run-id" in argv


def test_main_plan_unchanged_and_complete_against_frozen_v2():
    oldplan=d.read("outputs/kaggle-final-preparation/cached-abc-final-v2/plan-main.json")
    assert d.plan("main")==oldplan and len(oldplan)==1200
    assert d.SEED_DOMAIN=="cached-abc-final-evaluation-v2"
    assert all(s["phase"]=="main" for s in session.expected_manifest("x")["specs"])


def test_initial_export_and_empty_restore_duplicate_conflict_roundtrip(tmp_path):
    root=tmp_path/"original";folder=session_output(root)
    first=session.export(root)
    assert io.inventory(first["path"])["kind"]=="final-session-results"
    inputs=tmp_path/"inputs";inputs.mkdir()
    import shutil
    shutil.copyfile(first["path"],inputs/"renamed.zip")
    paths=io.discover_results(inputs,"synthetic")
    assert paths==[str(inputs/"renamed.zip")]
    target=tmp_path/"restored";target.mkdir();d.write(target/"study_manifest.json",session.expected_manifest("synthetic"))
    counts,done=session.restore_many(paths+paths,target,"synthetic")
    assert counts["completed"]==1 and counts["pending"]==1199 and len(done)==1
    exported=session.export(target)
    assert io.inventory(exported["path"])["identity"]=="synthetic"
    # Independent conflicting completion must not be selected by its result.
    other=tmp_path/"other";q=session_output(other)
    summary=d.read(q/"summary.json");summary["final_test"]["accuracy"]=.9;d.write(q/"summary.json",summary)
    status=d.read(q/"status.json");status["artifact_hashes"]=d.hashes(q,exclude=("status.json",));d.write(q/"status.json",status)
    conflict=session.export(other)
    with pytest.raises(ValueError,match="Conflicting completed"):session.restore_many([conflict["path"]],target,"synthetic")
    assert old.validate_completion(folder)["final_test"]["accuracy"]==.5


def test_partial_attempts_preserved_and_completed_cumulative_export(tmp_path):
    source=tmp_path/"source";session_output(source)
    spec=d.plan("main")[0];p=source/"runs"/spec["run_id"]/"attempt-001";p.mkdir(parents=True,exist_ok=True)
    d.write(p/"status.json",dict(state="incomplete",rounds_complete=2));(p/"partial.log").write_text("preserve")
    archive=session.export(source)
    root=tmp_path/"target";root.mkdir();d.write(root/"study_manifest.json",session.expected_manifest("synthetic"))
    counts,_=session.restore_many([archive["path"]],root,"synthetic")
    assert counts["completed"]==1 and counts["incomplete"]==1
    session.restore_many([archive["path"]],root,"synthetic")
    assert len(list((root/"runs"/spec["run_id"]).glob("attempt-*")))==1
    assert next(root.rglob("partial.log")).read_text()=="preserve"


def test_aggregation_partial_and_empty_never_launches_child(tmp_path,monkeypatch):
    root=tmp_path/"results";session_output(root)
    monkeypatch.setattr(stats,"figures",lambda *a:None)
    def forbidden(*a,**kw):raise AssertionError("no training during aggregation/export")
    monkeypatch.setattr(session.subprocess,"Popen",forbidden)
    result=session.aggregate_available(root)
    assert not result["main_complete"] and result["completed"]==1
    r=d.read(root/"analysis/comparison.json")
    assert r["expected"]==1200 and not r["complete"]
    assert all(x["p_raw"] is None for x in r["paired"])
    assert len(d.read(root/"analysis/paired_block_coverage.json"))==120
    assert len(d.read(root/"analysis/missing_main_runs.json"))==1199
    empty=tmp_path/"empty";empty.mkdir();d.write(empty/"study_manifest.json",session.expected_manifest("synthetic"))
    assert session.aggregate_available(empty)["pending"]==1200


def test_controller_budget_stop_initial_export_without_training(tmp_path,monkeypatch):
    root=tmp_path/"output";session_output(root)
    monkeypatch.setattr(d,"verify_bundle",lambda _:{"identity":"synthetic"})
    env=d.read(next((root/"runs").rglob("environment.json")))
    monkeypatch.setattr(old,"preflight",lambda *a:{"environment":env})
    calls=[]
    realexport=session.export
    def export(*a,**kw):calls.append("export");return realexport(*a,**kw)
    monkeypatch.setattr(session,"export",export)
    def forbidden(*a,**kw):raise AssertionError("budget must stop before a child")
    monkeypatch.setattr(session.subprocess,"Popen",forbidden)
    with pytest.raises(RuntimeError,match="START_MAIN"):session.execute(tmp_path/"bundle",root,.0001)
    session.execute(tmp_path/"bundle",root,.0001,start_main=True)
    assert len(calls)==2 and not (root/"execution.lock").exists()


def test_progress_measured_eta_and_readonly_status(tmp_path):
    root=tmp_path/"results";session_output(root)
    before=d.hashes(root);r=session.progress(root)
    assert r["completed"]==1 and r["approximate_remaining_run_seconds_range"] is None
    assert r["rolling_archive"].endswith("-latest.zip") and before==d.hashes(root)


def test_automatic_next_run_order_skips_only_verified_completion(tmp_path,monkeypatch):
    import shutil
    root=tmp_path/"results";original=session_output(root)
    template=tmp_path/"template";shutil.copytree(original,template)
    env=d.read(original/"environment.json")
    monkeypatch.setattr(d,"verify_bundle",lambda _:{"identity":"synthetic"})
    monkeypatch.setattr(old,"preflight",lambda *a:{"environment":env})
    clock=[0.];monkeypatch.setattr(session.time,"monotonic",lambda:clock[0])
    launched=[]
    class Child:
        def __init__(self,args,**kw):
            assert args[0]==session.sys.executable
            spec=next(s for s in d.plan("main") if s["run_id"]==args[args.index("--run-id")+1])
            launched.append(spec["method"])
            folder=Path(args[args.index("--output")+1])
            for p in template.iterdir():shutil.copyfile(p,folder/p.name)
            identity=d.read(folder/"identity.json");identity["run"]=spec;d.write(folder/"identity.json",identity)
            summary=d.read(folder/"summary.json");summary["run"]=spec;d.write(folder/"summary.json",summary)
            rows=[json.loads(x) for x in (folder/"rounds.jsonl").read_text().splitlines()]
            for r in rows:r["run_id"]=spec["run_id"]
            (folder/"rounds.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            d.write(folder/"status.json",dict(state="finalizing",rounds_complete=300))
        def wait(self,**kw):clock[0]+=1800;return 0
    monkeypatch.setattr(session.subprocess,"Popen",Child)
    session.execute(tmp_path/"bundle",root,1.,start_main=True)
    assert launched==["abc_cached","fedcs"]  # random was already hash-verified
    assert session.completed(root)[0]["completed"]==3
    assert not (root/"execution.lock").exists()
    with zipfile.ZipFile(root.parent/(root.name+"-latest.zip")) as z:
        assert sum(n.endswith('/test_access.json') for n in z.namelist())==3


@pytest.mark.parametrize("bad",["../a","/absolute","x\\bad","C:/x"])
def test_import_rejects_unsafe_names(bad):
    with pytest.raises(ValueError):io.member(bad)
