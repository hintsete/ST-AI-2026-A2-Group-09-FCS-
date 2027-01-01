"""One sequential, resumable MAIN controller. No training at import or aggregation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from . import final_design as d, final_benchmark as old
from .kaggle_io import inventory, member

CONTROLLER="automatic-main-v3"


def expected_manifest(identity):
    return dict(controller=CONTROLLER,bundle_identity=identity,phase="main",specs=d.plan("main"))


def command(python,bundle,folder,spec,device="cuda"):
    return [str(python),"-m","fcs.revision.final_benchmark","one","--bundle",str(bundle),
            "--output",str(folder),"--device",device,"--run-id",spec["run_id"]]


def check_root(root,identity=None):
    root=Path(root);m=d.read(root/"study_manifest.json")
    if m!=expected_manifest(identity or m["bundle_identity"]):raise ValueError("Incompatible session plan/source; no settings were relaxed")
    allowed={s["run_id"] for s in m["specs"]}
    if (root/"runs").exists() and any(p.name not in allowed for p in (root/"runs").iterdir()):raise ValueError("Unexpected/ablation run in main session")
    return m


def completed(root,identity=None):
    m=check_root(root,identity)
    counts,done=old.output_status(root,m["specs"])
    for path in done.values():old.validate_completion(path,m["bundle_identity"])
    return counts,done


def restore_many(paths,root,identity):
    """Merge individual immutable attempts, preserving originals and failed attempts."""
    root=Path(root);history=d.read(root/"restore_history.json") if (root/"restore_history.json").exists() else []
    for source in paths:
        source=Path(source);meta=inventory(source)
        if meta["kind"]!="final-session-results" or meta["identity"]!=identity:raise ValueError("Incompatible prior archive")
        archive_id=d.digest(meta)
        if archive_id in {r["archive_id"] for r in history}:continue
        with tempfile.TemporaryDirectory(prefix="restore-main-",dir=root.parent) as tmp:
            temp=Path(tmp)
            if source.is_dir():
                for name in meta["files"]:
                    target=temp/member(name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,target)
            else:
                with zipfile.ZipFile(source) as z:
                    for name in meta["files"]:
                        target=temp/member(name);target.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(name) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
            check_root(temp,identity);_,existing=completed(root,identity);_,incoming=completed(temp,identity)
            for rid,p in incoming.items():
                if rid in existing and d.read(p/"status.json")["artifact_hashes"]!=d.read(existing[rid]/"status.json")["artifact_hashes"]:
                    raise ValueError(f"Conflicting completed run: {rid}; neither input may be chosen by outcome")
            # Preserve every distinct interrupted/failed/completed attempt, but
            # not recursive copies of prior complete archives.
            deduplicated=0;copied=0
            for run in sorted((temp/"runs").glob("*")):
                destination=root/"runs"/run.name;destination.mkdir(parents=True,exist_ok=True)
                tokens={d.digest(d.hashes(p)) for p in destination.glob("attempt-*")}
                for attempt in sorted(run.glob("attempt-*")):
                    token=d.digest(d.hashes(attempt))
                    if token in tokens:deduplicated+=1;continue
                    target=destination/f"attempt-{len(list(destination.glob('attempt-*')))+1:03d}"
                    shutil.copytree(attempt,target);tokens.add(token);copied+=1
            for name in ("sessions","analysis_history"):
                for p in (temp/name).rglob("*"):
                    if not p.is_file():continue
                    target=root/name/p.relative_to(temp/name);target.parent.mkdir(parents=True,exist_ok=True)
                    if target.exists() and d.sha(target)!=d.sha(p):raise ValueError("Conflicting prior session evidence")
                    if not target.exists():shutil.copyfile(p,target)
            history.append(dict(archive_id=archive_id,source=str(source),copied_attempts=copied,deduplicated_attempts=deduplicated))
            d.write(root/"restore_history.json",history)
    return completed(root,identity)


def prepare(bundle,root,resumes=(),runtime_metadata=None,device="cuda"):
    bundle,root=Path(bundle).resolve(),Path(root).resolve()
    if root==bundle or bundle in root.parents:raise ValueError("Results must be outside frozen bundle")
    manifest=d.verify_bundle(bundle);identity=manifest["identity"]
    if (root/"execution.lock").exists():raise RuntimeError("Active/stale writer lock; inspect before continuing, never reclaim automatically")
    root.mkdir(parents=True,exist_ok=True)
    if (root/"study_manifest.json").exists():check_root(root,identity)
    else:d.write(root/"study_manifest.json",expected_manifest(identity))
    restore_many(resumes,root,identity)
    pre=old.preflight(bundle,device)  # imports/configuration/CUDA availability, no models
    key=old.environment_key(pre["environment"])
    _,done=completed(root,identity)
    if any(old.environment_key(d.read(p/"environment.json"))!=key for p in done.values()):
        raise RuntimeError("Prior hardware/software differs. Evidence preserved; select matching runtime rather than pool incompatible timings")
    sid=f"session-{time.time_ns()}"
    info={"id":sid,"created_unix":time.time(),"environment":pre,"executable":sys.executable,
          "runtime_bootstrap":d.read(runtime_metadata) if runtime_metadata else None}
    d.write(root/"sessions"/f"{sid}.json",info)
    for name in ("bundle_manifest.json","config.json","plan-main.json","plan-ablation.json","STATISTICAL_PROTOCOL.md","SCIENTIFIC_PROTOCOL.md","SCIENCE_COMPATIBILITY.json"):
        target=root/"frozen_inputs"/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and d.sha(target)!=d.sha(bundle/name):raise ValueError("Frozen evidence changed")
        if not target.exists():shutil.copyfile(bundle/name,target)
    export(root)  # an initial verifiable archive exists BEFORE any training
    return {"session":sid,**progress(root),"interpreter":sys.executable}


def progress(root, *, done=None,started=None,current=None):
    root=Path(root);m=check_root(root)
    if done is None:counts,done=completed(root)
    else:counts,_=old.output_status(root,m["specs"])
    cells={}
    for rid,p in done.items():
        s=d.read(p/"summary.json");spec=s["run"]
        cells.setdefault((spec["task"],spec["method"]),[]).append(s["end_to_end_host_seconds"])
    remaining=[s for s in m["specs"] if s["run_id"] not in done]
    supported=all(len(cells.get((s["task"],s["method"]),[]))>=2 for s in remaining)
    eta=[sum(f(cells[s["task"],s["method"]]) for s in remaining) for f in (min,max)] if remaining and supported else [0,0] if not remaining else None
    saved=d.read(root/"current_execution.json") if (root/"current_execution.json").exists() else {}
    elapsed=time.monotonic()-started if started is not None else saved.get("elapsed_seconds")
    if elapsed is None and saved.get("started_unix") and (root/"execution.lock").exists():elapsed=max(0,time.time()-saved["started_unix"])
    result={**counts,"main_complete":counts["completed"]==1200,"current":current,
        "elapsed_session_seconds":elapsed,
        "approximate_remaining_run_seconds_range":eta,
        "eta_note":"Measured task/method parent runtimes; need >=2 completions per remaining cell. Range is descriptive, not a CI; excludes future export/setup time and Kaggle downtime.",
        "rolling_archive":str(root.parent/(root.name+"-latest.zip"))}
    return result


def export(root, *, internal=False):
    root=Path(root)
    if (root/"execution.lock").exists() and not internal:raise RuntimeError("Do not export while writer is active")
    m=check_root(root);counts,done=completed(root)
    old.compact(root,done)
    d.write(root/"status.json",counts)
    (root/"README_RESULTS.md").write_text(f"# MAIN study: {counts['completed']}/1200 verified completions\n\n"
        "PARTIAL, not a finished study.\n" if counts["completed"]<1200 else "# MAIN study complete: 1200/1200\n")
    result=d.pack(root,root.parent/(root.name+"-latest.zip"),kind="final-session-results",identity=m["bundle_identity"],exclude=("execution.lock",))
    return result


def aggregate_available(root):
    root=Path(root)
    if (root/"execution.lock").exists():raise RuntimeError("Aggregate only after writer stops")
    m=check_root(root);counts,done=completed(root)
    all_specs=[*d.plan("main"),*d.plan("ablation")]
    missing=[s["run_id"] for s in all_specs if s["run_id"] not in done]
    d.write(root/"merged_inventory.json",dict(bundle_identity=m["bundle_identity"],
        completed={rid:p.relative_to(root).as_posix() for rid,p in done.items()},missing=missing,
        phase_coverage={"main":{"completed":len(done),"expected":1200},"ablation":{"completed":0,"expected":600,"status":"disabled, not part of main completion"}}))
    from .final_analysis import aggregate
    # The exact frozen inferential functions/families are reused unchanged.
    aggregate(root)
    report=d.read(root/"analysis/comparison.json")
    report.update(complete=len(done)==1200,expected=1200,scope="MAIN only; 600 extra ablations disabled",
                  all_primary_pairs_complete=all(r["n"]==30 for r in report["paired"] if r["phase"]=="main" and r["family"]=="participation"))
    d.write(root/"analysis/comparison.json",report)
    md=root/"analysis/comparison.md";text=md.read_text()
    text=text.replace(f"Verified {len(done)}/1800 runs. Complete: {len(done)==1800}.",f"MAIN: {len(done)}/1200 verified runs. Complete: {len(done)==1200}. Extra ablations remain disabled.")
    md.write_text(text)
    coverage=[]
    for task in d.TASKS:
        for alpha in d.ALPHAS:
            for block in range(1,31):
                ids=[s["run_id"] for s in m["specs"] if (s["task"],s["alpha"],s["block"])==(task,alpha,block)]
                coverage.append(dict(task=task,alpha=alpha,block=block,completed=sum(i in done for i in ids),expected=10,missing=[i for i in ids if i not in done]))
    d.write(root/"analysis/paired_block_coverage.json",coverage)
    d.write(root/"analysis/missing_main_runs.json",[s for s in m["specs"] if s["run_id"] not in done])
    return {**counts,"main_complete":len(done)==1200,"analysis":str(root/"analysis"),"export":export(root)}


def execute(bundle,root,hours, *, start_main=False,device="cuda"):
    if not start_main:raise RuntimeError("START_MAIN must be explicitly enabled")
    if not 0<hours<=24:raise ValueError("Session budget must be in (0,24] hours; this is not a Kaggle quota assertion")
    bundle,root=Path(bundle).resolve(),Path(root).resolve();identity=d.verify_bundle(bundle)["identity"]
    m=check_root(root,identity);counts,done=completed(root,identity)
    pre=old.preflight(bundle,device);key=old.environment_key(pre["environment"])
    if any(old.environment_key(d.read(p/"environment.json"))!=key for p in done.values()):raise ValueError("Incompatible resumed numerical/hardware environment")
    lock=root/"execution.lock"
    try:fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except FileExistsError:raise RuntimeError("Writer already active or stale lock; never auto-reclaim")
    with os.fdopen(fd,"w") as f:json.dump(dict(pid=os.getpid(),started=time.time()),f)
    started=time.monotonic();export_seconds=60.
    journal={"id":f"execution-{time.time_ns()}","started_unix":time.time(),"elapsed_seconds":None,
             "scope":"controller session including between-run exports; do not add enclosing run/component times"}
    d.write(root/"current_execution.json",journal)
    try:
        export(root,internal=True)
        for spec in m["specs"]:  # exact frozen order; no shard selection or ablations
            if spec["run_id"] in done:continue
            known=[d.read(p/"summary.json")["end_to_end_host_seconds"] for p in done.values() if d.read(p/"identity.json")["run"]["task"]==spec["task"]]
            predicted=1.5*max(known) if known else (1350 if spec["task"]=="cifar10" else 700)
            reserve=max(120.,2*export_seconds)
            if time.monotonic()-started+predicted+reserve>hours*3600:
                print("Clean partial stop BEFORE next run: session budget. Attach accumulated results next session.",flush=True);break
            latest=root.parent/(root.name+"-latest.zip")
            export_space=(latest.stat().st_size if latest.exists() else 0)+512*1024**2
            if shutil.disk_usage(root).free<max(2*1024**3,export_space):
                print("Clean partial stop: insufficient run/atomic rolling-export headroom; do not shorten study or delete evidence.",flush=True);break
            runroot=root/"runs"/spec["run_id"];runroot.mkdir(parents=True,exist_ok=True)
            folder=runroot/f"attempt-{len(list(runroot.glob('attempt-*')))+1:03d}";folder.mkdir()
            d.write(folder/"status.json",dict(state="incomplete",rounds_complete=0,reason="unsealed atomic attempt"))
            env={**os.environ,"PYTHONPATH":str(bundle/"src"),"CUBLAS_WORKSPACE_CONFIG":":4096:8","MPLCONFIGDIR":str(root.parent/"mpl-cache")}
            current={k:spec[k] for k in ("task","method","block")};current["round"]=0
            print(json.dumps(progress(root,done=done,started=started,current=current)),flush=True)
            began=time.perf_counter();process=subprocess.Popen(command(sys.executable,bundle,folder,spec,device),cwd=bundle,env=env)
            try:
                while True:
                    try:code=process.wait(timeout=15);break
                    except subprocess.TimeoutExpired:
                        try:current["round"]=d.read(folder/"status.json").get("rounds_complete",0)
                        except (OSError,ValueError):pass
                        print(json.dumps(progress(root,done=done,started=started,current=current)),flush=True)
                        if time.monotonic()-started>hours*3600-reserve:
                            process.terminate()
                            try:process.wait(timeout=10)
                            except subprocess.TimeoutExpired:process.kill();process.wait()
                            d.write(folder/"status.json",dict(state="incomplete",rounds_complete=current["round"],reason="time limit; restart same frozen run in new attempt"))
                            return
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                previous=d.read(folder/"status.json")
                d.write(folder/"status.json",{**previous,"state":"incomplete","reason":"parent interrupted; atomic restart"});raise
            if code:
                previous=d.read(folder/"status.json");d.write(folder/"status.json",{**previous,"state":"failed","returncode":code})
                raise RuntimeError("Run failed; evidence retained. No seed replacement, automatic tuning or silent skip.")
            old.seal_attempt(folder,time.perf_counter()-began)
            old.validate_completion(folder,identity);done[spec["run_id"]]=folder
            t=time.monotonic();export(root,internal=True);export_seconds=time.monotonic()-t
            print(json.dumps(progress(root,done=done,started=started)),flush=True)
    finally:
        lock.unlink()
        journal.update(stopped_unix=time.time(),elapsed_seconds=time.monotonic()-started)
        d.write(root/"current_execution.json",journal)
        d.write(root/"sessions"/(journal["id"]+".json"),journal)
        export(root)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","start","progress","aggregate"))
    p.add_argument("--bundle",type=Path,default=Path("."));p.add_argument("--output",type=Path,required=True)
    p.add_argument("--hours",type=float,default=3);p.add_argument("--start-main",action="store_true")
    p.add_argument("--resume",nargs="*",type=Path,default=[]);p.add_argument("--runtime-metadata",type=Path)
    a=p.parse_args()
    if a.action=="prepare":result=prepare(a.bundle,a.output,a.resume,a.runtime_metadata)
    elif a.action=="start":execute(a.bundle,a.output,a.hours,start_main=a.start_main);return
    elif a.action=="aggregate":result=aggregate_available(a.output)
    else:result=progress(a.output)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=="__main__":main()
