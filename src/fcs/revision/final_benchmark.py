"""Prepare/execute/export a versioned, manual-only Kaggle benchmark."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

from . import final_design as d


def partitions_validate(bundle):
    # Importing definitions does not construct/evaluate any model.
    from .final_execution import load_partition
    for spec in d.plan("main"):
        if spec["method"]=="abc_cached":
            load_partition(bundle,spec)
    return {"valid_partitions":120,"training_only":True,"models_constructed":0,"evaluations":0}


def preflight(bundle,device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import importlib.metadata as metadata
    import torch
    import numpy as np
    import yaml
    import matplotlib
    if not (3,10)<=sys.version_info[:2]<=(3,12):
        raise RuntimeError("frozen compatibility policy requires Python 3.10–3.12")
    if tuple(map(int,np.__version__.split('.')[:2]))!=(1,26):
        raise RuntimeError("NumPy 1.26.x required; run bootstrap then restart kernel")
    if not torch.__version__.startswith("2.") or not yaml.__version__.startswith("6."):
        raise RuntimeError("requires preinstalled PyTorch 2.x and PyYAML 6.x")
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("choose a GPU accelerator, or explicitly select CPU")
    from .final_execution import environment_metadata, configure
    configure(device)
    return {"bundle":d.verify_bundle(bundle)["identity"],"environment":environment_metadata(device),
        "packages":{k:metadata.version(k) for k in ("numpy","torch","PyYAML","matplotlib")},
        "training_launched":False,"model_evaluations":0}


def validate_completion(folder,bundle_identity=None):
    folder=Path(folder);status=d.read(folder/"status.json")
    if status["state"]!="completed" or status["rounds_complete"]!=300:
        raise ValueError("not a verified completion")
    actual=d.hashes(folder,exclude=("status.json",))
    required={"identity.json","environment.json","pairing.json","rounds.jsonl","summary.json","test_access.json","client_summary.csv","tier_summary.csv"}
    if not required<=set(actual):raise ValueError("required completion evidence missing")
    if actual!=status["artifact_hashes"]:
        raise ValueError("completion files changed/missing/unlisted")
    identity=d.read(folder/"identity.json")
    if bundle_identity is not None and identity["bundle_identity"]!=bundle_identity:
        raise ValueError("incompatible source/config/data/plan")
    summary=d.read(folder/"summary.json")
    access=d.read(folder/"test_access.json")
    if summary["test_evaluations"]!=1 or access["attempted"]!=1 or access["completed"]!=1 or summary["native_summary"]["test_rounds_averaged"]!=0 or summary["native_summary"]["final_test"] is not None:
        raise ValueError("invalid final-only test access")
    if not summary["invariants_passed"] or summary["training_rounds_complete"]!=300 or summary["run"]!=identity["run"]:
        raise ValueError("completion/identity/invariant failure")
    rows=[json.loads(x) for x in (folder/"rounds.jsonl").read_text().splitlines()]
    if [r["round"] for r in rows]!=list(range(1,301)) or any("test" in r or r["run_id"]!=summary["run"]["run_id"] for r in rows):
        raise ValueError("invalid round/test history")
    n=summary["native_summary"]
    if n["accepted"]!=sum(len(r["accepted"]) for r in rows) or n["accepted_examples"]!=sum(r["accepted_examples"] for r in rows):
        raise ValueError("contribution totals disagree with records")
    if n["deadline_misses"]!=sum(o["deadline_miss"] for r in rows for o in r["outcomes"]):
        raise ValueError("deadline numerator mismatch")
    if n["invited"]!=sum(len(r["selected"]) for r in rows):raise ValueError("invitation denominator mismatch")
    previous=None
    for r in rows:
        if set(r["accepted"])!={o["client_id"] for o in r["outcomes"] if o["accepted"]}:raise ValueError("accepted-only outcome mismatch")
        q=r.get("queue")
        if q is not None:
            import numpy as np
            if previous is not None and previous!=q["before"]:raise ValueError("queue discontinuity")
            credit=[int(c in (r["selected"] if q["credit_mode"]=="invited" else r["accepted"])) for c in q["client_order"]]
            if not np.allclose(q["after"],np.maximum(0,np.array(q["before"])+q["arrivals"]-np.array(credit)),atol=1e-12,rtol=0):raise ValueError("queue accounting mismatch")
            previous=q["after"]
    return summary


def output_status(root,specs):
    root=Path(root);state={};complete={}
    for spec in specs:
        attempts=sorted((root/"runs"/spec["run_id"]).glob("attempt-*"))
        dones=[]
        for p in attempts:
            try:
                st=d.read(p/"status.json")
            except (OSError,ValueError):
                st={"state":"incomplete"}
            if st["state"]=="completed":dones.append(p)
        if len(dones)>1:raise ValueError("duplicate completed attempts")
        if dones:state[spec["run_id"]]="completed";complete[spec["run_id"]]=dones[0]
        elif not attempts:state[spec["run_id"]]="pending"
        else:state[spec["run_id"]]=st["state"] if st["state"] in ("failed","running","incomplete") else "incomplete"
        if state[spec["run_id"]]=="running" and not (root/"execution.lock").exists():state[spec["run_id"]]="incomplete"
    return {"total":len(specs),**{k:sum(v==k for v in state.values()) for k in ("completed","failed","running","incomplete","pending")}},complete


def environment_key(metadata):
    return d.digest({k:metadata[k] for k in ("python","torch","numpy","cuda","cudnn","driver","device","device_name","platform","cpu_count","cpu_model","packages","threads","interop_threads","amp","tf32")})


def seal_attempt(folder,seconds):
    folder=Path(folder)
    if d.read(folder/"status.json")["state"]!="finalizing":raise ValueError("child did not finish cleanly")
    summary=d.read(folder/"summary.json")
    access=d.read(folder/"test_access.json")
    if summary["test_evaluations"]!=1 or not summary["invariants_passed"] or summary["training_rounds_complete"]!=300 or access["attempted"]!=1 or access["completed"]!=1:
        raise ValueError("cannot seal failed/incomplete test/invariants")
    summary["end_to_end_host_seconds"]=seconds
    summary["end_to_end_host_scope"]="parent launch through child exit, including imports, train/validation/final test/reporting; excludes parent sealing/exports; encloses child/component times, do not add them"
    d.write(folder/"summary.json",summary)
    d.write(folder/"status.json",{"state":"completed","rounds_complete":300,"artifact_hashes":d.hashes(folder,exclude=("status.json",))})


def estimate(root,specs):
    counts,complete=output_status(root,specs)
    cells={}
    for spec in specs:
        if spec["run_id"] in complete:
            s=validate_completion(complete[spec["run_id"]])
            cells.setdefault((spec["task"],spec["method"]),[]).append(s["end_to_end_host_seconds"])
    remaining=[s for s in specs if s["run_id"] not in complete]
    informed=all(len(cells.get((s["task"],s["method"]),[]))>=2 for s in remaining)
    current=[]
    for s in remaining:
        attempts=sorted((Path(root)/"runs"/s["run_id"]).glob("attempt-*"))
        if attempts:
            try:st=d.read(attempts[-1]/"status.json")
            except (OSError,ValueError):continue
            if st["state"]=="running" and (Path(root)/"execution.lock").exists():current.append({"task":s["task"],"method":s["method"],"round":st.get("rounds_complete")})
    return {**counts,"current":current,"remaining_run_seconds_range": [sum(f(cells[s["task"],s["method"]]) for s in remaining) for f in (min,max)] if remaining and informed else None,
        "note":"task/method-specific observed parent run durations, no overlapping timing sums; need two observations in each remaining cell; descriptive range, not CI"}


def compact(root,complete):
    from .final_analysis import metrics,write_csv
    rows=[]
    for run_id,folder in complete.items():
        s=validate_completion(folder)
        rounds=[json.loads(x) for x in (folder/"rounds.jsonl").read_text().splitlines()]
        rows.append({**{k:s["run"][k] for k in ("run_id","task","alpha","dropout","block","method","phase")},**metrics(s,rounds)})
    write_csv(Path(root)/"compact_summaries.csv",rows)


def export(root,target, *, internal=False):
    root=Path(root);manifest=d.read(root/"study_manifest.json")
    if not internal and (root/"execution.lock").exists():raise RuntimeError("writer lock present; use between-run parent export or stop writer first")
    counts,completed=output_status(root,manifest["specs"])
    for folder in completed.values():validate_completion(folder,manifest["bundle_identity"])
    compact(root,completed)
    d.write(root/"status.json",counts)
    (root/"README_RESULTS.md").write_text(f"# Shard results\n\n{counts}\n\n"+
        "Atomic whole runs. Failed/partial attempts retained. No intermediate checkpoints. Final held-out test once per completed run.\n"+
        "This ZIP must be downloaded or saved as Kaggle output; a local /kaggle/working ZIP alone is not persistent storage.\n")
    return d.pack(root,target,kind="final-results",identity=manifest["bundle_identity"],exclude=("execution.lock",))


def restore(path,destination):
    """Restore ONE latest shard ZIP, never combine partially trained attempts."""
    destination=Path(destination)
    if destination.exists():raise FileExistsError("resume restore needs a fresh destination")
    path=Path(path)
    if path.is_dir():
        manifest=d.read(path/"EXPORT_MANIFEST.json")
        for name,expected in manifest["files"].items():
            d.safe_name(name)
            if (path/name).is_symlink() or d.sha(path/name)!=expected:raise ValueError("extracted result input hash/path mismatch")
    else:manifest=d.zip_inventory(path)
    if manifest["kind"]!="final-results":raise ValueError("not a shard result archive")
    destination.mkdir(parents=True,exist_ok=False)
    if path.is_dir():
        for name in manifest["files"]:
            target=destination/str(d.safe_name(name));target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path/name,target)
    else:
        with zipfile.ZipFile(path) as z:
            for name in manifest["files"]:
                target=destination/str(d.safe_name(name));target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
    who=d.read(destination/"study_manifest.json")
    counts,done=output_status(destination,who["specs"])
    for folder in done.values():validate_completion(folder,who["bundle_identity"])
    return {"restored":str(destination),**counts,"restart":"incomplete runs restart from initial state in a new attempt"}


def import_results(zips,destination, *, expected=None, allow_incomplete=True):
    destination=Path(destination)
    if destination.exists():raise FileExistsError("choose a fresh import/merge destination")
    inventories=[(Path(p),d.zip_inventory(p)) for p in zips]
    if any(m["kind"]!="final-results" for _,m in inventories):raise ValueError("not final result ZIPs")
    identities={m["identity"] for _,m in inventories}
    if len(identities)!=1 or expected is not None and identities!={expected}:raise ValueError("incompatible bundle identities")
    destination.mkdir(parents=True,exist_ok=False)
    complete={};digests={};duplicates=[];hardware=set();partial=[];all_specs={s["run_id"]:s for phase in ("main","ablation") for s in d.plan(phase)}
    for index,(path,meta) in enumerate(inventories):
        folder=destination/"imports"/f"zip-{index:03d}";folder.mkdir(parents=True)
        with zipfile.ZipFile(path) as z:
            for name in meta["files"]:
                target=folder/str(d.safe_name(name));target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
        manifest=d.read(folder/"study_manifest.json")
        if manifest["specs"]!=d.shard(d.plan(manifest["phase"]),manifest["shard_index"],manifest["num_shards"]):raise ValueError("unfrozen shard assignment")
        for spec in manifest["specs"]:
            if spec!=all_specs.get(spec["run_id"]):raise ValueError("unfrozen run identity in imported shard")
        _,done=output_status(folder,manifest["specs"])
        for spec in manifest["specs"]:
            if spec["run_id"] in done:continue
            for attempt in sorted((folder/"runs"/spec["run_id"]).glob("attempt-*")):
                status_path=attempt/"status.json"
                partial.append({"run_id":spec["run_id"],"attempt":attempt.relative_to(destination).as_posix(),
                    "status":d.read(status_path) if status_path.exists() else {"state":"incomplete"}})
        for run_id,attempt in done.items():
            s=validate_completion(attempt,next(iter(identities)))
            hardware.add(environment_key(d.read(attempt/"environment.json")))
            content=d.digest(d.read(attempt/"status.json")["artifact_hashes"])
            if run_id in digests:
                if digests[run_id]!=content:raise ValueError(f"conflicting completions: {run_id}")
                duplicates.append(run_id);continue
            digests[run_id]=content;complete[run_id]=attempt.relative_to(destination).as_posix()
    if len(hardware)>1:raise ValueError("different hardware/software identities; preserved imports, refusing silent pooling")
    # Pairing checked across all available methods within each actual condition.
    pairing={}
    for run_id,relative in complete.items():
        s=all_specs[run_id];key=(s["task"],s["alpha"],s["dropout"],s["block"])
        pair=d.read(destination/relative/"pairing.json")
        if key in pairing and pairing[key]!=pair:raise ValueError("paired initialization/environment/data mismatch")
        pairing[key]=pair
    missing=sorted(set(all_specs)-set(complete))
    d.write(destination/"merged_inventory.json",{"bundle_identity":next(iter(identities)),"completed":complete,
        "missing":missing,"identical_duplicate_completions":duplicates,"complete":not missing,
        "failed_incomplete_evidence":partial,
        "phase_coverage":{p:{"completed":sum(all_specs[i]["phase"]==p for i in complete),"expected":len(d.plan(p))} for p in ("main","ablation")},
        "source_archives":[{"path":str(p),"sha256":d.sha(p)} for p,_ in inventories]})
    return {"completed":len(complete),"expected":1800,"missing":len(missing),"complete":not missing,"destination":str(destination)}


def execute(args):
    if not args.enable_execution or args.num_shards<2:
        raise RuntimeError("explicit --enable-execution and NUM_SHARDS>=2 required; never default to the whole matrix")
    bundle=Path(args.bundle).resolve();manifest=d.verify_bundle(bundle)
    pre=preflight(bundle,args.device)
    specs=d.shard(d.plan(args.phase),args.shard_index,args.num_shards)
    root=Path(args.output).resolve()
    if root==bundle or bundle in root.parents:raise ValueError("output root must be outside immutable bundle inputs")
    who={"bundle_identity":manifest["identity"],"phase":args.phase,"shard_index":args.shard_index,"num_shards":args.num_shards,"specs":specs,
        "environment_key":environment_key(pre["environment"])}
    if root.exists():
        if d.read(root/"study_manifest.json")!=who:raise ValueError("resume requires identical plan/source/data/hardware/software")
    else:
        root.mkdir(parents=True);d.write(root/"study_manifest.json",who)
    lock=root/"execution.lock"
    try:fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except FileExistsError:raise RuntimeError("writer lock exists; inspect it, do not silently reclaim")
    with os.fdopen(fd,"w") as f:json.dump({"pid":os.getpid(),"session":platform.node(),"started":time.time()},f)
    started=time.monotonic()
    try:
        for name in ("bundle_manifest.json","config.json","reproducibility.json","plan-main.json","plan-ablation.json","FROZEN_PROTOCOL.md","STATISTICAL_PROTOCOL.md"):
            target=root/"frozen_inputs"/name;target.parent.mkdir(exist_ok=True)
            if target.exists():
                if d.sha(target)!=d.sha(bundle/name):raise ValueError("frozen output input-record was changed")
            else:
                temp=target.with_name("."+name+f".copying-{time.time_ns()}")
                shutil.copyfile(bundle/name,temp);os.replace(temp,target)
        if (root/"session_environment.json").exists():
            if d.read(root/"session_environment.json")!=pre:raise ValueError("session environment metadata changed")
        else:d.write(root/"session_environment.json",pre)
        for s in specs:
            counts,done=output_status(root,specs)
            if s["run_id"] in done:
                validate_completion(done[s["run_id"]],manifest["identity"]);continue
            # Conservative historical CPU estimate, never a claimed GPU speedup.
            known=[validate_completion(p)["end_to_end_host_seconds"] for p in done.values() if d.read(p/"summary.json")["run"]["task"]==s["task"]]
            predicted=1.5*max(known) if known else (1350 if s["task"]=="cifar10" else 700)
            if time.monotonic()-started+predicted+120 > args.hours*3600:
                print("Stopping BETWEEN runs for selected session budget; resume this identical shard.",flush=True);break
            runroot=root/"runs"/s["run_id"];runroot.mkdir(parents=True,exist_ok=True)
            folder=runroot/f"attempt-{len(list(runroot.glob('attempt-*')))+1:03d}";folder.mkdir()
            d.write(folder/"status.json",{"state":"incomplete","rounds_complete":0,"reason":"atomic run not yet sealed"})
            env={**os.environ,"CUBLAS_WORKSPACE_CONFIG":":4096:8","PYTHONPATH":str(bundle/"src")}
            command=[sys.executable,"-m","fcs.revision.final_benchmark","one","--bundle",str(bundle),"--output",str(folder),"--device",args.device,"--run-id",s["run_id"]]
            remaining=max(1,args.hours*3600-(time.monotonic()-started)-60)
            began=time.perf_counter()
            process=subprocess.Popen(command,cwd=bundle,env=env)
            try:
                code=process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                previous=d.read(folder/"status.json")
                d.write(folder/"status.json",{**previous,"state":"incomplete","reason":"selected session budget; atomic restart required"})
                break
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                previous=d.read(folder/"status.json")
                d.write(folder/"status.json",{**previous,"state":"incomplete","reason":"parent interrupted; owned child stopped; atomic restart required"})
                raise
            if code:
                previous=d.read(folder/"status.json")
                d.write(folder/"status.json",{**previous,"state":"failed","child_returncode":code})
                export(root,root.parent/(root.name+"-latest.zip"),internal=True)
                raise RuntimeError("atomic run failed; evidence preserved, no seed replacement or automatic continuation")
            try:
                seal_attempt(folder,time.perf_counter()-began)
                validate_completion(folder,manifest["identity"])
            except BaseException as e:
                previous=d.read(folder/"status.json")
                d.write(folder/"status.json",{**previous,"state":"failed","completion_validation_error":repr(e)})
                raise
            print(json.dumps(estimate(root,specs)),flush=True)
            export(root,root.parent/(root.name+"-latest.zip"),internal=True)
    finally:
        lock.unlink()
        export(root,root.parent/(root.name+"-latest.zip"))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for name in ("plan","preflight","validate-inputs","execute","status","estimate","export","one"):
        c=sub.add_parser(name);c.add_argument("--bundle",type=Path,default=Path("."));c.add_argument("--device",choices=("cpu","cuda"),default="cuda")
        if name in ("plan","execute"):
            c.add_argument("--phase",choices=("main","ablation"),default="main");c.add_argument("--shard-index",type=int,default=0);c.add_argument("--num-shards",type=int,default=120)
        if name in ("execute","status","estimate","export","one"):c.add_argument("--output",type=Path,required=True)
        if name=="execute":c.add_argument("--enable-execution",action="store_true");c.add_argument("--hours",type=float,default=3)
        if name=="one":c.add_argument("--run-id",required=True)
        if name=="export":c.add_argument("--zip",type=Path,required=True)
    c=sub.add_parser("merge");c.add_argument("--output",type=Path,required=True);c.add_argument("--bundle",type=Path,required=True);c.add_argument("zips",nargs="+",type=Path)
    c=sub.add_parser("restore");c.add_argument("--output",type=Path,required=True);c.add_argument("--zip",type=Path,required=True)
    c=sub.add_parser("aggregate");c.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.command=="plan":
        d.verify_bundle(a.bundle);specs=d.shard(d.plan(a.phase),a.shard_index,a.num_shards)
        result={"main":1200,"ablation":600,"total":1800,"phase":a.phase,"shard_runs":len(specs),"specs":specs,"training_launched":False}
        result["historical_cpu_shard_proxy_seconds"]=sum(d.SHARD_CPU_WEIGHTS[s["task"]] for s in specs)
        result["proxy_note"]="fixed rounded historical CPU task proxy, not measured for every final method/condition and not a GPU estimate"
    elif a.command=="preflight":result=preflight(a.bundle,a.device)
    elif a.command=="validate-inputs":d.verify_bundle(a.bundle);result=partitions_validate(a.bundle)
    elif a.command=="execute":execute(a);return
    elif a.command in ("status","estimate"):
        if not (a.output/"study_manifest.json").exists():result={"state":"not_started"}
        else:result=estimate(a.output,d.read(a.output/"study_manifest.json")["specs"])
    elif a.command=="export":result=export(a.output,a.zip)
    elif a.command=="merge":result=import_results(a.zips,a.output,expected=d.verify_bundle(a.bundle)["identity"])
    elif a.command=="restore":result=restore(a.zip,a.output)
    elif a.command=="aggregate":
        from .final_analysis import aggregate
        result=aggregate(a.output)
    else:
        # Only the explicitly enabled parent calls this new-process entry point.
        from .final_execution import perform
        matches=[s for phase in ("main","ablation") for s in d.plan(phase) if s["run_id"]==a.run_id]
        if len(matches)!=1:raise ValueError("unknown frozen run")
        try:
            perform(a.bundle,a.output,matches[0],a.device,{"hostname":platform.node(),"pid":os.getpid()})
        except BaseException as e:
            previous=d.read(a.output/"status.json") if (a.output/"status.json").exists() else {}
            d.write(a.output/"status.json",{**previous,"state":"incomplete" if isinstance(e,KeyboardInterrupt) else "failed","error":repr(e)})
            raise
        return
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":main()
