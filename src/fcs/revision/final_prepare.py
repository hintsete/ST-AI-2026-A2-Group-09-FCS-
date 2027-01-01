"""Build the private-transfer Kaggle input bundle, without models/evaluation."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import final_design as d


def check_exclusions():
    requested_ids={s["partition"] for s in d.plan("main")}
    requested_seeds={v for s in d.plan("main") for v in s["seeds"].values()}
    numbers=set(); historical_hashes=set(); checked=0
    def collect(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k=="partition" and isinstance(v,int):numbers.add(v)
                elif k=="partitions" and isinstance(v,list):numbers.update(x for x in v if isinstance(x,int))
                elif k=="partition_sha256" and isinstance(v,str) and len(v)==64:historical_hashes.add(v)
                if isinstance(v,(dict,list)):collect(v)
        elif isinstance(value,list):
            for v in value:collect(v)
    for root in (Path("outputs"),Path("experimental-revision/results"),Path("experimental-revision/data")):
        for filename in ("identity.json","manifest.json","plan.json","summary.json","pairing.json"):
            for path in root.rglob(filename):
                # New preparation is reserved, not an older inspected study.
                if "kaggle-final-preparation" in path.parts:continue
                text=path.read_text();value=json.loads(text);collect(value)
                if requested_seeds & {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])",text)}:
                    raise ValueError(f"new stochastic root appears in historical metadata: {path}")
                checked+=1
    import yaml
    configs=list(Path("configs").rglob("*.yaml"))+list(Path("experimental-revision/configs").rglob("*.yaml"))
    for path in configs:
        text=path.read_text();collect(yaml.safe_load(text))
        if requested_seeds & {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])",text)}:raise ValueError(f"stochastic root appears in prior configuration: {path}")
        checked+=1
    for path in Path("docs").rglob("*PROTOCOL*.md"):
        if path.name.startswith("KAGGLE_"):continue
        text=path.read_text()
        if requested_seeds & {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])",text)}:raise ValueError(f"stochastic root appears in prior protocol: {path}")
        if any(re.search(rf"\bp?{pid}\b",text) for pid in requested_ids):raise ValueError(f"partition ID appears in prior protocol: {path}")
        checked+=1
    if requested_ids & numbers:raise ValueError("new partition ID was already recorded")
    if requested_ids & set(range(29001,29006)):raise ValueError("development ID reused")
    return {"checked_files":checked,"observed_partition_ids":sorted(numbers),"observed_partition_hashes":sorted(historical_hashes),
        "scope":"local outputs/results/prepared-data manifest, identity, plan, summary and pairing JSON; configs YAML and prior protocol Markdown; own final preparation excluded; no universal/remote uniqueness claim"}


def prior_snapshot():
    from . import bee_replication as rep, cached_replication
    root=Path("outputs/cached-replication/abc-baselines-p29005-v1")
    m=d.read(root/"manifest.json")
    if m["software"]["device"]!="cpu":raise ValueError("historical CPU estimate requires verified CPU evidence")
    if m["identity_sha256"]!=d.digest(m["identity"]):raise ValueError("pilot identity invalid")
    state=rep.states(root,m)
    if len(state)!=8 or any(v["state"]!="completed" for v in state.values()):raise ValueError("p29005 is not complete")
    files={}
    durations=[];storage=[];payloads={}
    for name,expected in m["identity"]["source_files"].items():
        if d.sha(name)!=expected:raise ValueError(f"executed source changed: {name}")
        files["src/fcs/"+name.split("/src/fcs/",1)[1]]=expected
    for s in m["specs"]:
        folder=Path(state[s["run_id"]]["folder"])
        summary=rep.verified_summary(folder,m,s)
        if summary["native_summary"]["device"]!="cpu":raise ValueError("cannot mislabel historical GPU time as CPU")
        cached_replication.verify_rounds(folder,summary)
        pair=d.read(folder/"pairing.json")
        payloads[s["task"]]={k:pair[k] for k in ("payload_bytes","head_payload_bytes","deadline")}
        durations.append({"task":s["task"],"method":s["method"],"seconds":summary["end_to_end_host_seconds"]})
        storage.append({"task":s["task"],"method":s["method"],"bytes":sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())})
    return {"identity":m["identity_sha256"],"manifest_sha256":d.sha(root/"manifest.json"),
        "study":m["identity"]["study"],"data":m["identity"]["data"],
        "source_files":files,"durations":durations,"storage":storage,"payloads":payloads,
        "development_outcomes_previously_inspected":True}


def prepare(destination):
    from . import run
    from .tasks import dirichlet_partition
    destination=Path(destination)
    if destination.exists():raise FileExistsError("versioned destination already exists; refusing overwrite")
    collision=check_exclusions()
    prior=prior_snapshot()
    source_config=Path("experimental-revision/configs/main.yaml")
    current=run.load_study(source_config)
    base=run.Study(**prior["study"])
    if base.settings()!=current.settings():raise ValueError("current shared training/resource settings differ from executed pilot")
    for task in d.TASKS:
        if {k:v for k,v in base.tasks[task].items() if k!="alphas"}!={k:v for k,v in current.tasks[task].items() if k!="alphas"}:
            raise ValueError("current task/data/learning settings differ from executed pilot")
    study=replace(base,study_id=d.VERSION,output_root="results",methods=list(d.MAIN+d.ABLATIONS),
        partitions=sorted({s["partition"] for s in d.plan("main")}),dropout_mean=.3,
        test_last_rounds=1,alphas=list(d.ALPHAS),tasks={t:{**base.tasks[t],"alphas":list(d.ALPHAS),"data":f"data/{t}"} for t in d.TASKS})
    # Validate actual availability before creating any upload tree.
    assets=[]
    for task in d.TASKS:
        folder=Path(base.tasks[task]["data"]);manifest=d.read(folder/"manifest.json")
        if d.sha(folder/"data.npz")!=manifest["file_sha256"] or manifest["file_sha256"]!=prior["data"][task]["file_sha256"] or d.sha(folder/"manifest.json")!=prior["data"][task]["manifest_sha256"]:
            raise ValueError("prepared data differ from executed pilot")
        assets.extend([(folder/"manifest.json",f"data/{task}/manifest.json"),(folder/"data.npz",f"data/{task}/data.npz")])
    run.verify_traces(run.ENVIRONMENT.parent)
    for name in ("environment.json","upload_variation.npz"):
        assets.append((run.ENVIRONMENT.parent/name,f"data/experiment/processed/flhetbench/{name}"))
    destination.mkdir(parents=True,exist_ok=False)
    # Snapshot required code; no caches, outputs, .git, worktrees or credentials.
    for p in Path("src/fcs").rglob("*.py"):
        out=destination/p;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for src,name in assets:
        out=destination/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,out)
    for src,name in ((Path("experimental-revision/ADAPTATIONS.md"),"BASELINE_FIDELITY.md"),
        (Path("configs/flhetbench_environment_sources.json"),"RESOURCE_PROVENANCE.json"),
        (Path("docs/KAGGLE_FINAL_PROTOCOL.md"),"FROZEN_PROTOCOL.md"),
        (Path("docs/KAGGLE_FINAL_STATISTICS.md"),"STATISTICAL_PROTOCOL.md"),
        (Path("docs/README_KAGGLE.md"),"README_KAGGLE.md"),
        (Path("docs/KAGGLE_DEPENDENCIES_AND_LICENSES.md"),"DEPENDENCIES_AND_LICENSE_NOTES.md"),
        (Path("notebooks/cached_abc_final.ipynb"),"cached_abc_final.ipynb"),
        (Path("scripts/kaggle_bootstrap.py"),"bootstrap.py")):
        shutil.copyfile(src,destination/name)
    (destination/"requirements-kaggle.txt").write_text("# Keep compatible preinstalled PyTorch 2.x; never reinstall CUDA here.\nnumpy==1.26.4\nPyYAML==6.0.2\nmatplotlib>=3.6,<4\n")
    (destination/"LICENSE_NOTICE.txt").write_text("No repository-wide LICENSE was supplied. No new license grant is invented. See DEPENDENCIES_AND_LICENSE_NOTES.md for upstream attribution and unresolved asset redistribution terms. This local bundle is not an authorization for public redistribution.\n")
    old_hashes=set(collision["observed_partition_hashes"])
    for root in (Path("experimental-revision/data"),):
        for p in root.rglob("manifest.json"):
            m=d.read(p)
            if "partition_sha256" in m:old_hashes.add(m["partition_sha256"])
    new_hashes=set();partition_records=[]
    for task in d.TASKS:
        folder=Path(base.tasks[task]["data"])
        with np.load(folder/"data.npz",allow_pickle=False) as z:
            labels=z["train_y"]  # No test/validation examples enter assignments.
        for alpha in d.ALPHAS:
            for b in range(1,31):
                seeds=d.domains(task,alpha,b,.3)
                partition=dirichlet_partition(labels,clients=300,alpha=alpha,seed=seeds["partition"],minimum=20)
                if partition.sha256 in old_hashes|new_hashes:raise RuntimeError("duplicate/historical partition content; preserved, no redraw")
                new_hashes.add(partition.sha256)
                out=destination/"partitions"/f"{task}-a{alpha:g}-b{b:02d}";out.mkdir(parents=True)
                np.savez(out/"indices.npz",**partition.indices)
                m={"task":task,"alpha":alpha,"block":b,"partition":d.partition_id(alpha,b),"seed":seeds["partition"],
                    "partition_sha256":partition.sha256,"indices_sha256":d.sha(out/"indices.npz"),
                    "moved_examples":partition.moved_examples,"train_examples":len(labels),
                    "generator_sha256":d.sha(Path("src/fcs/revision/tasks.py")),"data_sha256":d.sha(folder/"data.npz")}
                d.write(out/"manifest.json",m);partition_records.append(m)
    d.write(destination/"config.json",{"study":asdict(study),"main_methods":d.MAIN,"ablations":d.ABLATIONS,
        "dropout_means":d.DROPOUTS,"alphas":d.ALPHAS,"blocks":30,"main_runs":1200,"ablation_runs":600,
        "final_test_schedule":"once after all 300 rounds and observer invariants pass; no intermediate tests"})
    import inspect
    from .policies import SIMPLE, RBCSFPolicy
    defaults={}
    for method in d.MAIN[1:]:
        cls=RBCSFPolicy if method=="rbcsf" else SIMPLE[method]
        defaults[method]={"implementation":cls.__module__+"."+cls.__name__,"constructor":str(inspect.signature(cls)),
            "explicit_options":study.method_options.get(method,{}),"fidelity":"existing local adapter; see BASELINE_FIDELITY.md"}
    defaults["rbcsf"]["factory_rate"]="0.75 * min(1,K/N) = 0.025"
    d.write(destination/"BASELINE_IMPLEMENTATION_DEFAULTS.json",defaults)
    for phase,arms in (("main",d.MAIN),("ablation",d.ABLATIONS)):
        specs=d.plan(phase)
        d.write(destination/f"plan-{phase}.json",specs)
        d.write(destination/f"config-{phase}.json",{"phase":phase,"execution_enabled":False,
            "study":asdict(replace(study,methods=list(arms))),"expected_runs":len(specs),
            "dropout_means":d.DROPOUTS,"reference":"shared abc_cached main observations" if phase=="ablation" else None})
        d.write(destination/f"shards-{phase}-120.json",[{"shard_index":i,"num_shards":120,
            "run_ids":[s["run_id"] for s in d.shard(specs,i,120)],
            "historical_cpu_proxy_seconds":sum(d.SHARD_CPU_WEIGHTS[s["task"]] for s in d.shard(specs,i,120))} for i in range(120)])
    old_plan=run.plan(current)
    d.write(destination/"PREVIOUS_SCOPE.json",{"configuration":asdict(current),"configuration_sha256":d.sha(source_config),
        "plan":old_plan,"run_count":len(old_plan),"note":"reconstructed from actual main.yaml plus Study defaults and run.plan; not an inference from remembered totals"})
    (destination/"OLD_VERSUS_NEW.md").write_text(
        "# Scope reconstructed from saved source configuration\n\n"
        "|Field|Previous main.yaml plus actual defaults|New main|Disabled extra ablations|\n|---|---|---|---|\n"
        f"|Runs|{len(old_plan)}|1200|600|\n"
        f"|Methods|{', '.join(current.methods)}|{', '.join(d.MAIN)}|{', '.join(d.ABLATIONS)}|\n"
        f"|Partition IDs|{current.partitions}|42001-42030 / 42101-42130, task-specific fresh seeds|Reuse new main partitions|\n"
        f"|Tasks/alpha|{list(current.tasks)} / {current.alphas}|CIFAR-10,FEMNIST / .1,.5|Same|\n"
        f"|Mean dropout / pressure|{current.dropout_mean} / {current.pressures}|.3 / moderate|Same|\n"
        f"|N / K / rounds|{current.clients} / {current.clients_per_round} / {current.rounds}|300 / 10 / 300|Same|\n"
        f"|Test access|Last {current.test_last_rounds} rounds, averaged|One final call after complete valid horizon|Same|\n\n"
        "The separately preserved unexecuted cached-abc-final-v1 preparation used three dropout means. It is superseded, not authorized for execution or pooled with v2. No old observation is relabelled.\n")
    d.write(destination/"reproducibility.json",{"historical_candidate":prior,"seed_exclusions":collision,
        "partitions":partition_records,"base_config_sha256":d.sha(source_config),
        "calibration":{"femnist_batch_seconds":.007293556001968682,"femnist_probe_seconds":.0021208990,"cifar_scale":"8028800/3031040","note":"unchanged modelled CPU/device reference, not measured GPU throughput"}})
    runtime={"historical_cpu_evidence":prior["durations"],"no_gpu_speedup_assumed":True,"counts":[],"phase_cpu_proxy_seconds_range":{}}
    for phase,arms in (("main",d.MAIN),("ablation",d.ABLATIONS)):
        bounds=[0.,0.]
        for task in d.TASKS:
            observed=[r["seconds"] for r in prior["durations"] if r["task"]==task]
            for method in arms:runtime["counts"].append({"phase":phase,"task":task,"method":method,"runs":60})
            for i,f in enumerate((min,max)):bounds[i]+=60*len(arms)*f(observed)
        runtime["phase_cpu_proxy_seconds_range"][phase]=bounds
    runtime["total_cpu_proxy_seconds_range"]=[sum(x[i] for x in runtime["phase_cpu_proxy_seconds_range"].values()) for i in (0,1)]
    runtime["caveats"]="Task-range proxy from four measured CPU arms at dropout .3/alpha .1, NOT measured timing for every final method/alpha/dropout and not a confidence interval. Development times omitted test evaluation; final runs add one final test. Baseline reporting costs and changed partitions can exceed it. No GPU speedup is invented; estimate utility updates actual task/method cells after two final observations. First observations remain in the study."
    runtime["storage"]={"historical_eight_run_bytes":sum(v["bytes"] for v in prior["storage"]),
        "assumption":"rough 15-40 MiB/run logging allowance = 26-71 GiB for 1800 completed runs (main 18-47 GiB, ablations 9-24 GiB); excludes repeated snapshots, imports, plots and partial attempts. No full checkpoints; budget >=85 GiB cumulative external storage. Not a measured upper bound."}
    d.write(destination/"RUNTIME_STORAGE_PLAN.json",runtime)
    (destination/"RUNTIME_STORAGE_PLAN.md").write_text("# Runtime and storage plan\n\n"+
        "Main: 60 runs per task/method, 600 per task. Ablations: 60 per task/method, 300 per task. Total: 1800. At 120 shards, main 10 runs/shard; ablation 5.\n\n"+
        f"Historical sequential CPU task-proxy total: {runtime['total_cpu_proxy_seconds_range'][0]/3600:.1f}–{runtime['total_cpu_proxy_seconds_range'][1]/3600:.1f} hours.\n\n"+
        runtime["caveats"]+"\n\n"+runtime["storage"]["assumption"]+
        "\n\nThis workload may exceed available account time/storage; current entitlements have not been verified. Do not reduce the frozen design silently.\n")
    shutil.copyfile("docs/KAGGLE_FINAL_PREPARATION_REPORT.md",destination/"PREPARATION_REPORT.md")
    # Run training-free assignment checks without constructing or evaluating models.
    from .final_benchmark import partitions_validate
    check=partitions_validate(destination)
    inventory=d.hashes(destination)
    identity=d.digest({"files":inventory,"version":d.VERSION,"main":1200,"ablation":600})
    (destination/"SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n,h in inventory.items()))
    inventory["SHA256SUMS"]=d.sha(destination/"SHA256SUMS")
    d.write(destination/"bundle_manifest.json",{"version":d.VERSION,"status":"FROZEN","identity":identity,"files":inventory,
        "distribution":"local private-transfer artifact; public redistribution rights not certified",
        "validation":check})
    d.verify_bundle(destination)
    result=d.pack(destination,destination.with_suffix(".zip"),kind="kaggle-input",identity=identity)
    d.zip_inventory(result["path"])
    return {**result,"directory":str(destination),"identity":identity,"partitions":120,"main_runs":1200,"ablation_runs":600,"training_launched":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination",type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.destination),indent=2))


if __name__=="__main__":main()
