"""Prespecified task-separated paired statistics, reconstructed from individual runs."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import final_design as d
from ..femnist_evaluation_statistics import exact_wilcoxon

ENDPOINTS = {
    "jain_accepted": ("participation",1,"index"), "jain_eligibility_normalised":("participation",1,"index"),
    "test_accuracy_percent":("accuracy",1,"percentage points"),
    "accepted":("contributions",1,"updates"), "accepted_examples":("contributions",1,"example exposures"),
    "contributor_coverage":("contributions",1,"fraction of all clients"),
    "deadline_miss_rate":("deadlines",-1,"fraction of invitations"),
    "round_overrun_rate":("deadlines",-1,"fraction of nonempty rounds"),
    "scheduler_seconds":("overhead",-1,"seconds/run"),
}


def target(values, task):
    # No sustained-target/censoring endpoint exists in the inherited recipe.
    # Do not invent one after inspecting development learning trajectories.
    return {"target_reached":None,"restricted_target_round":None,"conditional_target_round":None}


def metrics(summary, rows):
    n = summary["native_summary"]
    return {"jain_accepted":n["jain_accepted"], "jain_eligibility_normalised":n["jain_eligibility_normalised"],
        "test_accuracy_percent":100*summary["final_test"]["accuracy"], "accepted":n["accepted"],
        "accepted_examples":n["accepted_examples"], "contributor_coverage":n["clients_with_an_accepted_update"]/300,
        "deadline_miss_rate":n["deadline_miss_rate"], "round_overrun_rate":n["rounds_with_a_miss_rate"],
        "scheduler_seconds":n["scheduler_seconds_total"],
        "contributors":n["clients_with_an_accepted_update"],
        "contributor_coverage_ever_feasible":n["clients_with_an_accepted_update"]/sum(v>0 for v in n["eligible_counts"].values()) if any(n["eligible_counts"].values()) else None,
        "validation_accuracy_percent":100*n["final_val"]["accuracy"],"validation_loss":n["final_val"]["loss"],
        "host_seconds":summary["end_to_end_host_seconds"],
        "validation_auc":summary.get("validation_auc"),
        **{f"cost_{k}":v for k,v in summary.get("cost_totals",{}).items()},
        **{f"tier_{t['tier']}_{k}":t[k] for t in summary.get("tiers",[]) for k in ("invited","accepted","accepted_examples","accepted_per_feasible","accepted_per_invitation")},
        "tier_low_minus_high_accepted_per_feasible":next((t["accepted_per_feasible"] for t in summary.get("tiers",[]) if t["tier"]=="low"),0)-next((t["accepted_per_feasible"] for t in summary.get("tiers",[]) if t["tier"]=="high"),0) if len(summary.get("tiers",[]))==3 and all(t["accepted_per_feasible"] is not None for t in summary["tiers"]) else None,
        **{f"failure_rate_{k}":v/n["invited"] if n["invited"] else None for k,v in summary["exclusive_failures"].items()},
        **target([r["val"]["accuracy"] for r in rows], summary["run"]["task"])}


def describe(values):
    values = [float(v) for v in values if v is not None]
    return {"n":len(values),"mean":float(np.mean(values)) if values else None,
        "sample_sd":float(np.std(values,ddof=1)) if len(values)>1 else None}


def paired(a,b, *, direction, key):
    pairs = [(x,y) for x,y in zip(a,b) if x is not None and y is not None]
    delta = np.array([y-x for x,y in pairs],float)
    if not len(delta):
        return dict(n=0,effect=None,ci95=None,wins=0,ties=0,losses=0,p_raw=None)
    wins = int(np.sum(direction*delta>d.TOL)); losses=int(np.sum(direction*delta < -d.TOL))
    # No partial 30-block hypothesis is silently treated as the completed study.
    if len(delta)==30:
        rng=np.random.default_rng(d.seed("paired-bootstrap-20000",key))
        boot=delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(axis=1)
        ci=np.quantile(boot,[.025,.975]).tolist()
        test=exact_wilcoxon(delta.tolist(),d.TOL)
    else:
        ci=None; test={"p_two_sided":None,"handling":"incomplete: descriptive only until all 30 matched valid blocks"}
    return dict(n=len(delta),effect=float(delta.mean()),ci95=ci,wins=wins,ties=len(delta)-wins-losses,
                losses=losses,p_raw=test["p_two_sided"],test=test)


def holm(rows):
    # Include every frozen hypothesis; unavailable tests occupy p=1 slots.
    order=sorted(range(len(rows)),key=lambda i:1 if rows[i]["p_raw"] is None else rows[i]["p_raw"])
    running=0.
    for rank,i in enumerate(order):
        p=rows[i]["p_raw"]
        running=max(running,min(1.,(len(rows)-rank)*(1 if p is None else p)))
        rows[i]["p_holm"]=running if p is not None else None
        rows[i]["family_size"]=len(rows)
        rows[i]["adjusted_result"]="+" if p is not None and running<=.05 and rows[i]["effect"]*rows[i]["direction"]>0 else "-" if p is not None and running<=.05 and rows[i]["effect"]*rows[i]["direction"]<0 else "=" if p is not None else "incomplete"


def write_csv(path,rows):
    if rows:
        with Path(path).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def aggregate(root):
    root=Path(root)
    inventory=d.read(root/"merged_inventory.json")
    observations={}
    trajectories=[]
    for run_id,folder in inventory["completed"].items():
        folder=root/folder
        summary=d.read(folder/"summary.json")
        records=[__import__("json").loads(x) for x in (folder/"rounds.jsonl").read_text().splitlines()]
        observations[run_id]=metrics(summary,records)
        trajectories.append((summary["run"], [r["val"]["accuracy"] for r in records]))
    tables=[]; contrasts=[]
    for phase in ("main","ablation"):
        methods=d.MAIN if phase=="main" else d.ABLATIONS
        for task in d.TASKS:
            for alpha in d.ALPHAS:
                for dropout in d.DROPOUTS:
                    def ids(method):
                        return [f"{task}-a{alpha:g}-d{dropout:g}-b{b:02d}-{method}" for b in range(1,31)]
                    for method in methods:
                        items=[observations[i] for i in ids(method) if i in observations]
                        keys=list(items[0]) if items else list(ENDPOINTS)+["conditional_target_round"]
                        tables.append(dict(phase=phase,task=task,alpha=alpha,dropout=dropout,method=method,
                            completed=len(items),target_reach_count=None,
                            statistics={k:describe(x[k] for x in items) for k in keys}))
                    for method in (d.MAIN[1:] if phase=="main" else d.ABLATIONS):
                        baseline_ids,full_ids=ids(method),ids("abc_cached")
                        for endpoint,(family,direction,unit) in ENDPOINTS.items():
                            a=[observations.get(i,{}).get(endpoint) for i in baseline_ids]
                            b=[observations.get(i,{}).get(endpoint) for i in full_ids]
                            key=f"{phase}/{task}/{alpha}/{dropout}/{method}/{endpoint}"
                            contrasts.append(dict(phase=phase,task=task,alpha=alpha,dropout=dropout,baseline=method,
                                candidate="abc_cached",endpoint=endpoint,family=family,direction=direction,unit=unit,
                                difference="full candidate minus baseline/variant",**paired(a,b,direction=direction,key=key)))
    for phase in ("main","ablation"):
        for task in d.TASKS:
            for family in {v[0] for v in ENDPOINTS.values()}:
                holm([r for r in contrasts if r["phase"]==phase and r["task"]==task and r["family"]==family])
    coverage={p:{"completed":sum(s["run_id"] in observations for s in d.plan(p)),"expected":len(d.plan(p))} for p in ("main","ablation")}
    result={"complete":len(observations)==1800,"completed":len(observations),"expected":1800,
        "main_complete":coverage["main"]["completed"]==1200,"ablation_complete":coverage["ablation"]["completed"]==600,
        "phase_coverage":inventory.get("phase_coverage"),
        "all_primary_pairs_complete":all(r["n"]==30 for r in contrasts if r["family"]=="participation"),
        "missing":inventory["missing"],"descriptive":tables,"paired":contrasts,
        "limitations":"Adapters, not native deployments. Dataset analyses separate. Development outcomes inspected before selection. Unknown/zero-service Jain is null, not perfect fairness. No archive/memory claim. No equivalence from nonsignificance. Incomplete cells stay incomplete; do not average shard statistics."}
    out=root/"analysis";out.mkdir(exist_ok=True)
    d.write(out/"comparison.json",result)
    write_csv(out/"mean_sd.csv",[{**{k:v for k,v in r.items() if k!="statistics"},"endpoint":e,**s} for r in tables for e,s in r["statistics"].items()])
    write_csv(out/"paired_effects.csv",[{k:(str(v) if isinstance(v,(dict,list)) else v) for k,v in r.items()} for r in contrasts])
    write_csv(out/"component_ablations.csv",[{k:(str(v) if isinstance(v,(dict,list)) else v) for k,v in r.items()} for r in contrasts if r["phase"]=="ablation"])
    write_csv(out/"holm_results.csv",[{k:r[k] for k in ("phase","task","alpha","dropout","baseline","endpoint","effect","p_raw","p_holm","adjusted_result","family_size")} for r in contrasts])
    lines=["# Final benchmark analysis","",f"Verified {len(observations)}/1800 runs. Complete: {result['complete']}.","",result["limitations"],"",
        "Mean +/- sample SD; n is available completed runs, not rounds/clients. Missing endpoints remain N/A.","",
        "|Phase|Task|Alpha|Dropout|Method|n|Raw Jain|Eligibility Jain|Test accuracy %|Accepted|Examples|Target reaches|",
        "|---|---|---:|---:|---|---:|---|---|---|---|---|---:|"]
    def cell(s):return "N/A" if s["mean"] is None else f"{s['mean']:.6g} +/- {s['sample_sd']:.6g}" if s["sample_sd"] is not None else f"{s['mean']:.6g} +/- N/A"
    for r in tables:
        lines.append(f"|{r['phase']}|{r['task']}|{r['alpha']}|{r['dropout']}|{r['method']}|{r['completed']}|"+
            "|".join(cell(r["statistics"][k]) for k in ("jain_accepted","jain_eligibility_normalised","test_accuracy_percent","accepted","accepted_examples"))+"|N/A (not defined)|")
    lines += ["","Complete endpoint distributions and paired comparisons: mean_sd.csv, paired_effects.csv, component_ablations.csv and holm_results.csv. Adjusted signs refer to full minus comparator with endpoint direction respected. '=' is no adjusted detection, not equivalence. AUC and target-reaching/censoring were not defined in the inherited recipe; no thresholds or endpoint families were invented."]
    (out/"comparison.md").write_text("\n".join(lines)+"\n")
    (out/"limitations.md").write_text(result["limitations"]+"\n\nHardware/software and source identities: merged_inventory.json and individual identity.json. AUC and target-reaching/censoring: unavailable, not defined by inherited recipe. Main completion is reported independently of disabled extra ablations.\n")
    figures(out,trajectories,observations)
    return {"completed":len(observations),"expected":1800,"complete":result["complete"],"analysis":str(out)}


def figures(out,trajectories,observations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for task in d.TASKS:
        for alpha in d.ALPHAS:
            for dropout in d.DROPOUTS:
                fig,ax=plt.subplots(figsize=(7,4))
                for method in d.MAIN:
                    values=[v for s,v in trajectories if (s["task"],s["alpha"],s["dropout"],s["method"])==(task,alpha,dropout,method)]
                    if values:
                        ax.plot(range(1,301),100*np.mean(values,axis=0),label=f"{method} (n={len(values)})")
                ax.set(xlabel="Opportunity",ylabel="Validation accuracy (%)",title=f"{task}, alpha={alpha}, dropout={dropout}")
                if ax.lines:ax.legend(fontsize=6)
                fig.tight_layout();fig.savefig(out/f"trajectory-{task}-a{alpha}-d{dropout}.svg");plt.close(fig)
                fig,ax=plt.subplots(figsize=(9,4));values=[];labels=[]
                for method in d.MAIN:
                    v=[observations[s["run_id"]]["jain_accepted"] for s,_ in trajectories if s["task"]==task and s["alpha"]==alpha and s["dropout"]==dropout and s["method"]==method and observations[s["run_id"]]["jain_accepted"] is not None]
                    if v:values.append(v);labels.append(method)
                if values:ax.boxplot(values);ax.set_xticks(range(1,len(labels)+1),labels,rotation=35,ha="right")
                ax.set(ylabel="Accepted-count Jain",title=f"{task}, alpha={alpha}, dropout={dropout}")
                fig.tight_layout();fig.savefig(out/f"jain-boxplot-{task}-a{alpha}-d{dropout}.svg");plt.close(fig)
