"""Build a matched v3 release by reusing the byte-verified v2 scientific inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from . import final_design as d

OLD_ID="c0a1ed0c2dc3706ce6d97d87270d29eede250a0ce517a600dec77be2f17ae181"


def notebook(identity):
    io=Path("src/fcs/revision/kaggle_io.py").read_text().replace("from __future__ import annotations\n","")
    cells=[]
    def cell(kind,text):
        item=dict(cell_type=kind,id=f"v3-{len(cells):02d}",metadata={},source=text.splitlines(keepends=True))
        if kind=="code":item.update(execution_count=None,outputs=[])
        cells.append(item)
    cell("markdown","# Cached-ABC final benchmark — matched Kaggle v3\n\n"
         "**Internet ON and a GPU accelerator are required.** Setup installs isolated Python 3.12.12 and CUDA-enabled dependencies, leaving Kaggle system Python/driver unchanged. No shard selection. Change START_MAIN once, then run the five cells in order. Save/download the rolling ZIP; local storage is ephemeral. GPU training has not been tested during preparation.\n")
    cell("code",'# 1. CONFIGURATION AND ENVIRONMENT SETUP (no model operations)\n'
         'START_MAIN = False\nSESSION_HOURS = 3.0  # our budget, not an asserted Kaggle quota\n'
         'RESUME_INPUT = None  # optional ZIP/extracted path; normally auto-discovered\n'
         f'EXPECTED_BUNDLE_ID = "{identity}"\n'
         'import os, sys, subprocess, json\nfrom pathlib import Path\n'
         'INPUTS = Path("/kaggle/input")\nWORK = Path("/kaggle/working")\n'
         'BUNDLE = WORK / "cached-abc-kaggle-v3"\nRUNTIME = WORK / "cached-abc-runtime"\n'
         'OUTPUT = WORK / "cached-abc-results"\n'
         'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\n'
         +io+'\n'
         'discover_bundle(INPUTS, BUNDLE, EXPECTED_BUNDLE_ID)\n'
         'subprocess.run([sys.executable, str(BUNDLE/"kaggle_runtime.py"), "--root", str(RUNTIME)], check=True)\n'
         'PYTHON = RUNTIME/"runtime/bin/python"\n'
         'ENV = {**os.environ, "PYTHONPATH": str(BUNDLE/"src"), "MPLCONFIGDIR": str(WORK/"mpl-cache")}\n'
         'def cli(*args):\n'
         '    return subprocess.run([str(PYTHON), "-m", "fcs.revision.kaggle_session", *map(str,args)], cwd=BUNDLE, env=ENV, check=True)\n'
         'print("Experiment interpreter:", PYTHON)\n')
    cell("code",'# 2. BUNDLE / DATA / FROZEN PLAN VERIFICATION AND INITIAL EXPORT\n'
         'verify_input(BUNDLE, EXPECTED_BUNDLE_ID)\n'
         'subprocess.run([str(PYTHON), "-m", "fcs.revision.final_benchmark", "validate-inputs", "--bundle", str(BUNDLE)], cwd=BUNDLE, env=ENV, check=True)\n'
         'plan = json.loads((BUNDLE/"plan-main.json").read_text())\n'
         'assert len(plan) == 1200 and len({s["run_id"] for s in plan}) == 1200\n'
         'assert {s["dropout"] for s in plan} == {0.3}\n'
         'resumes = discover_results(INPUTS, EXPECTED_BUNDLE_ID, RESUME_INPUT)\n'
         'cli("prepare", "--bundle", BUNDLE, "--output", OUTPUT, "--runtime-metadata", RUNTIME/"runtime_metadata.json", "--resume", *resumes)\n'
         'print("Frozen MAIN: 1,200 runs. Extra ablations disabled. Restored inputs:", resumes)\n')
    cell("code",'# 3. START / RESUME MAIN BENCHMARK — ONLY TRAINING CELL\n'
         'if START_MAIN:\n'
         '    cli("start", "--bundle", BUNDLE, "--output", OUTPUT, "--hours", SESSION_HOURS, "--start-main")\n'
         'else:\n'
         '    print("START_MAIN=False: training and model evaluation disabled.")\n')
    cell("code",'# 4. PROGRESS AND MEASURED REMAINING-RUNTIME SUMMARY (read-only)\n'
         'cli("progress", "--output", OUTPUT)\n')
    cell("code",'# 5. AGGREGATE AVAILABLE RESULTS AND EXPORT — NEVER TRAINS\n'
         'cli("aggregate", "--output", OUTPUT)\n'
         'RESULT_ZIP = WORK/"cached-abc-results-latest.zip"\n'
         'from IPython.display import display, FileLink\n'
         'display(FileLink(str(RESULT_ZIP)))\n'
         'print("Download this cumulative ZIP or retain it in saved notebook Output files before the session ends.")\n'
         'print("To continue: attach this ZIP plus the SAME v3 dataset in a new GPU/Internet-enabled session; run these cells again. No shard controls.")\n')
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),language_info=dict(name="python")),nbformat=4,nbformat_minor=5)


def build(destination,base=Path("outputs/kaggle-final-preparation/cached-abc-final-v2")):
    destination,base=Path(destination),Path(base)
    if destination.exists() or destination.with_suffix(".zip").exists():raise FileExistsError("Preserve prior releases; choose a fresh destination")
    old=d.read(base/"bundle_manifest.json")
    if old["identity"]!=OLD_ID:raise ValueError("Not the verified v2 preparation")
    proof={}
    for name,h in old["files"].items():
        if d.sha(base/name)!=h:raise ValueError(f"Original input changed: {name}")
        if name.startswith(("data/","partitions/")) or name in ("config.json","config-main.json","config-ablation.json","plan-main.json","plan-ablation.json","STATISTICAL_PROTOCOL.md"):
            proof[name]=h
        if name.startswith("src/") and name!="src/fcs/revision/final_design.py":
            if d.sha(Path(name))!=h:raise ValueError(f"Scientific/existing source changed: {name}")
            proof[name]=h
    if d.read(base/"plan-main.json")!=d.plan("main") or d.read(base/"plan-ablation.json")!=d.plan("ablation"):
        raise ValueError("Frozen seeds/run plan changed")
    obsolete={"README_KAGGLE.md","cached_abc_final.ipynb","bootstrap.py","requirements-kaggle.txt","PREPARATION_REPORT.md","RUNTIME_STORAGE_PLAN.md","SHA256SUMS","DEPENDENCIES_AND_LICENSE_NOTES.md","FROZEN_PROTOCOL.md"}
    destination.mkdir(parents=True)
    for name in old["files"]:
        if name in obsolete or name.startswith("src/"):continue
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/name,target)
    for p in Path("src/fcs").rglob("*.py"):
        target=destination/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for source,name in (("scripts/kaggle_runtime.py","kaggle_runtime.py"),("docs/KAGGLE_V3_QUICKSTART.md","QUICKSTART.md"),
                        ("docs/KAGGLE_V3_ENVIRONMENT.md","ENVIRONMENT_AND_WORKFLOW.md"),("docs/KAGGLE_V3_COMPATIBILITY.md","TEST_COMPATIBILITY_REPORT.md")):
        shutil.copyfile(source,destination/name)
    shutil.copyfile(base/"FROZEN_PROTOCOL.md",destination/"SCIENTIFIC_PROTOCOL.md")
    shutil.copyfile(base/"DEPENDENCIES_AND_LICENSE_NOTES.md",destination/"HISTORICAL_DATA_LICENSE_NOTES.md")
    (destination/"LICENSE_NOTICE.txt").write_text("No repository-wide license grant was supplied. Third-party redistribution clearance remains unverified. Keep inputs private pending permission checks. See HISTORICAL_DATA_LICENSE_NOTES.md for attribution; its old runtime instructions are superseded by ENVIRONMENT_AND_WORKFLOW.md.\n")
    d.write(destination/"SCIENCE_COMPATIBILITY.json",dict(original_bundle_identity=OLD_ID,
        unchanged_files=proof,seed_namespace=d.SEED_DOMAIN,model_operations=0,partitions_regenerated=False,
        execution_only_changes=["manifest version/verifier","isolated runtime bootstrap","automatic main session controller","input discovery and cumulative restore/export","notebook and reporting workflow"]))
    for name,h in proof.items():
        if d.sha(destination/name)!=h:raise ValueError(f"Release altered frozen scientific input: {name}")
    inv=d.hashes(destination)
    identity=d.digest(dict(files=inv,version=d.VERSION,main=1200,ablation=600))
    d.write(destination/"cached_abc_kaggle.ipynb",notebook(identity))
    inv=d.hashes(destination)
    (destination/"SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n,h in sorted(inv.items())))
    inv["SHA256SUMS"]=d.sha(destination/"SHA256SUMS")
    d.write(destination/"bundle_manifest.json",dict(version=d.VERSION,status="FROZEN",identity=identity,files=inv,
        science_identity=d.digest(proof),distribution="Private transfer only; third-party redistribution clearance unverified"))
    d.verify_bundle(destination)
    from .kaggle_io import verify_input
    verify_input(destination,identity)
    standalone=destination.parent/"cached_abc_kaggle.ipynb"
    if standalone.exists():raise FileExistsError("Standalone notebook already exists; choose a new release parent")
    shutil.copyfile(destination/"cached_abc_kaggle.ipynb",standalone)
    shutil.copyfile(destination/"QUICKSTART.md",destination.parent/"QUICKSTART.md")
    result=d.pack(destination,destination.with_suffix(".zip"),kind="kaggle-input",identity=identity)
    d.zip_inventory(result["path"])
    return {**result,"identity":identity,"notebook":str(standalone),"science_files_unchanged":len(proof),"main_runs":1200,"ablation_runs_disabled":600}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--destination",type=Path,required=True)
    print(json.dumps(build(p.parse_args().destination),indent=2))
