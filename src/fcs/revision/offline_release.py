"""Produce a single offline wheel + frozen benchmark ZIP, only after validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import zipfile

from . import final_design as d
from .offline_wheels import write_manifest

PREVIOUS="f244d06b7ee6ca0f65cc059b9f4dfce0f09d964b99413a07fd10fbbf51fe9ef7"


def payload_hashes(root):
    root=Path(root)
    excluded=tuple(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ("__pycache__" in p.parts or p.suffix==".pyc"))
    return d.hashes(root,exclude=excluded)


def make_notebook(identity):
    io=Path("src/fcs/revision/kaggle_io.py").read_text().replace("from __future__ import annotations\n","")
    cells=[]
    def add(kind,text):
        c=dict(cell_type=kind,id=f"offline-{len(cells):02d}",metadata={},source=text.splitlines(keepends=True))
        if kind=="code":c.update(execution_count=None,outputs=[])
        cells.append(c)
    add("markdown","# Cached-ABC benchmark — complete OFFLINE repair v4\n\n"
        "**Select Tesla T4. Internet may remain OFF.** Attach only the matched offline ZIP (or its extracted contents); it includes every wheel, source and unchanged data. Uses existing /usr/bin/python3.12. No downloads or changes to system Python/kernel torch. START_MAIN=False by default. Actual Kaggle GPU training remains unverified.\n")
    add("code",'# 1. CONFIGURATION / OFFLINE ENVIRONMENT SETUP — no model operations\n'
        'START_MAIN = False\nSESSION_HOURS = 3.0\nRESUME_INPUT = None\n'
        f'EXPECTED_BUNDLE_ID = "{identity}"\n'
        'import os,sys,json,subprocess\nfrom pathlib import Path\n'
        'INPUTS=Path("/kaggle/input");WORK=Path("/kaggle/working")\n'
        'BUNDLE=WORK/"cached-abc-offline-v4";RUNTIME=WORK/"cached-abc-offline-runtime"\n'
        'OUTPUT=WORK/"cached-abc-results"\n'
        'os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"\n'+io+'\n'
        'discover_bundle(INPUTS,BUNDLE,EXPECTED_BUNDLE_ID)\n'
        'subprocess.run([sys.executable,str(BUNDLE/"kaggle_offline_runtime.py"),"--bundle",str(BUNDLE),"--root",str(RUNTIME)],check=True)\n'
        'PYTHON=RUNTIME/"runtime/bin/python"\n'
        'ENV={**os.environ,"PYTHONPATH":str(BUNDLE/"src"),"MPLCONFIGDIR":str(WORK/"mpl-cache"),"PIP_NO_INDEX":"1","PYTHONNOUSERSITE":"1"}\n'
        'ENV["LD_LIBRARY_PATH"]=json.loads((RUNTIME/"runtime_metadata.json").read_text())["library_search_path"]\n'
        'def cli(*args):\n'
        '    return subprocess.run([str(PYTHON),"-m","fcs.revision.kaggle_session",*map(str,args)],cwd=BUNDLE,env=ENV,check=True)\n'
        'print("ALL benchmark/validation/analysis subprocesses use:",PYTHON)\n')
    add("code",'# 2. VERIFY DATA / PLAN; RESTORE; WRITE INITIAL EXPORT — no models\n'
        'verify_input(BUNDLE,EXPECTED_BUNDLE_ID)\n'
        'subprocess.run([str(PYTHON),"-m","fcs.revision.final_benchmark","validate-inputs","--bundle",str(BUNDLE)],cwd=BUNDLE,env=ENV,check=True)\n'
        'plan=json.loads((BUNDLE/"plan-main.json").read_text())\n'
        'assert len(plan)==1200 and len({s["run_id"] for s in plan})==1200\n'
        'resumes=discover_results(INPUTS,EXPECTED_BUNDLE_ID,RESUME_INPUT)\n'
        'cli("prepare","--bundle",BUNDLE,"--output",OUTPUT,"--runtime-metadata",RUNTIME/"runtime_metadata.json","--resume",*resumes)\n'
        'print("1,200 frozen MAIN runs; 600 extra ablations disabled. Restored:",resumes)\n')
    add("code",'# 3. START / RESUME MAIN — ONLY TRAINING CELL\n'
        'if START_MAIN:\n'
        '    cli("start","--bundle",BUNDLE,"--output",OUTPUT,"--hours",SESSION_HOURS,"--start-main")\n'
        'else:\n'
        '    print("START_MAIN=False; no training or evaluation launched.")\n')
    add("code",'# 4. READ-ONLY PROGRESS / MEASURED ETA\ncli("progress","--output",OUTPUT)\n')
    add("code",'# 5. AGGREGATE AVAILABLE OBSERVATIONS / EXPORT — NEVER TRAINS\n'
        'cli("aggregate","--output",OUTPUT)\n'
        'from IPython.display import display,FileLink\n'
        'display(FileLink(str(WORK/"cached-abc-results-latest.zip")))\n'
        'print("Download/save this cumulative ZIP before session end. Attach it plus the same v4 offline dataset next session; resume is automatic.")\n')
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),language_info=dict(name="python")),nbformat=4,nbformat_minor=5)


def stage(destination,wheels,base=Path("outputs/kaggle-execution-release/v3/cached-abc-kaggle-v3")):
    destination,base=Path(destination),Path(base)
    if destination.exists():raise FileExistsError("Refusing to overwrite an offline preparation")
    m=d.read(base/"bundle_manifest.json")
    if m["identity"]!=PREVIOUS:raise ValueError("Not the verified v3 package")
    proof={}
    for n,h in m["files"].items():
        if d.sha(base/n)!=h:raise ValueError(f"Original v3 input changed: {n}")
        if n.startswith("src/") and n not in ("src/fcs/revision/final_design.py","src/fcs/revision/kaggle_io.py"):
            if d.sha(n)!=h:raise ValueError(f"Frozen source changed: {n}")
            proof[n]=h
        elif n.startswith(("data/","partitions/")) or n in ("config.json","config-main.json","config-ablation.json","plan-main.json","plan-ablation.json","STATISTICAL_PROTOCOL.md"):
            proof[n]=h
    if d.read(base/"plan-main.json")!=d.plan("main") or d.read(base/"plan-ablation.json")!=d.plan("ablation"):raise ValueError("Scientific run plan/seeds changed")
    destination.mkdir(parents=True)
    skip={"cached_abc_kaggle.ipynb","SHA256SUMS","QUICKSTART.md","TEST_COMPATIBILITY_REPORT.md","ENVIRONMENT_AND_WORKFLOW.md","kaggle_runtime.py"}
    for n in m["files"]:
        if n in skip or n.startswith("src/"):continue
        p=destination/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/n,p)
    for source in Path("src/fcs").rglob("*.py"):
        target=destination/source;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    for source,name in (("scripts/kaggle_offline_runtime.py","kaggle_offline_runtime.py"),
                        ("docs/QUICKSTART_OFFLINE.md","QUICKSTART_OFFLINE.md"),
                        ("docs/OFFLINE_ENVIRONMENT_REPAIR.md","OFFLINE_ENVIRONMENT_REPAIR.md")):
        shutil.copyfile(source,destination/name)
    (destination/"wheels").mkdir()
    for p in Path(wheels).glob("*.whl"):shutil.copyfile(p,destination/"wheels"/p.name)
    manifest=write_manifest(destination/"wheels",destination)
    for n,h in proof.items():
        if d.sha(destination/n)!=h:raise ValueError("Science changed during offline staging")
    d.write(destination/"OFFLINE_SCIENCE_COMPATIBILITY.json",dict(previous_bundle=PREVIOUS,unchanged_files=proof,
        seed_namespace=d.SEED_DOMAIN,partitions_regenerated=False,model_operations=0,
        changes="packaging-only manifest verifier/version; offline environment setup; notebook operational instructions"))
    d.write(destination/"PREPARATION_STATUS.json",dict(status="NOT_READY",reason="awaiting clean CPython3.12 offline install/import/pip-check and synthetic/package validation",dependency_identity=manifest["identity"]))
    return manifest


def finish(destination,verification,tests):
    destination=Path(destination);verification=d.read(verification)
    if not verification.get("offline_install_and_imports_passed") or verification.get("model_operations")!=0 or verification.get("python")!="3.12.3":
        raise ValueError("Refusing to publish an unverified/incomplete offline wheel package")
    deps=d.read(destination/"OFFLINE_DEPENDENCIES.json")
    if deps["identity"]!=verification["dependency_identity"]:raise ValueError("Import test used different wheel set")
    d.write(destination/"OFFLINE_VERIFICATION.json",verification)
    d.write(destination/"SYNTHETIC_TEST_REPORT.json",tests)
    d.write(destination/"PREPARATION_STATUS.json",dict(status="READY_FOR_KAGGLE_PREFLIGHT",model_operations=0,
        gpu_training_verified=False,dependency_identity=deps["identity"]))
    inv=payload_hashes(destination);identity=d.digest(dict(files=inv,version=d.VERSION,main=1200,ablation=600))
    d.write(destination/"cached_abc_kaggle.ipynb",make_notebook(identity))
    inv=payload_hashes(destination)
    (destination/"SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n,h in sorted(inv.items())))
    inv["SHA256SUMS"]=d.sha(destination/"SHA256SUMS")
    d.write(destination/"bundle_manifest.json",dict(version=d.VERSION,status="FROZEN",identity=identity,files=inv,
        dependency_identity=deps["identity"],previous_source_bundle=PREVIOUS,
        gpu_training_verified=False,scientific_settings_unchanged=True))
    d.verify_bundle(destination)
    from .kaggle_io import verify_input
    verify_input(destination,identity)
    standalone=destination.parent/"cached_abc_kaggle_offline.ipynb"
    if standalone.exists():raise FileExistsError("Refusing to overwrite prior standalone notebook")
    shutil.copyfile(destination/"cached_abc_kaggle.ipynb",standalone)
    shutil.copyfile(destination/"QUICKSTART_OFFLINE.md",destination.parent/"QUICKSTART_OFFLINE.md")
    # Wheels are already compressed; store them, compress small code/data normally.
    target=destination.with_suffix(".zip");temporary=target.with_suffix(".writing.zip")
    files=payload_hashes(destination)
    with zipfile.ZipFile(temporary,"w",allowZip64=True) as z:
        for name in files:
            z.write(destination/name,name,compress_type=zipfile.ZIP_STORED if name.startswith("wheels/") else zipfile.ZIP_DEFLATED,compresslevel=3)
        z.writestr("EXPORT_MANIFEST.json",json.dumps(dict(kind="kaggle-input",identity=identity,files=files),sort_keys=True,indent=2))
    temporary.replace(target);d.zip_inventory(target)
    return dict(zip=str(target),sha256=d.sha(target),bytes=target.stat().st_size,identity=identity,
                notebook=str(standalone),wheels=len(deps["packages"]),model_operations=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--destination",type=Path,required=True);p.add_argument("--wheels",type=Path,required=True)
    a=p.parse_args();print(json.dumps(stage(a.destination,a.wheels),indent=2))
