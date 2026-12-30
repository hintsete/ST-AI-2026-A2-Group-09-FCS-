"""Install the hash-locked CPython-3.12 wheel set without network or model work."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def verify_wheels(bundle):
    bundle=Path(bundle);m=json.loads((bundle/"OFFLINE_DEPENDENCIES.json").read_text())
    wheel_dir=bundle/"wheels"
    actual={p.name for p in wheel_dir.iterdir() if p.is_file()}
    if actual!={p["filename"] for p in m["packages"]}:raise RuntimeError("Missing/unlisted wheels: reattach the complete offline ZIP; no download will be attempted")
    for p in m["packages"]:
        name=p["filename"]
        if Path(name).name!=name or not name.endswith(".whl"):raise ValueError("Unsafe wheel name")
        if sha(wheel_dir/name)!=p["sha256"]:raise RuntimeError(f"Wheel checksum mismatch: {name}")
    if sha(bundle/"requirements-offline.lock")!=m["lock_sha256"]:raise RuntimeError("Offline lock was modified")
    return m


def import_code(bundle):
    # Imports, compiled CUDA capabilities and device metadata only. No tensors,
    # forward/backward passes, probes, training, evaluation or calibration.
    return "\n".join((
        "import sys,json,platform,importlib.metadata as meta",
        f"sys.path.insert(0,{str(Path(bundle)/'src')!r})",
        "import torch,numpy,scipy,yaml,pandas,matplotlib",
        "def forbidden(*a,**kw): raise AssertionError('No model operations permitted in import preflight')",
        "torch.nn.Module.__init__=forbidden; torch.nn.Module.__call__=forbidden",
        "from fcs.revision import final_execution,final_methods,final_analysis,kaggle_session",
        "print(json.dumps(dict(python=platform.python_version(),executable=sys.executable,",
        " packages={p:meta.version(p) for p in ('torch','numpy','scipy','PyYAML','pandas','matplotlib')},",
        " cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),",
        " compiled_arches=torch._C._cuda_getArchFlags(),",
        " gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,model_operations=0)))"))


def setup(bundle,root, *, base_python="/usr/bin/python3.12",call=subprocess.run,require_cuda=True):
    bundle,root=Path(bundle).resolve(),Path(root).resolve()
    manifest=verify_wheels(bundle);root.mkdir(parents=True,exist_ok=True)
    venv=root/"runtime";python=venv/"bin/python"
    # Deliberately do not inherit kernel PYTHONPATH, user packages or pip indexes.
    env={k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV")}
    env.update(PIP_NO_INDEX="1",PIP_DISABLE_PIP_VERSION_CHECK="1",PIP_CONFIG_FILE=os.devnull,PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",MPLCONFIGDIR=str(root/"mpl-cache"))
    def run(args,**kw):return call(list(map(str,args)),check=True,env=env,**kw)
    version=json.loads(run([base_python,"-c","import sys,json; print(json.dumps(list(sys.version_info[:3])))"],capture_output=True,text=True).stdout)
    if version[:2]!=[3,12]:raise RuntimeError(f"Required existing Python 3.12, got {version}; no interpreter download allowed")
    marker=root/"installed-offline.json"
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved["dependency_identity"]!=manifest["identity"]:raise RuntimeError("Existing environment belongs to another wheel set; use a fresh runtime folder")
    if not python.exists():
        # --without-pip avoids ensurepip/OS package prerequisites and all downloads.
        run([base_python,"-m","venv","--without-pip",venv])
    pip_wheel=next((p for p in manifest["packages"] if p["canonical_name"]=="pip"),None)
    if not pip_wheel:raise RuntimeError("Offline pip wheel missing")
    bootstrap="import sys;sys.path.insert(0,sys.argv.pop(1));from pip._internal.cli.main import main;sys.exit(main())"
    # All direct AND transitive packages appear in the fully hashed lock. pip's
    # resolver is disabled here only because closure was verified during packing.
    run([python,"-c",bootstrap,bundle/"wheels"/pip_wheel["filename"],"install",
         "--no-index","--find-links",bundle/"wheels","--only-binary=:all:","--require-hashes",
         "--no-deps","--no-cache-dir","-r",bundle/"requirements-offline.lock"])
    run([python,"-m","pip","check"])
    installed=json.loads(run([python,"-m","pip","list","--format=json"],capture_output=True,text=True).stdout)
    normalise=lambda n:n.lower().replace("_","-").replace(".","-")
    actual={normalise(p["name"]):p["version"] for p in installed}
    expected={p["canonical_name"]:p["version"] for p in manifest["packages"]}
    if actual!=expected:raise RuntimeError(f"Private environment differs from full offline lock: {actual}")
    site=venv/"lib/python3.12/site-packages"
    private_libs=[str(p) for p in sorted((site/"nvidia").glob("*/lib"))]+[str(site/"torch/lib")]
    library_path=os.pathsep.join(private_libs+([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    env["LD_LIBRARY_PATH"]=library_path
    report=json.loads(run([python,"-c",import_code(bundle)],capture_output=True,text=True).stdout)
    if report["packages"]["torch"]!="2.6.0+cu124" or report["cuda"]!="12.4" or "sm_75" not in (report["compiled_arches"] or ""):
        raise RuntimeError("Wrong Torch build: requires CUDA 12.4 and compiled Tesla-T4/sm_75 support")
    if require_cuda and (not report["cuda_available"] or "T4" not in (report["gpu"] or "")):
        raise RuntimeError("Expected an available Tesla T4; select the verified accelerator. No CPU fallback or model execution.")
    metadata={"kernel_python":platform.python_version(),"kernel_executable":sys.executable,
              "existing_python":str(base_python),"existing_python_version":version,
              "dependency_identity":manifest["identity"],"experiment_runtime":report,
              "installed_packages":installed,"library_search_path":library_path,"internet_required":False,"gpu_training_verified":False}
    (root/"runtime_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    marker.write_text(json.dumps(dict(dependency_identity=manifest["identity"]),indent=2)+"\n")
    print(json.dumps(metadata,indent=2),flush=True)
    return python


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True);p.add_argument("--root",type=Path,required=True)
    args=p.parse_args();setup(args.bundle,args.root)
