"""Isolated supported runtime for a Python-3.13 notebook; never executes models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

PYTHON = "3.12.12"
UV = "0.9.18"
PINS = {"torch":"2.6.0+cu124", "numpy":"1.26.4", "PyYAML":"6.0.2", "matplotlib":"3.9.4"}


def inspect_code():
    return "\n".join((
        "import sys,json,platform,importlib.metadata as m",
        "import torch,numpy,yaml,matplotlib",
        "print(json.dumps(dict(python=platform.python_version(),executable=sys.executable,",
        " packages={p:m.version(p) for p in ('torch','numpy','PyYAML','matplotlib')},",
        " cuda=torch.version.cuda,cuda_available=torch.cuda.is_available())))"))


def compatible(report, require_cuda=True):
    return (report["python"] == PYTHON and report["packages"] == PINS
            and (not require_cuda or report["cuda_available"] and report["cuda"] == "12.4"))


def setup(root, *, call=subprocess.run, kernel=sys.executable):
    """Provision only inside root. Internet is required. No system installs."""
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    target=root/"runtime";python=target/"bin/python"
    env={**os.environ,"UV_PYTHON_INSTALL_DIR":str(root/"managed-python"),"UV_PYTHON_BIN_DIR":str(root/"managed-bin"),
         "UV_CACHE_DIR":str(root/"uv-cache"),"UV_NO_CACHE":"1","UV_PYTHON_PREFERENCE":"only-managed",
         "PIP_DISABLE_PIP_VERSION_CHECK":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8"}
    def run(args, **kw):return call(list(map(str,args)),check=True,env=env,**kw)
    # Reuse exactly this pinned runtime, never alter the notebook's system Python.
    if python.exists():
        report=json.loads(run([python,"-c",inspect_code()],capture_output=True,text=True).stdout)
        if not compatible(report):raise RuntimeError("Existing private runtime differs or CUDA is unavailable; choose a fresh session, not an in-place numerical change")
    else:
        tools=root/"bootstrap-tools";uv=tools/"bin/uv"
        if not uv.exists():
            run([kernel,"-m","pip","install","--no-cache-dir","--target",tools,"--only-binary=:all:",f"uv=={UV}"])
        run([uv,"python","install",PYTHON])
        run([uv,"venv","--python",PYTHON,"--python-preference","only-managed",target])
        # Fresh venv only: official CUDA wheel, not replacement of Kaggle torch,
        # system toolkit, driver or kernel. No torchvision/torchaudio needed.
        run([uv,"pip","install","--python",python,"--index-url","https://download.pytorch.org/whl/cu124","torch==2.6.0+cu124"])
        run([uv,"pip","install","--python",python,"numpy==1.26.4","PyYAML==6.0.2","matplotlib==3.9.4"])
        report=json.loads(run([python,"-c",inspect_code()],capture_output=True,text=True).stdout)
        if not compatible(report):raise RuntimeError("Pinned runtime import/CUDA availability check failed; no experiment was started")
    freeze=run([root/"bootstrap-tools/bin/uv","pip","freeze","--python",python],capture_output=True,text=True).stdout
    metadata={"kernel_python":platform.python_version(),"kernel_executable":kernel,
              "experiment_runtime":report,"installed_packages":freeze,"internet_required":True,
              "model_operations":0,"gpu_training_verified":False}
    (root/"runtime_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2),flush=True)
    return python


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    setup(p.parse_args().root)
