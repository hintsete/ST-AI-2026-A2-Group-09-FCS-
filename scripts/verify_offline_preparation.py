"""Real offline installation/import verification; never constructs/evaluates models."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True);p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--python312",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();bundle=a.bundle.resolve();root=a.runtime.resolve()
    spec=importlib.util.spec_from_file_location("offline_runtime",bundle/"kaggle_offline_runtime.py")
    runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    python=runtime.setup(bundle,root,base_python=str(a.python312.resolve()),require_cuda=False)
    metadata=json.loads((root/"runtime_metadata.json").read_text())
    code="\n".join((
        "from pathlib import Path",
        "import json,torch,numpy as np,pandas as pd",
        "from scipy import linalg,optimize,sparse",
        "import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt",
        "def forbidden(*a,**kw):raise AssertionError('No model operations authorized')",
        "torch.nn.Module.__init__=forbidden;torch.nn.Module.__call__=forbidden",
        "import fcs",
        "from fcs.revision import tasks,final_design as d,final_analysis as stats",
        "from fcs.revision.final_benchmark import partitions_validate",
        "for name in ('__init__','train','head_gradients','evaluate','losses'):setattr(tasks.Learner,name,forbidden)",
        f"root=Path({str(bundle)!r})",
        "assert Path(fcs.__file__).resolve()==root/'src/fcs/__init__.py'",
        "proof=d.read(root/'OFFLINE_SCIENCE_COMPATIBILITY.json')",
        "for name,h in proof['unchanged_files'].items():assert d.sha(root/name)==h",
        "assert len(d.plan('main'))==1200 and len(d.plan('ablation'))==600",
        "assert d.read(root/'plan-main.json')==d.plan('main')",
        "assert d.read(root/'plan-ablation.json')==d.plan('ablation')",
        "assert linalg.norm(np.array([3.,4.]))==5. and pd.Series([1.,2.]).sum()==3.",
        "r=stats.paired([0.]*30,[1.]*30,direction=1,key='synthetic-offline-import-check')",
        "assert r['wins']==30 and r['n']==30",
        "fig,ax=plt.subplots();ax.plot([0,1],[0,1])",
        f"fig.savefig({str(root/'synthetic-import-check.svg')!r});plt.close(fig)",
        "print(json.dumps(dict(partitions=partitions_validate(root),scientific_files_unchanged=len(proof['unchanged_files']),synthetic_numpy_scipy_pandas_plot_and_statistics=True,model_operations=0)))"))
    env={**os.environ,"PYTHONPATH":str(bundle/"src"),"PYTHONDONTWRITEBYTECODE":"1",
         "CUBLAS_WORKSPACE_CONFIG":":4096:8","MPLCONFIGDIR":str(root/"mpl-cache"),
         "LD_LIBRARY_PATH":metadata["library_search_path"],"PIP_NO_INDEX":"1"}
    checked=subprocess.run([str(python),"-c",code],cwd=bundle,env=env,check=True,text=True,capture_output=True)
    imports=json.loads(checked.stdout)
    report=dict(offline_install_and_imports_passed=True,python=metadata["experiment_runtime"]["python"],
        dependency_identity=metadata["dependency_identity"],experiment_runtime=metadata["experiment_runtime"],
        installed_packages=metadata["installed_packages"],preparation_interpreter=str(python),
        validation=imports,model_operations=0,gpu_training_verified=False,
        note="Real CPython3.12.3 offline installation/pip-check/imports and synthetic arithmetic/plot/statistics only; CUDA availability is the preparation machine's observation, not a Kaggle GPU training result")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
