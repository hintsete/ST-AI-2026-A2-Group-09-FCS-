"""Dependency checks only. No CUDA/PyTorch installation, training or evaluation."""
import argparse
import importlib.metadata as metadata
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install",action="store_true",help="internet-enabled installation of missing/incompatible SMALL dependencies only")
    a=parser.parse_args()
    if not (3,10)<=sys.version_info[:2]<=(3,12):
        raise SystemExit("Python 3.10–3.12 required by this compatibility policy")
    try:torch=metadata.version("torch")
    except metadata.PackageNotFoundError:raise SystemExit("Use a Kaggle image with preinstalled PyTorch 2.x; bootstrap will not download CUDA/PyTorch")
    if not torch.startswith("2."):raise SystemExit("Unsupported torch major version; do not silently replace the environment")
    install=[]
    for package,requirement,predicate in (
        ("numpy","numpy==1.26.4",lambda v:v.startswith("1.26.")),
        ("PyYAML","PyYAML==6.0.2",lambda v:v.startswith("6.")),
        ("matplotlib","matplotlib>=3.6,<4",lambda v:v.startswith("3.") and int(v.split('.')[1])>=6)):
        try:version=metadata.version(package)
        except metadata.PackageNotFoundError:version="missing"
        print(package,version)
        if not predicate(version):install.append(requirement)
    if install and not a.install:raise SystemExit("Missing/incompatible: "+str(install)+". Enable internet, run bootstrap.py --install, then restart kernel. No bundled wheels/offline installation claimed.")
    if install:
        subprocess.run([sys.executable,"-m","pip","install",*install],check=True)
        print("RESTART KERNEL, then rerun bootstrap without --install before continuing.")
    else:print("Dependency metadata checks passed; next run the import preflight. CUDA/PyTorch left unchanged.")


if __name__=="__main__":main()
