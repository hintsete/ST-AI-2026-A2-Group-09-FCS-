"""Export a copy/paste cell for the already-running CIFAR-10 2/3 notebook."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile


def cell(source):
    if "'''" in source: raise ValueError("Unexpected embedded string delimiter")
    digest = hashlib.sha256(source.encode()).hexdigest()
    return f'''# Continue CIFAR-10 MAIN 2/3 without retrying the ONE recorded divergent run.
# Paste into a NEW cell in your CURRENT notebook. Do not rerun old training cell.
HOURS = 3.0  # operational budget; stay within your remaining Kaggle session time
RESTORE_FROM_SAVED_OUTPUT = False  # True only in a NEW session after setup + attaching saved output

from pathlib import Path
import os, json, hashlib, subprocess
from IPython.display import FileLink, display

PATCH_SOURCE = r''' + "'''" + source + "'''" + f'''
assert hashlib.sha256(PATCH_SOURCE.encode()).hexdigest() == {digest!r}
work = Path("/kaggle/working")
bundle = work/"cached-abc-offline-v4"
root = work/"automatic-cifar10-main-2-3"
python = work/"cached-abc-offline-runtime/runtime/bin/python"
auto = work/"kaggle_dataset_session.py"
helper = work/"kaggle_manual_shard.py"
runtime_metadata = work/"cached-abc-offline-runtime/runtime_metadata.json"
for path in (python, auto, helper, runtime_metadata):
    if not path.exists():
        raise RuntimeError("Runtime missing: run the original SETUP cell only, keep STUDY_SHARD='2/3', then return here")
if not RESTORE_FROM_SAVED_OUTPUT and not (root/"AUTO_SESSION_MANIFEST.json").exists():
    raise RuntimeError("Existing results not found. Attach saved 2of3 output and set RESTORE_FROM_SAVED_OUTPUT=True")
patch = work/"continue_known_failure.py"
if patch.exists() and patch.read_text() != PATCH_SOURCE:
    raise RuntimeError("A different continuation script exists; do not overwrite it")
patch.write_text(PATCH_SOURCE)
env = {{k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV")}}
env.update(PYTHONPATH=str(bundle/"src"),PYTHONNOUSERSITE="1",PIP_NO_INDEX="1",
           MPLBACKEND="Agg",MPLCONFIGDIR=str(work/"mpl-cache"),CUBLAS_WORKSPACE_CONFIG=":4096:8")
env["LD_LIBRARY_PATH"] = json.loads(runtime_metadata.read_text())["library_search_path"]
command = [str(python),str(patch),"--bundle",str(bundle),"--root",str(root),
           "--auto",str(auto),"--helper",str(helper),"--hours",str(HOURS),"--start"]
if RESTORE_FROM_SAVED_OUTPUT: command += ["--restore","--inputs","/kaggle/input"]
try:
    subprocess.run(command,cwd=bundle,env=env,check=True)
finally:
    archive=work/"main-output-cifar10-2of3.zip"
    if archive.exists():
        os.chdir(work)
        display(FileLink(archive.name))
print("Do not retry the retained divergence. If all other jobs finished: 199 completed, 1 failed, 0 pending.")
print("planned_jobs_exhausted=True means no other planned jobs remain; complete stays False truthfully.")
'''


GUIDE = """# Continue the 138 pending CIFAR-10 MAIN 2/3 jobs

Use ONLY for the diagnosed cifar10-a0.5-d0.3-b10-abc_cached failure (client_047 nonfinite local loss). This is not a general retry/skip-all-failures mechanism.

CURRENT LIVE SESSION:
1. Preserve/download your current main-output-cifar10-2of3.zip as a backup.
2. Open CONTINUE_CELL.txt locally, copy ALL its contents into ONE NEW cell in the CURRENT CIFAR notebook. Leave STUDY_SHARD=2/3 and do NOT rerun the old training cell.
3. Run the new cell. HOURS=3.0 is a fresh operational time budget, not a Kaggle entitlement; choose no more than your remaining session allowance. It checks source identities, completed artifacts and the failed attempt before dispatching anything.
4. It skips 61 verified completed runs, retains the known failed run as failed, and dispatches the other 138 planned identities. New failures still stop. No model/optimizer/learning-rate/seed changes, no alternative seed replacement, no selecting lucky reruns.
5. It exports automatically and displays a RELATIVE download link. If every remaining job succeeds: completed=199, failed=1, pending=0, complete=false, planned_jobs_exhausted=true. That is intentional: 200 successful runs were NOT obtained.
6. Save the updated ZIP. Do not rerun the old final export cell: this new cell already exports the amendment/source alongside the original artifacts.

IF ANOTHER SESSION IS NEEDED:
Attach the latest saved AMENDED 2of3 output and the same v4 input; run the original SETUP cell only. Do not run the original prepare/training cells for this amended piece. Paste/use this same continuation cell with RESTORE_FROM_SAVED_OUTPUT=True. The amended prepare accepts its extra audit sidecars and restores their hashes. Keep matching hardware/software; incompatible inputs are rejected. No download/reupload is needed if you can attach the previous saved Kaggle output directly. No script can recover unsaved files from a deleted cloud session.

AUDIT:
This is an explicitly authorized post-failure dispatch-policy amendment. It does not repair the numerical divergence, and does not convert failure to success. It affects only one named run in one named piece. The failed directory and its complete file hashes are anchored and must remain unchanged. The original controllers and scientific bundle are hash-checked and NOT edited. An IN-MEMORY operational overlay skips that one failure and lets the enclosing loop continue; actual overlay source/hash and reason are saved in CONTINUATION_AMENDMENT.json and CONTINUE_REMAINING.py at root and in newly exported shard records. Base source identities are labelled base identities, not falsely claimed as the only executed orchestration.

Failure handling/statistical implications: the missing full-method observation remains missing. Do not impute zero accuracy, call it test success, replace its seed, silently lower its learning rate, or shrink correction families. Existing frozen analysis may leave comparisons lacking all 30 valid pairs descriptive/non-computable; no statistical method is changed here. A complete dispatch is not a complete finite 200-run study.

Only synthetic control-flow, hashing, preservation, export/restore and packaging checks were run locally; no training/model evaluation/calibration. New actual Kaggle continuation execution remains unverified. Any future numerical/software failure stops and requires its own diagnosis, not automatic suppression.
"""


def main():
    out = Path("outputs/cifar10-2of3-continuation")
    out.mkdir(parents=True, exist_ok=True)
    code = Path("scripts/continue_known_failure.py").read_text()
    text = cell(code)
    ast.parse(text)
    (out/"CONTINUE_CELL.txt").write_text(text)
    (out/"continue_known_failure.py").write_text(code)
    (out/"QUICKSTART.md").write_text(GUIDE)
    nb = dict(nbformat=4,nbformat_minor=5,metadata={},cells=[
        dict(cell_type="markdown",id="info",metadata={},source=["# Copy the next cell into the EXISTING CIFAR-10 MAIN 2/3 notebook\nDo not replace your notebook or run a new matrix. See QUICKSTART.md.\n"]),
        dict(cell_type="code",id="continue",metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True))])
    (out/"copy_continuation_cell.ipynb").write_text(json.dumps(nb,indent=1))
    target = out/"cifar10-2of3-continuation.zip"
    if target.exists(): raise FileExistsError(target)
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("CONTINUE_CELL.txt","continue_known_failure.py","QUICKSTART.md","copy_continuation_cell.ipynb"):
            z.write(out/name,name)
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),training_launched=False)))


if __name__ == "__main__": main()
