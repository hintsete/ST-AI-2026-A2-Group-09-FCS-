"""Create two outer operational packages around the byte-identical v4 ZIP."""
import hashlib
import json
from pathlib import Path
import zipfile

BASE = Path("outputs/offline-environment-repair/final")
OUT = Path("outputs/kaggle-manual-shards")
IDENTITY = "0a0e52dd3b329c92f88c1e451ba05ec2d7f4db4822cc81a3a496f6fc2e142c29"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def notebook(task, controller_hash):
    original = json.loads((BASE / "cached_abc_kaggle_offline.ipynb").read_text())
    setup = "".join(original["cells"][1]["source"])
    setup = setup[:setup.index('def cli(*args):')]
    setup = setup.replace('START_MAIN = False\nSESSION_HOURS = 3.0\nRESUME_INPUT = None',
        f'TASK = "{task}"\nSHARD = 1  # 1..60; choose next number ONLY after saving completed shard\nPHASE = "main"  # optional "ablation": separate 600 runs; never automatic\nRUN_SHARD = False\nSESSION_HOURS = 3.0\nRESUME_ZIP = None  # only needed to finish an interrupted SAME shard')
    setup = setup.replace('os.environ["CUBLAS_WORKSPACE_CONFIG"]',
        'os.environ["MPLBACKEND"] = "Agg"\nos.environ["CUBLAS_WORKSPACE_CONFIG"]', 1)
    before = f'''
# Both Kaggle-extracted packages and untouched outer ZIP inputs are supported.
import hashlib,zipfile,shutil
CONTROLLER_SHA = {controller_hash!r}
sources = list(INPUTS.rglob("kaggle_manual_shard.py"))
if not sources:
    candidates = []
    for zpath in INPUTS.rglob("*.zip"):
        with zipfile.ZipFile(zpath) as z:
            if "MANUAL_PACKAGE.json" in z.namelist(): candidates.append(zpath)
    if len(candidates) != 1:
        raise RuntimeError("Attach ONE dataset-specific manual package, extracted or as ZIP")
    package = WORK/"manual-package"
    package.mkdir(exist_ok=True)
    with zipfile.ZipFile(candidates[0]) as z:
        for name in ("kaggle_manual_shard.py","cached-abc-offline-v4.zip"):
            target = package/name
            if not target.exists():
                with z.open(name) as src,target.open("wb") as dst: shutil.copyfileobj(src,dst)
    sources = [package/"kaggle_manual_shard.py"]
    INPUTS = package
if len(sources) != 1:
    raise RuntimeError("Multiple manual packages attached; use only this dataset package")
controller = sources[0]
if hashlib.sha256(controller.read_bytes()).hexdigest() != CONTROLLER_SHA:
    raise RuntimeError("Manual controller checksum mismatch")
CONTROLLER = WORK/"kaggle_manual_shard.py"
shutil.copyfile(controller,CONTROLLER)
assert 1 <= SHARD <= 60 and PHASE in ("main","ablation")
OUTPUT = WORK/f"{{TASK}}-{{PHASE}}-shard-{{SHARD:02d}}"
'''
    setup = setup.replace('discover_bundle(INPUTS,BUNDLE,EXPECTED_BUNDLE_ID)', before + '\ndiscover_bundle(INPUTS,BUNDLE,EXPECTED_BUNDLE_ID)')
    cells = []
    def add(kind, source):
        cell = dict(cell_type=kind, id=f"manual-{len(cells)}", metadata={}, source=source.splitlines(keepends=True))
        if kind == "code": cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add("markdown", f"# {task.upper()} — manual, independent shards\n\n60 main shards × 10 methods = 600 runs. Each shard is one alpha/paired block.\nSelect T4; Internet OFF. Use Save Version → Save & Run All for unattended execution.\nOutputs are independent of earlier shards; SAVE/DOWNLOAD each shard before ending its session.\nThe original v4 inputs/scientific source remain byte-identical. No training unless RUN_SHARD=True.\n")
    add("code", setup)
    add("code", '''# Verify selected frozen plan and optional SAME-shard resume; no model operations.
def run(*args):
    return subprocess.run([str(PYTHON),*map(str,args)],cwd=BUNDLE,env=ENV,check=True)
if RESUME_ZIP is not None and not OUTPUT.exists():
    run("-m","fcs.revision.final_benchmark","restore","--zip",RESUME_ZIP,"--output",OUTPUT)
run("-c",f"import runpy; m=runpy.run_path({str(CONTROLLER)!r}); i,s=m['assignment']({TASK!r},{SHARD},{PHASE!r}); print('Frozen global shard:',i,'Runs:',len(s)); print(*[x['run_id'] for x in s],sep='\\n')")
''')
    add("code", '''# Execute ONLY the chosen shard. All subprocesses use the private Python 3.12.
if RUN_SHARD:
    run(CONTROLLER,"--bundle",BUNDLE,"--output",OUTPUT,"--task",TASK,
        "--shard",SHARD,"--phase",PHASE,"--hours",SESSION_HOURS,"--start")
else:
    print("RUN_SHARD=False: no training launched")
''')
    add("code", '''# Status and download ONLY; no training or statistical recomputation.
from IPython.display import FileLink,display
archive=OUTPUT.parent/(OUTPUT.name+"-latest.zip")
if OUTPUT.exists(): run("-m","fcs.revision.final_benchmark","status","--output",OUTPUT)
if archive.exists(): display(FileLink(str(archive)))
print("SAVE this notebook's output or download the ZIP before ending session.")
print("If complete, next session needs only the SAME dataset input and SHARD+1, not previous results.")
''')
    original["cells"] = cells
    return original


GUIDE = """# Independent dataset shards

Use one notebook/session for FEMNIST and a separate one for CIFAR-10, only if Kaggle permits concurrent GPUs within your quota. Do not run both on one GPU. Speedup is possible, not guaranteed; GPU-hour consumption is not reduced.

Each ZIP contains the SAME immutable, complete v4 scientific bundle and offline CUDA wheels, plus a dataset-specific notebook and a small operational controller. Both data inputs remain inside the frozen bundle to preserve its identity; dispatch is restricted to the selected dataset. No method, hyperparameter, partition, seed, test policy, or statistical family changed. The Matplotlib Agg fix is included.

1. Extract the downloaded package locally. Upload its contents as ONE private Kaggle Dataset (or upload the whole outer ZIP). Import its dataset-specific .ipynb as a Kaggle notebook; attach only that package. Select Tesla T4; Internet may stay OFF.
2. Choose SHARD=1..60. PHASE='main' is default: 10 original methods, 300 opportunities each. RUN_SHARD=False allows setup/plan inspection without training.
3. Set RUN_SHARD=True to execute. Use Save Version -> Save & Run All for a separate background execution independent of your browser. This starts a fresh cloud session: it does NOT inherit your current interactive /kaggle/working. Do not run duplicate interactive and background copies of the same shard.
4. Let the shard finish. Save its output ZIP and verify completed=10, pending=0. Kaggle saved notebook outputs can retain it; download is also recommended. Temporary /kaggle/working alone is NOT durable.
5. For the next independent shard change SHARD, save a NEW notebook version, and run. No previous-results upload is needed for a NEW shard. Keep all prior output versions. Do not overwrite your only backup.
6. If a shard stops partway, attach ONLY that shard's results ZIP and set RESUME_ZIP to its /kaggle/input/... path. Completed runs are verified/skipped; incomplete individual runs restart. A dead session cannot magically recover unsaved files. Do not advance past incomplete shards and later call the study complete.

There are 60 shards PER DATASET (one alpha/block per shard): 600 main runs per dataset, 1,200 total. Each shard's printed plan lists its exact block/alpha and all methods. PHASE='ablation' explicitly enables the separate 5-method component study: 5 runs/shard, 300/dataset, 600 additional runs. It is disabled by default; do not count it in main completion. There is no extra pilot execution.

Preserve all existing v4 cumulative results and do NOT replace them with these outputs. These new shard archives have kind final-results; the old automatic-session archives have kind final-session-results. Do not feed old session archives to the shard merge tool. Do not mix conflicting independently rerun completions or select one by accuracy. This package is a fresh operational route, not a claim that old progress was imported.

The new controller reuses the exact frozen whole-run training entry point, preflight, completion validation, sealing, export, and 120-way shard assignment. Unlike the historical manual controller, it copies SCIENTIFIC_PROTOCOL.md (the actual v4 filename) rather than requiring the absent FROZEN_PROTOCOL.md. It exports after each completion and on a handled stop; no checkpoint-dependent algorithm changes. Existing v4 source files are never edited.

After collecting all shard outputs, merge and aggregate ONCE with the frozen private interpreter and bundle:

```python
# Run in a prepared notebook, after attaching all chosen individual shard ZIPs.
from pathlib import Path
zips = sorted(Path('/kaggle/input/collected-shard-results').rglob('*-latest.zip'))
assert zips, 'Attach shard output ZIPs first'
merged = Path('/kaggle/working/merged-shards')  # fresh destination
run('-m','fcs.revision.final_benchmark','merge','--bundle',BUNDLE,'--output',merged,*zips)
run('-m','fcs.revision.final_benchmark','aggregate','--output',merged)
```

Merge rejects conflicting completions, mismatched pairing, source identities and incompatible hardware/software; do not bypass those checks. Frozen aggregation includes slots for 600 ablations, so main-only output remains explicitly partial for that overall 1,800-run scope. Do not change families or interpret main completion as ablation completion.

Only synthetic/import/packaging checks were run in preparation. No training or evaluation launched here. Real Kaggle execution of this new operational wrapper remains unverified. Runtime estimate: one shard is the sum of its ten actual method run durations plus setup/exports; parallel sessions can at most roughly halve wall time with equal loads, not GPU hours. The three-hour budget is a controller setting, not a Kaggle entitlement. Save completed shard outputs.
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inner = BASE / "cached-abc-offline-v4.zip"
    assert sha(inner) == "cc6de431bf069e1faec96da702cb0d7d46d5cca4c5e7309a624d7d7bdce236b3"
    controller = Path("scripts/kaggle_manual_shard.py")
    manifest = dict(frozen_bundle_identity=IDENTITY, inner_zip_sha256=sha(inner),
                    controller_sha256=sha(controller), scientific_changes=False,
                    main_total=1200, ablation_total=600, ablations_enabled_by_default=False)
    for task in ("femnist", "cifar10"):
        nb = OUT / f"{task}_manual_shards.ipynb"
        nb.write_text(json.dumps(notebook(task, sha(controller)), indent=1))
        target = OUT / f"cached-abc-{task}-manual.zip"
        if target.exists(): raise FileExistsError(target)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            z.write(inner, "cached-abc-offline-v4.zip")
            z.write(controller, "kaggle_manual_shard.py")
            z.write(nb, nb.name)
            z.writestr("QUICKSTART.md", GUIDE)
            z.writestr("MANUAL_PACKAGE.json", json.dumps(dict(**manifest,task=task, notebook_sha256=sha(nb)),indent=2))
        print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=sha(target))),flush=True)
    (OUT / "QUICKSTART.md").write_text(GUIDE)
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest,indent=2))


if __name__ == "__main__": main()
