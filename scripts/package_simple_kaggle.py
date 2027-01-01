"""Small, friend-style automatic notebooks; retain the frozen scientific bundle."""
import hashlib
import json
from pathlib import Path
import runpy
import zipfile


def notebook(task):
    compact = runpy.run_path("scripts/package_compact_shards.py")
    nb = compact["notebook"](task)
    setup = "".join(nb["cells"][1]["source"])
    start = setup.index("SHARD = 1")
    end = setup.index("EXPECTED_BUNDLE_ID", start)
    setup = setup[:start] + '''STUDY_SHARD = "1/3"  # three coarse pieces; then 2/3 and 3/3
MAX_HOURS = 9.0        # internal budget, not a Kaggle entitlement
RUN_EXPERIMENTS = False
PHASE = "main"        # extra ablations remain disabled
''' + setup[end:]
    setup = setup.replace('assert 1 <= SHARD <= 60 and PHASE in ("main","ablation")\nOUTPUT = WORK/f"{TASK}-{PHASE}-shard-{SHARD:02d}"',
        'assert PHASE in ("main","ablation")\nOUTPUT = WORK/f"automatic-{TASK}-{PHASE}-{STUDY_SHARD.replace(chr(47), chr(45))}"')
    code = Path("scripts/kaggle_dataset_session.py").read_bytes()
    setup += f'''
AUTO_BYTES = {code!r}
AUTO_SHA = {hashlib.sha256(code).hexdigest()!r}
assert hashlib.sha256(AUTO_BYTES).hexdigest() == AUTO_SHA
AUTO = WORK/"kaggle_dataset_session.py"
if AUTO.exists() and hashlib.sha256(AUTO.read_bytes()).hexdigest() != AUTO_SHA:
    raise RuntimeError("Different automatic controller present; use a fresh working session")
AUTO.write_bytes(AUTO_BYTES)
def cli(action, *extra):
    return subprocess.run([str(PYTHON),str(AUTO),action,"--bundle",str(BUNDLE),
        "--root",str(OUTPUT),"--helper",str(CONTROLLER),"--task",TASK,
        "--phase",PHASE,"--study-shard",STUDY_SHARD,*map(str,extra)],
        cwd=BUNDLE,env=ENV,check=True)
'''
    cells = []
    def add(kind, source):
        c = dict(cell_type=kind, id=f"simple-{len(cells)}", metadata={}, source=source.splitlines(keepends=True))
        if kind == "code": c.update(execution_count=None, outputs=[])
        cells.append(c)
    add("markdown", f"# {task.upper()} — automatic cached-ABC main study\n\nAttach your EXISTING working v4 offline Dataset. No large upload, internet download or data regeneration.\nSelect Tesla T4. Set RUN_EXPERIMENTS=True only when ready, then Save Version → Save & Run All.\nSTUDY_SHARD='1/3' runs 200 main runs automatically; later use '2/3' and '3/3' (600 per dataset total).\nIf interrupted, attach this notebook's latest saved output and keep the SAME STUDY_SHARD; verified finished runs are skipped. No 60-shard manual editing.\nThe 600 extra ablations are separate and disabled by default.\n")
    add("code", setup)
    add("code", '''# Restore this notebook's latest saved Kaggle output and verify completions; NO training.
cli("prepare","--inputs",INPUTS)
''')
    add("code", '''# The ONLY training cell. Automatically works through this coarse piece.
if RUN_EXPERIMENTS:
    cli("start","--hours",MAX_HOURS,"--start")
else:
    print("RUN_EXPERIMENTS=False: setup only; no training/evaluation launched")
''')
    add("code", '''# Save cumulative results. No statistical reanalysis or model evaluation.
cli("export")
from IPython.display import FileLink,display
archive=WORK/f"{PHASE}-output-{TASK}-{STUDY_SHARD.replace('/', 'of')}.zip"
display(FileLink(str(archive)))
print("Keep this saved notebook version and its Output files.")
print("For resume: Add Input -> this notebook's latest saved output; leave STUDY_SHARD unchanged.")
print("For a FINISHED piece: move to the next STUDY_SHARD; earlier pieces need not be attached.")
''')
    nb["cells"] = cells
    return nb


GUIDE = """# Simpler Kaggle main-study workflow

Use these notebooks INSTEAD of the earlier manual 1..60 notebooks. No new code/dependency Dataset upload is required. The notebooks embed their operational wrappers and reuse the v4 offline Dataset you already uploaded. This follows the friend's small-notebook/save-output pattern, not its historical 880-run code or kernel Python.

## First execution
1. Extract the small dataset-specific ZIP and import its .ipynb in Kaggle.
2. Add Input -> attach your EXISTING, working cached-abc-offline-v4 Dataset. Select Tesla T4. Internet may remain OFF. Do not attach the old friend's code ZIP instead.
3. In the first code cell, leave STUDY_SHARD='1/3', MAX_HOURS=9.0, PHASE='main'. Set RUN_EXPERIMENTS=True when ready. It defaults to False to prevent accidental launch.
4. Save Version -> Save & Run All. This is a separate background execution, independent of your browser. Do not run a duplicate interactive copy; stop the idle interactive GPU after the background version starts. Quota/concurrency/session limits are set by Kaggle, not this notebook.
5. It automatically executes 200 MAIN runs for that dataset's coarse piece, sequentially on one GPU. Ten-method paired groups remain together; you do not edit 60 individual shard numbers. It stops on failure, insufficient storage, or its conservative session budget; no seed replacement.
6. Its saved Output includes main-output-femnist-1of3.zip or main-output-cifar10-1of3.zip. Keep the output version. You may download the ZIP as a backup; uploading a downloaded copy is NOT required to resume on Kaggle.

## Resume an unfinished piece
Edit the SAME notebook. Add Input -> Notebooks/Your Work -> attach the LATEST saved output version of this notebook (Kaggle labels may vary). Keep the v4 Dataset attached. Keep STUDY_SHARD unchanged. Save Version -> Save & Run All again. The preparation cell automatically restores and hash-verifies its matching result ZIP, prints the completed count, and skips verified finished runs. Incomplete individual runs restart. Only attach ONE latest version for that same piece; conflicting snapshots are rejected, not overwritten.

## Next coarse piece
Only once progress shows complete=true (200/200 MAIN runs), save its output and change STUDY_SHARD to '2/3', then '3/3'. Earlier-piece outputs need not be attached to execute the next piece. All three pieces total 600 runs per dataset; both datasets total 1,200 MAIN runs. Do not confuse completion of one piece with the full study.

Use a separate FEMNIST and CIFAR-10 notebook to run concurrently if Kaggle allows it. That may shorten wall time, not GPU-hour usage. Do not run both on one GPU. If you deliberately choose '1/1' BEFORE starting this new route, it schedules all 600 runs for that dataset, but can require more storage and multiple saved sessions. The default three-piece grouping is operational only, fixed by original run identities; do not change its denominator mid-piece.

## Extra ablations
PHASE='ablation' is an explicit separate execution: 100 runs per coarse piece, 300/dataset, 600 additional total. It is disabled by default. Keep its ablation-output-... archives separate from main-output-... . The full method's original main results serve as the component reference; no duplicate full-method ablation arm is added. There is no new pilot execution.

## Important limits
The original v4 source/config/data/partitions/seeds/numerical policy/test access and statistical families are unchanged. All benchmark subprocesses use the private offline Python 3.12, not notebook-kernel Torch. MPLBACKEND=Agg is already set. No probes, calibration, data downloads or statistical analyses are triggered by setup.

The orchestration uses unchanged whole-run entry points and the verified manual wrapper internally; it is not the friend's older 880-run matrix. All source checks and matched environment checks remain active. Prepared-data acquisition cells and the destructive end-of-notebook deletion in the old notebook are not copied.

Temporary /kaggle/working is not permanent. A machine forcibly terminated before outputs are saved can lose unsaved work. Background saved notebook outputs are the persistence route; do not assume autosaved notebook TEXT preserves results. New sessions still perform local offline environment setup. The controller does not create cloud sessions or replenish GPU quota.

Preserve the earlier 64-run cumulative backup and any manual-route results. This new outer archive has a distinct versioned format; it does not automatically migrate older cumulative/manual outputs, or choose among independent rerun outcomes. Inside it are unchanged final-results individual-shard ZIPs, ready for the frozen final merge. No fresh statistical analysis is run here.

## Final collection, after the runs finish
Collect the three dataset piece outputs (and separate ablation outputs if executed). Extract each OUTER main-output-...zip locally or into a staging directory. Collect the nested task-main-shard-NN-latest.zip files; do not pass the outer archive itself to the frozen merge. After attaching these individual shard ZIPs to a prepared Kaggle notebook, use:

```python
zips = sorted(Path('/kaggle/input/collected-individual-shards').rglob('*-latest.zip'))
assert zips
merged = WORK/'merged-shards'  # fresh destination
subprocess.run([str(PYTHON),'-m','fcs.revision.final_benchmark','merge',
    '--bundle',str(BUNDLE),'--output',str(merged),*map(str,zips)],cwd=BUNDLE,env=ENV,check=True)
subprocess.run([str(PYTHON),'-m','fcs.revision.final_benchmark','aggregate',
    '--output',str(merged)],cwd=BUNDLE,env=ENV,check=True)
```

Merging rejects incompatible source/data/pairing/environment identities and conflicting completions. Main completion does not imply completion of the extra ablations. Frozen inference is left unchanged.

Only synthetic, import, notebook-syntax and packaging checks are authorized/run in preparation. The new automatic orchestration has NOT been GPU-trained or end-to-end tested on Kaggle. No claim that any setup can guarantee uninterrupted cloud execution.
"""


def main():
    out = Path("outputs/kaggle-simple-automatic")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(training_launched=False, dataset_input="existing v4", default_piece="1/3", files={})
    for task in ("femnist", "cifar10"):
        nb = out / f"{task}_automatic.ipynb"
        nb.write_text(json.dumps(notebook(task), indent=1))
        zpath = out / f"{task}-automatic.zip"
        if zpath.exists(): raise FileExistsError(zpath)
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(nb, nb.name)
            z.writestr("QUICKSTART.md", GUIDE)
        report["files"][zpath.name] = dict(bytes=zpath.stat().st_size,
            sha256=hashlib.sha256(zpath.read_bytes()).hexdigest())
    (out / "QUICKSTART.md").write_text(GUIDE)
    (out / "MANIFEST.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
