"""Package only the original cached_greedy arm; never launch experiments."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import zipfile

OUT = Path('outputs/cached-greedy-delivery/ready')
SCOPE = 'cached-greedy-only-120-v1'
ARMS = ('cached_greedy',)
OMITTED = ('abc_fresh', 'abc_zero_coverage', 'cached_invitation', 'cached_reject')


def template():
    loaded = runpy.run_path('scripts/package_reduced_ablation.py')
    g = loaded['sources'].__globals__
    g.update(ARMS=ARMS, OMITTED=OMITTED, SCOPE=SCOPE)
    original, replace = g['sources'], g['replace']
    def sources(task):
        nb, setup, helper, auto = original(task)
        helper = replace(helper, 'Three-arm amendment is ablation-only', 'Greedy-only completion is ablation-only')
        auto = replace(auto, 'counts["pending"] += 3', 'counts["pending"] += 1')
        auto = replace(auto, 'reduced_ablation_total=360', 'reduced_ablation_total=120')
        auto = replace(auto, '# Three selected arms per group; the other two remain explicitly unscheduled.',
                            '# One selected arm per group; the other four remain unscheduled in this package.')
        auto = auto.replace('ablation3', 'greedy')
        ast.parse(helper); ast.parse(auto)
        return nb, setup, helper, auto
    g['sources'] = sources
    return g


def notebook():
    t = template()
    nb = t['notebook']('femnist')
    setup = ''.join(nb['cells'][1]['source'])
    setup = t['replace'](setup, '# THREE-ARM time-budget amendment; 360 total', '# GREEDY-ONLY completion; 120 additional runs total')
    setup = t['replace'](setup, 'TASK = "femnist"', 'TASK = "femnist"  # setup placeholder; execution uses TASKS below\nTASKS = ("femnist", "cifar10")\nRUN_SCALABILITY = False')
    setup = setup.replace('kaggle_manual_ablation3.py', 'kaggle_manual_greedy.py')
    setup = setup.replace('kaggle_dataset_ablation3.py', 'kaggle_dataset_greedy.py')
    setup = setup.replace('automatic-{TASK}-ablation3-', 'automatic-{TASK}-greedy-')
    setup = setup[:setup.index('def cli(action, *extra):')]
    setup += '''
assert len(TASKS) == len(set(TASKS)) and set(TASKS) <= {"femnist", "cifar10"} and TASKS
def result_root(task):
    return WORK/f"automatic-{task}-greedy-{STUDY_SHARD.replace('/', '-')}"

# Optional intact backups renamed .bin avoid Kaggle auto-unpacking nested ZIPs.
# Otherwise restore from this notebook's ONE latest saved Output, as before.
RESTORE_INPUTS = INPUTS
binary_backups = list(INPUTS.rglob("greedy-output-*.bin"))
if binary_backups:
    import filecmp
    RESTORE_INPUTS = WORK/"greedy-intact-resume-inputs"
    RESTORE_INPUTS.mkdir(exist_ok=True)
    for path in binary_backups:
        inventory(path)  # all checksums checked BEFORE copying
        target = RESTORE_INPUTS/path.with_suffix(".zip").name
        if not target.exists(): shutil.copyfile(path, target)
        if not filecmp.cmp(path, target, shallow=False):
            raise RuntimeError("Conflicting saved greedy snapshots; attach only the latest per dataset/piece")

def cli(task, action, *extra):
    return subprocess.run([str(PYTHON),str(AUTO),action,"--bundle",str(BUNDLE),
        "--root",str(result_root(task)),"--helper",str(CONTROLLER),"--task",task,
        "--phase",PHASE,"--study-shard",STUDY_SHARD,*map(str,extra)],
        cwd=BUNDLE,env=ENV,check=True)
print("GREEDY ONLY: 60 runs/dataset; 120 total; 20/dataset/piece, 40 across both.")
print("Full abc_cached MAIN runs are reused later as matched references, not rerun.")
'''
    cells=[]
    def add(kind, text):
        c=dict(cell_type=kind, id=f'greedy-both-{len(cells)}', metadata={}, source=text.splitlines(keepends=True))
        if kind=='code': c.update(execution_count=None, outputs=[])
        cells.append(c)
    add('markdown', '''# Cached Greedy — FEMNIST and CIFAR-10

Attach your EXISTING working v4 offline dataset and select the same Tesla T4 environment.
No new dependency/data upload. Both datasets execute **sequentially**, not in parallel on one GPU.
This completes the originally planned `cached_greedy` arm after main/two-arm results were inspected;
it is not an outcome-blind new study. No scientific source or settings change.

**120 additional runs:** one method × two datasets × two alphas × 30 original blocks.
Use pieces `1/3`, `2/3`, `3/3` (40 runs each; 20 per dataset). Set RUN_EXPERIMENTS=True only to train.
Run setup, prepare, training, export. Save/download after each piece; keep the SAME piece when resuming.
Completed verified runs are skipped. An unfinished individual run restarts; failures stop, not silently retry/replace.
Do not run this same piece in another active session. Never delete an active/stale lock without checking processes.
''')
    add('code', setup)
    add('code', '''# Restore and verify saved results; NO training/model evaluation.
for task in TASKS:
    print("PREPARE", task, STUDY_SHARD, flush=True)
    cli(task, "prepare", "--inputs", RESTORE_INPUTS)
''')
    add('code', '''# The ONLY genuine training cell. One shared budget across BOTH datasets.
import time
if RUN_EXPERIMENTS:
    session_started = time.monotonic()
    for task in TASKS:
        remaining = MAX_HOURS-(time.monotonic()-session_started)/3600
        if remaining < 0.1:
            print("Shared time budget reached; save Output and resume the SAME piece.")
            break
        print("GREEDY DATASET", task, "piece", STUDY_SHARD, flush=True)
        cli(task, "start", "--hours", remaining, "--start")
else:
    print("RUN_EXPERIMENTS=False: no training or evaluation launched")
''')
    add('code', '''# Export existing observations only. Separate dataset ZIPs plus one combined download.
from IPython.display import FileLink, display
import zipfile
files={}
for task in TASKS:
    if not (result_root(task)/"AUTO_SESSION_MANIFEST.json").exists():
        print("Not prepared:",task); continue
    cli(task, "export")
    archive=WORK/f"greedy-output-{task}-{STUDY_SHARD.replace('/', 'of')}.zip"
    if archive.exists(): files[archive.name]=file_hash(archive)
if not files: raise RuntimeError("No prepared results to export")
combined=WORK/f"greedy-both-{STUDY_SHARD.replace('/', 'of')}.zip"
temporary=combined.with_suffix(".writing.zip")
with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
    for name in files: z.write(WORK/name,name)
    z.writestr("EXPORT_MANIFEST.json",json.dumps(dict(
        kind="cached-greedy-both-datasets-export-v1",identity=EXPECTED_BUNDLE_ID,files=files),indent=2))
os.replace(temporary,combined)
os.chdir(WORK)
for name in [combined.name,*files]: display(FileLink(name))
print("Download the combined ZIP; preserve this saved notebook Output for resume.")
print("Advance to the next piece only when each dataset reports 20 completed, 0 pending/running/failed.")
''')
    scaling=Path('scripts/cached_scheduler_scaling.py').read_bytes()
    add('markdown', '''## Optional no-training computational scaling check

Already-measured CPU figures are supplied separately with this package. Optionally set RUN_SCALABILITY=True
to measure the same frozen scheduler on the Kaggle host (no CNN/probes/evaluation). This is not training,
does not alter benchmark settings, and must not be pooled with measurements from another host.
Synthetic cached vectors, 10% candidates, 50/100/200/300/500 total clients; three warm-ups and ten snapshots.
The timer covers declaration+decision (including reference/similarity/search), not feedback or end-to-end training.
''')
    add('code', f'''import time, zipfile
from IPython.display import FileLink, display
SCALING_SOURCE={scaling!r}
SCALING_SHA={hashlib.sha256(scaling).hexdigest()!r}
assert hashlib.sha256(SCALING_SOURCE).hexdigest()==SCALING_SHA
if RUN_SCALABILITY:
    stamp=time.time_ns()
    script=WORK/"cached_scheduler_scaling.py"
    if script.exists() and file_hash(script)!=SCALING_SHA:
        raise RuntimeError("Different scaling script exists; preserve it and use a fresh session")
    script.write_bytes(SCALING_SOURCE)
    scaling_out=WORK/f"cached-scheduler-scaling-{{stamp}}"
    subprocess.run([str(PYTHON),str(script),"--source-root",str(BUNDLE/"src"),
        "--output",str(scaling_out)],env=ENV,cwd=BUNDLE,check=True)
    target=WORK/f"cached-scheduler-scaling-{{stamp}}.zip"
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(scaling_out.iterdir()): z.write(path,path.name)
    os.chdir(WORK);display(FileLink(target.name))
else:
    print("RUN_SCALABILITY=False: no timing benchmark launched")
''')
    nb['cells']=cells
    for cell in cells:
        if cell['cell_type']=='code': ast.parse(''.join(cell['source']))
    return nb


GUIDE='''# Cached Greedy completion and scheduler scaling

1. Import cached_greedy_both.ipynb into a NEW Kaggle notebook.
2. Attach the SAME working v4 offline dataset used for the completed main study. Same Tesla T4/private Python 3.12 runtime. No large new upload, downloads or calibration.
3. Keep TASKS=("femnist","cifar10"), STUDY_SHARD="1/3", PHASE="ablation". Set RUN_EXPERIMENTS=True when ready. It is False by default.
4. Run setup -> prepare -> training -> export. The two datasets run sequentially under one shared MAX_HOURS budget.
5. Each piece has 40 runs (20/dataset). Save the notebook Output and download greedy-both-1of3.zip. Then change to 2/3 and 3/3, repeating all four cells. Total 120 additional runs, not 1,200. Earlier finished pieces need not be attached to run a new piece.
6. For interruption, attach this greedy notebook's ONE latest saved Output, retain the SAME piece, and rerun setup/prepare/training. It skips verified completions; incomplete individual runs restart. Never run concurrent copies. If Kaggle unpacks nested archives incompletely, attach the intact individual greedy-output-{dataset}-{piece}.zip renamed .bin; setup validates it before use. Preserve failures and use the frozen analysis policy, never replace seeds or retry a divergence to select a successful result.

Only cached_greedy is selected. It uses the existing factory's p.enabled=False; accepted credit, cached vectors/report costs, resource reference, estimator, feasibility, training and original seeds are unchanged. No direct GA/archive algorithm is introduced. Existing abc_cached MAIN observations are the matched full-method reference and are NOT rerun. Identical original run IDs/pairing are retained; no changes to the frozen statistical families. Inner manifests retain all five original arm specs as provenance; execution_specs contains only greedy. The other four are unscheduled here, not failed or claimed completed. Earlier invitation/reject outputs remain separate. The greedy scope follows inspection of main/two-arm outcomes and must be disclosed accordingly. It is not outcome-blind preregistration.

The attached scaling plot is a NEW, clearly labelled CPU computational microbenchmark of the frozen cached ABC and greedy policies, not the old GA scaling data. Synthetic vectors and resource states are used, not new gradient reports or trained updates. Ten percent of the total population are candidates; all current candidate caches are populated. Model names indicate cached-head dimensions (650/7998), not CNN execution. Timing covers report declaration plus decision, including capacity-reference construction/solve, similarity and search. It excludes policy/cache setup, feedback, CNN/probes, serialization and training. Median/IQR, p95, max, raw timings, observed 0.740-second exceedance counts, environment, source hashes and exact protocol are supplied. Ten observations per point do not establish a worst-case timing bound. Do not equate this timer to main end-to-end scheduler/training totals or call the synthetic reservations a new genuine resource experiment. Do not infer fairness/accuracy gains from timing. Optional RUN_SCALABILITY=True reruns the no-training timing script on Kaggle in a fresh output; it is disabled by default and those host-specific times must stay separate.

Source/data bundle: 0a0e52dd3b329c92f88c1e451ba05ec2d7f4db4822cc81a3a496f6fc2e142c29. Original 30 blocks per alpha, 300 opportunities, moderate resources, dropout mean 0.3, accepted-only FedAvg and final held-out test once remain unchanged. Main failures remain missing and may prevent complete pairs under frozen statistics; no imputation or silent family reduction. No genuine GPU training has been run locally to validate this new combined notebook; synthetic/packaging checks only.
'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path=OUT/'cached_greedy_both.ipynb'
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(notebook(),indent=1))
    (OUT/'QUICKSTART.md').write_text(GUIDE)
    target=OUT/'cached-greedy-both-notebook.zip'
    if target.exists(): raise FileExistsError(target)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(path,path.name)
        z.writestr('QUICKSTART.md',GUIDE)
    (OUT/'NOTEBOOK_MANIFEST.json').write_text(json.dumps(dict(scope=SCOPE, selected_methods=ARMS,
        additional_runs=120, datasets=['femnist','cifar10'], alphas=[.1,.5], blocks=30,
        scientific_bundle_unchanged=True, training_launched=False,
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,target)}),indent=2)+'\n')
    print(path)


if __name__=='__main__':main()
