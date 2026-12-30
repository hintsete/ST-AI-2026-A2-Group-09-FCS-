"""Tiny notebook overlays; reuse the already-uploaded, immutable v4 dataset."""
import hashlib
import json
from pathlib import Path
import runpy
import zipfile


def notebook(task):
    full = runpy.run_path("scripts/package_manual_shards.py")
    controller = Path("scripts/kaggle_manual_shard.py").read_bytes()
    digest = hashlib.sha256(controller).hexdigest()
    nb = full["notebook"](task, digest)
    setup = "".join(nb["cells"][1]["source"])
    start = setup.index("# Both Kaggle-extracted packages")
    end = setup.index("\ndiscover_bundle(INPUTS,BUNDLE,EXPECTED_BUNDLE_ID)", start)
    embedded = f'''# Operational wrapper embedded here: no extra dataset upload needed.
import hashlib
CONTROLLER_BYTES = {controller!r}
CONTROLLER_SHA = {digest!r}
assert hashlib.sha256(CONTROLLER_BYTES).hexdigest() == CONTROLLER_SHA
CONTROLLER = WORK/"kaggle_manual_shard.py"
if CONTROLLER.exists() and hashlib.sha256(CONTROLLER.read_bytes()).hexdigest() != CONTROLLER_SHA:
    raise RuntimeError("Different manual wrapper already present; use a fresh working session")
CONTROLLER.write_bytes(CONTROLLER_BYTES)
assert 1 <= SHARD <= 60 and PHASE in ("main","ablation")
OUTPUT = WORK/f"{{TASK}}-{{PHASE}}-shard-{{SHARD:02d}}"
'''
    nb["cells"][1]["source"] = (setup[:start] + embedded + setup[end:]).splitlines(keepends=True)
    nb["cells"][0]["source"] += ["\n**COMPACT edition:** attach your EXISTING v4 offline Kaggle Dataset. This notebook embeds the operational controller; do not upload the large wheels again. No new execution-package dataset is needed.\n"]
    return nb


GUIDE = """# Compact manual-shard notebooks — no large reupload

These ZIPs contain notebooks/instructions only. They are NOT standalone dependency bundles. The CUDA wheels and frozen source/data already exist in your uploaded cached-abc-offline-v4 Kaggle Dataset. Reuse that same input for both notebooks; do not upload the 3.12-GiB manual packages.

1. Extract the small ZIP locally and import its .ipynb into Kaggle.
2. Add Input: attach the SAME v4 offline Dataset that worked in your current notebook. Detach obsolete v1/v2/v3 inputs and the large manual packages if present. You do not need to upload this small ZIP as a Dataset: the wrapper is embedded in the notebook.
3. Select Tesla T4. Internet can remain OFF. The notebook includes MPLBACKEND=Agg and uses the existing /usr/bin/python3.12 to install from the attached v4 wheels, never the kernel's PyTorch. A new cloud session still needs this local offline installation; no network download is needed.
4. Choose SHARD=1..60, keep PHASE='main'. RUN_SHARD=False is the default for setup/plan checks. Set RUN_SHARD=True when ready. Use Save Version -> Save & Run All to run in a background cloud session. Do not run the same shard in both interactive and background sessions.
5. Each main shard has all ten methods for one task/alpha/paired block, 300 opportunities each. Save the output ZIP and verify completed=10 and pending=0 before advancing. Use SHARD=2 next, etc. Prior COMPLETED shard ZIPs are not needed as inputs for a NEW shard. Keep all saved output versions for final collection.
6. A partly completed shard requires its own saved ZIP: attach it and set RESUME_ZIP='/kaggle/input/.../task-main-shard-NN-latest.zip'. Its completed runs are verified/skipped; interrupted whole runs restart. No software can recover unsaved temporary files after Kaggle deletes a session.

There are 600 MAIN runs per dataset (60 shards x 10 methods), 1,200 total. PHASE='ablation' is an explicit, optional switch to the separate 600 additional runs (60 shards x 5 methods per dataset); it is never enabled automatically. No pilot or training is launched by preparation.

FEMNIST and CIFAR-10 may run in separate Kaggle GPU sessions if your concurrent-session permissions and GPU quota allow it. This may reduce wall time, not total GPU hours. Do not run two controllers on one GPU. The controller budget defaults to three hours; this is not a promise about Kaggle limits.

Nothing scientific changed: same immutable v4 bundle identity, models, partitions, seeds, methods, hyperparameters, whole-run entry point, completion checks and statistical families. The external operational wrapper's SHA-256 is embedded and checked; original bundle files are not edited. Only syntax/import/synthetic and packaging checks were run locally; this compact route is not claimed GPU-tested.

Preserve your previous cumulative-results ZIP. These new outputs use final-results shard format, not the old final-session-results format; no automatic migration or favorable-result selection is performed. Later merge rejects incompatible source/pairing/hardware/software and conflicting duplicate completions. Do not bypass checks.

Final collection commands (only AFTER collecting results; not executed by these notebooks):

```python
zips = sorted(Path('/kaggle/input/collected-shard-results').rglob('*-latest.zip'))
assert zips
merged = Path('/kaggle/working/merged-shards')  # fresh destination
run('-m','fcs.revision.final_benchmark','merge','--bundle',BUNDLE,'--output',merged,*zips)
run('-m','fcs.revision.final_benchmark','aggregate','--output',merged)
```

The frozen aggregate also tracks the 600 optional ablation slots: a finished 1,200-run main study is not a finished 1,800-run main-plus-component study. Preserve the original statistical families.
"""


def main():
    out = Path("outputs/kaggle-compact-shards")
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(reuses_existing_v4_dataset=True, dependencies_included=False,
                    frozen_bundle_identity="0a0e52dd3b329c92f88c1e451ba05ec2d7f4db4822cc81a3a496f6fc2e142c29",
                    training_launched=False, packages={})
    for task in ("femnist", "cifar10"):
        nb = out / f"{task}_compact_shards.ipynb"
        nb.write_text(json.dumps(notebook(task), indent=1))
        target = out / f"{task}-compact-shards.zip"
        if target.exists(): raise FileExistsError(target)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(nb, nb.name)
            z.writestr("QUICKSTART.md", GUIDE)
        manifest["packages"][target.name] = dict(bytes=target.stat().st_size,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (out / "QUICKSTART.md").write_text(GUIDE)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__": main()
