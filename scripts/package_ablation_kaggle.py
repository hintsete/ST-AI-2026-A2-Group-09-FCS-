"""Package the existing frozen ablation phase; do not modify scientific source."""
import hashlib
import json
from pathlib import Path
import runpy

write_notebook_package = runpy.run_path(
    str(Path(__file__).with_name("packaging_support.py"))
)["write_notebook_package"]

BASE = Path("outputs/kaggle-simple-automatic")
OUT = Path("outputs/kaggle-ablation-automatic")
ARMS = ("abc_fresh", "abc_zero_coverage", "cached_greedy", "cached_invitation", "cached_reject")


def notebook(task):
    source = BASE / f"{task}_automatic.ipynb"
    nb = json.loads(source.read_text())
    setup = "".join(nb["cells"][1]["source"])
    old = 'PHASE = "main"        # extra ablations remain disabled'
    if setup.count(old) != 1:
        raise ValueError("Unexpected main notebook configuration; refusing ambiguous replacement")
    setup = setup.replace(old, 'PHASE = "ablation"    # frozen extra component-study arms ONLY')
    nb["cells"][1]["source"] = setup.splitlines(keepends=True)
    nb["cells"][0]["source"] = [
        f"# {task.upper()} — separate frozen ablation study\n\n",
        "Use a NEW notebook, with the SAME existing v4 offline Dataset and Tesla T4. No large upload.\n",
        "Five frozen arms: abc_fresh, abc_zero_coverage, cached_greedy, cached_invitation, cached_reject.\n",
        "100 runs per piece (1/3, 2/3, 3/3), 300 per dataset, 600 across both datasets.\n",
        "The full abc_cached reference comes from MAIN results; it is NOT rerun here.\n",
        "RUN_EXPERIMENTS=False by default. Set True only when ready; Save Version → Save & Run All.\n",
        "Resume an unfinished piece by attaching THIS ablation notebook's latest saved output and keeping the same STUDY_SHARD.\n",
    ]
    export = "".join(nb["cells"][-1]["source"])
    export = export.replace('display(FileLink(str(archive)))', 'os.chdir(WORK)\ndisplay(FileLink(archive.name))')
    nb["cells"][-1]["source"] = export.splitlines(keepends=True)
    return nb


GUIDE = """# Separate FEMNIST / CIFAR-10 ablation notebooks

These small ZIPs contain notebooks, not new data or dependencies. They reuse your EXISTING working v4 offline Kaggle Dataset. Use NEW notebooks; leave your completed MAIN notebook/results untouched.

1. Extract the dataset ZIP and import its .ipynb into a NEW Kaggle notebook.
2. Attach the SAME v4 offline Dataset already used for main evaluation. Select Tesla T4; Internet can stay OFF. Do not upload the old large packages again.
3. In the first code cell use STUDY_SHARD='1/3', PHASE='ablation', MAX_HOURS=9.0. Set RUN_EXPERIMENTS=True when ready. It defaults to False to prevent accidental training.
4. Run setup -> prepare -> training -> export, as before. Or use Save Version -> Save & Run All for a separate background execution. Do not launch duplicate interactive/background copies.
5. A complete piece reports total=100, completed=100, complete=true. Save its ablation-output-femnist-1of3.zip or ablation-output-cifar10-1of3.zip. Then proceed to 2/3 and 3/3. Each dataset has 300 additional runs; both total 600, not 1,200.
6. If unfinished, attach THIS ablation notebook's latest saved Kaggle output through Add Input -> Notebooks / Your Work and leave STUDY_SHARD unchanged. Completed verified runs are skipped; incomplete individual runs restart. Keep only the latest output for that same piece attached. Saved cloud output avoids downloading/reuploading for resume.

Five frozen arms, without renaming or redesign:
- abc_fresh: fresh gradient coverage.
- abc_zero_coverage: zero coverage term.
- cached_greedy: cached-coverage greedy selector.
- cached_invitation: invitation rather than accepted credit.
- cached_reject: reject infeasible proposals instead of repair.

The full abc_cached method is the existing MAIN reference. Do not rerun it as a sixth component arm. No external baseline, full main matrix, new pilot, calibration, partition generation or statistical reanalysis is launched by preparation.

Main results do NOT need to be attached to EXECUTE these ablations. Preserve the main outputs for the later matched comparison. Same frozen partitions, paired seeds, training settings, resource model, numerical policy and original component statistical families. Separate notebooks are compatible: source/data/config/pairing/environment checks remain enabled. Use the same environment/GPU configuration as main; a later incompatibility must be reported, not bypassed.

Output names are deliberately separate: ablation-output-... rather than main-output-... . The final cell uses a relative download link; Kaggle Output/Files is an alternative. Save/download before terminating interactive sessions; /kaggle/working is temporary. Concurrent dataset execution is subject to Kaggle GPU quota and permissions.

To download FEMNIST piece 1 interactively after export:

```python
import os
from IPython.display import FileLink, display
os.chdir('/kaggle/working')
display(FileLink('ablation-output-femnist-1of3.zip'))
```

Use 2of3 / 3of3 for later pieces, or cifar10 for the other dataset. Only advance once the current piece reports all 100 complete.

Preserve the OUTER archives. Later extract their nested task-ablation-shard-NN-latest.zip files and combine with the nested MAIN shard files using the existing frozen merge/aggregation procedure. No p-values or aggregate statistics are averaged. No analyses or training were run during this packaging task.

These notebooks preserve the exact embedded operational controllers from the delivered MAIN notebooks. The only execution configuration change is selecting the already-frozen ablation phase; labels and download-link formatting are updated. Runtime bounds and failure behavior are unchanged. The new notebook packages have synthetic/syntax/plan/hash checks, not fresh end-to-end Kaggle GPU validation.
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(kind="separate-frozen-ablation-notebooks", phase="ablation",
        arms=ARMS, runs_per_piece=100, runs_per_dataset=300, additional_runs_total=600,
        full_method_reference="abc_cached from existing MAIN results; not rerun",
        training_launched=False, source_behavior_changes=False, files={})
    for task in ("femnist", "cifar10"):
        name, details = write_notebook_package(OUT, task, "ablation", notebook(task), GUIDE, "QUICKSTART.md")
        details["original_main_notebook_sha256"] = hashlib.sha256((BASE / f"{task}_automatic.ipynb").read_bytes()).hexdigest()
        manifest["files"][name] = details
    (OUT / "QUICKSTART.md").write_text(GUIDE)
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__": main()
