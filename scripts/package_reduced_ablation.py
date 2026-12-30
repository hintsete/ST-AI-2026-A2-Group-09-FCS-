"""Export a three-arm operational filter over the unchanged frozen ablation plan."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

_support = runpy.run_path(str(Path(__file__).with_name("packaging_support.py")))
replace = _support["replace"]
literals = _support["literals"]
write_notebook_package = _support["write_notebook_package"]

BASE = Path("outputs/kaggle-simple-automatic")
OUT = Path("outputs/kaggle-ablation-three-arm")
ARMS = ("cached_greedy", "cached_invitation", "cached_reject")
OMITTED = ("abc_fresh", "abc_zero_coverage")
SCOPE = "time-budget-ablation3-360-v1"


def sources(task):
    nb = json.loads((BASE / f"{task}_automatic.ipynb").read_text())
    setup = "".join(nb["cells"][1]["source"])
    original = literals(setup)
    helper = original["CONTROLLER_BYTES"].decode()
    helper = replace(helper, 'return assignments(phase)[task][number - 1]',
        f'''if phase != "ablation":
        raise ValueError("Three-arm amendment is ablation-only")
    index, specs = assignments(phase)[task][number - 1]
    return index, [s for s in specs if s["method"] in {ARMS!r}]''')
    # Keep the ORIGINAL five-arm assignment as provenance/merge schema. Execution
    # is explicitly filtered, not falsely presented as all-five-arm completion.
    helper = replace(helper, 'shard_index=index, num_shards=120, specs=specs,',
        f'''shard_index=index, num_shards=120,
               specs=d.shard(d.plan(phase), index, 120), execution_specs=specs,
               reduced_scope={SCOPE!r}, omitted_methods={list(OMITTED)!r},''')
    helper = replace(helper, 'choices=("main", "ablation"), default="main"',
                     'choices=("ablation",), default="ablation"')
    auto = original["AUTO_BYTES"].decode()
    auto = replace(auto, 'KIND = "cached-abc-dataset-results-v1"', f'KIND = {SCOPE!r}')
    auto = replace(auto, 'return f"{task}-{phase}-shard-{number:02d}"',
                         'return f"{task}-ablation3-shard-{number:02d}"')
    auto = replace(auto, 'task=task, phase=phase, study_shard=piece, numbers=selected, specs=specs,',
        f'''task=task, phase=phase, study_shard=piece, numbers=selected, specs=specs,
                reduced_scope={SCOPE!r}, selected_methods={list(ARMS)!r},
                omitted_methods={list(OMITTED)!r}, original_ablation_total=600, reduced_ablation_total=360,''')
    auto = replace(auto, 'd.read(folder / "study_manifest.json")["specs"] if folder.exists() else []',
                         'd.read(folder / "study_manifest.json")["execution_specs"] if folder.exists() else []')
    auto = replace(auto, 'counts["pending"] += 10 if meta["phase"] == "main" else 5',
                         'counts["pending"] += 3')
    auto = replace(auto, '# Every group has ten main methods or five extra ablations.',
                         '# Three selected arms per group; the other two remain explicitly unscheduled.')
    auto = replace(auto, 'specs != who["specs"]', 'specs != who["execution_specs"]')
    auto = replace(auto, 'f"{meta[\'phase\']}-output-{meta[\'task\']}-{meta[\'study_shard\'].replace(\'/\', \'of\')}.zip"',
                         'f"ablation3-output-{meta[\'task\']}-{meta[\'study_shard\'].replace(\'/\', \'of\')}.zip"')
    auto = replace(auto, 'prefix = f"{phase}-output-{task}-{piece.replace(\'/\', \'of\')}"',
                         'prefix = f"ablation3-output-{task}-{piece.replace(\'/\', \'of\')}"')
    auto = replace(auto, 'choices=("main", "ablation"), default="main"',
                         'choices=("ablation",), default="ablation"')
    return nb, setup, helper, auto


def notebook(task):
    nb, setup, helper, auto = sources(task)
    setup = replace(setup, 'PHASE = "main"        # extra ablations remain disabled',
                           'PHASE = "ablation"    # THREE-ARM time-budget amendment; 360 total')
    # Replace only operational embedded sources and their matching identities.
    tree = ast.parse(setup)
    lines = setup.splitlines(keepends=True)
    changes = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("CONTROLLER_BYTES", "AUTO_BYTES"):
                code = helper if key == "CONTROLLER_BYTES" else auto
                changes[node.lineno - 1] = (node.end_lineno, f"{key} = {code.encode()!r}\n")
            elif key in ("CONTROLLER_SHA", "AUTO_SHA"):
                code = helper if key == "CONTROLLER_SHA" else auto
                changes[node.lineno - 1] = (node.end_lineno, f"{key} = {hashlib.sha256(code.encode()).hexdigest()!r}\n")
    for start, (stop, replacement) in sorted(changes.items(), reverse=True): lines[start:stop] = [replacement]
    setup = "".join(lines)
    setup = replace(setup, 'WORK/"kaggle_manual_shard.py"', 'WORK/"kaggle_manual_ablation3.py"')
    setup = replace(setup, 'WORK/"kaggle_dataset_session.py"', 'WORK/"kaggle_dataset_ablation3.py"')
    setup = replace(setup, 'WORK/f"automatic-{TASK}-{PHASE}-{STUDY_SHARD.replace(chr(47), chr(45))}"',
                           'WORK/f"automatic-{TASK}-ablation3-{STUDY_SHARD.replace(chr(47), chr(45))}"')
    nb["cells"][1]["source"] = setup.splitlines(keepends=True)
    nb["cells"][0]["source"] = [f"# {task.upper()} — reduced THREE-ARM ablation\n\n",
        "Cached Greedy / Invitation credit / Reject instead of repair ONLY.\n",
        "60 runs per piece; 180 per dataset; 360 across both datasets. Existing abc_cached MAIN results are the reference.\n",
        "Time-budget scope amendment after main execution began; not the original frozen five-arm/600-run study.\n",
        "Attach the SAME v4 Dataset. Separate output namespace ablation3-output-...; do not attach old five-arm outputs to resume.\n",
        "RUN_EXPERIMENTS=False by default. Use 1/3, then 2/3 and 3/3 after each piece finishes.\n"]
    export = "".join(nb["cells"][-1]["source"])
    export = replace(export, 'f"{PHASE}-output-{TASK}-{STUDY_SHARD.replace(\'/\', \'of\')}.zip"',
                             'f"ablation3-output-{TASK}-{STUDY_SHARD.replace(\'/\', \'of\')}.zip"')
    export = replace(export, 'display(FileLink(str(archive)))', 'os.chdir(WORK)\ndisplay(FileLink(archive.name))')
    nb["cells"][-1]["source"] = export.splitlines(keepends=True)
    return nb


GUIDE = """# Three-arm ablation amendment — 360 runs

Requested scope reduction for time constraints, recorded after main execution began and FEMNIST main completion was reported. This is NOT the original five-arm frozen ablation plan, and must not be described as an unchanged/outcome-blind preregistered scope. No claim is made here about which comparative results were viewed before this decision.

Selected original method IDs: cached_greedy (Cached Greedy), cached_invitation (Invitation credit), cached_reject (Reject instead of repair). Omitted from this reduced execution: abc_fresh and abc_zero_coverage. Thus this study cannot test the benefit of caching versus fresh gradients, or coverage versus no coverage.

3 variants x 2 datasets x 2 alphas x 30 paired blocks = 360 ADDITIONAL runs. Each variant has 120 runs across datasets. Per dataset: 180 runs, split into pieces 1/3, 2/3, 3/3 with 60 runs each. Each internal paired group has three selected methods. Existing abc_cached MAIN results supply the full-method reference, not a fourth rerun arm. Preserve all main outputs.

## Run
1. Extract this small ZIP, import its .ipynb into a NEW Kaggle notebook.
2. Attach the SAME existing working v4 offline Dataset. Use the same T4 environment as main; Internet may remain OFF. No large upload or dependency download.
3. Keep STUDY_SHARD='1/3', PHASE='ablation', MAX_HOURS=9.0. Set RUN_EXPERIMENTS=True when ready. Defaults remain False to avoid unintended execution.
4. Run setup -> prepare -> training -> export; or Save Version -> Save & Run All for a separate background execution.
5. Only advance to 2/3, then 3/3 after total=60, completed=60, complete=true. Save every output.

Output examples: ablation3-output-femnist-1of3.zip and ablation3-output-cifar10-1of3.zip. The download cell uses a relative link.

For resume: attach THIS reduced notebook's ONE latest saved output through Add Input -> Notebooks / Your Work, keeping the SAME piece. Do not attach an older five-arm ablation output as a resume input. Completed verified runs are skipped; interrupted individual runs restart. New output folders/helper filenames/archive identities avoid overwriting either main or earlier five-arm work. /kaggle/working is temporary; keep saved cloud outputs/downloads.

Preserve any five-arm ablation results already obtained. They are not deleted, automatically migrated, or selected among by outcome. Later reuse of identical retained-arm runs requires individual source/config/pairing/environment checks and duplicate-conflict resolution; do not rerun/merge competing outcomes and choose the favorable one.

## What changes / what does not
Only operational execution selection changes. The v4 scientific bundle, algorithms for all retained arms, data, original partitions, paired seeds, training recipe, resource model, target definitions and numerical policy remain unchanged. Whole-run execution still invokes the original frozen one-run entry point. No model/probe/training/calibration was run in preparation.

Each inner shard manifest keeps the ORIGINAL five-arm specs as provenance and records execution_specs with the three selected arms plus omitted_methods/reduced_scope explicitly. Its original status.json may therefore correctly show 3/5 completed with two unscheduled slots. The new outer progress.json counts the AMENDED scope (60 per piece). Neither means omitted original runs were trained or failed.

The original statistical protocol and families are NOT rewritten or shrunk. Later original aggregation must retain omitted comparisons as unexecuted/missing slots (the existing frozen procedure uses p=1 for non-computable tests); do not silently apply Holm only over the favorable/subset comparisons. No p-values/statistical analyses are computed here. An amended inferential protocol, if desired later, must be explicit and not presented as the original freeze.

Later extract the nested *-latest.zip shard archives and use the existing frozen merge with matched MAIN records. The original five-arm assignment remains present so its manifest checks continue to work. Original aggregation will remain incomplete for the original 600-run ablation scope: report completion of the reduced 360-run scope separately. Do not average aggregate statistics or p-values.

This ablates three retained mechanisms; it does not establish general ABC superiority or causal learning benefits without the matched downstream comparisons. Cached Greedy tests the incremental ABC search under matching cached inputs, Invitation credit tests credit semantics, and Reject tests repair versus safe rejection. Main results provide the shared reference.

Synthetic plan/import/notebook/hash/packaging checks only; no new real-data experiment or Kaggle GPU validation during preparation. Concurrent notebooks remain subject to Kaggle GPU quota/permissions.
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(amendment=SCOPE, selected_methods=ARMS, omitted_methods=OMITTED,
        runs_per_piece=60, runs_per_dataset=180, total_additional=360,
        original_ablation_total=600, original_statistical_families_preserved=True,
        scientific_bundle_changed=False, training_launched=False, files={})
    for task in ("femnist", "cifar10"):
        name, details = write_notebook_package(OUT, task, "ablation3", notebook(task), GUIDE, "AMENDMENT_AND_QUICKSTART.md")
        report["files"][name] = details
    (OUT / "AMENDMENT_AND_QUICKSTART.md").write_text(GUIDE)
    (OUT / "MANIFEST.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
