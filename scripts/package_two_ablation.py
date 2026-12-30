"""Two-arm time-budget amendment; reuse checked operational packaging templates."""
import ast
import json
from pathlib import Path
import runpy

write_notebook_package = runpy.run_path(
    str(Path(__file__).with_name("packaging_support.py"))
)["write_notebook_package"]

ARMS = ("cached_invitation", "cached_reject")
OMITTED = ("abc_fresh", "abc_zero_coverage", "cached_greedy")
SCOPE = "time-budget-ablation2-240-v1"
OUT = Path("outputs/kaggle-ablation-two-arm")


def factory():
    loaded = runpy.run_path("scripts/package_reduced_ablation.py")
    template = loaded["sources"].__globals__
    template.update(ARMS=ARMS, OMITTED=OMITTED, SCOPE=SCOPE)
    original_sources = template["sources"]
    replace = template["replace"]
    def selected_sources(task):
        nb, setup, helper, auto = original_sources(task)
        helper = replace(helper, "Three-arm amendment is ablation-only", "Two-arm amendment is ablation-only")
        auto = replace(auto, 'counts["pending"] += 3', 'counts["pending"] += 2')
        auto = replace(auto, "reduced_ablation_total=360", "reduced_ablation_total=240")
        auto = replace(auto, "# Three selected arms per group; the other two remain explicitly unscheduled.",
                               "# Two selected arms per group; the other three remain explicitly unscheduled.")
        auto = auto.replace("ablation3", "ablation2")
        ast.parse(helper)
        ast.parse(auto)
        return nb, setup, helper, auto
    template["sources"] = selected_sources
    return template


def sources(task):
    return factory()["sources"](task)


def notebook(task):
    template = factory()
    nb = template["notebook"](task)
    setup = "".join(nb["cells"][1]["source"])
    setup = template["replace"](setup, "# THREE-ARM time-budget amendment; 360 total",
                                        "# TWO-ARM time-budget amendment; 240 total")
    setup = setup.replace('"kaggle_manual_ablation3.py"', '"kaggle_manual_ablation2.py"')
    setup = setup.replace('"kaggle_dataset_ablation3.py"', '"kaggle_dataset_ablation2.py"')
    setup = setup.replace('automatic-{TASK}-ablation3-', 'automatic-{TASK}-ablation2-')
    nb["cells"][1]["source"] = setup.splitlines(keepends=True)
    nb["cells"][0]["source"] = [f"# {task.upper()} — TWO-ARM ablation\n\n",
        "Invitation credit and Reject instead of repair ONLY.\n",
        "40 runs per piece; 120 per dataset; 240 total. Reuse abc_cached MAIN as full-method reference.\n",
        "Use the SAME v4 Dataset and T4 environment. New ablation2-output-... namespace.\n",
        "Time-budget scope amendment, not the original five-arm protocol. ABC-versus-Greedy is NOT tested here.\n",
        "RUN_EXPERIMENTS=False by default. Use 1/3, 2/3, 3/3, saving each finished piece.\n"]
    nb["cells"][-1]["source"] = "".join(nb["cells"][-1]["source"]).replace("ablation3-output-", "ablation2-output-").splitlines(keepends=True)
    return nb


GUIDE = """# Two-arm ablation amendment: accepted credit and repair

Keep cached_invitation (Invitation credit) and cached_reject (Reject instead of repair). These isolate the two central mechanisms against the existing full abc_cached MAIN reference: credit accepted outcomes rather than invitations, and repair rather than safely reject infeasible proposals. No full-method rerun is added.

2 variants x 2 datasets x 2 alphas x 30 paired blocks = 240 ADDITIONAL runs. Each variant has 120 across datasets. Each dataset has 120, split into pieces 1/3, 2/3, 3/3 of 40 runs each. Each internal paired group executes two arms.

## Run, exactly as before
1. Import the .ipynb into a NEW Kaggle notebook; attach the SAME existing v4 offline Dataset. No large upload. Use the same T4 environment as main; Internet can stay OFF.
2. Keep STUDY_SHARD='1/3', PHASE='ablation', MAX_HOURS=9.0. Set RUN_EXPERIMENTS=True only when ready; it defaults to False.
3. Run setup -> prepare -> training -> export, or Save Version -> Save & Run All for a separate background session. Do not duplicate the same piece in two active sessions.
4. Only after total=40, completed=40, complete=true, save the ZIP and move to 2/3, then 3/3.
5. Resume unfinished work by attaching THIS two-arm notebook's ONE latest saved output and keeping STUDY_SHARD unchanged. It verifies/skips completed runs; interrupted individual runs restart. Saved cloud outputs avoid reuploading downloaded results.

Output names: ablation2-output-femnist-1of3.zip and ablation2-output-cifar10-1of3.zip (similarly 2of3/3of3). Download links are relative, as in the working main notebook. Preserve every output version; /kaggle/working alone is temporary.

## Scope and integrity
This is a second, time-driven scope amendment after main execution began and FEMNIST main completion was reported. Do not present the reduced scope as the original/outcome-blind frozen five-arm study. This package does not establish whether particular comparative outcomes were inspected before amendment.

Omitted: abc_fresh, abc_zero_coverage, cached_greedy. Therefore this two-arm study provides no matched evidence for fresh-versus-cached, coverage removal, or incremental ABC benefit over its greedy incumbent. It supports testing accepted-accounting and repair mechanisms only; observed benefits remain to be measured, not assumed.

No scientific source, model, partition, seed, learning recipe, estimator, objective or numerical policy changes. Each retained run uses its original frozen run ID and one-run entry point. The existing MAIN abc_cached runs are the matched reference. Keep MAIN results for later analysis; they are not execution inputs here.

Original five-arm manifests/protocols and statistical families stay intact. Inner manifests retain all original five specs as provenance, with execution_specs selecting two and omitted_methods explicitly naming three. Original inner status.json may show 2/5 completed and three unscheduled slots; OUTER progress counts the amended scope. This is not failure or completion of the omitted original runs.

Later use the existing frozen merge on nested individual *-latest.zip archives plus matched MAIN records. Original aggregation remains incomplete for the original 600-run scope. Report reduced 240-run completion separately. Keep all original Holm-family slots (unavailable tests occupy p=1 slots under the frozen procedure); do not silently shrink families, average p-values, or claim all 600 original ablations finished. No statistical analysis is run during packaging.

Older five-arm and three-arm outputs remain untouched. New helper names, folder names and archive identity use ablation2. Old archives are NOT automatic resume inputs. Preserve any already-completed retained-arm runs for later identity-checked reuse; do not choose favorable outcomes among independent reruns. No deletion, migration or analysis of old results here.

Same failure/timeout and environment checks as the checked orchestration. Concurrency depends on Kaggle quota/permissions. Only synthetic plan/import/notebook/hash/packaging checks in preparation; no training/probe/calibration/evaluation was launched. The new two-arm notebook path is not claimed end-to-end Kaggle GPU tested.
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(amendment=SCOPE, selected_methods=ARMS, omitted_methods=OMITTED,
        runs_per_piece=40, runs_per_dataset=120, additional_total=240,
        original_ablation_total=600, original_statistical_families_preserved=True,
        training_launched=False, scientific_bundle_changed=False, files={})
    for task in ("femnist", "cifar10"):
        name, details = write_notebook_package(OUT, task, "ablation2", notebook(task), GUIDE, "AMENDMENT_AND_QUICKSTART.md")
        report["files"][name] = details
    (OUT / "AMENDMENT_AND_QUICKSTART.md").write_text(GUIDE)
    (OUT / "MANIFEST.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
