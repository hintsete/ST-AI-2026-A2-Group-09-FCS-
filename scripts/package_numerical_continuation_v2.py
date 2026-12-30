"""Export the v2 paste cell; do not execute it or launch training."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import zipfile


GUIDE = """# Numerical-divergence continuation v2: CIFAR-10 MAIN 2/3

This supersedes the ONE-failure continuation cell for the current 200-run piece only. It retains the two console-confirmed failures:
- cifar10-a0.5-d0.3-b10-abc_cached (client_047)
- cifar10-a0.5-d0.3-b13-fedcsga (client_006)

CURRENT SESSION:
1. Keep/download the current main-output-cifar10-2of3.zip as a backup.
2. Open CONTINUE_CELL_V2.txt, copy ALL text, paste into ONE NEW cell in the CURRENT CIFAR notebook and run it. Do NOT rerun either the original training cell or the old one-failure continuation cell. Keep STUDY_SHARD=2/3.
3. Leave RESTORE_FROM_SAVED_OUTPUT=False in the current session. HOURS=3.0 is a fresh operational budget; use no more than the remaining Kaggle session allowance.
4. The preflight should report 83 completed, 2 failed, 115 pending (unless more work has legitimately completed). No completed run is retrained. Both known failures remain failed and are not retried.
5. It runs the other 115 jobs. Any FUTURE child failure is retained automatically ONLY if exit code=1 AND the child's own saved state is failed AND its original error repr starts with Diverged( AND contains 'training diverged for client_'. Parent logging preserves that original error. GPU/OOM/storage/import/other errors still stop. No arbitrary exit-code skipping.
6. If all remaining jobs succeed: 198 completed, 2 failed, 0 pending, planned_jobs_exhausted=true, complete=false. If another strictly classified training divergence occurs, completed is correspondingly lower and the failure is added to the audit registry. No failed run becomes a success.
7. The cell exports automatically and provides the same relative download link. Do NOT rerun the old export cell: v2 includes new audit sidecars, v1 history and source automatically.

NEW SESSION:
Attach the latest saved amended 2of3 output plus the same v4 input. Run the ORIGINAL SETUP cell only, then this V2 cell with RESTORE_FROM_SAVED_OUTPUT=True. Do not run original prepare/training or v1 continuation. Source/hardware/pairing integrity checks stay enabled. Only one latest matching output should be attached. Saved Kaggle output can be attached directly without download/reupload. Unsaved lost cloud files cannot be recovered by this script.

INTEGRITY AND REPORTING:
This is an explicit dispatch/failure-recording amendment after observing numerical instability, not a fix to learning or a pristine 200-finite-run result. Model, optimizer, learning rate, objectives, data, partitions, seeds, resource model and all scientific source files are unchanged. Whole-run training still uses the original frozen entry point and original run IDs.

Both original controller files are hash-pinned and never edited. Only the orchestration is overlaid in memory; actual v2 source/hash, original identities, evidence origins, exact failed-run artifact hashes, original error strings, and the policy are recorded in CONTINUATION_NUMERICAL_V2.json / CONTINUE_NUMERICAL_V2.py at root and in newly exported groups. Old CONTINUATION_AMENDMENT.json / CONTINUE_REMAINING.py are preserved and included, not overwritten. Existing failure artifacts must match their anchors; competing successful retries are rejected.

The same classification applies to all remaining methods in this piece, not only the proposed scheduler. Missing/nonfinite outcomes stay missing/failed. Do not impute zero accuracy, substitute seeds, choose lucky retry results, silently lower one arm's learning rate, shrink Holm families, or call finite-subset comparisons a full outcome-blind matrix. Frozen statistics are unchanged; comparisons lacking all required valid pairs may remain descriptive/non-computable under that procedure. Completion of dispatch is not 200 successful training runs.

Only synthetic control-flow/retention/error-classification/export/restore and packaging tests were run locally. No actual training, probes, calibration, model evaluation or statistical analysis launched. New v2 Kaggle execution remains unverified.
"""


def main():
    out = Path("outputs/cifar10-2of3-continuation-v2")
    out.mkdir(parents=True, exist_ok=True)
    source = Path("scripts/continue_numerical_failures_v2.py").read_text()
    old = runpy.run_path("scripts/package_failure_continuation.py")
    cell = old["cell"](source)
    cell = cell.replace("# Continue CIFAR-10 MAIN 2/3 without retrying the ONE recorded divergent run.",
                        "# V2: continue CIFAR-10 MAIN 2/3; retain confirmed training divergences, stop other errors.")
    cell = cell.replace('patch = work/"continue_known_failure.py"', 'patch = work/"continue_numerical_failures_v2.py"')
    cell = cell.replace('print("Do not retry the retained divergence. If all other jobs finished: 199 completed, 1 failed, 0 pending.")',
                        'print("If no further divergence: 198 completed, 2 failed, 0 pending. Failures stay failed.")')
    ast.parse(cell)
    embedded = next(ast.literal_eval(n.value) for n in ast.parse(cell).body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="PATCH_SOURCE")
    if embedded != source: raise ValueError("Cell embedding changed source")
    (out/"CONTINUE_CELL_V2.txt").write_text(cell)
    (out/"continue_numerical_failures_v2.py").write_text(source)
    (out/"QUICKSTART.md").write_text(GUIDE)
    nb = dict(nbformat=4,nbformat_minor=5,metadata={},cells=[
        dict(cell_type="markdown",id="info-v2",metadata={},source=["# Copy this V2 cell into your EXISTING CIFAR-10 MAIN 2/3 notebook\nDo not launch the old continuation cell. See QUICKSTART.md.\n"]),
        dict(cell_type="code",id="continue-v2",metadata={},execution_count=None,outputs=[],source=cell.splitlines(keepends=True))])
    (out/"copy_continuation_v2.ipynb").write_text(json.dumps(nb,indent=1))
    target=out/"cifar10-2of3-continuation-v2.zip"
    if target.exists(): raise FileExistsError(target)
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("CONTINUE_CELL_V2.txt","continue_numerical_failures_v2.py","QUICKSTART.md","copy_continuation_v2.ipynb"):
            z.write(out/name,name)
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),training_launched=False)))


if __name__ == "__main__": main()
