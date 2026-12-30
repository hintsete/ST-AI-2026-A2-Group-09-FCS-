"""Explicit operational amendment: retain one observed failure, dispatch other jobs.

Original scientific bundle and both original controller files remain unchanged.
The in-memory dispatch overlay and its source are recorded in future exports.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from fcs.revision import final_design as d, final_benchmark as b

FAILED_ID = "cifar10-a0.5-d0.3-b10-abc_cached"
AMENDMENT = "CONTINUATION_AMENDMENT.json"
CODE = "CONTINUE_REMAINING.py"
SCOPE = "retain-cifar10-b10-observed-divergence-v1"


def once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("Controller template differs; refusing an unverified overlay")
    return text.replace(old, new)


def main_identity(root):
    meta = d.read(Path(root) / "AUTO_SESSION_MANIFEST.json")
    if (meta["task"], meta["phase"], meta["study_shard"]) != ("cifar10", "main", "2/3"):
        raise ValueError("This continuation is ONLY for CIFAR-10 MAIN piece 2/3")
    if len(meta["specs"]) != 200 or FAILED_ID not in {s["run_id"] for s in meta["specs"]}:
        raise ValueError("Unexpected original 200-run plan")
    return meta


def record_failure(root, auto, helper):
    root = Path(root)
    meta = main_identity(root)
    for source, key in ((auto, "dataset_controller_sha256"), (helper, "whole_run_wrapper_sha256")):
        if d.sha(source) != meta[key]: raise ValueError("Original controller identity differs")
    runs = list(root.glob(f"*/runs/{FAILED_ID}"))
    if len(runs) != 1: raise ValueError("Expected one retained failed run directory")
    attempts = sorted(runs[0].glob("attempt-*"))
    if not attempts or any(d.read(p / "status.json").get("state") == "completed" for p in attempts):
        raise ValueError("Missing failure or competing completion; do not choose outcomes")
    latest = attempts[-1]
    status = d.read(latest / "status.json")
    if status.get("state") != "failed" or status.get("returncode") != 1:
        raise ValueError("Known failure status changed")
    evidence = dict(run_id=FAILED_ID, run_folder=runs[0].relative_to(root).as_posix(),
                    failed_attempt=latest.relative_to(root).as_posix(), artifact_hashes=d.hashes(runs[0]))
    path = root / AMENDMENT
    if path.exists():
        record = d.read(path)
        if (record["scope"] != SCOPE or record["failure_evidence"] != evidence
                or record["overlay_sha256"] != d.sha(Path(__file__))):
            raise ValueError("Recorded amendment/failure evidence differs; do not overwrite")
    else:
        record = dict(scope=SCOPE, recorded_utc=datetime.now(timezone.utc).isoformat(),
            authorization="User requested execution of the other 138 planned jobs after diagnosing divergence",
            observed_console_error="fcs.revision.tasks.Diverged: training diverged for client_047; lower the learning rate",
            failure_evidence=evidence, original_bundle_identity=meta["bundle_identity"],
            original_auto_sha256=d.sha(auto), original_helper_sha256=d.sha(helper),
            overlay_sha256=d.sha(Path(__file__)),
            policy="Retain this one failed run as failed; do not retry, replace seed or mark completed. New failures stop.",
            scientific_changes=False, statistical_families_changed=False,
            inference_note="Missing full-method observation remains missing; no zero imputation, replacement or hidden family reduction")
        d.write(path, record)
    (root / CODE).write_bytes(Path(__file__).read_bytes())
    return record


def build_overlay(auto, helper, root):
    """Validate old identities first; preserve them as BASE identities, not overlay IDs."""
    auto, helper, root = Path(auto), Path(helper), Path(root)
    base_auto, base_helper = auto.read_text(), helper.read_text()
    helper_text = once(base_helper, '            if spec["run_id"] in done:\n                continue',
        '            if spec["run_id"] in done:\n                continue\n'
        '            if _retain_known(root, spec):\n'
        '                print("RETAINED FAILED (not completed):", spec["run_id"], flush=True)\n'
        '                continue')
    helper_text = once(helper_text, '        d.write(root / "session_environment.json", pre)\n        b.export(root, target, internal=True)',
        '        d.write(root / "session_environment.json", pre)\n        _annotate_group(root)\n        b.export(root, target, internal=True)')
    auto_text = once(base_auto, 'module = runpy.run_path(str(helper))',
                     'module = _load_helper()', count=2)
    auto_text = once(auto_text,
        'complete = next((g["completed"] == g["expected"] for g in p["groups"] if g["number"] == n), False)',
        'complete = _resolved(root, n)')
    auto_text = once(auto_text,
        'if not all(g["completed"] == g["expected"] for g in progress(root)["groups"] if g["number"] == n): break',
        'if not _resolved(root, n): break')
    auto_text = once(auto_text,
        'paths = [root / "AUTO_SESSION_MANIFEST.json", root / "progress.json", root / "environment.json"]',
        'paths = [root / "AUTO_SESSION_MANIFEST.json", root / "progress.json", root / "environment.json", root / "CONTINUATION_AMENDMENT.json", root / "CONTINUE_REMAINING.py"]')
    auto_text = once(auto_text,
        'allowed = {"AUTO_SESSION_MANIFEST.json", "progress.json", "environment.json"}',
        'allowed = {"AUTO_SESSION_MANIFEST.json", "progress.json", "environment.json", "CONTINUATION_AMENDMENT.json", "CONTINUE_REMAINING.py"}')
    scope = {"__name__": "continuation_base_overlay", "__file__": str(auto)}
    def retained(group, spec):
        if spec["run_id"] != FAILED_ID: return False
        record = d.read(root / AMENDMENT)
        run = root / record["failure_evidence"]["run_folder"]
        if run.parent.parent.resolve() != Path(group).resolve(): raise ValueError("Wrong failure group")
        if d.hashes(run) != record["failure_evidence"]["artifact_hashes"]:
            raise ValueError("Retained failure artifacts changed")
        return True
    def annotate(group):
        (Path(group) / AMENDMENT).write_bytes((root / AMENDMENT).read_bytes())
        (Path(group) / CODE).write_bytes(Path(__file__).read_bytes())
    def load_helper():
        module = {"__name__": "continuation_helper_overlay", "__file__": str(helper),
                  "_retain_known": retained, "_annotate_group": annotate}
        exec(compile(helper_text, str(helper), "exec"), module)
        return module
    def resolved(folder, number):
        meta = main_identity(folder)
        group = Path(folder) / scope["name"](meta["task"], meta["phase"], number)
        if not group.exists(): return False
        specs = d.read(group / "study_manifest.json")["specs"]
        counts, done = b.output_status(group, specs)
        allowed = sum(retained(group, spec) for spec in specs if spec["run_id"] not in done)
        return counts["completed"] + allowed == len(specs) and counts["failed"] == allowed
    scope.update(_load_helper=load_helper, _resolved=resolved)
    exec(compile(auto_text, str(auto), "exec"), scope)
    original_progress = scope["progress"]
    def progress(folder, validate=True):
        p = original_progress(folder, validate)
        p["retained_failed_run_ids"] = [FAILED_ID]
        p["planned_jobs_exhausted"] = (p["pending"] == p["running"] == p["incomplete"] == 0
                                        and p["failed"] == 1 and p["completed"] == p["total"] - 1)
        return p
    scope["progress"] = progress
    return scope


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--auto", type=Path, required=True)
    p.add_argument("--helper", type=Path, required=True)
    p.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--hours", type=float, default=3)
    p.add_argument("--restore", action="store_true")
    p.add_argument("--start", action="store_true")
    a = p.parse_args()
    # Pin to the exact originally delivered controllers, including in a new session.
    expected_auto = "107c018e486447795812d4bba339ba34537cd37c317b3eb216945f7cab913ed5"
    expected_helper = "9b8fc600c0392d7f1552405361c1e54221eea5f260dd7a441fe478c828a79d80"
    if d.sha(a.auto) != expected_auto or d.sha(a.helper) != expected_helper:
        raise ValueError("Not the original delivered main controller; no source checks bypassed")
    overlay = build_overlay(a.auto, a.helper, a.root)
    if a.restore:
        overlay["prepare"](a.bundle, a.root, "cifar10", "main", "2/3", a.helper, a.inputs)
    if not (a.root / "AUTO_SESSION_MANIFEST.json").exists():
        raise RuntimeError("Original results missing. Restore saved 2of3 output first; do not start a fresh matrix")
    if (a.root / "execution.lock").exists() or any(a.root.glob("*/execution.lock")):
        raise RuntimeError("Writer/stale lock exists. Do not delete it or start duplicate workers")
    record_failure(a.root, a.auto, a.helper)
    before = overlay["progress"](a.root)
    print(json.dumps({"before": before, "policy": "Only this known divergence retained; other failures stop"}), flush=True)
    overlay["export"](a.root)
    if not a.start:
        print("Validation/amendment/export complete; no training requested", flush=True)
        return
    overlay["execute"](a.bundle, a.root, a.helper, a.hours, True)
    print(json.dumps({"after": overlay["progress"](a.root)}), flush=True)


if __name__ == "__main__": main()
