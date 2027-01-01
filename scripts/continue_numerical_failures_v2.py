"""Recorded numerical-failure continuation for CIFAR-10 MAIN 2/3 only.

No original controller or scientific bundle files are modified. The explicit
in-memory dispatch overlay and failure registry are exported as extra evidence.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from fcs.revision import final_design as d, final_benchmark as b

KNOWN = {
    "cifar10-a0.5-d0.3-b10-abc_cached": "Diverged: training diverged for client_047; lower the learning rate",
    "cifar10-a0.5-d0.3-b13-fedcsga": "Diverged: training diverged for client_006; lower the learning rate",
}
SCOPE = "retain-explicit-training-divergence-cifar10-main-2of3-v2"
AMENDMENT = "CONTINUATION_NUMERICAL_V2.json"
CODE = "CONTINUE_NUMERICAL_V2.py"
LEGACY = ("CONTINUATION_AMENDMENT.json", "CONTINUE_REMAINING.py")
AUTO_SHA = "107c018e486447795812d4bba339ba34537cd37c317b3eb216945f7cab913ed5"
HELPER_SHA = "9b8fc600c0392d7f1552405361c1e54221eea5f260dd7a441fe478c828a79d80"


def once(text, old, new, count=1):
    if text.count(old) != count: raise ValueError("Unexpected base controller; overlay not applied")
    return text.replace(old, new)


def confirmed_divergence(status, code):
    error = status.get("error")
    return (code == 1 and status.get("state") == "failed" and isinstance(error, str)
            and error.startswith("Diverged(") and "training diverged for client_" in error)


class Continuation:
    def __init__(self, auto, helper, root):
        self.auto, self.helper, self.root = Path(auto), Path(helper), Path(root)
        if d.sha(self.auto) != AUTO_SHA or d.sha(self.helper) != HELPER_SHA:
            raise ValueError("Original controller identities differ; no integrity checks bypassed")
        self.record = None

    def identity(self):
        m = d.read(self.root / "AUTO_SESSION_MANIFEST.json")
        if (m["task"], m["phase"], m["study_shard"], len(m["specs"])) != ("cifar10", "main", "2/3", 200):
            raise ValueError("This amendment is only for the existing CIFAR-10 MAIN 2/3 plan")
        if m["dataset_controller_sha256"] != AUTO_SHA or m["whole_run_wrapper_sha256"] != HELPER_SHA:
            raise ValueError("Original manifest identity differs")
        return m

    def save(self):
        d.write(self.root / AMENDMENT, self.record)
        (self.root / CODE).write_bytes(Path(__file__).read_bytes())

    def verify_entry(self, entry):
        run = self.root / entry["run_folder"]
        if d.hashes(run) != entry["artifact_hashes"]:
            raise ValueError("Retained failed artifacts changed or are missing")
        return run

    def register(self, run_id, reason, origin):
        if run_id not in {s["run_id"] for s in self.identity()["specs"]}:
            raise ValueError("Failure outside the original plan")
        if run_id in self.record["failures"]:
            self.verify_entry(self.record["failures"][run_id])
            return
        runs = list(self.root.glob(f"*/runs/{run_id}"))
        if len(runs) != 1: raise ValueError("Missing/ambiguous failed run")
        attempts = sorted(runs[0].glob("attempt-*"))
        if not attempts or any(d.read(p / "status.json").get("state") == "completed" for p in attempts):
            raise ValueError("Missing failure or competing successful retry")
        state = d.read(attempts[-1] / "status.json")
        if state.get("state") != "failed" or state.get("returncode") != 1:
            raise ValueError("Failure status differs from the confirmed evidence")
        self.record["failures"][run_id] = dict(run_folder=runs[0].relative_to(self.root).as_posix(),
            latest_attempt=attempts[-1].name, artifact_hashes=d.hashes(runs[0]),
            classification="numerical_training_divergence", evidence_origin=origin,
            observed_error=reason, recorded_utc=datetime.now(timezone.utc).isoformat())
        self.save()

    def bootstrap(self):
        m = self.identity()
        if (self.root / LEGACY[0]).exists():
            old = d.read(self.root / LEGACY[0])
            evidence = old.get("failure_evidence")
            if evidence and d.hashes(self.root / evidence["run_folder"]) != evidence["artifact_hashes"]:
                raise ValueError("Previously anchored failed evidence changed")
            if (self.root / LEGACY[1]).exists() and d.sha(self.root / LEGACY[1]) != old.get("overlay_sha256"):
                raise ValueError("Prior continuation source changed")
        path = self.root / AMENDMENT
        if path.exists():
            self.record = d.read(path)
            if self.record["scope"] != SCOPE or self.record["overlay_sha256"] != d.sha(Path(__file__)):
                raise ValueError("Different numerical-continuation revision; do not overwrite")
            for entry in self.record["failures"].values(): self.verify_entry(entry)
        else:
            self.record = dict(scope=SCOPE, recorded_utc=datetime.now(timezone.utc).isoformat(),
                authorization="User requested remaining jobs after two console-confirmed numerical divergences",
                original_bundle_identity=m["bundle_identity"], original_auto_sha256=AUTO_SHA,
                original_helper_sha256=HELPER_SHA, overlay_sha256=d.sha(Path(__file__)),
                prior_amendment_hashes={n:d.sha(self.root/n) for n in LEGACY if (self.root/n).exists()},
                policy="Retain verified training Diverged failures, never retry/replace/count completed; all other errors stop",
                scientific_changes=False, statistical_families_changed=False, failures={})
        for run_id, error in KNOWN.items(): self.register(run_id, error, "user-provided original child console traceback")
        self.save()

    def retained(self, group, spec):
        if self.record is None or spec["run_id"] not in self.record["failures"]: return False
        run = self.verify_entry(self.record["failures"][spec["run_id"]])
        if run.parent.parent.resolve() != Path(group).resolve(): raise ValueError("Failure belongs to another group")
        return True

    def new_numerical(self, group, spec, folder, status, code):
        if not confirmed_divergence(status, code): return False
        if Path(folder).parent != Path(group) / "runs" / spec["run_id"]:
            raise ValueError("Failure path/identity mismatch")
        self.register(spec["run_id"], status["error"], "original child failed status before parent overwrite")
        print("RETAINED NUMERICAL FAILURE (not completed):", spec["run_id"], status["error"], flush=True)
        return True

    def annotate(self, group):
        for filename in (AMENDMENT, CODE):
            (Path(group) / filename).write_bytes((self.root / filename).read_bytes())

    def overlay(self):
        helper_text = once(self.helper.read_text(), '            if spec["run_id"] in done:\n                continue',
            '            if spec["run_id"] in done:\n                continue\n'
            '            if _retain_known(root, spec):\n'
            '                print("RETAINED FAILED (not completed):", spec["run_id"], flush=True)\n'
            '                continue')
        helper_text = once(helper_text,
            '        d.write(root / "session_environment.json", pre)\n        b.export(root, target, internal=True)',
            '        d.write(root / "session_environment.json", pre)\n        _annotate_group(root)\n        b.export(root, target, internal=True)')
        helper_text = once(helper_text,
            '            if code:\n                d.write(folder / "status.json", dict(state="failed", returncode=code))\n                raise RuntimeError("Run failed; no automatic skip or seed replacement")',
            '            if code:\n'
            '                child_status = d.read(folder / "status.json")\n'
            '                d.write(folder / "status.json", {**child_status, "state":"failed", "returncode":code})\n'
            '                if _new_numerical(root, spec, folder, child_status, code):\n'
            '                    _annotate_group(root)\n'
            '                    b.export(root, target, internal=True)\n'
            '                    continue\n'
            '                raise RuntimeError("Non-numerical or unclassified run failure; evidence preserved, stopping")')
        text = once(self.auto.read_text(), 'module = runpy.run_path(str(helper))', 'module = _load_helper()', count=2)
        text = once(text,
            'complete = next((g["completed"] == g["expected"] for g in p["groups"] if g["number"] == n), False)',
            'complete = _resolved(root, n)')
        text = once(text,
            'if not all(g["completed"] == g["expected"] for g in progress(root)["groups"] if g["number"] == n): break',
            'if not _resolved(root, n): break')
        all_sidecars = (*LEGACY, AMENDMENT, CODE)
        old_paths = 'paths = [root / "AUTO_SESSION_MANIFEST.json", root / "progress.json", root / "environment.json"]'
        text = once(text, old_paths, old_paths[:-1] + ', ' + ', '.join(f'root / {n!r}' for n in all_sidecars) + ']')
        old_allowed = 'allowed = {"AUTO_SESSION_MANIFEST.json", "progress.json", "environment.json"}'
        text = once(text, old_allowed, old_allowed[:-1] + ', ' + ', '.join(repr(n) for n in all_sidecars) + '}')
        scope = {"__name__":"numerical_continuation_base_overlay", "__file__":str(self.auto)}
        def load_helper():
            module = dict(__name__="numerical_helper_overlay", __file__=str(self.helper),
                _retain_known=self.retained, _new_numerical=self.new_numerical, _annotate_group=self.annotate)
            exec(compile(helper_text, str(self.helper), "exec"), module)
            return module
        def resolved(root, number):
            m = self.identity()
            group = Path(root) / scope["name"](m["task"], m["phase"], number)
            if not group.exists(): return False
            specs = d.read(group / "study_manifest.json")["specs"]
            counts, done = b.output_status(group, specs)
            retained = sum(self.retained(group, s) for s in specs if s["run_id"] not in done)
            return counts["completed"] + retained == len(specs) and counts["failed"] == retained
        scope.update(_load_helper=load_helper, _resolved=resolved)
        exec(compile(text, str(self.auto), "exec"), scope)
        base_progress = scope["progress"]
        def progress(root, validate=True):
            p = base_progress(root, validate)
            failures = sorted(self.record["failures"]) if self.record else []
            p["retained_failed_run_ids"] = failures
            p["planned_jobs_exhausted"] = (p["pending"] == p["running"] == p["incomplete"] == 0
                and p["failed"] == len(failures) and p["completed"] + p["failed"] == p["total"])
            return p
        scope["progress"] = progress
        return scope


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "root", "auto", "helper"): p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--hours", type=float, default=3)
    p.add_argument("--restore", action="store_true")
    p.add_argument("--start", action="store_true")
    a = p.parse_args()
    engine = Continuation(a.auto, a.helper, a.root)
    scope = engine.overlay()
    if a.restore: scope["prepare"](a.bundle, a.root, "cifar10", "main", "2/3", a.helper, a.inputs)
    if not (a.root / "AUTO_SESSION_MANIFEST.json").exists(): raise RuntimeError("Restore the existing 2of3 output; do not start over")
    if (a.root / "execution.lock").exists() or any(a.root.glob("*/execution.lock")):
        raise RuntimeError("Active/stale writer lock; do not delete or launch duplicate workers")
    engine.bootstrap()
    print(json.dumps({"before":scope["progress"](a.root),"policy":engine.record["policy"]}), flush=True)
    scope["export"](a.root)
    if a.start: scope["execute"](a.bundle, a.root, a.helper, a.hours, True)
    print(json.dumps({"after":scope["progress"](a.root)}), flush=True)


if __name__ == "__main__": main()
