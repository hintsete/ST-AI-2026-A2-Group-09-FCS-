"""Operational wrapper only; executes unchanged frozen whole-run entry points."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from fcs.revision import final_design as d, final_benchmark as b


@lru_cache(maxsize=2)
def assignments(phase):
    plan = d.plan(phase)
    result = {task: [] for task in d.TASKS}
    for index in range(120):
        specs = d.shard(plan, index, 120)
        result[specs[0]["task"]].append((index, specs))
    return result


def assignment(task, number, phase="main"):
    if task not in d.TASKS or not 1 <= number <= 60:
        raise ValueError("task must be cifar10/femnist and shard must be 1..60")
    return assignments(phase)[task][number - 1]


def execute(bundle, root, task, number, phase, hours, enabled):
    if not enabled:
        raise RuntimeError("Explicit --start required")
    if not 0 < hours <= 12:
        raise ValueError("hours must be in (0,12]")
    bundle, root = Path(bundle).resolve(), Path(root).resolve()
    if root == bundle or bundle in root.parents:
        raise ValueError("Results must be outside immutable bundle")
    manifest = d.verify_bundle(bundle)
    index, specs = assignment(task, number, phase)
    pre = b.preflight(bundle, "cuda")
    who = dict(bundle_identity=manifest["identity"], phase=phase,
               shard_index=index, num_shards=120, specs=specs,
               operational_controller_sha256=d.sha(Path(__file__)),
               environment_key=b.environment_key(pre["environment"]))
    if root.exists():
        if d.read(root / "study_manifest.json") != who:
            raise ValueError("Existing shard source/plan/environment mismatch")
    else:
        root.mkdir(parents=True)
        d.write(root / "study_manifest.json", who)
    lock = root / "execution.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(dict(pid=os.getpid(), started=time.time()), stream)
    started = time.monotonic()
    target = root.parent / (root.name + "-latest.zip")
    try:
        for name in ("bundle_manifest.json", "config.json", "plan-main.json",
                     "plan-ablation.json", "SCIENTIFIC_PROTOCOL.md", "STATISTICAL_PROTOCOL.md"):
            dest = root / "frozen_inputs" / name
            dest.parent.mkdir(exist_ok=True)
            if dest.exists() and d.sha(dest) != d.sha(bundle / name):
                raise ValueError("Frozen input changed")
            if not dest.exists():
                shutil.copyfile(bundle / name, dest)
        d.write(root / "session_environment.json", pre)
        b.export(root, target, internal=True)
        for spec in specs:
            _, done = b.output_status(root, specs)
            for folder in done.values():
                b.validate_completion(folder, manifest["identity"])
            if spec["run_id"] in done:
                continue
            if time.monotonic() - started > hours * 3600 - 180:
                print("Session budget: save ZIP and resume this same shard.", flush=True)
                break
            if shutil.disk_usage(root).free < max(2 * 1024**3, target.stat().st_size + 512 * 1024**2):
                raise RuntimeError("Insufficient export headroom; save existing ZIP")
            run = root / "runs" / spec["run_id"]
            run.mkdir(parents=True, exist_ok=True)
            folder = run / f"attempt-{len(list(run.glob('attempt-*'))) + 1:03d}"
            folder.mkdir()
            d.write(folder / "status.json", dict(state="incomplete", rounds_complete=0,
                                                 reason="unsealed whole-run attempt"))
            command = [sys.executable, "-m", "fcs.revision.final_benchmark", "one",
                       "--bundle", str(bundle), "--output", str(folder), "--device", "cuda",
                       "--run-id", spec["run_id"]]
            print("START", spec["run_id"], flush=True)
            began = time.perf_counter()
            child = subprocess.Popen(command, cwd=bundle, env={**os.environ, "PYTHONPATH": str(bundle / "src")})
            try:
                code = child.wait(timeout=max(1, hours * 3600 - (time.monotonic() - started) - 60))
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                d.write(folder / "status.json", dict(state="incomplete", reason="interrupted; same frozen run restarts"))
                raise
            if code:
                d.write(folder / "status.json", dict(state="failed", returncode=code))
                raise RuntimeError("Run failed; no automatic skip or seed replacement")
            b.seal_attempt(folder, time.perf_counter() - began)
            b.validate_completion(folder, manifest["identity"])
            b.export(root, target, internal=True)
            print(json.dumps(b.estimate(root, specs)), flush=True)
    finally:
        lock.unlink()
        b.export(root, target)
    counts, _ = b.output_status(root, specs)
    print(json.dumps(dict(**counts, shard_complete=counts["completed"] == len(specs), archive=str(target))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=d.TASKS, required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--phase", choices=("main", "ablation"), default="main")
    p.add_argument("--hours", type=float, default=3)
    p.add_argument("--start", action="store_true")
    a = p.parse_args()
    execute(a.bundle, a.output, a.task, a.shard, a.phase, a.hours, a.start)


if __name__ == "__main__":
    main()
