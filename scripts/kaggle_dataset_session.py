"""Automatic per-dataset orchestration around the unchanged manual whole-run wrapper."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import time
import zipfile

from fcs.revision import final_design as d, final_benchmark as b
from fcs.revision.kaggle_io import inventory, member

KIND = "cached-abc-dataset-results-v1"


def numbers(piece):
    try:
        part, total = map(int, piece.split("/"))
    except (ValueError, AttributeError):
        raise ValueError("STUDY_SHARD must be '1/1', or e.g. '1/3'") from None
    if not 1 <= part <= total <= 60:
        raise ValueError("Require 1 <= part <= total <= 60")
    return list(range(1, 61))[part - 1::total]


def name(task, phase, number):
    return f"{task}-{phase}-shard-{number:02d}"


def expected(bundle, task, phase, piece, helper):
    plan = d.plan(phase)
    selected = numbers(piece)
    module = runpy.run_path(str(helper))
    specs = [s for n in selected for s in module["assignment"](task, n, phase)[1]]
    assert all(s in plan and s["task"] == task for s in specs)
    return dict(controller=KIND, bundle_identity=d.verify_bundle(bundle)["identity"],
                task=task, phase=phase, study_shard=piece, numbers=selected, specs=specs,
                dataset_controller_sha256=d.sha(Path(__file__)),
                whole_run_wrapper_sha256=d.sha(helper))


def progress(root, validate=True):
    root = Path(root)
    meta = d.read(root / "AUTO_SESSION_MANIFEST.json")
    counts = dict(total=len(meta["specs"]), completed=0, failed=0, incomplete=0, running=0, pending=0)
    groups = []
    for number in meta["numbers"]:
        folder = root / name(meta["task"], meta["phase"], number)
        specs = [s for s in meta["specs"] if s["run_id"] in {
            x["run_id"] for x in (d.read(folder / "study_manifest.json")["specs"] if folder.exists() else [])}]
        if not folder.exists():
            # Every group has ten main methods or five extra ablations.
            counts["pending"] += 10 if meta["phase"] == "main" else 5
            continue
        who = d.read(folder / "study_manifest.json")
        if who["bundle_identity"] != meta["bundle_identity"] or specs != who["specs"]:
            raise ValueError("Unfrozen/wrong dataset shard")
        c, done = b.output_status(folder, specs)
        if validate:
            for path in done.values(): b.validate_completion(path, meta["bundle_identity"])
        for key in counts:
            if key != "total": counts[key] += c.get(key, 0)
        groups.append(dict(number=number, completed=c["completed"], expected=len(specs)))
    return dict(**counts, dataset=meta["task"], study_shard=meta["study_shard"],
                complete=counts["completed"] == counts["total"], groups=groups)


def export(root):
    """Pack only latest individual-shard ZIPs, never recursively pack old exports."""
    root = Path(root)
    meta = d.read(root / "AUTO_SESSION_MANIFEST.json")
    p = progress(root)
    d.write(root / "progress.json", p)
    paths = [root / "AUTO_SESSION_MANIFEST.json", root / "progress.json", root / "environment.json"]
    paths += [root / (name(meta["task"], meta["phase"], n) + "-latest.zip") for n in meta["numbers"]]
    files = {f.name: d.sha(f) for f in paths if f.exists()}
    target = root.parent / f"{meta['phase']}-output-{meta['task']}-{meta['study_shard'].replace('/', 'of')}.zip"
    temp = target.with_suffix(".writing.zip")
    required = target.stat().st_size if target.exists() else 0
    if shutil.disk_usage(root).free < max(1024**3, required + 128 * 1024**2):
        raise RuntimeError("Insufficient space for cumulative export; preserve existing saved outputs")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for filename in files: z.write(root / filename, filename)
        z.writestr("EXPORT_MANIFEST.json", json.dumps(dict(kind=KIND, identity=meta["bundle_identity"], files=files), indent=2))
    os.replace(temp, target)
    print(json.dumps({**p, "archive": str(target)}), flush=True)
    return target


def prepare(bundle, root, task, phase, piece, helper, inputs):
    root, bundle = Path(root).resolve(), Path(bundle).resolve()
    if root == bundle or bundle in root.parents:
        raise ValueError("Outputs must be outside immutable bundle")
    wanted = expected(bundle, task, phase, piece, helper)
    pre = b.preflight(bundle, "cuda")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "execution.lock").exists(): raise RuntimeError("Active/stale controller lock; do not auto-reclaim")
    mf = root / "AUTO_SESSION_MANIFEST.json"
    if mf.exists() and d.read(mf) != wanted: raise ValueError("Different dataset/session/source selection")
    sources = []
    prefix = f"{phase}-output-{task}-{piece.replace('/', 'of')}"
    for path in Path(inputs).rglob("*.zip"):
        if not path.name.startswith(prefix): continue
        with zipfile.ZipFile(path) as z:
            if "EXPORT_MANIFEST.json" not in z.namelist(): continue
            m = json.loads(z.read("EXPORT_MANIFEST.json"))
        if m.get("kind") != KIND: raise ValueError("Old/incompatible result format; keep historical outputs separately")
        sources.append(path)
    # A saved notebook output normally contains the ZIP. Also accept Kaggle-extracted output.
    if not sources:
        for path in Path(inputs).rglob("AUTO_SESSION_MANIFEST.json"):
            if d.read(path) == wanted and (path.parent / "EXPORT_MANIFEST.json").exists(): sources.append(path.parent)
    tokens = set()
    for source in sources:
        inv = inventory(source)
        token = d.digest(inv)
        if token in tokens: continue
        if tokens: raise ValueError("Attach only the LATEST output for this notebook; multiple distinct snapshots found")
        tokens.add(token)
        if inv["identity"] != wanted["bundle_identity"]: raise ValueError("Wrong frozen bundle identity")
        def read(filename):
            if source.is_dir(): return (source / filename).read_bytes()
            with zipfile.ZipFile(source) as z: return z.read(filename)
        if json.loads(read("AUTO_SESSION_MANIFEST.json")) != wanted: raise ValueError("Incompatible previous session")
        allowed = {"AUTO_SESSION_MANIFEST.json", "progress.json", "environment.json"} | {
            name(task, phase, n) + "-latest.zip" for n in wanted["numbers"]}
        if not set(inv["files"]) <= allowed: raise ValueError("Unexpected result files")
        for filename, digest in inv["files"].items():
            member(filename)
            dest = root / filename
            if dest.exists():
                if filename == "progress.json": continue  # rebuilt from individual observations
                if d.sha(dest) != digest: raise ValueError("Conflicting saved/current evidence; do not overwrite")
            else:
                if source.is_dir(): shutil.copyfile(source / filename, dest)
                else:
                    with zipfile.ZipFile(source) as z, z.open(filename) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        print("Restored saved Kaggle output:", source, flush=True)
    d.write(mf, wanted)
    envpath = root / "environment.json"
    if envpath.exists() and b.environment_key(d.read(envpath)["environment"]) != b.environment_key(pre["environment"]):
        raise ValueError("Hardware/software changed; refusing silent pooling")
    d.write(envpath, pre)
    for n in wanted["numbers"]:
        folder = root / name(task, phase, n)
        archive = folder.with_name(folder.name + "-latest.zip")
        if archive.exists() and not folder.exists(): b.restore(archive, folder)
    export(root)
    return progress(root)


def execute(bundle, root, helper, hours, enabled):
    if not enabled: raise RuntimeError("RUN_EXPERIMENTS must explicitly be True")
    if not 0 < hours <= 12: raise ValueError("MAX_HOURS must be in (0,12]")
    root = Path(root)
    meta = d.read(root / "AUTO_SESSION_MANIFEST.json")
    if expected(bundle, meta["task"], meta["phase"], meta["study_shard"], helper) != meta:
        raise ValueError("Source/selection changed")
    module = runpy.run_path(str(helper))
    lock = root / "execution.lock"
    fd = os.open(lock, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream: json.dump(dict(pid=os.getpid(), started=time.time()), stream)
    started = time.monotonic()
    reserve = 180.0
    try:
        for n in meta["numbers"]:
            p = progress(root)
            complete = next((g["completed"] == g["expected"] for g in p["groups"] if g["number"] == n), False)
            if complete: continue
            remaining = hours * 3600 - (time.monotonic() - started) - reserve
            if remaining < 180:
                print("Clean session-budget stop. Next saved version resumes automatically.", flush=True)
                break
            folder = root / name(meta["task"], meta["phase"], n)
            try:
                module["execute"](bundle, folder, meta["task"], n, meta["phase"], remaining / 3600, True)
            except subprocess.TimeoutExpired:
                print("Session budget exhausted; incomplete whole run retained for restart.", flush=True)
                break
            finally:
                before = time.monotonic()
                export(root)
                reserve = max(180., 2 * (time.monotonic() - before))
            if not all(g["completed"] == g["expected"] for g in progress(root)["groups"] if g["number"] == n): break
    finally:
        lock.unlink()
        export(root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "start", "status", "export"))
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--helper", type=Path, required=True)
    p.add_argument("--task", choices=d.TASKS, required=True)
    p.add_argument("--phase", choices=("main", "ablation"), default="main")
    p.add_argument("--study-shard", default="1/1")
    p.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--hours", type=float, default=9)
    p.add_argument("--start", action="store_true")
    a = p.parse_args()
    if a.action == "prepare": result = prepare(a.bundle, a.root, a.task, a.phase, a.study_shard, a.helper, a.inputs)
    elif a.action == "start": result = execute(a.bundle, a.root, a.helper, a.hours, a.start)
    elif a.action == "export": result = str(export(a.root))
    else: result = progress(a.root)
    print(json.dumps(result), flush=True)


if __name__ == "__main__": main()
