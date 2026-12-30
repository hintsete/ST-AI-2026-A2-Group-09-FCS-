"""Final benchmark design and training-free integrity/packaging primitives."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

TASKS = ("cifar10", "femnist")
ALPHAS = (.1, .5)
DROPOUTS = (.3,)
MAIN = ("abc_cached", "random", "fedcs", "oort", "powd", "fedfair3", "fedcsga", "rbcsf", "longfed", "divfl")
ABLATIONS = ("abc_fresh", "abc_zero_coverage", "cached_greedy", "cached_invitation", "cached_reject")
VERSION = "cached-abc-kaggle-offline-v4"
SEED_DOMAIN = "cached-abc-final-evaluation-v2"
TOL = 1e-12
SHARD_CPU_WEIGHTS = {"cifar10":850., "femnist":375.}  # rounded p29005 CPU upper task observations; NOT GPU forecasts


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    def finite(text):
        value=float(text)
        if not math.isfinite(value):raise ValueError("nonfinite JSON number")
        return value
    return json.loads(Path(path).read_text(), parse_float=finite, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        name = f.name
    os.replace(name, path)


def seed(*parts):
    # Same established stable helper, imported without model/training code.
    from ..reproducibility import keyed_seed
    return keyed_seed(SEED_DOMAIN, *parts)


def partition_id(alpha, block):
    if alpha not in ALPHAS or not 1 <= block <= 30:
        raise ValueError("not a frozen partition cell")
    return 42000 + 100 * ALPHAS.index(alpha) + block


def domains(task, alpha, block, dropout):
    if dropout not in DROPOUTS:raise ValueError("unknown frozen dropout condition")
    common = {d: seed(task, alpha, block, d) for d in ("partition", "model", "traces", "upload", "shuffle", "probe", "policy", "reference")}
    # Common tier assignment and potential uniforms across means; only delta's
    # probability thresholds change. Assignment and outcome are separate domains.
    common.update({d: seed(task, alpha, block, d) for d in ("dropout_tiers", "dropout")})
    return common


def plan(phase):
    methods = MAIN if phase == "main" else ABLATIONS if phase == "ablation" else None
    if methods is None:
        raise ValueError("phase must be main or ablation")
    result = []
    for b in range(1, 31):
        for alpha in ALPHAS:
            for task in TASKS:
                for dropout in DROPOUTS:
                    order = methods[(b - 1) % len(methods):] + methods[:(b - 1) % len(methods)]
                    for method in order:
                        result.append(dict(phase=phase, task=task, alpha=alpha, block=b,
                            partition=partition_id(alpha, b), dropout=dropout, pressure="moderate", arm=method, method=method,
                            seeds=domains(task, alpha, b, dropout),
                            run_id=f"{task}-a{alpha:g}-d{dropout:g}-b{b:02d}-{method}"))
    assert len(result) == len({r["run_id"] for r in result}) == (1200 if phase == "main" else 600)
    return result


def shard(specs, index, count):
    if not 1 <= count <= 120 or not 0 <= index < count:
        raise ValueError("0 <= SHARD_INDEX < NUM_SHARDS <= 120 required")
    # Whole task/alpha/block groups keep methods and all dropout conditions together.
    # Fixed longest-processing-time assignment uses historical CPU task proxies;
    # never rebalance from completion status or observed evaluation outcomes.
    groups = list(dict.fromkeys((s["task"], s["alpha"], s["block"]) for s in specs))
    bins=[set() for _ in range(count)];loads=[0.]*count
    for i in sorted(range(len(groups)),key=lambda i:(-SHARD_CPU_WEIGHTS[groups[i][0]],i)):
        chosen=min(range(count),key=lambda j:(loads[j],len(bins[j]),j))
        bins[chosen].add(groups[i]);loads[chosen]+=SHARD_CPU_WEIGHTS[groups[i][0]]
    assigned = bins[index]
    return [s for s in specs if (s["task"], s["alpha"], s["block"]) in assigned]


def safe_name(name):
    p = PurePosixPath(name)
    if not name or "\\" in name or p.is_absolute() or any(x in (".", "..", "") for x in name.split("/")) or ":" in name:
        raise ValueError(f"unsafe ZIP path: {name}")
    return p


def hashes(root, *, exclude=()):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() not in exclude}


def verify_bundle(root):
    root = Path(root)
    manifest = read(root / "bundle_manifest.json")
    if manifest["status"] != "FROZEN":
        raise RuntimeError("bundle is not execution-frozen; inspect preparation blockers")
    # The companion notebook pins this payload identity; exclude its bytes to
    # avoid a circular self-hash. Its hash is still checked in the inventory.
    identity_files={k:v for k,v in manifest["files"].items() if k not in ("SHA256SUMS","cached_abc_kaggle.ipynb")}
    if manifest["version"]!=VERSION or manifest["identity"]!=digest({"files":identity_files,"version":VERSION,"main":1200,"ablation":600}):
        raise ValueError("bundle manifest identity invalid")
    for name, expected in manifest["files"].items():
        safe_name(name)
        if (root/name).is_symlink() or sha(root / name) != expected:
            raise ValueError(f"bundle hash mismatch: {name}")
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc"}
    unexpected=actual-set(manifest["files"])-{"bundle_manifest.json","EXPORT_MANIFEST.json"}
    if unexpected:raise ValueError(f"unlisted files in frozen input: {sorted(unexpected)[:5]}")
    return manifest


def pack(root, target, *, kind, identity, exclude=()):
    root, target = Path(root), Path(target)
    if target.resolve() == root.resolve() or root.resolve() in target.resolve().parents:
        raise ValueError("ZIP destination must be outside input tree")
    files = hashes(root, exclude=exclude)
    metadata = {"kind": kind, "identity": identity, "files": files}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".writing.zip")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in files:
            safe_name(name)
            if (root / name).is_symlink():
                raise ValueError("symlinks are not exportable")
            z.write(root / name, name)
        z.writestr("EXPORT_MANIFEST.json", json.dumps(metadata, sort_keys=True, indent=2))
    os.replace(temp, target)
    return {"path": str(target), "sha256": sha(target), "bytes": target.stat().st_size}


def zip_inventory(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate ZIP members")
        for info in z.infolist():
            safe_name(info.filename)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("ZIP symlink not allowed")
        manifest = json.loads(z.read("EXPORT_MANIFEST.json"))
        if set(names) != set(manifest["files"]) | {"EXPORT_MANIFEST.json"}:
            raise ValueError("ZIP has missing/unlisted files")
        for name, expected in manifest["files"].items():
            h = hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda: f.read(1048576), b""):
                    h.update(block)
            if h.hexdigest() != expected:
                raise ValueError(f"ZIP hash mismatch: {name}")
        return manifest
