"""Standard-library discovery/checks used by the notebook's original kernel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def member(name):
    if not name or "\\" in name or ":" in name or PurePosixPath(name).is_absolute() or any(x in (".","..","") for x in name.split("/")):
        raise ValueError(f"Unsafe archive member: {name}")
    return name


def inventory(path):
    path=Path(path)
    if path.is_dir():
        m=json.loads((path/"EXPORT_MANIFEST.json").read_text())
        for name,h in m["files"].items():
            member(name)
            target=path/name
            if any(p.is_symlink() for p in (target,*target.parents)) or file_hash(target)!=h:
                raise ValueError(f"Extracted input changed: {name}")
        actual={p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
        if actual!=set(m["files"])|{"EXPORT_MANIFEST.json"}:raise ValueError("Unlisted extracted result files")
        return m
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError("Duplicate ZIP members")
        for i in z.infolist():
            member(i.filename)
            if (i.external_attr>>16)&0o170000==0o120000:raise ValueError("ZIP symlink")
        m=json.loads(z.read("EXPORT_MANIFEST.json"))
        if set(names)!=set(m["files"])|{"EXPORT_MANIFEST.json"}:raise ValueError("Unlisted ZIP members")
        for name,h in m["files"].items():
            value=hashlib.sha256()
            with z.open(name) as f:
                for b in iter(lambda:f.read(1048576),b""):value.update(b)
            if value.hexdigest()!=h:raise ValueError(f"ZIP checksum mismatch: {name}")
    return m


def verify_input(root,expected):
    root=Path(root);m=json.loads((root/"bundle_manifest.json").read_text())
    payload={k:v for k,v in m["files"].items() if k not in ("SHA256SUMS","cached_abc_kaggle.ipynb")}
    identity=hashlib.sha256(json.dumps(dict(files=payload,version=m["version"],main=1200,ablation=600),sort_keys=True,allow_nan=False).encode()).hexdigest()
    if m["status"]!="FROZEN" or m["version"] not in ("cached-abc-kaggle-v3","cached-abc-kaggle-offline-v4") or identity!=expected or m["identity"]!=expected:
        raise ValueError("Notebook and dataset ZIP are not the matched release pair; detach obsolete inputs")
    for name,h in m["files"].items():
        member(name);p=root/name
        if any(x.is_symlink() for x in (p,*p.parents)) or file_hash(p)!=h:raise ValueError(f"Input checksum mismatch: {name}")
    return m


def discover_bundle(inputs,work,expected):
    """Accept extracted input and/or identical ZIP; never guess between versions."""
    inputs,work=Path(inputs),Path(work);found=[]
    for p in inputs.rglob("bundle_manifest.json"):
        if (p.parent/"src/fcs").is_dir() and (p.parent/"data").is_dir():
            m=json.loads(p.read_text());found.append((p.parent,m["identity"]))
    for p in inputs.rglob("*.zip"):
        if not zipfile.is_zipfile(p):continue
        with zipfile.ZipFile(p) as z:
            if "bundle_manifest.json" in z.namelist():found.append((p,json.loads(z.read("bundle_manifest.json"))["identity"]))
    if not found:raise FileNotFoundError("Attach the matched benchmark dataset ZIP or its extracted contents")
    if {i for _,i in found}!={expected}:raise ValueError("Multiple incompatible/obsolete input bundles or wrong notebook; detach them before proceeding")
    chosen=next((p for p,_ in found if p.is_dir()),found[0][0])
    if work.exists():verify_input(work,expected);return work
    if chosen.is_dir():
        verify_input(chosen,expected)
        m=json.loads((chosen/"bundle_manifest.json").read_text())
        work.mkdir(parents=True)
        for name in list(m["files"])+["bundle_manifest.json"]:
            target=work/member(name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(chosen/name,target)
    else:
        m=inventory(chosen)
        if m["kind"]!="kaggle-input" or m["identity"]!=expected:raise ValueError("Wrong bundle ZIP")
        work.mkdir(parents=True)
        with zipfile.ZipFile(chosen) as z:
            for name in m["files"]:
                target=work/member(name);target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
    verify_input(work,expected)
    return work


def discover_results(inputs,expected,override=None):
    """Identify all supplied cumulative snapshots; content conflicts checked on import."""
    inputs=Path(inputs)
    paths=[Path(override)] if override else list(inputs.rglob("*-latest.zip"))+list(inputs.rglob("*-download.zip"))
    if not override:
        # Accept renamed ZIPs too; dataset ZIP is excluded by its manifest kind.
        paths=list(dict.fromkeys(paths+list(inputs.rglob("*.zip"))))
        paths += [p.parent for p in inputs.rglob("EXPORT_MANIFEST.json")]
    result=[];seen=set()
    for p in paths:
        try:
            if p.is_dir():m=json.loads((p/"EXPORT_MANIFEST.json").read_text())
            else:
                with zipfile.ZipFile(p) as z:
                    if "EXPORT_MANIFEST.json" not in z.namelist():continue
                    m=json.loads(z.read("EXPORT_MANIFEST.json"))
        except (OSError,zipfile.BadZipFile):
            if override or "result" in p.name.lower() or "latest" in p.name.lower():raise
            continue
        if m["kind"]!="final-session-results":
            if m["kind"]=="final-results":raise ValueError("Obsolete v1/v2 shard results attached; not a compatible v3 cumulative session archive")
            if override:raise ValueError("Resume input is not a v3 session results archive")
            continue
        if m["identity"]!=expected:raise ValueError("Attached results belong to incompatible source/data/plan")
        checked=inventory(p)
        token=json.dumps(checked,sort_keys=True)
        if token not in seen:result.append(str(p));seen.add(token)
    return result
