"""Audit CPython-3.12 wheel closure, licenses and hashes; no package execution."""
from __future__ import annotations

from email.parser import BytesParser
import json
from pathlib import Path
import re
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename

from . import final_design as d

ROOTS={"torch":"2.6.0+cu124","numpy":"1.26.4","pyyaml":"6.0.2","matplotlib":"3.9.4",
       "scipy":"1.13.1","pandas":"2.2.3","pip":"25.3","setuptools":"75.6.0","wheel":"0.45.1"}


def inspect(wheels):
    records={}
    for path in sorted(Path(wheels).glob("*.whl")):
        distribution,version,_,tags=parse_wheel_filename(path.name)
        if not any(t.interpreter in ("cp312","py3") and t.abi in ("cp312","abi3","none") and
                   (t.platform=="any" or t.platform.endswith("x86_64") and ("manylinux" in t.platform or t.platform=="linux_x86_64")) for t in tags):
            raise ValueError(f"Not a supported CP312/Linux x86_64 wheel: {path.name}")
        with zipfile.ZipFile(path) as z:
            # Setuptools also embeds vendored distributions; only the wheel's
            # top-level dist-info defines the installed distribution itself.
            files=[n for n in z.namelist() if n.endswith(".dist-info/METADATA") and n.count("/")==1]
            if len(files)!=1:raise ValueError("Wheel METADATA missing/ambiguous")
            m=BytesParser().parsebytes(z.read(files[0]))
            name=canonicalize_name(m["Name"])
            if name!=canonicalize_name(distribution) or str(version)!=m["Version"]:raise ValueError("Wheel filename/METADATA mismatch")
            if name in records:raise ValueError(f"Multiple versions of {name}")
            if m.get("Requires-Python") and "3.12.3" not in SpecifierSet(m["Requires-Python"]):raise ValueError(f"{name} excludes Python 3.12.3")
            licences=[n for n in z.namelist() if not n.endswith("/") and re.search(r"(^|/)(licen[sc]e[^/]*|copying[^/]*|notice[^/]*|eula[^/]*)$",n,re.I)]
            records[name]=dict(canonical_name=name,name=m["Name"],version=m["Version"],filename=path.name,
                sha256=d.sha(path),bytes=path.stat().st_size,requires_python=m.get("Requires-Python"),
                metadata_filename=files[0],requires_dist=[str(x) for x in m.get_all("Requires-Dist",[])],license_expression=str(m.get("License-Expression")) if m.get("License-Expression") is not None else None,
                license_field=str(m.get("License")) if m.get("License") is not None else None,license_classifiers=[str(c) for c in m.get_all("Classifier",[]) if str(c).startswith("License")],
                notice_files=licences,source_indexes=["https://download.pytorch.org/whl/cu124","https://pypi.org/simple"])
    for name,version in ROOTS.items():
        if name not in records or records[name]["version"]!=version:raise ValueError(f"Missing required root {name}=={version}")
    env=default_environment();env.update(python_version="3.12",python_full_version="3.12.3",implementation_name="cpython",
        implementation_version="3.12.3",platform_python_implementation="CPython",sys_platform="linux",os_name="posix",platform_machine="x86_64",platform_system="Linux",extra="")
    edges=[]
    for name,p in records.items():
        for text in p["requires_dist"]:
            requirement=Requirement(text)
            if requirement.marker and not requirement.marker.evaluate(env):continue
            target=canonicalize_name(requirement.name)
            if target not in records or records[target]["version"] not in requirement.specifier:
                raise ValueError(f"Unsatisfied transitive dependency for CPython3.12: {name}: {text}")
            edges.append(dict(package=name,requires=text,resolved=records[target]["version"]))
    return records,edges


def write_manifest(wheels,destination):
    records,edges=inspect(wheels);destination=Path(destination)
    lock="".join(f"{name}=={p['version']} --hash=sha256:{p['sha256']}\n" for name,p in sorted(records.items()))
    (destination/"requirements-offline.lock").write_text(lock)
    for p in records.values():
        with zipfile.ZipFile(Path(wheels)/p["filename"]) as z:
            metadata=destination/"licenses"/p["canonical_name"]/"METADATA.txt"
            metadata.parent.mkdir(parents=True,exist_ok=True);metadata.write_bytes(z.read(p["metadata_filename"]))
            for n in p["notice_files"]:
                if ".." in Path(n).parts or Path(n).is_absolute():raise ValueError("Unsafe license path")
                target=destination/"licenses"/p["canonical_name"]/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
    manifest=dict(target="CPython 3.12.3 / Linux x86_64 / Tesla T4 (sm_75)",roots=ROOTS,
        packages=list(records.values()),dependency_edges=edges,lock_sha256=d.sha(destination/"requirements-offline.lock"),
        resolver_note="Binary-only target download; CPython-3.12 marker closure audited independently; exact versions and hashes locked; private installation/pip check required before ready.")
    manifest["identity"]=d.digest(manifest)
    d.write(destination/"OFFLINE_DEPENDENCIES.json",manifest)
    lines=["# Offline wheel licences and notices","","Binary wheels are redistributed with their embedded notices preserved below licenses/. No new licence grant is invented. NVIDIA CUDA components carry vendor licence/EULA terms; retain them on redistribution. See each wheel's METADATA and embedded notices for complete terms.","","|Package|Version|Wheel SHA-256|Notices|","|---|---|---|---:|"]
    lines.extend(f"|{p['name']}|{p['version']}|{p['sha256']}|{len(p['notice_files'])}|" for p in records.values())
    (destination/"THIRD_PARTY_NOTICES.md").write_text("\n".join(lines)+"\n")
    return manifest
