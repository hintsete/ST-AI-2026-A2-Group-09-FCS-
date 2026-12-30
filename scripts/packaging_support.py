"""Shared operational helpers; no benchmark or scientific policy decisions."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one operational template occurrence: {old!r}")
    return source.replace(old, new)


def literals(source):
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (TypeError, ValueError):
                pass
    return values


def write_notebook_package(out, task, suffix, notebook, guide, guide_name):
    """Write a small notebook ZIP, refusing to replace existing deliverables."""
    out = Path(out)
    path = out / f"{task}_{suffix}.ipynb"
    target = out / f"{task}-{suffix}.zip"
    if path.exists():
        raise FileExistsError(path)
    if target.exists():
        raise FileExistsError(target)
    path.write_text(json.dumps(notebook, indent=1))
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(path, path.name)
        archive.writestr(guide_name, guide)
    return target.name, dict(
        bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
