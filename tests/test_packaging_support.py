import hashlib
import json
import runpy
import zipfile

import pytest


def test_shared_package_writer_preserves_notebook_and_guide(tmp_path):
    write = runpy.run_path("scripts/packaging_support.py")["write_notebook_package"]
    notebook = {"cells": [], "nbformat": 4}
    name, details = write(tmp_path, "femnist", "ablation2", notebook, "local guide", "QUICKSTART.md")
    payload = (tmp_path / "femnist_ablation2.ipynb").read_bytes()
    assert payload == json.dumps(notebook, indent=1).encode()
    assert details["notebook_sha256"] == hashlib.sha256(payload).hexdigest()
    with zipfile.ZipFile(tmp_path / name) as archive:
        assert archive.read("femnist_ablation2.ipynb") == payload
        assert archive.read("QUICKSTART.md") == b"local guide"
    with pytest.raises(FileExistsError):
        write(tmp_path, "femnist", "ablation2", notebook, "changed", "QUICKSTART.md")
    assert (tmp_path / "femnist_ablation2.ipynb").read_bytes() == payload


def test_package_writer_rejects_existing_zip_before_creating_notebook(tmp_path):
    write = runpy.run_path("scripts/packaging_support.py")["write_notebook_package"]
    (tmp_path / "femnist-ablation2.zip").write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        write(tmp_path, "femnist", "ablation2", {}, "guide", "QUICKSTART.md")
    assert not (tmp_path / "femnist_ablation2.ipynb").exists()
