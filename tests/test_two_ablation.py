import ast
import hashlib
import json
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def generated(tmp_path):
    m = runpy.run_path("scripts/package_two_ablation.py")
    _, _, helper, auto = m["sources"]("femnist")
    hp, ap = tmp_path / "helper.py", tmp_path / "auto.py"
    hp.write_text(helper)
    ap.write_text(auto)
    return m, hp, ap, runpy.run_path(str(hp)), runpy.run_path(str(ap))


def test_only_240_exact_original_runs(generated):
    m, hp, ap, helper, auto = generated
    original = {s["run_id"]: s for s in helper["d"].plan("ablation")}
    seen = []
    for task in ("femnist", "cifar10"):
        for part in (1, 2, 3):
            piece = [s for n in auto["numbers"](f"{part}/3") for s in helper["assignment"](task, n, "ablation")[1]]
            assert len(piece) == 40
            assert {s["method"] for s in piece} == {"cached_invitation", "cached_reject"}
            assert all(s == original[s["run_id"]] for s in piece)
            seen += [s["run_id"] for s in piece]
    assert len(seen) == len(set(seen)) == 240


@pytest.mark.parametrize("task", ["femnist", "cifar10"])
def test_notebooks_syntax_hashes_and_default_guard(generated, task):
    m, *_ = generated
    nb = m["notebook"](task)
    for c in nb["cells"]:
        if c["cell_type"] == "code": ast.parse("".join(c["source"]))
    setup = "".join(nb["cells"][1]["source"])
    values = m["factory"]()["literals"](setup)
    assert values["PHASE"] == "ablation"
    assert values["RUN_EXPERIMENTS"] is False and values["STUDY_SHARD"] == "1/3"
    for prefix in ("AUTO", "CONTROLLER"):
        assert hashlib.sha256(values[prefix + "_BYTES"]).hexdigest() == values[prefix + "_SHA"]
    assert '"kaggle_manual_ablation2.py"' in setup
    assert '"kaggle_dataset_ablation2.py"' in setup
    assert 'automatic-{TASK}-ablation2-' in setup
    assert "ablation2-output-" in "".join(nb["cells"][-1]["source"])
    assert "ablation3-output-" not in "".join(nb["cells"][-1]["source"])


def test_prepare_progress_export_restore_40(generated, tmp_path, monkeypatch):
    m, hp, ap, helper, auto = generated
    d, b = helper["d"], helper["b"]
    monkeypatch.setattr(d, "verify_bundle", lambda p: {"identity": "fake"})
    monkeypatch.setattr(b, "preflight", lambda *a: {"environment": {"key": "same"}})
    monkeypatch.setattr(b, "environment_key", lambda e: e["key"])
    bundle, inputs = tmp_path / "bundle", tmp_path / "inputs"
    bundle.mkdir()
    inputs.mkdir()
    expected = auto["expected"](bundle, "femnist", "ablation", "1/3", hp)
    assert json.loads(json.dumps(expected)) == expected
    assert expected["reduced_ablation_total"] == 240 and len(expected["specs"]) == 40
    p = auto["prepare"](bundle, tmp_path / "first", "femnist", "ablation", "1/3", hp, inputs)
    assert p["pending"] == p["total"] == 40
    archive = auto["export"](tmp_path / "first")
    assert archive.name == "ablation2-output-femnist-1of3.zip"
    (inputs / archive.name).write_bytes(archive.read_bytes())
    p = auto["prepare"](bundle, tmp_path / "restored", "femnist", "ablation", "1/3", hp, inputs)
    assert p["completed"] == 0 and p["pending"] == 40
