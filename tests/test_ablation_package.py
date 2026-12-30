import ast
import hashlib
import json
from pathlib import Path
import runpy

import pytest


def literals(code):
    result = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try: result[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError): pass
    return result


@pytest.mark.parametrize("task", ["femnist", "cifar10"])
def test_ablation_notebook_preserves_main_embedded_source(task):
    m = runpy.run_path("scripts/package_ablation_kaggle.py")
    nb = m["notebook"](task)
    for c in nb["cells"]:
        if c["cell_type"] == "code": ast.parse("".join(c["source"]))
    new = literals("".join(nb["cells"][1]["source"]))
    old_nb = json.loads((m["BASE"] / f"{task}_automatic.ipynb").read_text())
    old = literals("".join(old_nb["cells"][1]["source"]))
    assert new["PHASE"] == "ablation"
    assert new["STUDY_SHARD"] == "1/3" and new["RUN_EXPERIMENTS"] is False
    assert new["TASK"] == task
    assert new["EXPECTED_BUNDLE_ID"] == old["EXPECTED_BUNDLE_ID"]
    for key in ("AUTO_BYTES", "AUTO_SHA", "CONTROLLER_BYTES", "CONTROLLER_SHA", "MAX_HOURS"):
        assert new[key] == old[key]
    for prefix in ("AUTO", "CONTROLLER"):
        assert hashlib.sha256(new[prefix + "_BYTES"]).hexdigest() == new[prefix + "_SHA"]
    assert 'FileLink(archive.name)' in "".join(nb["cells"][-1]["source"])


@pytest.mark.parametrize("task", ["femnist", "cifar10"])
def test_ablation_plan_exactly_300_per_dataset_without_main_reference(task):
    helper = runpy.run_path("scripts/kaggle_manual_shard.py")
    auto = runpy.run_path("scripts/kaggle_dataset_session.py")
    seen = []
    for part in (1, 2, 3):
        piece = [s for n in auto["numbers"](f"{part}/3")
                 for s in helper["assignment"](task, n, "ablation")[1]]
        assert len(piece) == 100
        assert {s["method"] for s in piece} == set(helper["d"].ABLATIONS)
        assert all(s["phase"] == "ablation" and s["task"] == task for s in piece)
        seen += [s["run_id"] for s in piece]
    assert len(seen) == len(set(seen)) == 300
    assert "abc_cached" not in helper["d"].ABLATIONS
