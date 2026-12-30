import ast
import hashlib
import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize("task", ["femnist", "cifar10"])
def test_embedded_controller_and_no_dependency_reupload(task, tmp_path):
    m = runpy.run_path("scripts/package_compact_shards.py")
    nb = m["notebook"](task)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code": ast.parse("".join(cell["source"]))
    setup = "".join(nb["cells"][1]["source"])
    assignments = {}
    for node in ast.parse(setup).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try: assignments[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError): pass
    source = assignments["CONTROLLER_BYTES"]
    assert source == Path("scripts/kaggle_manual_shard.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == assignments["CONTROLLER_SHA"]
    assert assignments["TASK"] == task and assignments["RUN_SHARD"] is False
    assert assignments["PHASE"] == "main" and assignments["SHARD"] == 1
    assert "INPUTS = package" not in setup and "MANUAL_PACKAGE.json" not in setup
    assert 'os.environ["MPLBACKEND"] = "Agg"' in setup
    start = setup.index("# Operational wrapper embedded")
    stop = setup.index("\ndiscover_bundle(INPUTS,BUNDLE,EXPECTED_BUNDLE_ID)", start)
    scope = dict(WORK=tmp_path, SHARD=1, PHASE="main", TASK=task)
    exec(setup[start:stop], scope)
    assert (tmp_path / "kaggle_manual_shard.py").read_bytes() == source
    assert scope["OUTPUT"].name == f"{task}-main-shard-01"
