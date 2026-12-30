import ast
import hashlib
import importlib.util
from pathlib import Path
import runpy

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coarse_pieces_are_fixed_disjoint_complete():
    m = load("kaggle_dataset_session")
    pieces = [m.numbers(f"{p}/3") for p in (1, 2, 3)]
    assert [len(p) for p in pieces] == [20, 20, 20]
    assert sorted(n for p in pieces for n in p) == list(range(1, 61))
    for invalid in ("0/3", "4/3", "1/61", "hello", "1/0"):
        with pytest.raises(ValueError): m.numbers(invalid)


@pytest.mark.parametrize("task", ["femnist", "cifar10"])
def test_simple_notebook_embedded_code_and_guards(task):
    m = load("package_simple_kaggle")
    nb = m.notebook(task)
    assignments = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code": continue
        code = "".join(cell["source"])
        for node in ast.parse(code).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try: assignments[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError): pass
    assert assignments["STUDY_SHARD"] == "1/3"
    assert assignments["RUN_EXPERIMENTS"] is False
    assert assignments["PHASE"] == "main"
    assert assignments["TASK"] == task
    assert assignments["MAX_HOURS"] == 9.0
    for key, filename in (("AUTO", "kaggle_dataset_session.py"), ("CONTROLLER", "kaggle_manual_shard.py")):
        data = assignments[key + "_BYTES"]
        assert data == (Path("scripts") / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == assignments[key + "_SHA"]
        ast.parse(data.decode())
    setup = "".join(nb["cells"][1]["source"])
    assert "1 <= SHARD" not in setup
    assert 'os.environ["MPLBACKEND"] = "Agg"' in setup
    assert 'sys.executable,"-m"' not in setup


def test_empty_export_restore_and_skip_completed_synthetic(tmp_path, monkeypatch):
    m = load("kaggle_dataset_session")
    helper = Path("scripts/kaggle_manual_shard.py").resolve()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    monkeypatch.setattr(m.d, "verify_bundle", lambda p: dict(identity="fake"))
    monkeypatch.setattr(m.b, "preflight", lambda *a: {"environment": {"key": "same"}})
    monkeypatch.setattr(m.b, "environment_key", lambda e: e["key"])
    root = tmp_path / "first"
    assert m.prepare(bundle, root, "femnist", "main", "1/60", helper, inputs)["pending"] == 10
    archive = m.export(root)
    assert m.inventory(archive)["kind"] == m.KIND
    saved = inputs / archive.name
    saved.write_bytes(archive.read_bytes())
    restored = tmp_path / "restored"
    assert m.prepare(bundle, restored, "femnist", "main", "1/60", helper, inputs)["completed"] == 0
    real_helper = runpy.run_path(str(helper))
    calls = []
    def fake_execute(bundle, folder, task, number, phase, hours, enabled):
        assert enabled and 0 < hours < 3
        calls.append(number)
        folder.mkdir()
        specs = real_helper["assignment"](task, number, phase)[1]
        m.d.write(folder / "study_manifest.json", dict(bundle_identity="fake", specs=specs))
        # No models/subprocesses: an observational fake for parent control flow only.
    monkeypatch.setattr(m.runpy, "run_path", lambda *a: dict(real_helper, execute=fake_execute))
    monkeypatch.setattr(m.b, "output_status", lambda folder, specs: (dict(completed=len(specs)), {}))
    with pytest.raises(RuntimeError, match="explicitly"):
        m.execute(bundle, restored, helper, 3, False)
    m.execute(bundle, restored, helper, 3, True)
    assert calls == [1]
    assert m.progress(restored)["complete"]
    assert not (restored / "execution.lock").exists()
    m.execute(bundle, restored, helper, 3, True)
    assert calls == [1]


def test_incompatible_source_not_silently_restored(tmp_path, monkeypatch):
    m = load("kaggle_dataset_session")
    root = tmp_path / "output"
    root.mkdir()
    m.d.write(root / "AUTO_SESSION_MANIFEST.json", {"controller": "different"})
    monkeypatch.setattr(m, "expected", lambda *a: {"controller": "new"})
    monkeypatch.setattr(m.b, "preflight", lambda *a: {"environment": {}})
    with pytest.raises(ValueError, match="Different"):
        m.prepare(tmp_path / "bundle", root, "femnist", "main", "1/3", "helper", tmp_path)
