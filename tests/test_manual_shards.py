import ast
import importlib.util
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_disjoint_frozen_assignment():
    m = load("kaggle_manual_shard")
    for phase, size in (("main", 10), ("ablation", 5)):
        plan = m.d.plan(phase)
        seen = []
        for task in m.d.TASKS:
            for number in range(1, 61):
                index, specs = m.assignment(task, number, phase)
                assert len(specs) == size
                assert {s["task"] for s in specs} == {task}
                assert len({(s["alpha"], s["block"]) for s in specs}) == 1
                assert specs == m.d.shard(plan, index, 120)
                seen += [s["run_id"] for s in specs]
        assert len(seen) == len(set(seen)) == len(plan)
    for number in (0, 61):
        with pytest.raises(ValueError):
            m.assignment("femnist", number)


def test_notebooks_compile_default_disabled_and_offline():
    m = load("package_manual_shards")
    for task in ("femnist", "cifar10"):
        nb = m.notebook(task, "a" * 64)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
        setup = "".join(nb["cells"][1]["source"])
        assert f'TASK = "{task}"' in setup
        assert 'RUN_SHARD = False' in setup and 'PHASE = "main"' in setup
        assert 'os.environ["MPLBACKEND"] = "Agg"' in setup
        assert '"runtime/bin/python"' in setup
        assert 'kaggle_session' not in "".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb["cells"])


@pytest.mark.parametrize("returncode", [0, 1])
def test_synthetic_execution_and_completed_resume(tmp_path, monkeypatch, returncode):
    m = load("kaggle_manual_shard")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("bundle_manifest.json", "config.json", "plan-main.json", "plan-ablation.json",
                 "SCIENTIFIC_PROTOCOL.md", "STATISTICAL_PROTOCOL.md"):
        (bundle / name).write_text("synthetic")
    monkeypatch.setattr(m.d, "verify_bundle", lambda p: {"identity": "fake"})
    monkeypatch.setattr(m.b, "preflight", lambda *a: {"environment": {}})
    monkeypatch.setattr(m.b, "environment_key", lambda x: "fake-env")
    def status(root, specs):
        done = {}
        for s in specs:
            for f in (root / "runs" / s["run_id"]).glob("attempt-*"):
                if m.d.read(f / "status.json")["state"] == "completed": done[s["run_id"]] = f
        return dict(total=len(specs), completed=len(done)), done
    monkeypatch.setattr(m.b, "output_status", status)
    monkeypatch.setattr(m.b, "validate_completion", lambda *a: None)
    monkeypatch.setattr(m.b, "seal_attempt", lambda f, seconds: m.d.write(f / "status.json", {"state": "completed"}))
    def export(root, target, **kw): target.write_bytes(b"synthetic archive")
    monkeypatch.setattr(m.b, "export", export)
    monkeypatch.setattr(m.b, "estimate", lambda r, s: status(r, s)[0])
    calls = []
    class Child:
        def __init__(self, command, **kw):
            calls.append(command)
            assert command[0] == m.sys.executable
            assert "fcs.revision.final_benchmark" in command and "one" in command
        def wait(self, **kw): return returncode
    monkeypatch.setattr(m.subprocess, "Popen", Child)
    root = tmp_path / "results"
    if returncode:
        with pytest.raises(RuntimeError, match="failed"):
            m.execute(bundle, root, "femnist", 1, "main", 3, True)
        assert len(calls) == 1 and not (root / "execution.lock").exists()
        assert list((root / "runs").rglob("status.json"))
        assert (tmp_path / "results-latest.zip").exists()
        return
    m.execute(bundle, root, "femnist", 1, "main", 3, True)
    assert len(calls) == 10 and not (root / "execution.lock").exists()
    m.execute(bundle, root, "femnist", 1, "main", 3, True)
    assert len(calls) == 10
    with pytest.raises(ValueError, match="mismatch"):
        m.execute(bundle, root, "femnist", 2, "main", 3, True)
    with pytest.raises(RuntimeError, match="Explicit"):
        m.execute(bundle, root, "femnist", 1, "main", 3, False)
