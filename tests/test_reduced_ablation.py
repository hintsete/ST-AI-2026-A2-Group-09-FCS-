import ast
import hashlib
import json
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def generated(tmp_path):
    m = runpy.run_path("scripts/package_reduced_ablation.py")
    _, _, helper, auto = m["sources"]("femnist")
    hp, ap = tmp_path / "helper.py", tmp_path / "auto.py"
    hp.write_text(helper)
    ap.write_text(auto)
    return m, hp, ap, runpy.run_path(str(hp)), runpy.run_path(str(ap))


def test_360_unique_original_run_identities(generated):
    m, hp, ap, helper, auto = generated
    original = helper["d"].plan("ablation")
    original_by_id = {s["run_id"]: s for s in original}
    all_seen = []
    for task in ("femnist", "cifar10"):
        seen = []
        for part in (1, 2, 3):
            piece = [s for n in auto["numbers"](f"{part}/3")
                     for s in helper["assignment"](task, n, "ablation")[1]]
            assert len(piece) == 60
            assert {s["method"] for s in piece} == set(m["ARMS"])
            assert all(s == original_by_id[s["run_id"]] for s in piece)
            seen += [s["run_id"] for s in piece]
        assert len(seen) == len(set(seen)) == 180
        all_seen += seen
    assert len(all_seen) == len(set(all_seen)) == 360
    with pytest.raises(ValueError, match="ablation-only"):
        helper["assignment"]("femnist", 1, "main")


@pytest.mark.parametrize("task", ["femnist", "cifar10"])
def test_generated_notebooks_defaults_hashes_namespaces(generated, task):
    m, *_ = generated
    nb = m["notebook"](task)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code": ast.parse("".join(cell["source"]))
    setup = "".join(nb["cells"][1]["source"])
    values = m["literals"](setup)
    assert values["RUN_EXPERIMENTS"] is False
    assert values["PHASE"] == "ablation" and values["STUDY_SHARD"] == "1/3"
    assert values["EXPECTED_BUNDLE_ID"] == "0a0e52dd3b329c92f88c1e451ba05ec2d7f4db4822cc81a3a496f6fc2e142c29"
    for key in ("AUTO", "CONTROLLER"):
        assert hashlib.sha256(values[key + "_BYTES"]).hexdigest() == values[key + "_SHA"]
        ast.parse(values[key + "_BYTES"].decode())
    assert '"kaggle_manual_ablation3.py"' in setup
    assert '"kaggle_dataset_ablation3.py"' in setup
    assert 'automatic-{TASK}-ablation3-' in setup
    assert 'ablation3-output-' in "".join(nb["cells"][-1]["source"])


def test_empty_export_restore_round_trip_and_scope(generated, tmp_path, monkeypatch):
    m, hp, ap, helper, auto = generated
    d, b = helper["d"], helper["b"]
    monkeypatch.setattr(d, "verify_bundle", lambda p: {"identity": "fake"})
    monkeypatch.setattr(b, "preflight", lambda *a: {"environment": {"key": "same"}})
    monkeypatch.setattr(b, "environment_key", lambda e: e["key"])
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    root = tmp_path / "results"
    expected = auto["expected"](bundle, "femnist", "ablation", "1/3", hp)
    assert json.loads(json.dumps(expected)) == expected
    p = auto["prepare"](bundle, root, "femnist", "ablation", "1/3", hp, inputs)
    assert p["total"] == p["pending"] == 60
    archive = auto["export"](root)
    assert archive.name == "ablation3-output-femnist-1of3.zip"
    (inputs / archive.name).write_bytes(archive.read_bytes())
    restored = tmp_path / "restored"
    p = auto["prepare"](bundle, restored, "femnist", "ablation", "1/3", hp, inputs)
    assert p["pending"] == 60 and p["completed"] == 0
    with pytest.raises(RuntimeError, match="explicitly"):
        auto["execute"](bundle, restored, hp, 3, False)


def test_three_executions_full_provenance_and_resume(generated, tmp_path, monkeypatch):
    m, hp, ap, helper, auto = generated
    d, b = helper["d"], helper["b"]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("bundle_manifest.json", "config.json", "plan-main.json", "plan-ablation.json",
                 "SCIENTIFIC_PROTOCOL.md", "STATISTICAL_PROTOCOL.md"):
        (bundle / name).write_text("synthetic")
    monkeypatch.setattr(d, "verify_bundle", lambda p: {"identity": "fake"})
    monkeypatch.setattr(b, "preflight", lambda *a: {"environment": {"key": "same"}})
    monkeypatch.setattr(b, "environment_key", lambda e: e["key"])
    def status(root, specs):
        done = {}
        for s in specs:
            for f in (root / "runs" / s["run_id"]).glob("attempt-*"):
                if d.read(f / "status.json")["state"] == "completed": done[s["run_id"]] = f
        return dict(total=len(specs), completed=len(done), pending=len(specs) - len(done)), done
    monkeypatch.setattr(b, "output_status", status)
    monkeypatch.setattr(b, "validate_completion", lambda *a: None)
    monkeypatch.setattr(b, "seal_attempt", lambda f, seconds: d.write(f / "status.json", {"state": "completed"}))
    monkeypatch.setattr(b, "estimate", lambda r, s: status(r, s)[0])
    monkeypatch.setattr(b, "export", lambda root, target, **kw: target.write_bytes(b"synthetic"))
    calls = []
    class Child:
        def __init__(self, command, **kw): calls.append(command[-1])
        def wait(self, **kw): return 0
    monkeypatch.setattr(helper["subprocess"], "Popen", Child)
    root = tmp_path / "one-group"
    helper["execute"](bundle, root, "femnist", 1, "ablation", 3, True)
    assert len(calls) == 3 and all(any(arm in rid for arm in m["ARMS"]) for rid in calls)
    who = d.read(root / "study_manifest.json")
    # The existing frozen merger's original assignment check continues to pass.
    assert who["specs"] == d.shard(d.plan("ablation"), who["shard_index"], 120)
    assert len(who["specs"]) == 5 and len(who["execution_specs"]) == 3
    assert who["omitted_methods"] == list(m["OMITTED"])
    helper["execute"](bundle, root, "femnist", 1, "ablation", 3, True)
    assert len(calls) == 3
    outer = tmp_path / "outer"
    outer.mkdir()
    d.write(outer / "AUTO_SESSION_MANIFEST.json", auto["expected"](bundle, "femnist", "ablation", "1/60", hp))
    helper["shutil"].copytree(root, outer / auto["name"]("femnist", "ablation", 1))
    p = auto["progress"](outer)
    assert p["total"] == p["completed"] == 3 and p["pending"] == 0 and p["complete"]
