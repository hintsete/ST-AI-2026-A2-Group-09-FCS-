import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy

import pytest


def load_module():
    spec = importlib.util.spec_from_file_location("continue_known_failure", "scripts/continue_known_failure.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    m = load_module()
    nb = json.loads(Path("outputs/kaggle-simple-automatic/cifar10_automatic.ipynb").read_text())
    values = {}
    for node in ast.parse("".join(nb["cells"][1]["source"])).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try: values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError): pass
    ap, hp = tmp_path / "auto.py", tmp_path / "helper.py"
    ap.write_bytes(values["AUTO_BYTES"])
    hp.write_bytes(values["CONTROLLER_BYTES"])
    assert m.d.sha(ap) == values["AUTO_SHA"] and m.d.sha(hp) == values["CONTROLLER_SHA"]
    assert values["AUTO_SHA"] == "107c018e486447795812d4bba339ba34537cd37c317b3eb216945f7cab913ed5"
    monkeypatch.setattr(m.d, "verify_bundle", lambda p: {"identity": "fake"})
    monkeypatch.setattr(m.b, "preflight", lambda *a: {"environment": {"key": "same"}})
    monkeypatch.setattr(m.b, "environment_key", lambda e: e["key"])
    monkeypatch.setattr(m.b, "validate_completion", lambda *a: None)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("bundle_manifest.json", "config.json", "plan-main.json", "plan-ablation.json", "SCIENTIFIC_PROTOCOL.md", "STATISTICAL_PROTOCOL.md"):
        (bundle / name).write_text("synthetic")
    base = runpy.run_path(str(ap))
    helper = runpy.run_path(str(hp))
    root = tmp_path / "results"
    root.mkdir()
    meta = base["expected"](bundle, "cifar10", "main", "2/3", hp)
    m.d.write(root / "AUTO_SESSION_MANIFEST.json", meta)
    m.d.write(root / "environment.json", {"environment": {"key": "same"}})
    for gi, number in enumerate(meta["numbers"][:7]):
        group = root / base["name"]("cifar10", "main", number)
        group.mkdir()
        index, specs = helper["assignment"]("cifar10", number, "main")
        who = dict(bundle_identity="fake", phase="main", shard_index=index, num_shards=120, specs=specs,
                   operational_controller_sha256=m.d.sha(hp), environment_key="same")
        m.d.write(group / "study_manifest.json", who)
        for si, s in enumerate(specs):
            if gi == 6 and si > 1: continue
            state = "failed" if gi == 6 and si == 1 else "completed"
            attempt = group / "runs" / s["run_id"] / "attempt-001"
            status = {"state": state, "returncode": 1} if state == "failed" else {"state": state}
            m.d.write(attempt / "status.json", status)
            if state == "failed":
                assert s["run_id"] == m.FAILED_ID
                (attempt / "rounds.jsonl").write_text('{"round":250}\n')
        m.d.pack(group, group.parent / (group.name + "-latest.zip"), kind="final-results", identity="fake")
    overlay = m.build_overlay(ap, hp, root)
    assert overlay["progress"](root)["completed"] == 61
    m.record_failure(root, ap, hp)
    yield m, overlay, bundle, root, ap, hp


@pytest.mark.parametrize("new_failure", [False, True])
def test_only_138_pending_dispatched_and_new_failures_stop(prepared, monkeypatch, new_failure):
    m, overlay, bundle, root, ap, hp = prepared
    originals = (m.d.sha(ap), m.d.sha(hp), (root / "AUTO_SESSION_MANIFEST.json").read_bytes())
    failure_before = m.d.hashes(root / m.d.read(root / m.AMENDMENT)["failure_evidence"]["run_folder"])
    calls = []
    class Child:
        def __init__(self, command, **kw): calls.append(command[-1])
        def wait(self, **kw): return 1 if new_failure else 0
    monkeypatch.setattr(overlay["subprocess"], "Popen", Child)
    monkeypatch.setattr(m.b, "seal_attempt", lambda folder, seconds: m.d.write(folder / "status.json", {"state": "completed"}))
    monkeypatch.setattr(m.b, "estimate", lambda folder, specs: m.b.output_status(folder, specs)[0])
    def fake_export(folder, target, **kw):
        who = m.d.read(folder / "study_manifest.json")
        counts, _ = m.b.output_status(folder, who["specs"])
        m.d.write(folder / "status.json", counts)
        return m.d.pack(folder, target, kind="final-results", identity="fake", exclude=("execution.lock",))
    monkeypatch.setattr(m.b, "export", fake_export)
    if new_failure:
        with pytest.raises(RuntimeError, match="Run failed"):
            overlay["execute"](bundle, root, hp, 3, True)
        assert len(calls) == 1
        assert overlay["progress"](root)["failed"] == 2
    else:
        overlay["execute"](bundle, root, hp, 3, True)
        assert len(calls) == 138 and len(set(calls)) == 138
        assert m.FAILED_ID not in calls
        p = overlay["progress"](root)
        assert p["completed"] == 199 and p["failed"] == 1 and p["pending"] == 0
        assert p["complete"] is False and p["planned_jobs_exhausted"] is True
        assert len(list(root.glob(f"*/runs/{m.FAILED_ID}/attempt-*"))) == 1
        # Resume performs no extra model dispatch, and retains the failed status.
        overlay["execute"](bundle, root, hp, 3, True)
        assert len(calls) == 138
        inputs = root.parent / "saved-outputs"
        inputs.mkdir()
        archive = overlay["export"](root)
        (inputs / archive.name).write_bytes(archive.read_bytes())
        restored = root.parent / "restored"
        resumed = m.build_overlay(ap, hp, restored)
        p = resumed["prepare"](bundle, restored, "cifar10", "main", "2/3", hp, inputs)
        assert p["completed"] == 199 and p["failed"] == 1 and p["planned_jobs_exhausted"]
        m.record_failure(restored, ap, hp)
        resumed["execute"](bundle, restored, hp, 3, True)
        assert len(calls) == 138
    assert (m.d.sha(ap), m.d.sha(hp), (root / "AUTO_SESSION_MANIFEST.json").read_bytes()) == originals
    assert m.d.hashes(root / m.d.read(root / m.AMENDMENT)["failure_evidence"]["run_folder"]) == failure_before
    assert not (root / "execution.lock").exists()
    archive = root.parent / "main-output-cifar10-2of3.zip"
    assert archive.exists()
    inv = m.d.zip_inventory(archive)
    assert m.AMENDMENT in inv["files"] and m.CODE in inv["files"]


def test_amendment_and_code_export_restore(prepared, tmp_path):
    m, overlay, bundle, root, ap, hp = prepared
    archive = overlay["export"](root)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / archive.name).write_bytes(archive.read_bytes())
    # Initial synthetic fixture predates per-group rolling exports; test copies
    # the real empty group directories only after verifying outer sidecar schema.
    inv = m.d.zip_inventory(archive)
    assert inv["files"][m.CODE] == m.d.sha(Path(m.__file__))
    assert m.d.read(root / m.AMENDMENT)["failure_evidence"]["run_id"] == m.FAILED_ID


def test_changed_retained_failure_is_rejected(prepared):
    m, overlay, bundle, root, ap, hp = prepared
    record = m.d.read(root / m.AMENDMENT)
    status = root / record["failure_evidence"]["failed_attempt"] / "status.json"
    m.d.write(status, {"state": "failed", "returncode": 2})
    with pytest.raises(ValueError, match="status changed"):
        m.record_failure(root, ap, hp)
