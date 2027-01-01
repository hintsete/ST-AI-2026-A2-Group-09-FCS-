import importlib.util
from pathlib import Path
import runpy

import pytest

from test_continue_known_failure import prepared


def module():
    spec = importlib.util.spec_from_file_location("numerical_v2", "scripts/continue_numerical_failures_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_only_explicit_training_divergence_is_classified():
    m = module()
    valid = dict(state="failed", error="Diverged('training diverged for client_099; lower the learning rate')")
    assert m.confirmed_divergence(valid, 1)
    assert not m.confirmed_divergence(valid, -9)
    for error in ("OutOfMemoryError('CUDA out of memory')", "OSError('No space left on device')", "ValueError('bad')", "Diverged('different failure')", None):
        assert not m.confirmed_divergence(dict(state="failed", error=error), 1)


@pytest.fixture
def current83(prepared):
    old, _, bundle, root, ap, hp = prepared
    m = module()
    helper = runpy.run_path(str(hp))
    # Complete eight additional methods of block 10, then the next ten-method
    # group and four methods of block 13: exactly the user's 83/2/115 state.
    for number in (20, 23, 26):
        group = root / f"cifar10-main-shard-{number:02d}"
        group.mkdir(exist_ok=True)
        index, specs = helper["assignment"]("cifar10", number, "main")
        old.d.write(group / "study_manifest.json", dict(bundle_identity="fake", phase="main", shard_index=index,
            num_shards=120, specs=specs, operational_controller_sha256=old.d.sha(hp), environment_key="same"))
        for i, s in enumerate(specs):
            if s["run_id"] == "cifar10-a0.5-d0.3-b10-abc_cached": continue
            if number == 26 and i > 4: continue
            attempt = group / "runs" / s["run_id"] / "attempt-001"
            state = "failed" if number == 26 and i == 4 else "completed"
            if state == "failed":
                assert s["run_id"] == "cifar10-a0.5-d0.3-b13-fedcsga"
                old.d.write(attempt / "status.json", dict(state=state, returncode=1))
            else: old.d.write(attempt / "status.json", dict(state=state))
        old.d.pack(group, root / (group.name + "-latest.zip"), kind="final-results", identity="fake")
    engine = m.Continuation(ap, hp, root)
    overlay = engine.overlay()
    engine.bootstrap()
    p = overlay["progress"](root)
    assert (p["completed"], p["failed"], p["pending"]) == (83, 2, 115)
    return m, engine, overlay, bundle, root, ap, hp


@pytest.mark.parametrize("new_error", [None, "numerical", "gpu"])
def test_115_pending_preservation_and_error_policy(current83, monkeypatch, new_error):
    m, engine, overlay, bundle, root, ap, hp = current83
    hashes = {rid:dict(e["artifact_hashes"]) for rid,e in engine.record["failures"].items()}
    original = (m.d.sha(ap), m.d.sha(hp), (root / "AUTO_SESSION_MANIFEST.json").read_bytes())
    calls = []
    class Child:
        def __init__(self, command, **kw):
            calls.append(command[-1])
            self.folder = Path(command[command.index("--output") + 1])
        def wait(self, **kw):
            if len(calls) == 1 and new_error:
                error = "Diverged('training diverged for client_099; lower the learning rate')" if new_error == "numerical" else "OutOfMemoryError('CUDA out of memory')"
                m.d.write(self.folder / "status.json", dict(state="failed", error=error, rounds_complete=27))
                return 1
            return 0
    monkeypatch.setattr(overlay["subprocess"], "Popen", Child)
    monkeypatch.setattr(m.b, "seal_attempt", lambda folder, seconds: m.d.write(folder / "status.json", dict(state="completed")))
    monkeypatch.setattr(m.b, "estimate", lambda folder, specs: m.b.output_status(folder,specs)[0])
    def export(group, target, **kw):
        who = m.d.read(group / "study_manifest.json")
        m.d.write(group / "status.json", m.b.output_status(group, who["specs"])[0])
        return m.d.pack(group, target, kind="final-results", identity="fake", exclude=("execution.lock",))
    monkeypatch.setattr(m.b, "export", export)
    if new_error == "gpu":
        with pytest.raises(RuntimeError, match="Non-numerical"):
            overlay["execute"](bundle, root, hp, 3, True)
        assert len(calls) == 1
        assert len(engine.record["failures"]) == 2
        assert overlay["progress"](root)["pending"] == 114
    else:
        overlay["execute"](bundle, root, hp, 3, True)
        assert len(calls) == len(set(calls)) == 115
        assert not set(calls) & set(m.KNOWN)
        count = 3 if new_error else 2
        p = overlay["progress"](root)
        assert (p["completed"], p["failed"], p["pending"]) == (200-count, count, 0)
        assert p["planned_jobs_exhausted"] and not p["complete"]
        overlay["execute"](bundle, root, hp, 3, True)
        assert len(calls) == 115
        inputs = root.parent / "v2-inputs"
        inputs.mkdir()
        archive = overlay["export"](root)
        (inputs / archive.name).write_bytes(archive.read_bytes())
        restored = root.parent / "v2-restored"
        second = m.Continuation(ap, hp, restored)
        resume = second.overlay()
        resume["prepare"](bundle, restored, "cifar10", "main", "2/3", hp, inputs)
        second.bootstrap()
        assert len(second.record["failures"]) == count
        resume["execute"](bundle, restored, hp, 3, True)
        assert len(calls) == 115
    assert (m.d.sha(ap),m.d.sha(hp),(root / "AUTO_SESSION_MANIFEST.json").read_bytes()) == original
    for rid, expected in hashes.items():
        entry = engine.record["failures"][rid]
        assert m.d.hashes(root / entry["run_folder"]) == expected
    assert not (root / "execution.lock").exists()
    inv = m.d.zip_inventory(root.parent / "main-output-cifar10-2of3.zip")
    assert set((*m.LEGACY, m.AMENDMENT, m.CODE)) <= set(inv["files"])
