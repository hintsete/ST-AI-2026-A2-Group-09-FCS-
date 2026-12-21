import json
from pathlib import Path

import pytest

from fcs.reproducibility import sha256_file, write_json
from fcs.shakespeare_evaluation import (
    _digest,
    _exact_wilcoxon,
    _plan_identity,
    aggregate,
    audit_replay_support,
    build_plan,
    initialize_root,
    load_config,
)


CONFIG = Path("configs/shakespeare_evaluation.yaml")


def test_shakespeare_final_plan_is_frozen_and_smoke_disjoint():
    config = load_config(CONFIG)
    plan = build_plan(config)
    smoke = build_plan(config, smoke=True)
    assert len(plan) == 1080
    assert sum(run["rounds"] for run in plan) == 51_840
    assert len(smoke) == 9 and not any(run["test_evaluation"] for run in smoke)
    assert {run["method"] for run in plan} == set(config["methods"])
    assert {(run["alpha"], run["dropout_mean"]) for run in plan} == {
        (alpha, delta) for alpha in (0.1, 0.5) for delta in (0.1, 0.3, 0.5)}
    final_roots = {value for run in plan for key, value in run["seeds"].items()
                   if key not in ("replicate", "policy")}
    smoke_roots = {value for run in smoke for key, value in run["seeds"].items()
                   if key not in ("replicate", "policy")}
    assert final_roots.isdisjoint(smoke_roots)


def test_shakespeare_48_opportunity_replay_gate_passes_prospectively():
    support = audit_replay_support(load_config(CONFIG))
    assert support["all_mappings_useful_at_48"]
    assert len(support["rows"]) == 20
    assert min(row["nonempty_opportunities"] for row in support["rows"]) >= 36
    assert min(row["last_12_eligible_client_opportunities"] for row in support["rows"]) > 0


def test_twenty_pair_exact_wilcoxon_and_zero_handling():
    result = _exact_wilcoxon([1.0] * 20, 1e-12)
    assert result["p_two_sided"] == 2 / (2 ** 20)
    tied = _exact_wilcoxon([0.0] * 20, 1e-12)
    assert tied["p_two_sided"] == 1.0 and tied["nonzero_pairs"] == 0


def test_shakespeare_root_identity_and_partial_aggregation(tmp_path):
    config = load_config(CONFIG)
    plan = build_plan(config, smoke=True)
    root = tmp_path / "root"
    initialize_root(root, CONFIG, config, plan, True, False)
    with pytest.raises(RuntimeError, match="pass --resume"):
        initialize_root(root, CONFIG, config, plan, True, False)
    initialize_root(root, CONFIG, config, plan, True, True)
    result = json.loads(aggregate(root).read_text())
    assert result["complete"] == 0 and result["expected"] == 9 and result["partial"]


def test_shakespeare_aggregation_requires_hash_verified_completion(tmp_path):
    config = load_config(CONFIG)
    plan = build_plan(config, smoke=True)[:1]
    root = tmp_path / "root"
    initialize_root(root, CONFIG, config, plan, True, False)
    spec = plan[0]
    run = root / "runs" / spec["run_id"]
    run.mkdir(parents=True)
    write_json(run / "run.json", {})
    write_json(run / "summary.json", {"method": spec["method"]})
    (run / "metrics.jsonl").write_text("{}\n")
    (run / "checkpoint-final.pt").write_bytes(b"checkpoint")
    identity = {"plan_identity": _plan_identity(config, plan, True), "run": spec}
    hashes = {name: sha256_file(run / name) for name in
              ("run.json", "metrics.jsonl", "summary.json", "checkpoint-final.pt")}
    write_json(run / "completion.json", {"status": "completed",
        "run_identity_sha256": _digest(identity), "sha256": hashes})
    result = json.loads(aggregate(root).read_text())
    assert result["complete"] == 1 and not result["partial"]
    (run / "metrics.jsonl").write_text("tampered\n")
    assert json.loads(aggregate(root).read_text())["complete"] == 0
