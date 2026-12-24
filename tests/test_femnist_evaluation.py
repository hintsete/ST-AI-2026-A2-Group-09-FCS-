import json
from pathlib import Path

import pytest

from fcs.femnist_evaluation import (
    _analysis, _digest, _exact_wilcoxon, _plan_identity, _sustained, aggregate, build_plan, initialize_root,
    load_config,
)
from fcs.reproducibility import sha256_file, write_json


CONFIG = Path("configs/femnist_evaluation.yaml")


def test_final_plan_is_frozen_complete_and_smoke_is_disjoint():
    config = load_config(CONFIG)
    plan = build_plan(config)
    smoke = build_plan(config, smoke=True)
    assert len(plan) == 1080
    assert len(smoke) == 9
    assert sum(item["rounds"] for item in plan) == 51_840
    assert {item["method"] for item in plan} == set(config["methods"])
    assert {(item["alpha"], item["dropout_mean"]) for item in plan} == {
        (alpha, delta) for alpha in (0.1, 0.5) for delta in (0.1, 0.3, 0.5)}
    final_roots = {value for item in plan for key, value in item["seeds"].items()
                   if key not in ("replicate",)}
    smoke_roots = {value for item in smoke for key, value in item["seeds"].items()
                   if key not in ("replicate",)}
    assert final_roots.isdisjoint(smoke_roots)
    assert not any(item["test_evaluation"] for item in smoke)


def test_sustained_target_preserves_censoring():
    trajectory = [{"sample_weighted_accuracy": value}
                  for value in (0.01, 0.11, 0.12, 0.09, 0.10, 0.11, 0.12)]
    assert _sustained(trajectory, 0.10, 3) == 6
    assert _sustained(trajectory[:5], 0.10, 3) is None


def test_exact_wilcoxon_resolution_and_all_zero_handling():
    result = _exact_wilcoxon([1.0] * 8, 1e-12)
    assert result["p_two_sided"] == 0.0078125
    tied = _exact_wilcoxon([0.0] * 8, 1e-12)
    assert tied["p_two_sided"] == 1.0 and tied["nonzero_pairs"] == 0


def test_root_compatibility_and_partial_aggregation(tmp_path, monkeypatch):
    config = load_config(CONFIG)
    plan = build_plan(config, smoke=True)
    root = tmp_path / "root"
    protocol = Path("docs/paper_evidence/EVALUATION_AND_STATISTICS.md")
    assert protocol.is_file()
    initialize_root(root, CONFIG, config, plan, True, False)
    with pytest.raises(RuntimeError, match="pass --resume"):
        initialize_root(root, CONFIG, config, plan, True, False)
    initialize_root(root, CONFIG, config, plan, True, True)
    result = json.loads(aggregate(root).read_text())
    assert result["complete"] == 0 and result["expected"] == 9 and result["partial"]


def test_aggregation_accepts_only_hash_verified_completion(tmp_path):
    config = load_config(CONFIG)
    plan = build_plan(config, smoke=True)[:1]
    root = tmp_path / "root"
    initialize_root(root, CONFIG, config, plan, True, False)
    spec = plan[0]
    run = root / "runs" / spec["run_id"]
    run.mkdir(parents=True)
    for name in ("run.json", "summary.json"):
        write_json(run / name, {} if name == "run.json" else {"method": spec["method"]})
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
    result = json.loads(aggregate(root).read_text())
    assert result["complete"] == 0 and result["partial"]


def test_analysis_uses_all_twenty_blocks():
    config = {**load_config(CONFIG), "bootstrap_resamples": 50}
    completed = [{"run": run, "summary": {
        "restricted_rounds_to_target": 48, "nonempty_round_overrun_rate": 0.0,
        "jain_accepted_count_all_50": 0.5 + 0.001 * run["replicate"] * (run["method"] == "row_d"),
        "final_validation": {"sample_weighted_accuracy": 0.05},
    }} for run in build_plan(config)]
    result = _analysis(completed, config)
    record = next(r for r in result["families"]["fairness_deadline"]
                  if r["endpoint"] == "jain_accepted_count_all_50")
    assert record["pairs"] == 20
    assert record["wilcoxon"]["p_two_sided"] == pytest.approx(2 / 2**20)
