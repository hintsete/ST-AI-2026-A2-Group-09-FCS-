import json
from pathlib import Path

import pytest

from fcs.femnist_evaluation import (
    _analysis, _digest, _exact_wilcoxon, _plan_identity, _sustained, aggregate, build_plan, initialize_root,
    load_config,
)
from fcs.reproducibility import sha256_file, write_json


CONFIG = Path("configs/femnist_evaluation.yaml")


def _save_completed_run(root, plan_identity, spec, summary):
    run = root / "runs" / spec["run_id"]
    run.mkdir(parents=True)
    write_json(run / "run.json", {})
    write_json(run / "summary.json", summary)
    (run / "metrics.jsonl").write_text("{}\n")
    (run / "checkpoint-final.pt").write_bytes(b"checkpoint")
    identity = {"plan_identity": plan_identity, "run": spec}
    hashes = {name: sha256_file(run / name) for name in
              ("run.json", "metrics.jsonl", "summary.json", "checkpoint-final.pt")}
    write_json(run / "completion.json", {"status": "completed",
        "run_identity_sha256": _digest(identity), "sha256": hashes})
    return run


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


def test_greedy_ablation_smoke_has_matched_descriptive_comparisons():
    config = load_config(CONFIG)
    plan = build_plan(config, smoke=True, greedy_ablation=True)
    assert len(build_plan(config, greedy_ablation=True)) == 600
    assert len(plan) == 5 and sum(spec["rounds"] for spec in plan) == 10
    assert all(spec["seeds"] == plan[0]["seeds"] for spec in plan)
    assert all(spec["partition_dir"] == plan[0]["partition_dir"] for spec in plan)
    completed = [{"run": spec, "summary": {
        "accepted": 3 if spec["method"] == "row_c" else 2,
        "jain_accepted_count_all_50": 0.20, "jain_accepted_per_eligible_opportunity": 0.25,
        "scheduler_seconds": 0.5, "final_validation": {"sample_weighted_accuracy": 0.04},
        "ga_feasible_offspring_yield": 0.9,
    }} for spec in plan]
    analysis = _analysis(completed, config, plan, descriptive_only=True)
    comparisons = analysis["families"]["greedy_ablation"]
    assert analysis["descriptive_only"] and len(comparisons) == 21
    assert all(record["pairs"] == 1 and "wilcoxon" not in record for record in comparisons)
    assert {record["contrast"] for record in comparisons} == {
        "row_c-greedy_accepted", "greedy_accepted-greedy_invitation", "row_c-row_b", "row_d-row_c",
    }
    accepted = next(record for record in comparisons
                    if record["contrast"] == "row_c-greedy_accepted" and record["endpoint"] == "accepted")
    assert accepted["mean_difference"] == 1


def test_exact_wilcoxon_resolution_and_all_zero_handling():
    result = _exact_wilcoxon([1.0] * 8, 1e-12)
    assert result["p_two_sided"] == 0.0078125
    assert _exact_wilcoxon([1.0] * 20, 1e-12)["p_two_sided"] == 2 / 2**20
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
    run = _save_completed_run(root, _plan_identity(config, plan, True), spec,
                              {"method": spec["method"]})
    result = json.loads(aggregate(root).read_text())
    assert result["complete"] == 1 and not result["partial"]
    (run / "metrics.jsonl").write_text("tampered\n")
    result = json.loads(aggregate(root).read_text())
    assert result["complete"] == 0 and result["partial"]


@pytest.mark.parametrize("first,last,expected_effect", [(1, 8, 0.0), (9, 20, 0.10), (1, 20, 0.06)],
                         ids=["original", "extension", "combined"])
def test_aggregation_uses_planned_pairs(tmp_path, first, last, expected_effect):
    config = load_config(CONFIG)
    config["bootstrap_resamples"] = 64
    plan = [spec for spec in build_plan(config)
            if spec["alpha"] == 0.1 and spec["dropout_mean"] == 0.1
            and first <= spec["replicate"] <= last]
    plan_identity = _plan_identity(config, plan, False)
    root = tmp_path / "saved-study"
    initialize_root(root, CONFIG, config, plan, False, False)
    for spec in plan:
        replicate = spec["replicate"]
        if spec["method"] == "row_d":
            jain = 0.3 if replicate > 8 else 0.2
            final_test = None if replicate == last else {"sample_weighted_accuracy": 0.04}
        elif spec["method"] == "random":
            jain = 0.2
            final_test = {"sample_weighted_accuracy": 0.04}
        else:
            continue
        _save_completed_run(root, plan_identity, spec, {
            "jain_accepted_count_all_50": jain, "final_test": final_test,
            "nonempty_round_overrun_rate": 0.0,
        })

    archived = root / "aggregation.json"
    archived.write_text("preserved historical output\n")
    output = tmp_path / "recalculated" / "aggregation.json"
    analysis = json.loads(aggregate(root, output=output).read_text())["paired_analysis"]
    records = {(row["contrast"], row["endpoint"]): row
               for family in analysis["families"].values() for row in family}
    fairness = records["row_d-random", "jain_accepted_count_all_50"]
    assert fairness["status"] == "complete"
    assert fairness["pairs"] == last - first + 1
    assert fairness["planned_replicate_ids"] == list(range(first, last + 1))
    assert fairness["missing_replicate_ids"] == []
    assert fairness["mean_difference"] == pytest.approx(expected_effect)
    assert fairness["holm_adjusted_p"] == min(1.0, 60 * fairness["wilcoxon"]["p_two_sided"])

    accuracy = records["row_d-random", "final_weighted_test_accuracy"]
    assert accuracy["status"] == "unavailable"
    assert accuracy["pairs"] == last - first
    assert accuracy["missing_replicate_ids"] == [last]
    assert "wilcoxon" not in accuracy and "holm_adjusted_p" not in accuracy
    missing_baseline = records["row_d-fedcs", "jain_accepted_count_all_50"]
    assert missing_baseline["pairs"] == 0
    assert missing_baseline["missing_replicate_ids"] == list(range(first, last + 1))
    assert analysis["available_hypotheses"] == {"learning": 0, "fairness_deadline": 2, "ablation": 0}
    assert archived.read_text() == "preserved historical output\n"
    with pytest.raises(FileExistsError):
        aggregate(root, output=output)
