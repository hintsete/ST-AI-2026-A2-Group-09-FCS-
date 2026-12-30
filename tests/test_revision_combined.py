import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from fcs.revision import analyse, run
from fcs.revision.gradient_reports import GradientReportConfig
from fcs.revision.policies import create_policy
from fcs.revision.tasks import load_task

CONFIGS = Path("experimental-revision/configs")


def effective(study, method):
    policy = create_policy(method, [], 1, clients_per_round=10, request_rate=0.1,
                           options=study.method_options.get(method))
    report = GradientReportConfig(**study.gradient_reports.get(method, {}))
    return {
        "reports": report, "quantile": policy.upload_quantile, "archive": policy.archive is not None,
        "generations": policy.search_config.generations, "crossover": policy.search_config.crossover_mode,
        "mutation": policy.search_config.mutation_mode, "credit": policy.credit, "search": policy.search,
    }


def test_track5_plans_and_leave_one_out_components():
    studies = {name: run.load_study(CONFIGS / f"ausr_combined_{name}.yaml")
               for name in ("smoke", "pilot", "ablation", "full")}
    smoke, pilot, ablation, full = studies.values()
    assert [len(run.plan(s)) for s in studies.values()] == [6, 18, 15, 1280]
    assert [s.rounds for s in studies.values()] == [10, 100, 100, 300]
    assert len({s.output_root for s in studies.values()}) == 4
    assert pilot.partitions == ablation.partitions == [101, 102, 103]
    assert all(s.coverage_weight == 1 and s.monitor_upload_groups for s in studies.values())
    original = run.load_study(CONFIGS / "main.yaml")
    assert set(original.methods) <= set(full.methods)
    assert len(run.plan(original)) == 880
    assert (full.tasks, full.alphas, full.partitions) == (original.tasks, original.alphas, original.partitions)
    assert {entry.split(":")[0] for entry in run.setting_conflicts(original, full)} == {
        "method_options", "gradient_reports", "monitor_upload_groups"}
    assert original.test_last_rounds == full.test_last_rounds == 10
    combined = effective(pilot, "ausr_combined")
    assert combined["generations"] == 5 and combined["quantile"] == 0.75
    assert combined["reports"] == GradientReportConfig(mode="cache", refresh_rounds=5)
    assert combined["crossover"] == "uniform" and combined["mutation"] == "bitflip"
    assert all(effective(s, "ausr_combined") == combined for s in studies.values())
    assert effective(full, "combined_median") == effective(ablation, "combined_median")
    for variant, key in (("no_cache", "reports"), ("median", "quantile"), ("ga20", "generations"),
                         ("archive", "archive")):
        options = effective(ablation, f"combined_{variant}")
        assert {k for k in combined if combined[k] != options[k]} == {key}


def test_combined_cache_prediction_and_resume_with_a_synthetic_partition(tmp_path):
    preset = run.load_study(CONFIGS / "ausr_combined_pilot.yaml")
    study = replace(preset, output_root=str(tmp_path), tasks={"synthetic": {"learning_rate": 0.1}},
                    methods=["ga", "b0", "ausr_combined"], alphas=[0.5], partitions=[101],
                    rounds=6, clients=80, minimum_client_examples=8, clients_per_round=4,
                    test_last_rounds=1).validate()
    device = torch.device("cpu")
    specs = run.plan(study)
    assert run.execute(study, specs, device, None) == 3
    assert run.execute(study, specs, device, None) == 0
    rows = analyse.load_runs(study)
    for key in ("seeds", "initial_model_sha256", "eligible_counts", "partition_sha256", "deadline"):
        assert all(row[key] == rows[0][key] for row in rows)
    by_method = {row["method"]: row for row in rows}
    combined = by_method["ausr_combined"]
    assert combined["cached_report_count_total"] > 0
    assert combined["gradient_report_age_max"] in range(1, 5)
    assert combined["gradient_report_bytes_total"] < by_method["b0"]["gradient_report_bytes_total"]
    assert combined["upload_quantile"] == 0.75

    task = load_task("synthetic", None, device)
    block = run.build_block(study, specs[0], task.spec, task.labels)
    with (combined["folder"] / "rounds.jsonl").open() as stream:
        rounds = [json.loads(line) for line in stream]
    assert any(row["search"]["generations"] == 5 for row in rounds)
    assert all(row["search"]["remembered_groups"] == 0 for row in rounds)
    predictions = 0
    for row in rounds:
        for client, values in row["upload_predictions"].items():
            median = block.clients[client].upload_seconds
            assert values["predicted_seconds"] >= median
            assert values["realized_seconds"] == pytest.approx(
                median * block.environment.upload_slowdown(client, row["round"]))
            assert values["error_seconds"] == pytest.approx(values["realized_seconds"] - values["predicted_seconds"])
            predictions += 1
    assert predictions > 0
    blocks, skipped = analyse.complete_blocks(study, rows)
    assert skipped == 0
    contrasts = analyse.comparisons(study, blocks, ["ausr_combined"],
                                    (*analyse.TESTED, *analyse.TRACK5_SECONDARY))
    analyse.paper_tables(tmp_path, analyse.describe(study, blocks), contrasts, blocks, ["ausr_combined"])
    assert (tmp_path / "ieee_methods_synthetic_moderate_a0.5.tex").is_file()
    assert (tmp_path / "ieee_paired_synthetic_moderate_a0.5.tex").is_file()
    with (tmp_path / "paired_partition_differences.csv").open() as stream:
        differences = list(csv.DictReader(stream))
    assert differences and {row["partition"] for row in differences} == {"101"}
    assert any(row["endpoint"] == "gradient_report_bytes_total" for row in differences)
    assert all(row["pairs"] == 1 and row["paired_cohens_dz"] is None for row in contrasts)


def test_effect_size_uses_the_standard_deviation_of_paired_differences():
    stats = analyse.paired([2, 4, 7], [1, 2, 4], seed=1)
    assert stats["pairs"] == 3
    assert stats["mean_difference"] == pytest.approx(2)
    assert stats["paired_cohens_dz"] == pytest.approx(2)
    assert stats["ci_low"] < stats["mean_difference"] < stats["ci_high"]
