from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.baselines import BaselineClient
from fcs.deadlines import DeadlineConfig
from fcs.revision import analyse, policies, run
from fcs.revision.search import SearchConfig
from fcs.revision.tasks import load_task
from fcs.revision.upload_admission import UploadGroupMonitor, UploadTimeHistory, reserve_upload_seconds


def test_upload_quantiles_preserve_b0_and_handle_missing_history():
    medians = {"a": 2., "b": 1., "returning": 3.}
    calibration = {"a": [1., 2., 3., 4., 6.], "b": [None, -5, np.inf, np.nan, 0, 8.]}
    median, p75, p90 = (UploadTimeHistory(q, medians, calibration) for q in (0.50, 0.75, 0.90))
    assert [model.predict("a") for model in (median, p75, p90)] == pytest.approx([2., 4., 5.2])
    assert p75.predict("b") == 1.0 and p75.predict("returning") == 3.0
    p75.observe("returning", 0.)
    p75.observe("returning", None)
    for seconds in (4., 5., 6., 7.):
        p75.observe("returning", seconds)
        assert p75.predict("returning") == 3.0
    p75.observe("returning", 10.)
    assert p75.predict("returning") == 7.0
    median.observe("a", 50.)
    assert median.predict("a") == 2.0
    assert UploadTimeHistory(0.90, {"a": 2.}, {"a": [1.] * 5}).predict("a") == 2.0
    with pytest.raises(ValueError, match="upload_quantile"):
        UploadTimeHistory(0.1, medians, calibration)


def test_risk_buffer_is_bounded_and_preserves_singleton_feasibility():
    assert reserve_upload_seconds(2., 8., 0.5, 0., 0.10) == 2.0
    assert reserve_upload_seconds(2., 8., 0.0, 0., 0.10) == pytest.approx(2.20)
    assert reserve_upload_seconds(2., 8., 0.0, 3., 0.10) == pytest.approx(2.05)
    assert reserve_upload_seconds(2., 2.1, 0.0, 0., 0.10) == pytest.approx(2.05)
    assert reserve_upload_seconds(2., 2., 0.0, 0., 0.10) == 2.0


def test_risk_only_changes_reserved_resources_not_objective_or_arrivals(monkeypatch):
    candidates = {c: BaselineClient(c, 20, .2, 1.0) for c in ("a", "b", "c")}
    reports = dict(zip(candidates, np.eye(3), strict=True))
    deadline = DeadlineConfig(600., 5., 2.07, .74, 2)
    problems = []
    search = policies.genetic_search

    def trace(problem, config, **kwargs):
        assert config == SearchConfig(memory_enabled=False) and kwargs["archive"] is None
        problems.append(problem)
        return search(problem, config, **kwargs)

    monkeypatch.setattr(policies, "genetic_search", trace)
    objects = []
    for strength in (0., 0.10):
        policy = policies.create_policy("b0_risk", tuple(candidates.values()), 5, clients_per_round=2,
                                        request_rate=0.1, options={"reliability_risk": strength})
        policy.acceptance[:] = [0.1, 0.5, 0.1]
        policy.queue[:] = [0.1, 0.2, 0.0]
        policy.declare_reports(1, tuple(candidates), 2)
        decision = policy.prepare_selection(1, candidates, reports, deadline, 0.)
        assert all(problems[-1].feasible((i,)) for i in range(3))
        assert decision.evidence["fitness_requests"] == 504
        objects.append(policy)

    base, risk = problems
    assert base.feasible((0, 2)) and not risk.feasible((0, 2))
    assert base.score((0,)).fitness == risk.score((0,)).fitness
    np.testing.assert_array_equal(objects[0].arrivals, objects[1].arrivals)


def test_monitor_marks_starvation_within_predecision_buckets():
    monitor = UploadGroupMonitor({"a": 1., "b": 2., "c": 4.})
    first = monitor.record(set("abc"), set("ab"), {"b"}, {"b"}, {"a": .2, "b": .5, "c": .9},
                           {"a": 1., "b": 2., "c": 0.})
    monitor.record(set("ac"), set("ac"), {"c"}, set(), {"a": .2, "c": .9}, {"a": 3., "c": 1.})
    assert first["reliability"]["low"]["mean_eligible_backlog"] == 1.0
    grouped = monitor.summary()
    assert grouped["reliability"]["low"]["eligible"] == 2
    assert grouped["reliability"]["low"]["eligible_clients_never_invited_in_group"] == 1
    assert grouped["reliability"]["low"]["mean_eligible_backlog"] == 2.0
    assert grouped["upload_speed"]["medium"]["accepted_per_eligible"] == 1.0


@pytest.mark.parametrize("preset, rounds", [("smoke", 10), ("pilot", 100)])
def test_variance_presets_keep_paired_baseline_settings(preset, rounds):
    folder = Path("experimental-revision/configs")
    study = run.load_study(folder / f"ausr_upload_{preset}.yaml")
    reference = run.load_study(folder / f"ausr_femnist_{preset}.yaml")
    assert study.rounds == rounds and study.tasks == reference.tasks
    assert [r["method"] for r in run.plan(study)] == list(policies.B0_UPLOAD_LABELS)
    assert {(r["partition"], r["alpha"]) for r in run.plan(study)} == {(101, 0.1)}
    assert study.method_options["b0_p75_risk"] == {"upload_quantile": 0.75, "reliability_risk": 0.10}


def test_paired_runner_preserves_realized_draws_and_updates_history_only_after_outcomes(tmp_path):
    arms = ["row_c", "b0_median", "b0_p75", "b0_risk", "b0_p75_risk", "b0_p90"]
    preset = run.load_study(Path("experimental-revision/configs/ausr_upload_smoke.yaml"))
    study = run.Study("upload", str(tmp_path), {"synthetic": {"learning_rate": 0.1}}, arms, [0.1], [101],
                      clients=140, clients_per_round=3, minimum_client_examples=8, rounds=5,
                      test_last_rounds=2, method_options=preset.method_options).validate()
    data = load_task("synthetic", None, torch.device("cpu"))
    specs = run.plan(study)
    block = run.build_block(study, specs[0], data.spec, data.labels)
    results = {spec["method"]: run.run_one(study, spec, data, block=block) for spec in specs}
    base = results["row_c"][1]
    median = results["b0_median"][1]
    for left, right in zip(base, median, strict=True):
        for key in ("selected", "accepted", "search", "report_seconds", "deadline_misses", "val"):
            assert left[key] == right[key]

    durations = {c: info.upload_seconds for c, info in block.clients.items()}
    observed = {}
    for arm in arms[1:]:
        summary, rows = results[arm]
        options = study.method_options.get(arm, {})
        calibration = {c: block.environment.calibration_upload_seconds(c, u) for c, u in durations.items()}
        history = UploadTimeHistory(options.get("upload_quantile", 0.5), durations, calibration)
        assert summary["eligible_counts"] == block.eligible
        probabilities = dict.fromkeys(durations, 0.5)
        for row in rows:
            for c, sample in row["upload_predictions"].items():
                realized = durations[c] * block.environment.upload_slowdown(c, row["round"])
                assert sample["realized_seconds"] == realized
                assert sample["predicted_seconds"] == history.predict(c)
                assert sample["error_seconds"] == realized - history.predict(c)
                assert sample["p_hat_before_feedback"] == pytest.approx(probabilities[c])
                observed.setdefault((row["round"], c), {})[arm] = (sample["predicted_seconds"], realized)
            for c, sample in row["upload_predictions"].items():
                probabilities[c] = 0.8 * probabilities[c] + 0.2 * float(c in row["accepted"])
                # In this fixture every round's simulated completion precedes the next opportunity.
                assert row["completion_seconds"] < study.round_seconds
                if row["statuses"][c] in ("success", "late_return"):
                    history.observe(c, sample["realized_seconds"])
        for groups in summary["service_groups"].values():
            assert sum(g["accepted"] for g in groups.values()) == summary["accepted"]
            assert sum(g["eligible"] for g in groups.values()) == sum(block.eligible.values())
    shared = [by_arm for by_arm in observed.values() if {"b0_median", "b0_p75"} <= by_arm.keys()]
    assert any(pair["b0_median"][0] != pair["b0_p75"][0] for pair in shared)
    assert all(pair["b0_median"][1] == pair["b0_p75"][1] for pair in shared)
    blocks = {("synthetic", "moderate", 0.1): {101: {arm: s for arm, (s, _) in results.items()}}}
    assert len(analyse.upload_service_rows(blocks)) == 6 * 5
