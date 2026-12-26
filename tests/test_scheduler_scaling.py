from pathlib import Path

import pytest

from fcs.scheduler_scaling import (
    METHODS, PROPOSED, _deadline, _make_fixture, _time_baseline, _time_proposed,
    historical_overhead, load_config, plot_scaling, summarize,
)


def test_small_fixture_exercises_scheduler_boundaries():
    config = load_config(Path("configs/scheduler_scaling.yaml"), smoke=True)
    config["clients_per_opportunity"] = 2
    fixture = _make_fixture(config, population_size=6, eligible_count=4, trial=0, smoke=True)
    deadline = _deadline(config)
    for method in METHODS:
        if method in PROPOSED:
            result = _time_proposed(method, fixture, config, deadline)
            assert "similarity_construction" in result["phases_seconds"]
            assert "capacity_solve" in result["phases_seconds"]
            assert "archive_maintenance" in result["phases_seconds"]
            assert bool(result["archive_size_before"]) == (method == "row_d")
        else:
            result = _time_baseline(method, fixture, config, deadline)
            assert "dispatch_recheck" in result["phases_seconds"]
        assert 0 <= result["selected_count"] <= 2
        assert result["scheduler_seconds"] > 0


def test_scaling_summary_and_plot_artifacts(tmp_path):
    rows = summarize([
        {"population_size": 50, "eligible_count": 25, "method": "row_d", "scheduler_seconds": seconds,
         "phases_seconds": {"archive_maintenance": 0.01}, "watchdog_stop": False}
        for seconds in (0.1, 0.3)
    ])
    assert rows[0]["samples"] == 2
    assert rows[0]["median_seconds"] == pytest.approx(0.2)
    assert rows[0]["p95_seconds"] == pytest.approx(0.29)
    plot_scaling(rows, [50], tmp_path)
    assert {file.name for file in tmp_path.iterdir()} == {
        "scheduler_median.svg", "scheduler_median.png", "scheduler_p95.svg", "scheduler_p95.png",
    }


def test_historical_ratio_matches_conditions():
    history = historical_overhead()
    assert len(history["femnist"]["conditions"]) == len(history["shakespeare"]["conditions"]) == 6
    assert history["femnist"]["matched_fedfair3_selection_only_ratio_range"][0] == pytest.approx(207.97, abs=0.01)
    assert history["shakespeare"]["matched_fedfair3_selection_only_ratio_range"][1] == pytest.approx(273.88, abs=0.01)
