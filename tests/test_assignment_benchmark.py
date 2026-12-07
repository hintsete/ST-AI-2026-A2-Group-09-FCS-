import json

import pytest

from fcs.assignment_benchmark import learning_metrics
from fcs.assignment_report import signed_rank


def test_signed_rank_exact_with_ties_and_zero_differences():
    assert signed_rank([1, 1, 1, 0]) == {"w_plus": 6.0, "nonzero_pairs": 3, "p": 0.25}
    assert signed_rank([1, -1, 0]) == {"w_plus": 1.5, "nonzero_pairs": 2, "p": 1.0}
    assert signed_rank([0, 0])["p"] == 1.0


def test_target_time_charges_cumulative_scheduler_and_obeys_first_crossing(tmp_path):
    records = [{
        "round": index, "simulated_round_start_seconds": (index - 1) * 3600,
        "constraints": {"reserved_completion_seconds": service},
        "mixture_planner": {"planner_runtime_seconds": overhead},
        "global_validation": {"sample_weighted_accuracy": accuracy, "loss": 4.0},
        "accepted_client_count": 1,
    } for index, (service, overhead, accuracy) in enumerate([
        (0.2, 0.1, 0.04), (0.4, 0.3, 0.05), (0.1, 0.1, 0.06)
    ], 1)]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, records)))
    hit = learning_metrics(tmp_path, 0.05)["first_hit"]
    assert hit["round"] == 2
    assert hit["scheduled_elapsed_seconds"] == pytest.approx(3600.8)
    assert hit["active_seconds"] == pytest.approx(1.0)
    assert learning_metrics(tmp_path, 0.07)["first_hit"] is None

    (tmp_path / "initial_validation.json").write_text(json.dumps({
        "sample_weighted_accuracy": 0.05, "loss": 4.2,
    }))
    assert learning_metrics(tmp_path, 0.05)["first_hit"]["round"] == 0
    assert learning_metrics(tmp_path, 0.05, sustain_rounds=2)["first_hit"]["round"] == 3
