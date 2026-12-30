import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.deadlines import DeadlineConfig
from fcs.revision import analyse, run
from fcs.revision.policies import create_policy
from fcs.revision.search import GroupProblem, local_search
from test_revision_policies import WIDE, by_id, clients


def problem(uploads, *, limit=2, similarity=None, queues=None):
    n = len(uploads)
    return GroupProblem(
        [f"c{i:03d}" for i in range(n)], np.eye(n) if similarity is None else similarity,
        [0.0] * n if queues is None else queues, [1.0] * n, [0.1] * n, uploads,
        DeadlineConfig(5.0, 3.0, 1.0, 0.1, limit), 0.1,
    )


def test_local_search_finds_a_strictly_improving_feasible_exchange():
    similarity = np.eye(4)
    similarity[0, 1] = similarity[1, 0] = 1.0
    state = problem([0.65, 0.35, 0.60, 2.0], similarity=similarity, queues=[0.1, 0.05, 0.05, 0.0])
    result = local_search(state, 10, seed=4, round_id=2)
    assert result.incumbent.group == (0, 1)
    assert result.selected.group == (1, 2)
    assert result.selected.fitness > result.incumbent.fitness
    assert state.feasible(result.selected.group)
    assert result.audit["accepted_swaps"] == 1
    assert result.audit["feasible_swaps"] < result.audit["proposed_swaps"] <= 10
    assert local_search(state, 10, seed=4, round_id=2) == result


def test_swap_that_fits_the_upload_window_can_still_miss_the_deadline():
    similarity = np.eye(3)
    similarity[0, 1] = similarity[1, 0] = 1.0
    state = problem([0.65, 0.35, 0.60], similarity=similarity, queues=[0.1, 0.05, 0.05])
    state.compute[2] = 1.9
    assert state.feasible((2,))
    assert sum(state.upload[i] for i in (1, 2)) <= state.window
    assert not state.feasible((1, 2))
    result = local_search(state, 10, seed=4, round_id=2)
    assert result.selected.group == (0, 1)
    assert result.audit["proposed_swaps"] == 2
    assert result.audit["feasible_swaps"] == 0


@pytest.mark.parametrize("budget", [10, 30, 50])
def test_budget_counts_infeasible_neighbors_and_feasible_ties(budget):
    state = problem([0.1] * 28 + [2.0] * 28, limit=3)
    result = local_search(state, budget, seed=2, round_id=1)
    assert result.audit["proposed_swaps"] == budget
    assert 0 < result.audit["feasible_swaps"] < budget
    assert result.audit["accepted_swaps"] == 0
    assert result.selected == result.incumbent


@pytest.mark.parametrize("uploads,group", [([], ()), ([2.0, 2.0], ()), ([0.1], (0,)), ([0.1, 0.1], (0, 1))])
def test_empty_or_full_cohorts_have_no_neighbors(uploads, group):
    state = problem(uploads)
    result = local_search(state, 30, seed=1, round_id=1)
    assert result.selected.group == result.incumbent.group == group
    assert result.audit["proposed_swaps"] == 0


def test_single_client_cohort_stops_at_local_optimum():
    state = problem([0.1, 0.2, 0.3], limit=1, queues=[0.3, 0.2, 0.1])
    result = local_search(state, 50, seed=1, round_id=1)
    assert result.selected.group == (0,)
    assert result.audit["proposed_swaps"] == result.audit["feasible_swaps"] == 2
    assert result.audit["accepted_swaps"] == 0


@pytest.mark.parametrize("budget", [0, -1, 5.5, True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="positive integer"):
        local_search(problem([]), budget, seed=1, round_id=1)


def test_explicit_ga_preserves_default_search_and_b0_policy():
    people = clients()
    candidates = by_id(people)
    reports = {client: np.array([i, 1.0]) for i, client in enumerate(candidates)}
    decisions = []
    for method, options in [("b0_ga20", None), ("b0_ga20", {"search": "ga"}),
                            ("row_c", None), ("b0_greedy", {"search": "ga"})]:
        policy = create_policy(method, people, 1, clients_per_round=3, request_rate=0.1, options=options)
        assert policy.archive is None
        assert policy.search_config.generations == 20
        policy.declare_reports(1, tuple(candidates), 3)
        decisions.append(policy.prepare_selection(1, candidates, reports, WIDE, 0.0))
    assert all(decision == decisions[0] for decision in decisions)
    original = create_policy("ga", people, 1, clients_per_round=3, request_rate=0.1)
    assert original.archive is not None
    assert original.search == "ga"


def test_cli_overrides_are_passed_to_policy(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", "--config", "experimental-revision/configs/ausr_local_search_smoke.yaml",
                                     "--methods", "b0_ga20", "--search-mode", "local-search", "--local-search-budget",
                                     "50", "--device", "cpu"])

    def inspect(study, runs, *_args, **_kwargs):
        assert len(runs) == 1
        options = study.method_options[runs[0]["method"]]
        policy = create_policy("b0_ga20", [], 1, clients_per_round=10, request_rate=0.1, options=options)
        assert policy.search == "local-search"
        assert policy.local_search_budget == 50
        assert policy.archive is None
        return 0

    monkeypatch.setattr(run, "execute", inspect)
    run.main()


def test_matched_search_runs_save_round_metrics_and_comparison(tmp_path):
    configs = Path("experimental-revision/configs")
    smoke = run.load_study(configs / "ausr_local_search_smoke.yaml")
    pilot = run.load_study(configs / "ausr_local_search_pilot.yaml")
    assert len(smoke.methods) == 6 and smoke.methods == pilot.methods
    assert smoke.partitions == pilot.partitions == [101]
    assert run.setting_conflicts(smoke, pilot) == ["rounds: 10 / 100"]

    study = run.Study("search", str(tmp_path), {"synthetic": {"learning_rate": 0.1}},
                      smoke.methods, [0.5], [1], clients=80, clients_per_round=4, rounds=2,
                      test_last_rounds=1, minimum_client_examples=8).validate()
    assert run.execute(study, run.plan(study), torch.device("cpu"), None) == 6
    rows = analyse.load_runs(study)
    for key in ("seeds", "partition_sha256", "initial_model_sha256", "eligible_counts", "deadline"):
        assert all(row[key] == rows[0][key] for row in rows)
    for row in rows:
        if row["method"].startswith("b0_local"):
            budget = int(row["method"].removeprefix("b0_local"))
            search = [json.loads(line)["search"] for line in (row["folder"] / "rounds.jsonl").read_text().splitlines()]
            assert all(s["accepted_swaps"] <= s["feasible_swaps"] <= s["proposed_swaps"] <= budget for s in search)
            assert all(s["final_fitness"] >= s["incumbent_fitness"] for s in search)
            assert row["proposed_swaps_total"] == sum(s["proposed_swaps"] for s in search)
            assert row["repair_count_total"] == row["ga_rounds"] == 0
        assert row["objective_gain_over_greedy_mean"] >= 0
    blocks, skipped = analyse.complete_blocks(study, rows)
    assert skipped == 0
    analyse.search_comparison(study, blocks, tmp_path)
    with (tmp_path / "search_comparison.csv").open() as stream:
        results = list(csv.DictReader(stream))
    assert [r["method"] for r in results] == study.methods
    assert float(results[0]["objective_gain_over_greedy_mean"]) == 0.0
    for extension in ("pdf", "png"):
        assert (tmp_path / f"search_tradeoffs_synthetic_moderate_a0.5.{extension}").stat().st_size > 0
