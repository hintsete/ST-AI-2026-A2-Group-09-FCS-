import csv
from pathlib import Path

import pytest
import torch

from fcs.revision import analyse, run
from fcs.revision.policies import GENERATION_METHODS, create_policy
from fcs.revision.search import SearchConfig, genetic_search
from test_revision_search import problem_pair


@pytest.mark.parametrize("crossover,mutation", [("uniform", "bitflip"), ("feasible", "guided-swap")])
def test_generation_counts_are_reproducible_search_prefixes(crossover, mutation):
    prefixes = []
    for count in (20, 10, 5):
        _, problem = problem_pair(17, 23)
        result = genetic_search(problem, SearchConfig(generations=count, memory_enabled=False,
                                crossover_mode=crossover, mutation_mode=mutation, track_generation_metrics=True),
                                seed=2, round_id=3)
        trace = result.audit["generation_trace"]
        assert [row["generation"] for row in trace] == list(range(count + 1))
        assert result.audit["generations"] == count
        assert result.audit["fitness_requests"] == 24 * (count + 1)
        assert result.selected.fitness == trace[-1]["best_objective"]
        assert result.audit["gain_over_greedy"] == trace[-1]["best_gain_over_greedy"]
        assert trace[0]["objective_improvement"] is None
        assert all(row["objective_improvement"] >= 0 for row in trace[1:])
        assert all(0 < row["population_diversity"] <= 1 for row in trace)
        times = [row["cumulative_scheduler_runtime_ms"] for row in trace]
        assert times == sorted(times) and times[0] > 0
        assert sum(row["repair_count"] for row in trace) == problem.repair_count
        assert sum(row["objective_evaluations"] for row in trace) == problem.objective_evaluations
        assert problem.feasible(result.selected.group)
        prefixes.append([{k: v for k, v in row.items() if k != "cumulative_scheduler_runtime_ms"} for row in trace])
    assert prefixes[2] == prefixes[1][:6] == prefixes[0][:6]
    assert prefixes[1] == prefixes[0][:11]


def test_default_and_generation_logging_do_not_change_search():
    _, plain = problem_pair(3, 20)
    _, measured = problem_pair(3, 20)
    a = genetic_search(plain, SearchConfig(memory_enabled=False), seed=7, round_id=1)
    b = genetic_search(measured, SearchConfig(memory_enabled=False, track_generation_metrics=True), seed=7, round_id=1)
    assert a.selected == b.selected and a.incumbent == b.incumbent
    assert a.audit["generations"] == 20
    assert a.audit == {k: v for k, v in b.audit.items() if k != "generation_trace"}
    assert plain.objective_evaluations == measured.objective_evaluations


@pytest.mark.parametrize("value", [0, -1, True, 5.5, "10"])
def test_invalid_generation_counts(value):
    with pytest.raises(ValueError, match="positive integer"):
        SearchConfig(generations=value)


def test_runner_ga_generations_override(monkeypatch):
    config = "experimental-revision/configs/ausr_mutation_smoke.yaml"
    monkeypatch.setattr("sys.argv", ["run", "--config", config, "--methods", "b0_uniform",
                                     "--ga-generations", "5", "--device", "cpu"])

    def inspect(study, runs, *_args, **_kwargs):
        assert len(runs) == 1
        policy = create_policy("b0_uniform", [], 1, clients_per_round=10, request_rate=0.1,
                               options=study.method_options["b0_uniform"])
        assert policy.search_config.generations == 5
        assert policy.search_config.track_generation_metrics
        assert policy.search_config.population_size == 24
        assert policy.archive is None
        return 0

    monkeypatch.setattr(run, "execute", inspect)
    run.main()


def test_generation_runs_save_matched_results_and_generate_plots(tmp_path):
    configs = Path("experimental-revision/configs")
    smoke = run.load_study(configs / "ausr_generations_smoke.yaml")
    pilot = run.load_study(configs / "ausr_generations_pilot.yaml")
    assert smoke.methods == pilot.methods == list(GENERATION_METHODS)
    assert smoke.rounds == 10 and pilot.rounds == 100
    assert smoke.partitions == pilot.partitions == [101]
    assert run.setting_conflicts(smoke, pilot) == ["rounds: 10 / 100"]

    study = run.Study("test_generations", str(tmp_path), {"synthetic": {"learning_rate": 0.1}},
                      smoke.methods, [0.5], [1], clients=80, clients_per_round=4, rounds=2,
                      test_last_rounds=1, minimum_client_examples=8).validate()
    assert run.execute(study, run.plan(study), torch.device("cpu"), None) == 6
    rows = analyse.load_runs(study)
    for key in ("seeds", "partition_sha256", "initial_model_sha256", "eligible_counts", "deadline"):
        assert all(row[key] == rows[0][key] for row in rows)
    blocks, skipped = analyse.complete_blocks(study, rows)
    assert skipped == 0
    analyse.generation_reports(study, blocks, tmp_path)
    for stem in ("ga_convergence", "ga_scheduler_runtime"):
        assert (tmp_path / f"{stem}_synthetic_moderate_a0.5.png").stat().st_size > 0

    with (tmp_path / "ga_generation_comparison.csv").open() as stream:
        comparison = {(row["method"], row["reference"]): row for row in csv.DictReader(stream)}
    baseline = comparison["b0_uniform_g20", "b0_uniform_g20"]
    assert float(baseline["runtime_speedup"]) == 1
    assert float(baseline["objective_evaluation_reduction_percent"]) == 0
    reduced = comparison["b0_uniform_g5", "b0_uniform_g20"]
    assert float(reduced["objective_evaluation_reduction_percent"]) > 0
    assert ("b0_feasible_swap_g5", "b0_feasible_swap_g20") in comparison

    with (tmp_path / "ga_convergence.csv").open() as stream:
        curves = list(csv.DictReader(stream))
    assert {int(row["generation"]) for row in curves if row["method"] == "b0_uniform_g5"} == set(range(6))
