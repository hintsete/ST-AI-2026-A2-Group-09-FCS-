import numpy as np

from fcs.plotting import PRICING_SOLVERS, _pricing_samples, _validation_samples


def test_validation_alignment_uses_latest_completed_round():
    learning = {
        "random_fedavg": [{
            "trajectory": [
                {"scheduled_elapsed_seconds": 0, "accuracy": 0.125},
                {"scheduled_elapsed_seconds": 3610, "accuracy": 0.25},
                {"scheduled_elapsed_seconds": 7210, "accuracy": 0.50},
            ],
        }],
    }
    checkpoints = np.asarray([0, 3600, 7200, 10800])
    result = _validation_samples(learning, checkpoints)
    np.testing.assert_array_equal(result["random_fedavg"], [[12.5, 12.5, 25, 50]])


def test_pricing_trajectory_only_credits_complete_generations_and_final_budget():
    full = {
        "fitness_requests": 6,
        "best_score_by_generation": [4, 6, 5],
        "best_score": 7,
    }
    methods = dict.fromkeys(PRICING_SOLVERS, full)
    methods["no_elitism"] = {**full, "best_score_by_generation": [4, 6]}
    methods["random_search"] = {"best_score_by_request": [1, 2, 4, 5, 5, 8]}
    requests, gaps = _pricing_samples([{"methods": methods, "exact_score": 10}],
                                     {"ga_population_size": 3, "ga_elites": 1})
    np.testing.assert_array_equal(requests, [3, 4, 5, 6])
    np.testing.assert_array_equal(gaps["ga"], [[60, 60, 40, 30]])
    np.testing.assert_array_equal(gaps["no_elitism"], [[60, 60, 60, 30]])
    np.testing.assert_array_equal(gaps["random_search"], [[60, 50, 50, 20]])
