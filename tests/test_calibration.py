import math
from pathlib import Path

import numpy as np
import pytest

from fcs.capacity_reference import (
    CapacityReferenceResult, OperationalArrivals, build_reference_archive,
    solve_capacity_reference,
)
from fcs.deadlines import DeadlineConfig, ResourceReservation
from fcs.direct_ga import RevisionGAConfig, RevisionFitnessState, run_direct_ga
from fcs.gradient_coverage import SimilarityMatrix
from fcs.direct_scheduler import allocate_search_budget, verify_reference_witness
from fcs.evaluation_config import (
    load_phase3c_learning_config, load_phase3c_timing_config,
)


def _fixture():
    deadline = DeadlineConfig(100, 2.0, 1.0, 0.1, 1)
    resources = {
        "A": ResourceReservation("A", True, 0.1, 0.2),
        "B": ResourceReservation("B", True, 0.1, 0.2),
    }
    archive = build_reference_archive(
        population=("A", "B"), reservations=resources, deadline=deadline,
        metadata_seconds=0.1, construction_seed=9,
    )
    reference = solve_capacity_reference(
        archive=archive, requests=(0.5, 0.5), acceptance_estimates=(0.8, 0.4),
    )
    arrivals = OperationalArrivals(
        ("A", "B"), np.array([0.5, 0.5]),
        np.minimum(np.array([0.5, 0.5]), reference.predicted_service),
        np.array([0.5, 0.5]) - np.minimum(np.array([0.5, 0.5]), reference.predicted_service),
        {}, True,
    )
    return deadline, resources, reference, arrivals


def test_phase3c_strict_configs_load_with_frozen_seed_set_and_split():
    timing = load_phase3c_timing_config(Path("configs/calibration_timing.yaml"))
    learning = load_phase3c_learning_config(Path("configs/calibration_learning.yaml"))
    assert len(timing.calibration_states) == 5 and len(timing.heldout_states) == 3
    assert set(learning.method_policy_seeds) == {"random", "row_d"}
    assert {
        learning.model_seed, learning.environment_mapping_seed,
        learning.dropout_assignment_seed, learning.dropout_outcome_seed,
        learning.local_shuffle_seed, learning.probe_seed,
        learning.reference_archive_seed, *learning.method_policy_seeds.values(),
    } == set(range(47001, 47010))


def test_total_budget_subtracts_elapsed_and_dispatch_allowance_without_negative_time():
    snapshot = allocate_search_budget(
        total_seconds=0.05, elapsed_seconds=0.02, dispatch_allowance_seconds=0.005)
    assert snapshot.remaining_search_seconds == pytest.approx(0.025)
    exhausted = allocate_search_budget(
        total_seconds=0.05, elapsed_seconds=0.06, dispatch_allowance_seconds=0.005)
    assert exhausted.remaining_search_seconds == 0
    with pytest.raises(ValueError):
        allocate_search_budget(total_seconds=0.05, elapsed_seconds=-1,
                               dispatch_allowance_seconds=0.005)


def test_clock_controlled_watchdog_retains_incumbent_and_reports_components():
    class Clock:
        def __init__(self):
            self.value = 0.0
        def __call__(self):
            self.value += 0.01
            return self.value
    ids = ("A", "B")
    state = RevisionFitnessState(
        SimilarityMatrix(ids, np.eye(2)), {"A": 0.0, "B": 0.0},
        {"A": 0.5, "B": 0.5},
        {client: ResourceReservation(client, True, 0.1, 0.1) for client in ids},
        DeadlineConfig(10, 2, 1, 0.1, 1), 0.0,
    )
    result = run_direct_ga(
        state, RevisionGAConfig(population_size=8, generations=20), seed=1,
        round_id=1, watchdog_seconds=0.05, clock=Clock())
    assert result.audit["stop_reason"] == "watchdog"
    assert result.selected.fitness >= result.incumbent.fitness
    assert set(result.audit["component_seconds"]) == {
        "greedy_incumbent", "archive_revalidation_and_rescoring",
        "population_initialization", "evolution_repair_and_scoring",
    }


def test_reserve_excess_does_not_invalidate_feasible_reference_support():
    deadline, resources, reference, arrivals = _fixture()
    audit = verify_reference_witness(
        reference=reference, arrivals=arrivals, resources=resources,
        deadline=deadline, metadata_seconds=0.1, scheduler_seconds=0.2,
        dispatch_status={"A": "eligible", "B": "eligible"})
    assert audit.reserve_exceeded
    assert audit.status == "reference_witness_valid"
    assert audit.violating_support_probability_mass == 0


def test_executed_group_can_be_feasible_while_positive_reference_support_is_not():
    deadline, resources, reference, arrivals = _fixture()
    audit = verify_reference_witness(
        reference=reference, arrivals=arrivals, resources=resources,
        deadline=deadline, metadata_seconds=0.1, scheduler_seconds=0.05,
        dispatch_status={"A": "eligible", "B": "not_eligible"})
    assert audit.status == "reference_witness_invalid"
    assert audit.violating_support_probability_mass > 0


def test_no_dispatch_time_and_zero_probability_columns_are_handled_by_support():
    deadline, resources, reference, arrivals = _fixture()
    late = verify_reference_witness(
        reference=reference, arrivals=arrivals, resources=resources,
        deadline=deadline, metadata_seconds=0.1, scheduler_seconds=3.0,
        dispatch_status={"A": "eligible", "B": "eligible"})
    assert late.status == "reference_witness_invalid"
    probabilities = np.zeros_like(reference.probabilities)
    a_index = next(i for i, group in enumerate(reference.archive.groups)
                   if group.client_ids == ("A",))
    probabilities[a_index] = 1.0
    only_a = CapacityReferenceResult(
        reference.archive, probabilities, np.array([0.8, 0.0]), 0.0, 0.0, 0,
        True, 0.0, reference.planning_metadata_seconds,
        reference.planning_scheduler_seconds, True,
    )
    only_a_arrivals = OperationalArrivals(
        ("A", "B"), np.array([0.1, 0.0]), np.array([0.1, 0.0]),
        np.array([0.0, 0.0]), {}, True)
    audit = verify_reference_witness(
        reference=only_a, arrivals=only_a_arrivals, resources=resources,
        deadline=deadline, metadata_seconds=0.1, scheduler_seconds=0.05,
        dispatch_status={"A": "eligible", "B": "not_eligible"})
    assert audit.status == "reference_witness_valid"


def test_witness_check_never_mutates_frozen_arrivals_and_invalid_distribution_fails():
    deadline, resources, reference, arrivals = _fixture()
    before = arrivals.arrivals.copy()
    verify_reference_witness(
        reference=reference, arrivals=arrivals, resources=resources,
        deadline=deadline, metadata_seconds=0.1, scheduler_seconds=0.05,
        dispatch_status={"A": "eligible", "B": "not_eligible"})
    assert np.array_equal(arrivals.arrivals, before)
    invalid = CapacityReferenceResult(
        reference.archive, np.full_like(reference.probabilities, math.nan),
        reference.predicted_service, reference.objective, reference.first_order_residual,
        reference.iterations, reference.converged, reference.runtime_seconds,
        reference.planning_metadata_seconds, reference.planning_scheduler_seconds,
        reference.witness_satisfies_arrivals,
    )
    with pytest.raises(ValueError):
        verify_reference_witness(
            reference=invalid, arrivals=arrivals, resources=resources,
            deadline=deadline, metadata_seconds=0.1, scheduler_seconds=0.05,
            dispatch_status={"A": "eligible", "B": "eligible"})
