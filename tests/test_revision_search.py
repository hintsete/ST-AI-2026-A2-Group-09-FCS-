import numpy as np
import pytest

from fcs.deadlines import DeadlineConfig, ResourceReservation
from fcs.direct_ga import (
    PersistentParetoArchive, RevisionFitnessState, RevisionGAConfig, exact_best_group,
    greedy_incumbent, run_direct_ga,
)
from fcs.gradient_coverage import SimilarityMatrix
from fcs.revision.policies import similarity_matrix
from fcs.revision.search import GroupArchive, GroupProblem, SearchConfig, genetic_search


def problem_pair(seed, n, k=4, universe=None):
    rng = np.random.default_rng(seed)
    ids = tuple(sorted(rng.choice(universe or [f"c{i:03d}" for i in range(n)], n, replace=False).tolist()))
    sim = similarity_matrix(rng.normal(size=(n, 6)) + 0.4)
    queue, accept = rng.random(n) * 0.3, rng.random(n)
    compute, upload = rng.random(n) * 0.4, rng.exponential(0.5, n)
    deadline = DeadlineConfig(3600, 4.0, 1.5, 0.74, k)
    resources = {c: ResourceReservation(c, True, float(a), float(b)) for c, a, b in zip(ids, compute, upload)}
    old = RevisionFitnessState(SimilarityMatrix(ids, sim), dict(zip(ids, queue)), dict(zip(ids, accept)),
                               resources, deadline, 0.2)
    return old, GroupProblem(ids, sim, queue, accept, compute, upload, deadline, 0.2)


def names(problem, scored):
    return tuple(problem.ids[i] for i in scored.group)


@pytest.mark.parametrize("repair", [True, False])
@pytest.mark.parametrize("n", [0, 1, 2, 9, 22])
def test_matches_published_search_when_last_generation_is_skipped(n, repair):
    for seed in range(4):
        old, new = problem_pair(seed, n)
        left = run_direct_ga(old, RevisionGAConfig(repair_enabled=repair), seed=5, round_id=seed)
        right = genetic_search(new, SearchConfig(repair_enabled=repair, memory_enabled=False,
                                                 score_last_generation=False), seed=5, round_id=seed)
        assert names(new, right.selected) == left.selected.group
        assert names(new, right.incumbent) == left.incumbent.group == greedy_incumbent(old).group
        assert right.selected.fitness == pytest.approx(left.selected.fitness, abs=1e-14)
        assert right.audit["fitness_requests"] == left.audit["fitness_requests"]


def test_matches_published_archive_over_rounds():
    universe = [f"c{i:03d}" for i in range(24)]
    old_archive, new_archive = PersistentParetoArchive(cap=20), GroupArchive(cap=20)
    for round_id in range(1, 9):
        old, new = problem_pair(100 + round_id, 12, universe=universe)
        historical = old_archive.revalidate(old, round_id=round_id, repair_enabled=True)
        left = run_direct_ga(old, RevisionGAConfig(), seed=3, round_id=round_id, archive=old_archive,
                             memory_enabled=True)
        old_archive.update(old, left.feasible_groups, round_id=round_id, revalidated=historical)
        right = genetic_search(new, SearchConfig(score_last_generation=False), seed=3, round_id=round_id,
                               archive=new_archive)
        assert names(new, right.selected) == left.selected.group
        assert {g for g, _ in new_archive.entries} == {e.group for e in old_archive.entries}


def test_greedy_per_second_prefers_several_fast_clients():
    # One slow, slightly more valuable client fills the window; three fast ones also fit it.
    config = DeadlineConfig(3600, 1000.0, 3.0, 0.74, 4)
    problem = GroupProblem(("a", "b", "c", "d"), np.eye(4), [3.0, 1.0, 1.0, 1.0], [0.5] * 4,
                           [0.1] * 4, [2.9, 1.0, 1.0, 1.0], config, 0.0, 1.0)
    assert problem.greedy().group == (0,)
    assert problem.greedy(per_second=True).group == (1, 2, 3)


def test_exact_and_never_worse_than_greedy():
    for seed in range(5):
        old, new = problem_pair(seed, 10)
        best = new.exact()
        assert names(new, best) == exact_best_group(old).group
        found = genetic_search(new, SearchConfig(), seed=1, round_id=1)
        assert new.greedy().fitness - 1e-12 <= found.selected.fitness <= best.fitness + 1e-12
        assert new.feasible(found.selected.group)
        assert found.audit["fitness_requests"] == 24 * 21


@pytest.mark.parametrize("n", [0, 1, 10, 22])
def test_archive_disabled_ignores_supplied_archive_and_keeps_full_search(monkeypatch, n):
    archive = GroupArchive()

    def unexpected(*args, **kwargs):
        pytest.fail("archive access with memory disabled")

    monkeypatch.setattr(archive, "revalidate", unexpected)
    monkeypatch.setattr(archive, "update", unexpected)
    deadline = DeadlineConfig(3600, 3.0, 1.25, 0.74, 4)
    problem = GroupProblem(tuple(f"c{i:03d}" for i in range(n)), np.eye(n), [0.2] * n, [0.5] * n,
                           [0.1] * n, [0.4] * n, deadline, 0.2)
    config = SearchConfig(memory_enabled=False)
    greedy = problem.greedy()
    found = genetic_search(problem, config, seed=5, round_id=2, archive=archive)
    assert found.incumbent == greedy
    assert found.selected.rank <= greedy.rank
    assert problem.feasible(found.selected.group)
    assert found.audit["remembered_groups"] == 0
    assert found.audit["fitness_requests"] == (24 * 21 if n > 1 else n)
    assert found.audit["generations"] == (20 if n > 1 else 0)
    if n >= 10:
        assert problem.repair_count > 0
    if n > 1:
        limited = genetic_search(problem, SearchConfig(memory_enabled=False, max_fitness_requests=1),
                                 seed=5, round_id=2, archive=archive)
        assert limited.selected == greedy


def test_repair_yield_is_reported_before_repair():
    _, new = problem_pair(2, 22)
    audit = genetic_search(new, SearchConfig(), seed=1, round_id=1).audit
    assert audit["usable_requests"] == audit["fitness_requests"] > audit["raw_feasible_requests"]
    assert 0 < new.repair_count <= new.repair_removals
    assert new.repair_count <= audit["fitness_requests"] - audit["raw_feasible_requests"]
    assert 0 < new.objective_evaluations < audit["fitness_requests"]
