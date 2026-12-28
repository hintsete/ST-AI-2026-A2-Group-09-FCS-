from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from fcs.deadlines import DeadlineConfig, evaluate_metadata_phase
from fcs.revision import analyse, run
from fcs.revision.loss_utility import DEFAULT_LOSS_QUANTILES, LOSS_REPORT_BYTES, loss_report_transfers, normalize_probe_losses
from fcs.revision.search import GroupProblem, SearchConfig, genetic_search
from fcs.revision.tasks import Learner, dirichlet_partition, load_task


def test_normalization_bounds_outliers_and_ignores_invalid_missing_or_other_clients():
    raw = {str(i): float(i) for i in range(1, 10)}
    raw.update({"outlier": 1e30, "nan": np.nan, "inf": np.inf, "negative": -1., "outside": 1e50})
    clients = [c for c in raw if c != "outside"] + ["unseen"]
    reports, norm = normalize_probe_losses(clients, raw, (0.1, 0.9))
    assert norm["1"] == 0. and norm["5"] == .5 and norm["9"] == norm["outlier"] == 1.
    assert "outside" not in norm
    for client in ("nan", "inf", "negative", "unseen"):
        assert reports[client] is None and norm[client] == 0.
    assert normalize_probe_losses(["a", "b"], {"a": 7., "b": 7.}, (.1, .9))[1] == {"a": 0., "b": 0.}
    assert normalize_probe_losses(["a", "b"], None, (.1, .9))[1] == {"a": 0., "b": 0.}
    assert normalize_probe_losses(clients, raw, (0., 1.))[1]["9"] < norm["9"]


def test_appended_scalar_overhead_accounts_for_partial_transfer():
    metadata = evaluate_metadata_phase(
        client_ids=("a", "b"), round_start_status={"a": "eligible", "b": "eligible"},
        compute_seconds={"a": 0., "b": 0.}, upload_seconds={"a": 2., "b": 2.},
        cutoff_seconds=3.8, scheduler_reserve_seconds=0.74, current_status_at=lambda *_: "eligible",
        interval_available=lambda *_: True,
    )
    assert metadata.valid_report_count == 1
    wire_bytes, seconds = loss_report_transfers(metadata, 20)
    assert wire_bytes == 6
    assert seconds == pytest.approx(.6)


def test_probe_loss_reuses_forward_pass_and_gradients_are_unchanged(monkeypatch):
    data = load_task("synthetic", None, torch.device("cpu"))
    partition = dirichlet_partition(data.labels, clients=4, alpha=.1, seed=7, minimum=20)
    learner = Learner(data, partition, batch_size=32, local_epochs=1, learning_rate=.1,
                      probe_examples=16, probe_seed=2, model_seed=3)
    clients, state = partition.client_ids[:2], learner.state()
    forward_calls, loss_calls = [], []
    handle = learner.model.register_forward_hook(lambda *_: forward_calls.append(True))
    original_loss = F.cross_entropy

    def count_loss(*args, **kwargs):
        loss_calls.append(True)
        return original_loss(*args, **kwargs)

    monkeypatch.setattr(F, "cross_entropy", count_loss)
    plain = learner.head_gradients(clients, state)
    assert len(forward_calls) == 1 and not loss_calls
    losses = {}
    with_loss = learner.head_gradients(clients, state, probe_losses=losses)
    assert len(forward_calls) == 2 and len(loss_calls) == 1
    handle.remove()
    for c in clients:
        np.testing.assert_array_equal(plain[c], with_loss[c])
        x, y = data.batch("train", learner.probes[c])
        assert losses[c] == pytest.approx(float(original_loss(learner.model(x), y).detach()))


def test_acceptance_weighted_loss_changes_greedy_repair_and_ga():
    inputs = (("a", "b", "c"), [[1., .8, 0.], [.8, 1., 0.], [0., 0., 1.]], [0.] * 3,
              [1., 1., .75], [.1] * 3, [.4] * 3, DeadlineConfig(600., 4., 2., .74, 1), 0.)
    off = GroupProblem(*inputs, normalized_losses=[0., 0., 1.])
    on = GroupProblem(*inputs, loss_weight=.5, normalized_losses=[0., 0., 1.])
    assert off.greedy().group == (0,) and on.greedy().group == (2,)
    for problem, winner in ((off, 0), (on, 2)):
        assert problem.repair((0, 2)) == ((winner,), 1)
        result = genetic_search(problem, SearchConfig(memory_enabled=False), seed=9, round_id=3)
        assert result.selected.group == problem.exact().group == (winner,)
        assert result.audit["fitness_requests"] == 504 and result.audit["generations"] == 20
    assert on.score((2,)).loss_utility == .75
    assert on.score((2,)).fitness - off.score((2,)).fitness == pytest.approx(.375)


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan, "1"])
def test_study_rejects_invalid_loss_weight(tmp_path, bad):
    study = run.Study("invalid", str(tmp_path), {"synthetic": {"learning_rate": .1}}, ["b0_loss0"], [.1], [101],
                      method_options={"b0_loss0": {"loss_weight": bad}})
    with pytest.raises(ValueError, match="loss_weight"):
        study.validate()


def test_study_rejects_invalid_normalization(tmp_path):
    study = run.Study("invalid", str(tmp_path), {"synthetic": {"learning_rate": .1}}, ["b0_loss0"], [.1], [101],
                      loss_clip_quantiles=[.9, .1])
    with pytest.raises(ValueError, match="loss_clip_quantiles"):
        study.validate()


@pytest.mark.parametrize("preset, horizon", [("smoke", 10), ("pilot", 100)])
def test_loss_matrix_includes_the_track_2a_matched_control(preset, horizon):
    folder = Path("experimental-revision/configs")
    study = run.load_study(folder / f"ausr_loss_{preset}.yaml")
    weights = run.load_study(folder / f"ausr_objective_{preset}.yaml")
    assert study.rounds == weights.rounds == horizon and study.tasks == weights.tasks
    assert {(r["partition"], r["alpha"]) for r in run.plan(study)} == {(101, .1)}
    assert len(study.methods) == 6 and study.method_options["b0_wq05"] == weights.method_options["b0_wq05"]
    assert study.method_options["b0_q05_loss05"] == {"queue_weight": .5, "loss_weight": .5}


def test_runner_uses_predecision_probe_losses_and_charges_only_enabled_arms(tmp_path):
    arms = ["row_c", "b0_loss0", "b0_loss05"]
    study = run.Study("loss", str(tmp_path), {"synthetic": {"learning_rate": .1}}, arms, [.1], [101],
                      clients=100, clients_per_round=3, rounds=4, test_last_rounds=2, minimum_client_examples=8,
                      method_options={"b0_loss05": {"loss_weight": .5}}).validate()
    data = load_task("synthetic", None, torch.device("cpu"))
    specs = run.plan(study)
    block = run.build_block(study, specs[0], data.spec, data.labels)
    by_arm = {r["method"]: run.run_one(study, r, data, block=block) for r in specs}
    base_summary, baseline = by_arm["row_c"]
    off, zero = by_arm["b0_loss0"]
    for key in ("seeds", "eligible_counts", "initial_model_sha256", "accepted_counts", "test_accuracy"):
        assert off[key] == base_summary[key]
    assert off["loss_report_wire_bytes_total"] == 0
    for original, current in zip(baseline, zero, strict=True):
        for key in ("report_seconds", "gradient_report_attempted_bytes", "selected", "accepted", "search", "val"):
            assert original[key] == current[key]
        assert "raw_probe_loss" not in current["search"]

    on, records = by_arm["b0_loss05"]
    p_hat = dict.fromkeys(block.clients, .5)
    assert on["loss_report_wire_bytes_total"] > 0
    assert on["weighted_loss_mean"] > 0
    for r in records:
        s = r["search"]
        _, normalized = normalize_probe_losses(list(s["raw_probe_loss"]), s["raw_probe_loss"], DEFAULT_LOSS_QUANTILES)
        assert normalized == s["normalized_probe_loss"]
        assert s["loss_utility"] == pytest.approx(sum(normalized[c] * p_hat[c] for c in r["selected"]))
        assert s["final_fitness"] == s["weighted_coverage"] + s["weighted_queue_service"] + s["weighted_loss"]
        assert (r["loss_report_attempted_bytes"] * (block.head_payload + LOSS_REPORT_BYTES)
                == r["gradient_report_attempted_bytes"] * LOSS_REPORT_BYTES)
        for c in r["selected"]:
            p_hat[c] = .8 * p_hat[c] + .2 * float(c in r["accepted"])
    blocks = {("synthetic", "moderate", .1): {101: {arm: s for arm, (s, _) in by_arm.items()}}}
    table = analyse.describe(study, blocks)
    assert table[-1]["validation_accuracy_tail_mean_mean"] == on["validation_accuracy_tail_mean"]
    assert table[-1]["loss_report_wire_bytes_total_mean"] == on["loss_report_wire_bytes_total"]
