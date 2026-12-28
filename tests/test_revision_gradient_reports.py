from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.deadlines import evaluate_metadata_phase
from fcs.environment import ClientEnvironment, FixtureEnvironment
from fcs.revision import policies, run
from fcs.revision.gradient_reports import GradientReportCache, GradientReportConfig, transmitted_bytes
from fcs.revision.tasks import Learner, TASKS, TaskData, synthetic_arrays


def test_gradient_payloads_include_headers_and_index_storage():
    vector = np.array([1, -9, 3, 9, 0, 0, 4, -8, 2, 0], dtype=np.float32)
    quant = GradientReportConfig("int8")
    encoded = quant.encode(vector)
    assert len(encoded) == quant.payload_bytes(vector.nbytes) == 8 + len(vector)
    np.testing.assert_allclose(quant.decode(encoded), vector, atol=9 / 127 / 2 + 1e-6)

    sparse = GradientReportConfig("topk")
    encoded = sparse.encode(vector)
    assert len(encoded) == sparse.payload_bytes(vector.nbytes) == 8 + 2 + 4
    assert sparse.decode(encoded).tolist() == [0, -9, 0, 0, 0, 0, 0, 0, 0, 0]
    wide = np.zeros(65537, dtype=np.float32)
    wide[-1] = -4
    packed = sparse.encode(wide)
    assert len(packed) == sparse.payload_bytes(wide.nbytes) == 8 + 6554 * (4 + 4)
    assert sparse.decode(packed)[-1] == -4


@pytest.mark.parametrize("mode", ["int8", "topk"])
def test_compressed_reports_have_finite_similarities(mode):
    config = GradientReportConfig(mode)
    info = np.finfo(np.float32)
    vectors = [[0, 0, 0, 0], [info.max, -info.max, np.inf, np.nan], [0, info.smallest_subnormal, 0, 0]]
    decoded = np.stack([config.decode(config.encode(row)) for row in vectors])
    assert np.isfinite(decoded).all()
    assert not decoded[0].any()
    matrix = policies.similarity_matrix(decoded)
    assert np.isfinite(matrix).all() and np.all((0 <= matrix) & (matrix <= 1))


def test_cache_uses_only_past_unexpired_reports():
    cache = GradientReportCache(3)
    cache.store(4, {"a": np.zeros(4)})
    assert cache.reusable_ages(["a"], 3) == {}
    assert cache.reusable_ages(["a"], 4) == {}
    assert cache.reusable_ages([], 5) == {}
    assert cache.reusable_ages(["a", "b"], 6) == {"a": 2}
    assert cache.reusable_ages(["a"], 7) == {}
    assert GradientReportCache(3).reusable_ages(["a"], 5) == {}
    with pytest.raises(ValueError, match="refresh_rounds"):
        GradientReportConfig("int8", refresh_rounds=3)


def test_wire_bytes_include_partial_transfer_and_preserve_link_reservation():
    metadata = evaluate_metadata_phase(
        client_ids=("a", "b", "c"), round_start_status=dict.fromkeys("abc", "eligible"),
        compute_seconds=dict.fromkeys("abc", 1.0), upload_seconds=dict.fromkeys("abc", 2.0),
        cutoff_seconds=4.0, scheduler_reserve_seconds=0.74, current_status_at=lambda *_: "eligible",
        interval_available=lambda *_: False,
    )
    assert metadata.valid_report_count == 0
    assert transmitted_bytes(metadata, 100) == 150


@pytest.fixture
def paired_run(tmp_path, monkeypatch):
    cpu = torch.device("cpu")
    data = TaskData(TASKS["synthetic"], synthetic_arrays(train=120), cpu, "fixture")
    matrix = {"b0_full": {"mode": "full"}, "b0_int8": {"mode": "int8"}, "b0_topk": {"mode": "topk"},
              "b0_cache3": {"mode": "cache", "refresh_rounds": 3},
              "b0_cache5": {"mode": "cache", "refresh_rounds": 5}}
    study = run.Study("reports", str(tmp_path), {"synthetic": {"learning_rate": 0.1}}, ["row_c", *matrix],
                      [0.1], [101], clients=4, clients_per_round=2, rounds=6, test_last_rounds=2,
                      upload_variation=False, gradient_reports=matrix).validate()
    plans = {item["method"]: item for item in run.plan(study)}
    block = run.build_block(study, plans["b0_full"], data.spec, data.labels)
    returning = block.partition.client_ids[0]
    period = study.round_seconds
    end = 6 * period

    class UplinkFixture(FixtureEnvironment):
        def upload_slowdown(self, client, round_id):
            return 1.0

    environment = UplinkFixture({
        c: ClientEnvironment(c, c, 0.0, end, ((0., period - 1), (3 * period, end)) if c == returning else ((0., end),),
                             0.0, c, 1024.0, c, "test", 1.0) for c in block.partition.client_ids
    })
    resources = {c: replace(resource, compute_seconds=0.1, upload_seconds=0.4)
                 for c, resource in block.clients.items()}
    block = replace(block, environment=environment, clients=resources, eligible={
        c: 4 if c == returning else 6 for c in resources
    }, deadline=replace(block.deadline, upload_window_seconds=1.0, service_deadline_seconds=3.0,
                        report_header_bytes=7))
    samples = []
    inputs = []
    original = policies.AcceptedQueuePolicy.prepare_selection

    def gradients(self, clients, state):
        raw = np.linspace(-8.3, 9.1, block.head_payload // 4, dtype=np.float32)
        reports = {c: raw + len(samples) for c in clients}
        samples.append(reports)
        return reports

    def observe(self, round_id, candidates, reports, deadline, metadata_seconds):
        assert self.search_config == policies.SearchConfig(memory_enabled=False)
        assert self.credit == "accepted" and self.archive is None
        inputs.append(reports)
        return original(self, round_id, candidates, reports, deadline, metadata_seconds)

    monkeypatch.setattr(Learner, "head_gradients", gradients)
    monkeypatch.setattr(policies.AcceptedQueuePolicy, "prepare_selection", observe)

    def execute(arm):
        samples.clear()
        inputs.clear()
        summary, rounds = run.run_one(study, plans[arm], data, block=block)
        return summary, rounds, list(samples), list(inputs)

    return execute, block, returning


def test_full_mode_matches_archive_free_baseline(paired_run):
    execute, _, _ = paired_run
    first, first_rounds, _, _ = execute("row_c")
    second, second_rounds, _, _ = execute("b0_full")
    for field in ("initial_model_sha256", "seeds", "test_accuracy", "eligible_counts", "accepted_counts",
                  "jain_eligibility_normalised", "deadline_misses", "gradient_report_bytes_total"):
        assert first[field] == second[field]
    for old, new in zip(first_rounds, second_rounds, strict=True):
        for field in ("selected", "accepted", "search", "report_seconds", "gradient_report_upload_seconds"):
            assert old[field] == new[field]


@pytest.mark.parametrize("mode", ["int8", "topk"])
def test_scheduler_receives_reconstructed_reports_and_charges_wire_bytes(paired_run, mode):
    execute, block, _ = paired_run
    _, rounds, generated, used = execute(f"b0_{mode}")
    config = GradientReportConfig(mode)
    for row, source, received in zip(rounds, generated, used, strict=True):
        assert source and received
        for client, vector in received.items():
            np.testing.assert_array_equal(vector, config.decode(config.encode(source[client])))
            assert not np.array_equal(vector, source[client])
        bytes_each = config.payload_bytes(block.head_payload) + block.deadline.report_header_bytes
        assert row["gradient_report_bytes"] == len(source) * bytes_each
        assert row["gradient_report_upload_seconds"] == pytest.approx(len(source) * bytes_each / 1024**2)
        assert row["search"]["fitness_requests"] == 504


@pytest.mark.parametrize("interval", [3, 5])
def test_runner_reuses_reports_when_clients_return_and_refreshes_expired_reports(paired_run, interval):
    execute, block, returning = paired_run
    summary, rounds, generated, used = execute(f"b0_cache{interval}")
    assert rounds[0]["cached_report_count"] == 0 and rounds[0]["gradient_report_bytes"] > 0
    assert rounds[1]["gradient_report_bytes"] == 0 and rounds[1]["report_seconds"] == 0
    assert rounds[1]["cached_report_count"] == 3
    assert returning not in used[1] and returning not in used[2]
    assert rounds[3]["gradient_report_age_rounds"][returning] == (0 if interval == 3 else 3)
    assert all(0 <= age < interval for row in rounds for age in row["gradient_report_age_rounds"].values())
    for index, (row, reports) in enumerate(zip(rounds, used, strict=True)):
        for c, age in row["gradient_report_age_rounds"].items():
            np.testing.assert_array_equal(reports[c], generated[index - age][c])
    assert rounds[interval]["fresh_report_attempts"] > 0
    assert summary["gradient_report_bytes_total"] == sum(r["gradient_report_bytes"] for r in rounds)
    assert summary["gradient_report_bytes_total"] < (block.head_payload + 7) * sum(len(x) for x in used)
    assert execute(f"b0_cache{interval}")[1][0]["cached_report_count"] == 0


@pytest.mark.parametrize("preset, horizon", [("smoke", 10), ("pilot", 100)])
def test_femnist_report_matrix_is_paired(preset, horizon):
    study = run.load_study(Path(f"experimental-revision/configs/ausr_reports_{preset}.yaml"))
    plans = run.plan(study)
    assert len(plans) == 5 and study.rounds == horizon
    assert {(p["task"], p["alpha"], p["partition"]) for p in plans} == {("femnist", 0.1, 101)}
    assert study.gradient_reports["b0_cache3"]["refresh_rounds"] == 3
    assert study.gradient_reports["b0_cache5"]["refresh_rounds"] == 5
