import json
from pathlib import Path

import pytest

from fcs.environment import (
    ClientEnvironment,
    FixtureEnvironment,
    PublishedReplayEnvironment,
    parse_availability,
    parse_computation,
    parse_mobiperf,
)


def test_published_parsers_apply_documented_schema_and_units(tmp_path: Path) -> None:
    timers = tmp_path / "timers.json"
    timers.write_text(json.dumps({
        "ok": {"isSuccess": True, "trace_start": 10, "trace_end": 20, "ready_time": [[11, 13]]},
        "bad": {"isSuccess": False, "trace_start": None, "trace_end": None, "ready_time": []},
    }))
    mobi = tmp_path / "mobi.json"
    mobi.write_text(json.dumps([
        {"id": "a", "tcp_speed_results": [1, 3, 5]},
        {"id": "empty", "tcp_speed_results": [0, -1]},
    ]))
    compute = tmp_path / "compute.json"
    compute.write_text(json.dumps([
        {"Phone Model": "slow", "ResNet Latency": 30},
        {"Phone Model": "fast", "ResNet Latency": 10},
        {"Phone Model": "invalid", "ResNet Latency": 0},
    ]))

    traces, trace_stats = parse_availability(timers)
    speeds, speed_stats = parse_mobiperf(mobi)
    profiles, compute_stats = parse_computation(compute)
    assert traces[0]["ready_intervals_seconds"] == [[11.0, 13.0]]
    assert trace_stats == {"input": 2, "valid": 1, "rejected": 1}
    assert speeds[0]["median_positive_speed"] == 3.0
    assert speed_stats["rejected"] == 1
    assert compute_stats["positive_median_raw_resnet_latency"] == 20.0
    assert [profile["relative_to_positive_median"] for profile in profiles] == [1.5, 0.5]


def _profile(intervals=((10.0, 20.0),), *, phase=10.0, end=30.0) -> ClientEnvironment:
    return ClientEnvironment(
        client_id="c", availability_source_id="trace", trace_start_seconds=0.0,
        trace_end_seconds=end, ready_intervals_seconds=intervals, phase_seconds=phase,
        upload_source_id="upload", upload_kib_per_second=1000.0,
        computation_source_id="compute", computation_phone_model="phone",
        computation_multiplier=1.0,
    )


def test_finite_interval_boundaries_and_exhaustion() -> None:
    environment = FixtureEnvironment({"c": _profile()})
    assert environment.current_status("c", 0.0) == "eligible"
    assert environment.interval_available("c", 0.0, 10.0)
    assert not environment.interval_available("c", 0.0, 10.0001)
    assert environment.current_status("c", 20.0) == "not_eligible"
    assert environment.current_status("c", 20.0001) == "trace_exhausted"


def test_mapping_is_reproducible_and_domain_separated(tmp_path: Path) -> None:
    document = {
        "format_version": 1,
        "provider_kind": "published_replay",
        "source_repository": "repo", "source_revision": "rev", "source_sha256": {}, "stats": {},
        "availability_traces": [
            {"source_id": str(i), "trace_start_seconds": 0, "trace_end_seconds": 100,
             "ready_intervals_seconds": [[0, 100]]} for i in range(4)
        ],
        "upload_profiles": [
            {"source_id": str(i), "median_positive_speed": i + 1} for i in range(4)
        ],
        "computation_profiles": [
            {"source_id": str(i), "phone_model": str(i), "relative_to_positive_median": i + 1}
            for i in range(4)
        ],
    }
    path = tmp_path / "environment.json"
    path.write_text(json.dumps(document))
    first = PublishedReplayEnvironment(path, ["b", "a", "c"], mapping_seed=9)
    second = PublishedReplayEnvironment(path, ["c", "b", "a"], mapping_seed=9)
    assert first.mapping_record() == second.mapping_record()
    assert len(set(first.mapping_seeds.values())) == 4
    assert first.mapping_seeds == second.mapping_seeds


def test_environment_duration_calculations() -> None:
    environment = FixtureEnvironment({"c": _profile()})
    assert environment.computation_seconds(
        "c", train_examples=33, batch_size=32, local_epochs=2, reference_batch_seconds=0.5
    ) == 2.0
    assert environment.upload_seconds("c", 1024) == pytest.approx(0.001)
