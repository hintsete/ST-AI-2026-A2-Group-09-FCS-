"""Published-data environment preparation, mapping, and finite trace replay."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .reproducibility import keyed_seed, sha256_file, write_json

ENVIRONMENT_FORMAT_VERSION = 1
REQUIRED_RAW_FILES = (
    "cached_timers.json",
    "mobiperf_tcp_down_2018.json",
    "mobiperf_tcp_up_2018.json",
    "training_latency.json",
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _positive_values(values: Any) -> list[float]:
    if not isinstance(values, list):
        return []
    return [
        float(value) for value in values
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0
    ]


def _validate_provenance(raw_dir: Path, path: Path) -> dict[str, Any]:
    provenance = _load_json(path)
    artifacts = provenance.get("artifacts", {})
    for name in REQUIRED_RAW_FILES:
        artifact = artifacts.get(name)
        if not isinstance(artifact, dict):
            raise RuntimeError(f"Missing provenance for {name}")
        raw_path = raw_dir / name
        if not raw_path.is_file():
            raise FileNotFoundError(raw_path)
        if raw_path.stat().st_size != int(artifact["bytes"]):
            raise RuntimeError(f"Raw byte-count mismatch for {name}")
        if sha256_file(raw_path) != artifact["sha256"]:
            raise RuntimeError(f"Raw SHA-256 mismatch for {name}")
    return provenance


def parse_availability(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse FLHetBench's processed timer cache without cyclic replay."""
    source = _load_json(path)
    if not isinstance(source, dict):
        raise ValueError("cached_timers.json must contain an object")
    traces: list[dict[str, Any]] = []
    rejected = 0
    for source_id, value in sorted(source.items()):
        try:
            if not isinstance(value, dict) or value.get("isSuccess") is not True:
                raise ValueError
            trace_start = float(value["trace_start"])
            trace_end = float(value["trace_end"])
            if not (math.isfinite(trace_start) and math.isfinite(trace_end) and trace_end > trace_start):
                raise ValueError
            intervals: list[list[float]] = []
            previous_end = -math.inf
            for raw_interval in value["ready_time"]:
                if not isinstance(raw_interval, list) or len(raw_interval) != 2:
                    raise ValueError
                start, end = map(float, raw_interval)
                if not (
                    math.isfinite(start) and math.isfinite(end)
                    and trace_start <= start <= end <= trace_end
                    and start >= previous_end
                ):
                    raise ValueError
                intervals.append([start, end])
                previous_end = end
            if not intervals:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            rejected += 1
            continue
        traces.append({
            "source_id": str(source_id),
            "trace_start_seconds": trace_start,
            "trace_end_seconds": trace_end,
            "ready_intervals_seconds": intervals,
        })
    if not traces:
        raise RuntimeError("No valid availability traces")
    return traces, {"input": len(source), "valid": len(traces), "rejected": rejected}


def parse_mobiperf(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract positive per-measurement medians from a MobiPerf JSON list."""
    source = _load_json(path)
    if not isinstance(source, list):
        raise ValueError(f"{path.name} must contain a list")
    profiles: list[dict[str, Any]] = []
    for index, value in enumerate(source):
        if not isinstance(value, dict):
            continue
        speeds = _positive_values(value.get("tcp_speed_results"))
        if not speeds:
            continue
        profiles.append({
            "source_id": str(value.get("id", index)),
            "source_index": index,
            "median_positive_speed": float(np.median(speeds)),
            "positive_observations": len(speeds),
        })
    if not profiles:
        raise RuntimeError(f"No valid MobiPerf profiles in {path}")
    return profiles, {
        "input": len(source), "valid": len(profiles), "rejected": len(source) - len(profiles)
    }


def parse_computation(path: Path) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    """Convert raw ResNet latency values to unit-free ratios."""
    source = _load_json(path)
    if not isinstance(source, list):
        raise ValueError("training_latency.json must contain a list")
    valid: list[tuple[int, str, float]] = []
    for index, value in enumerate(source):
        if not isinstance(value, dict):
            continue
        latency = value.get("ResNet Latency")
        if isinstance(latency, (int, float)) and math.isfinite(latency) and latency > 0:
            valid.append((index, str(value.get("Phone Model", "unknown")), float(latency)))
    if not valid:
        raise RuntimeError("No positive ResNet latency profiles")
    median = float(np.median([item[2] for item in valid]))
    profiles = [
        {
            "source_id": f"row-{index}",
            "source_index": index,
            "phone_model": model,
            "raw_resnet_latency": latency,
            "relative_to_positive_median": latency / median,
        }
        for index, model, latency in valid
    ]
    return profiles, {
        "input": len(source), "valid": len(profiles), "rejected": len(source) - len(profiles),
        "positive_median_raw_resnet_latency": median,
    }


def prepare_published_environment(
    raw_dir: Path,
    output_dir: Path,
    provenance_path: Path = Path("configs/flhetbench_environment_sources.json"),
) -> Path:
    """Validate pinned raw artifacts and create the compact production input."""
    raw_dir = raw_dir.resolve()
    output_dir = output_dir.resolve()
    provenance_path = provenance_path.resolve()
    provenance = _validate_provenance(raw_dir, provenance_path)
    source_hashes = {
        name: provenance["artifacts"][name]["sha256"] for name in REQUIRED_RAW_FILES
    }
    output_path = output_dir / "environment.json"
    if output_path.exists():
        existing = _load_json(output_path)
        if existing.get("source_sha256") != source_hashes:
            raise RuntimeError("Existing processed environment has different raw inputs")
        return output_path
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Non-empty environment target lacks environment.json: {output_dir}")

    traces, availability_stats = parse_availability(raw_dir / "cached_timers.json")
    downloads, download_stats = parse_mobiperf(raw_dir / "mobiperf_tcp_down_2018.json")
    uploads, upload_stats = parse_mobiperf(raw_dir / "mobiperf_tcp_up_2018.json")
    computation, computation_stats = parse_computation(raw_dir / "training_latency.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "format_version": ENVIRONMENT_FORMAT_VERSION,
        "provider_kind": "published_replay",
        "source_repository": provenance["repository"],
        "source_revision": provenance["revision"],
        "source_sha256": source_hashes,
        "source_provenance_sha256": sha256_file(provenance_path),
        "semantics": {
            "availability": "processed FLHetBench intervals; seconds from 2020-01-02; finite replay",
            "upload_speed": "median positive tcp_speed_results; FLHetBench benchmark interpretation KiB/s",
            "download_speed": "audited only; not used by Phase 2 admission",
            "computation": "positive ResNet raw latency divided by positive median; dimensionless",
        },
        "stats": {
            "availability": availability_stats,
            "download": download_stats,
            "upload": upload_stats,
            "computation": computation_stats,
        },
        "availability_traces": traces,
        "upload_profiles": uploads,
        "download_profile_count_audited": len(downloads),
        "computation_profiles": computation,
    }
    write_json(output_path, document)
    return output_path


@dataclass(frozen=True)
class ClientEnvironment:
    client_id: str
    availability_source_id: str
    trace_start_seconds: float
    trace_end_seconds: float
    ready_intervals_seconds: tuple[tuple[float, float], ...]
    phase_seconds: float
    upload_source_id: str
    upload_kib_per_second: float
    computation_source_id: str
    computation_phone_model: str
    computation_multiplier: float


class PublishedReplayEnvironment:
    """Finite, exogenous replay with fixed client/profile mappings."""

    def __init__(
        self,
        processed_path: Path,
        client_ids: Sequence[str],
        *,
        mapping_seed: int,
    ) -> None:
        self.processed_path = processed_path.resolve()
        self.document = _load_json(self.processed_path)
        if self.document.get("format_version") != ENVIRONMENT_FORMAT_VERSION:
            raise RuntimeError("Unsupported processed environment format")
        if self.document.get("provider_kind") != "published_replay":
            raise RuntimeError("Production runs require provider_kind=published_replay")
        traces = self.document["availability_traces"]
        uploads = self.document["upload_profiles"]
        computations = self.document["computation_profiles"]
        if not client_ids or not traces or not uploads or not computations:
            raise ValueError("Client IDs and all environment profile sets must be non-empty")

        sorted_clients = sorted(client_ids)
        seeds = {
            name: keyed_seed("phase2-environment-mapping", mapping_seed, name)
            for name in ("availability", "availability_phase", "upload", "computation")
        }
        trace_order = np.random.default_rng(seeds["availability"]).permutation(len(traces))
        upload_order = np.random.default_rng(seeds["upload"]).permutation(len(uploads))
        computation_order = np.random.default_rng(seeds["computation"]).permutation(len(computations))
        phase_rng = np.random.default_rng(seeds["availability_phase"])
        self.mapping_seeds = seeds
        self.clients: dict[str, ClientEnvironment] = {}
        for index, client_id in enumerate(sorted_clients):
            trace = traces[int(trace_order[index % len(trace_order)])]
            upload = uploads[int(upload_order[index % len(upload_order)])]
            computation = computations[int(computation_order[index % len(computation_order)])]
            trace_start = float(trace["trace_start_seconds"])
            trace_end = float(trace["trace_end_seconds"])
            phase = float(phase_rng.uniform(trace_start, trace_end))
            self.clients[client_id] = ClientEnvironment(
                client_id=client_id,
                availability_source_id=trace["source_id"],
                trace_start_seconds=trace_start,
                trace_end_seconds=trace_end,
                ready_intervals_seconds=tuple(tuple(map(float, pair)) for pair in trace["ready_intervals_seconds"]),
                phase_seconds=phase,
                upload_source_id=upload["source_id"],
                upload_kib_per_second=float(upload["median_positive_speed"]),
                computation_source_id=computation["source_id"],
                computation_phone_model=computation["phone_model"],
                computation_multiplier=float(computation["relative_to_positive_median"]),
            )

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "processed_path": str(self.processed_path),
            "processed_sha256": sha256_file(self.processed_path),
            "provider_kind": self.document["provider_kind"],
            "source_repository": self.document["source_repository"],
            "source_revision": self.document["source_revision"],
            "source_sha256": self.document["source_sha256"],
            "stats": self.document["stats"],
        }

    def mapping_record(self) -> dict[str, Any]:
        return {
            client_id: {
                "availability_source_id": profile.availability_source_id,
                "availability_phase_seconds": profile.phase_seconds,
                "trace_end_seconds": profile.trace_end_seconds,
                "upload_source_id": profile.upload_source_id,
                "upload_kib_per_second": profile.upload_kib_per_second,
                "computation_source_id": profile.computation_source_id,
                "computation_phone_model": profile.computation_phone_model,
                "computation_multiplier": profile.computation_multiplier,
            }
            for client_id, profile in self.clients.items()
        }

    def current_status(self, client_id: str, simulated_time_seconds: float) -> str:
        profile = self.clients[client_id]
        point = profile.phase_seconds + simulated_time_seconds
        if point > profile.trace_end_seconds:
            return "trace_exhausted"
        return "eligible" if any(start <= point <= end for start, end in profile.ready_intervals_seconds) else "not_eligible"

    def interval_available(self, client_id: str, start_seconds: float, end_seconds: float) -> bool:
        if end_seconds < start_seconds:
            raise ValueError("Availability interval end precedes start")
        profile = self.clients[client_id]
        start = profile.phase_seconds + start_seconds
        end = profile.phase_seconds + end_seconds
        if end > profile.trace_end_seconds:
            return False
        return any(left <= start and end <= right for left, right in profile.ready_intervals_seconds)

    def computation_seconds(
        self,
        client_id: str,
        *,
        train_examples: int,
        batch_size: int,
        local_epochs: int,
        reference_batch_seconds: float,
    ) -> float:
        if min(train_examples, batch_size, local_epochs) <= 0 or reference_batch_seconds <= 0:
            raise ValueError("Computation inputs must be positive")
        batches = math.ceil(train_examples / batch_size) * local_epochs
        return batches * reference_batch_seconds * self.clients[client_id].computation_multiplier

    def upload_seconds(self, client_id: str, payload_bytes: int) -> float:
        if payload_bytes <= 0:
            raise ValueError("Payload bytes must be positive")
        return (payload_bytes / 1024.0) / self.clients[client_id].upload_kib_per_second


class FixtureEnvironment(PublishedReplayEnvironment):
    """Explicit deterministic test-only provider; never accepted by production CLI."""

    def __init__(self, clients: Mapping[str, ClientEnvironment]) -> None:
        self.processed_path = Path("<synthetic-fixture>")
        self.document = {"provider_kind": "synthetic_fixture"}
        self.mapping_seeds = {}
        self.clients = dict(clients)
