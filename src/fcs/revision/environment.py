"""Trace replay at any client count, with measured upload variation.

The published study judged lateness with exactly the durations the scheduler had
planned with, so an accepted plan could never miss. Here the scheduler still
plans with each client's median speed, but the realised upload uses one speed
sample from the *same* MobiPerf test, so misses come from measured fluctuation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..deadlines import TOLERANCE, DeadlineConfig
from ..dropout import ControlledTierDropout
from ..environment import PublishedReplayEnvironment
from ..reproducibility import keyed_seed, sha256_file

RAW_UPLOAD_SHA256 = "b4a3b685a598a9b3c81c4079eab9f47381b56eb18a830b49a76b77c1a8e36ef1"


# The first value is the replay used by the published study (LF line endings).
TRACE_SHA256 = {
    "environment.json": "4edbe6990ec92703dd57935ecc436456d9d4da6a2a9b0d66c35fe8723813db5c",
    "upload_variation.npz": "a32b631c23e495a79d1286a5f2363b9a6d963e609527c2df440d34918c26107b",
}
# Uncompressed NumPy members produced from the pinned raw MobiPerf input.
# ZIP compression can vary across systems without changing the replay data.
UPLOAD_MEMBERS_SHA256 = {
    "speed_ratio.npy": "9dde9d00c8a46b56c65f38ce05252e4f7c1f64504ec39e108b8a13224461fedd",
    "offsets.npy": "24484d04e0358ea2ce982af5b38c50f171ff41e8c79e8946c8fa6d70e5f0f1e8",
}


def verify_traces(folder: Path) -> dict[str, str]:
    """Check the pinned traces and return their canonical replay identity."""
    found = {}
    for name, expected in TRACE_SHA256.items():
        content = (Path(folder) / name).read_bytes()
        if name.endswith(".json"):  # a Windows checkout may hold CRLF; the content is the same
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            if name != "upload_variation.npz" or not _matches_upload_members(Path(folder) / name):
                raise RuntimeError(f"{folder}/{name} is not the pinned trace file")
        found[name] = expected
    return found


def _matches_upload_members(path: Path) -> bool:
    try:
        with ZipFile(path) as archive:
            return sorted(archive.namelist()) == sorted(UPLOAD_MEMBERS_SHA256) and all(
                hashlib.sha256(archive.read(name)).hexdigest() == expected
                for name, expected in UPLOAD_MEMBERS_SHA256.items()
            )
    except (BadZipFile, NotImplementedError, RuntimeError):
        return False


def build_upload_variation(raw_upload: Path, processed: Path, output: Path) -> None:
    """Store every positive speed sample divided by its own test's median."""
    if sha256_file(raw_upload) != RAW_UPLOAD_SHA256:
        raise RuntimeError("raw MobiPerf upload file does not match the pinned source")
    source = json.loads(raw_upload.read_text(encoding="utf-8"))
    profiles = json.loads(processed.read_text(encoding="utf-8"))["upload_profiles"]
    ratios, offsets = [], [0]
    for profile in profiles:
        speeds = np.array([float(v) for v in source[profile["source_index"]]["tcp_speed_results"]])
        speeds = speeds[np.isfinite(speeds) & (speeds > 0)]
        if len(speeds) != profile["positive_observations"] or not np.isclose(
                np.median(speeds), profile["median_positive_speed"], rtol=1e-12):
            raise RuntimeError(f"profile {profile['source_id']} disagrees with the processed file")
        ratios.append(speeds / np.median(speeds))
        offsets.append(offsets[-1] + len(speeds))
    np.savez_compressed(output, speed_ratio=np.concatenate(ratios).astype(np.float32),
                        offsets=np.asarray(offsets, dtype=np.int64))


class VariableUploadEnvironment(PublishedReplayEnvironment):
    def __init__(self, processed_path: Path, client_ids: Sequence[str], *, mapping_seed: int,
                 outcome_seed: int, variation_path: Path | None) -> None:
        super().__init__(processed_path, client_ids, mapping_seed=mapping_seed)
        self.outcome_seed = outcome_seed
        self._ratios: dict[str, np.ndarray] | None = None
        if variation_path is not None:
            profiles = self.document["upload_profiles"]
            order = np.random.default_rng(self.mapping_seeds["upload"]).permutation(len(profiles))
            with np.load(variation_path, allow_pickle=False) as stored:
                values, offsets = stored["speed_ratio"], stored["offsets"]
            if len(offsets) != len(profiles) + 1:
                raise RuntimeError("upload variation does not match the environment file")
            self._ratios = {}
            for index, client in enumerate(sorted(client_ids)):
                profile = int(order[index % len(order)])
                if profiles[profile]["source_id"] != self.clients[client].upload_source_id:
                    raise RuntimeError("upload profile mapping mismatch")
                self._ratios[client] = values[offsets[profile]:offsets[profile + 1]].astype(np.float64)

    def upload_slowdown(self, client: str, round_id: int) -> float:
        """Planned speed over realised speed; the same for every method in a block."""
        if self._ratios is None:
            return 1.0
        samples = self._ratios[client]
        seed = keyed_seed("revision-realised-upload", self.outcome_seed, round_id, client)
        return 1.0 / float(samples[int(np.random.default_rng(seed).integers(0, len(samples)))])

    def calibration_upload_seconds(self, client: str, median_seconds: float) -> np.ndarray:
        """Offline trace observations available before the first scheduling round."""
        if self._ratios is None:
            return np.empty(0, dtype=np.float64)
        ratios = self._ratios.get(client, np.empty(0, dtype=np.float64))
        ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
        with np.errstate(over="ignore"):
            return median_seconds / ratios


def tiered_dropout(client_ids: Sequence[str], *, delta: float, assignment_seed: int,
                   outcome_seed: int) -> ControlledTierDropout:
    """The published low/medium/high tiers for any N; identical to them at N=50."""
    ids = tuple(sorted(client_ids))
    if not 0 <= delta <= 2 / 3:
        raise ValueError("delta must keep all tier probabilities in [0,1]")
    outer = len(ids) // 3 + (len(ids) % 3 == 2)
    shuffled = list(ids)
    np.random.default_rng(keyed_seed("revision-dropout-tier-assignment", assignment_seed)).shuffle(shuffled)
    tiers = {client: "medium" for client in shuffled}
    tiers.update({client: "low" for client in shuffled[:outer]})
    tiers.update({client: "high" for client in shuffled[len(ids) - outer:]})
    return ControlledTierDropout(ids, delta, assignment_seed, outcome_seed, tiers)


def eligibility_counts(environment: PublishedReplayEnvironment, compute: dict[str, float],
                       upload: dict[str, float], deadline: DeadlineConfig, rounds: int,
                       period: float) -> dict[str, int]:
    """E_i: rounds in which client i is online at the start and could finish alone.

    It uses planned durations and no reporting time, so it depends only on the
    environment and is the same for every method.
    """
    counts = {}
    for client in environment.clients:
        alone = (upload[client] <= deadline.upload_window_seconds + TOLERANCE
                 and deadline.scheduler_reserve_seconds + compute[client] + upload[client]
                 <= deadline.service_deadline_seconds + TOLERANCE)
        counts[client] = sum(
            environment.current_status(client, r * period) == "eligible" for r in range(rounds)
        ) if alone else 0
    return counts


PRESSURE_QUANTILES = {"loose": 0.75, "moderate": 0.50, "tight": 0.25}


def deadline_from_traces(processed_path: Path, *, payload_bytes: int, clients_per_round: int,
                         typical_compute_seconds: float, pressure: str, reserve: float,
                         report_allowance: float, period: float) -> DeadlineConfig:
    """Upload window = K uploads at a trace quantile; deadline adds the fixed phases.

    ``typical_compute_seconds`` is local training at multiplier 1; the 90th
    percentile device multiplier is allowed for.
    """
    document = json.loads(Path(processed_path).read_text(encoding="utf-8"))
    speeds = np.array([p["median_positive_speed"] for p in document["upload_profiles"]])
    devices = np.array([p["relative_to_positive_median"] for p in document["computation_profiles"]])
    upload = float(np.quantile(payload_bytes / 1024.0 / speeds, PRESSURE_QUANTILES[pressure]))
    window = round(clients_per_round * upload, 3)
    compute = typical_compute_seconds * float(np.quantile(devices, 0.9))
    return DeadlineConfig(period, round(float(window + compute + reserve + report_allowance), 3), window,
                          reserve, clients_per_round)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the upload-variation file from pinned raw data")
    parser.add_argument("raw", type=Path)
    parser.add_argument("--processed", type=Path,
                        default=Path("data/experiment/processed/flhetbench/environment.json"))
    arguments = parser.parse_args()
    output = arguments.processed.with_name("upload_variation.npz")
    build_upload_variation(arguments.raw, arguments.processed, output)
    print(output, sha256_file(output))


if __name__ == "__main__":
    main()
