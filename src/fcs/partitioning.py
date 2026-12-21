"""Deterministic training-only Dirichlet partitions for revision Phase 2A."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import PreparedFEMNIST, SPLIT_TO_CODE
from .reproducibility import keyed_seed, sha256_file, write_json
from .evaluation_config import PartitionConfig, config_sha256, software_versions, source_identity


ALGORITHM = "per-class-dirichlet-multinomial-first-valid-v1"


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RevisionPartition:
    root: Path
    manifest: dict[str, Any]
    client_positions: np.ndarray
    source_indices: np.ndarray
    manifest_sha256: str

    @property
    def client_ids(self) -> list[str]:
        return list(self.manifest["client_ids"])

    def sources_for(self, client_id: str) -> np.ndarray:
        if client_id not in self.client_ids:
            raise KeyError(f"unknown synthetic client: {client_id}")
        position = self.client_ids.index(client_id)
        return self.source_indices[self.client_positions == position].copy()


def _expected_identity(prepared: PreparedFEMNIST, config: PartitionConfig) -> dict[str, Any]:
    return {
        "source_manifest_sha256": prepared.manifest_sha256,
        "prepared_data_sha256": prepared.manifest["prepared_data_sha256"],
        "configuration_sha256": config_sha256(config),
        "alpha": config.alpha,
        "client_count": config.client_count,
        "minimum_examples": config.min_examples,
        "maximum_attempts": config.max_attempts,
        "partition_seed": config.partition_seed,
        "algorithm": ALGORITHM,
    }


def prepare_revision_partition(
    prepared: PreparedFEMNIST, config: PartitionConfig
) -> RevisionPartition:
    config.validate()
    output = Path(config.output_dir).resolve()
    manifest_path = output / "manifest.json"
    data_path = output / "partition.npz"
    if manifest_path.exists() or data_path.exists():
        if not (manifest_path.exists() and data_path.exists()):
            raise RuntimeError(f"incomplete partition at {output}; preserving it")
        loaded = load_revision_partition(output, prepared)
        expected = _expected_identity(prepared, config)
        actual = {key: loaded.manifest[key] for key in expected}
        if actual != expected:
            raise RuntimeError("existing partition is incompatible with source or configuration")
        return loaded
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"nonempty incomplete partition target preserved: {output}")

    train_mask = prepared.arrays["split_codes"] == SPLIT_TO_CODE["train"]
    train_sources = prepared.arrays["source_indices"][train_mask].astype(np.int64)
    train_labels = prepared.arrays["labels"][train_mask].astype(np.int64)
    if len(train_sources) < config.client_count * config.min_examples:
        raise RuntimeError("not enough training examples for the requested minimum")
    client_ids = [f"revision_client_{index:03d}" for index in range(config.client_count)]
    accepted: list[list[int]] | None = None
    accepted_attempt = -1
    accepted_class_seeds: list[dict[str, int]] = []
    for attempt in range(config.max_attempts):
        allocations = [[] for _ in client_ids]
        class_seeds: list[dict[str, int]] = []
        for label in sorted(np.unique(train_labels).tolist()):
            label_sources = train_sources[train_labels == label]
            shuffle_seed = keyed_seed(config.partition_seed, "class-shuffle", attempt, label)
            draw_seed = keyed_seed(config.partition_seed, "dirichlet-multinomial", attempt, label)
            shuffled = np.random.default_rng(shuffle_seed).permutation(label_sources)
            draw_rng = np.random.default_rng(draw_seed)
            proportions = draw_rng.dirichlet(np.full(config.client_count, config.alpha))
            counts = draw_rng.multinomial(len(shuffled), proportions)
            offset = 0
            for position, count in enumerate(counts.tolist()):
                allocations[position].extend(int(value) for value in shuffled[offset : offset + count])
                offset += count
            class_seeds.append({"class": int(label), "shuffle": shuffle_seed, "draw": draw_seed})
        if all(len(values) >= config.min_examples for values in allocations):
            accepted = [sorted(values) for values in allocations]
            accepted_attempt = attempt
            accepted_class_seeds = class_seeds
            break
    if accepted is None:
        raise RuntimeError(f"no valid allocation found in {config.max_attempts} attempts")

    source_to_label = dict(zip(train_sources.tolist(), train_labels.tolist(), strict=True))
    assignments = {client: values for client, values in zip(client_ids, accepted, strict=True)}
    class_counts = {
        client: {str(label): count for label, count in sorted(Counter(source_to_label[s] for s in values).items())}
        for client, values in assignments.items()
    }
    content = {"client_ids": client_ids, "source_assignments": assignments}
    identity = _expected_identity(prepared, config)
    manifest: dict[str, Any] = {
        "format_version": 1,
        **identity,
        "configuration": asdict(config),
        "source_identity": source_identity(Path(__file__).resolve().parents[2]),
        "software_versions": software_versions(),
        "seed_domains": {
            "class_shuffle": "keyed_seed(partition_seed,'class-shuffle',attempt,class)",
            "dirichlet_multinomial": "keyed_seed(partition_seed,'dirichlet-multinomial',attempt,class)",
        },
        "accepted_attempt_index": accepted_attempt,
        "accepted_class_seeds": accepted_class_seeds,
        "client_ids": client_ids,
        "source_assignments": assignments,
        "client_sample_counts": {client: len(values) for client, values in assignments.items()},
        "client_class_counts": class_counts,
        "source_training_example_count": int(len(train_sources)),
        "partition_content_sha256": _canonical_hash(content),
        "partition_file": "partition.npz",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    working = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    try:
        flat_sources: list[int] = []
        flat_positions: list[int] = []
        for position, client in enumerate(client_ids):
            values = assignments[client]
            flat_sources.extend(values)
            flat_positions.extend([position] * len(values))
        np.savez_compressed(
            working / "partition.npz",
            source_indices=np.asarray(flat_sources, dtype=np.int64),
            client_positions=np.asarray(flat_positions, dtype=np.int16),
        )
        manifest["partition_file_sha256"] = sha256_file(working / "partition.npz")
        write_json(working / "manifest.json", manifest)
        if output.exists():
            output.rmdir()
        os.replace(working, output)
    except Exception as error:
        raise RuntimeError(f"partition preparation failed; working data preserved at {working}") from error
    return load_revision_partition(output, prepared)


def load_revision_partition(root: Path, prepared: PreparedFEMNIST) -> RevisionPartition:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = root / manifest["partition_file"]
    if sha256_file(data_path) != manifest["partition_file_sha256"]:
        raise RuntimeError("partition file hash mismatch")
    if manifest["source_manifest_sha256"] != prepared.manifest_sha256:
        raise RuntimeError("partition source manifest is incompatible")
    if manifest["prepared_data_sha256"] != prepared.manifest["prepared_data_sha256"]:
        raise RuntimeError("partition prepared-data hash is incompatible")
    with np.load(data_path, allow_pickle=False) as stored:
        if set(stored.files) != {"source_indices", "client_positions"}:
            raise RuntimeError("unexpected partition array schema")
        sources = stored["source_indices"].copy()
        positions = stored["client_positions"].copy()
    if len(sources) != len(positions):
        raise RuntimeError("partition arrays have inconsistent lengths")
    train_mask = prepared.arrays["split_codes"] == SPLIT_TO_CODE["train"]
    source_train = set(prepared.arrays["source_indices"][train_mask].tolist())
    if len(sources) != len(source_train) or len(np.unique(sources)) != len(sources):
        raise RuntimeError("partition does not conserve every training example exactly once")
    if set(sources.tolist()) != source_train:
        raise RuntimeError("partition includes non-training examples or omits training examples")
    client_ids = list(manifest["client_ids"])
    if positions.size and (positions.min() < 0 or positions.max() >= len(client_ids)):
        raise RuntimeError("partition client position is invalid")
    assignments: dict[str, list[int]] = {}
    prepared_labels = dict(
        zip(
            prepared.arrays["source_indices"][train_mask].tolist(),
            prepared.arrays["labels"][train_mask].tolist(),
            strict=True,
        )
    )
    for position, client in enumerate(client_ids):
        values = sorted(int(value) for value in sources[positions == position])
        assignments[client] = values
        if values != manifest["source_assignments"][client]:
            raise RuntimeError("partition arrays disagree with explicit manifest assignments")
        if len(values) < manifest["minimum_examples"]:
            raise RuntimeError("partition client violates minimum example count")
        if manifest["client_sample_counts"][client] != len(values):
            raise RuntimeError("partition sample count manifest is inconsistent")
        counts = {
            str(label): count
            for label, count in sorted(Counter(prepared_labels[source] for source in values).items())
        }
        if manifest["client_class_counts"][client] != counts:
            raise RuntimeError("partition class count manifest is inconsistent")
    expected_content = _canonical_hash({"client_ids": client_ids, "source_assignments": assignments})
    if expected_content != manifest["partition_content_sha256"]:
        raise RuntimeError("partition content identity mismatch")
    return RevisionPartition(root, manifest, positions, sources, sha256_file(manifest_path))
