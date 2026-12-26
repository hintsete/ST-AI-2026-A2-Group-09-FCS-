"""Revision-pinned FEMNIST preparation and prepared-data access."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from .reproducibility import sha256_file, write_json

DATASET_SOURCE = "flwrlabs/femnist"
PREPARATION_SEED = 20261205
NUM_WRITERS = 50
MIN_EXAMPLES = 100
MAX_EXAMPLES = 300
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_TO_CODE = {name: index for index, name in enumerate(SPLIT_NAMES)}


class TensorImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(self.images[index].copy()).to(torch.float32).div_(255.0)
        return image.unsqueeze(0), torch.tensor(int(self.labels[index]), dtype=torch.long)


@dataclass(frozen=True)
class PreparedFEMNIST:
    root: Path
    manifest: dict[str, Any]
    arrays: dict[str, np.ndarray]
    manifest_sha256: str

    @property
    def writer_ids(self) -> list[str]:
        return list(self.manifest["selected_writer_ids"])

    def dataset(self, writer_id: str, split: str) -> TensorImageDataset:
        if writer_id not in self.writer_ids:
            raise KeyError(f"Unknown prepared writer: {writer_id}")
        if split not in SPLIT_TO_CODE:
            raise KeyError(f"Unknown split: {split}")
        writer_position = self.writer_ids.index(writer_id)
        mask = (self.arrays["writer_positions"] == writer_position) & (
            self.arrays["split_codes"] == SPLIT_TO_CODE[split]
        )
        return TensorImageDataset(self.arrays["images"][mask], self.arrays["labels"][mask])


def _split_sizes(count: int) -> tuple[int, int, int]:
    train = int(count * 0.70)
    validation = int(count * 0.10)
    return train, validation, count - train - validation


def _class_counts(labels: Iterable[int]) -> dict[str, int]:
    return {str(label): count for label, count in sorted(Counter(labels).items())}


def prepare_femnist(
    output_dir: Path,
    *,
    local_parquet: Path | None = None,
    source_revision: str | None = None,
    expected_raw_sha256: str | None = None,
    writer_count: int = NUM_WRITERS,
) -> PreparedFEMNIST:
    """Create a deterministic writer cohort, or validate and reuse an existing one."""
    if not 1 <= writer_count <= np.iinfo(np.int16).max + 1:
        raise ValueError("writer count is outside the prepared-data index range")
    output_dir = output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    data_path = output_dir / "femnist_prepared.npz"
    if manifest_path.exists() or data_path.exists():
        if not (manifest_path.exists() and data_path.exists()):
            raise RuntimeError(f"Incomplete prepared data in {output_dir}; refusing regeneration")
        prepared = load_prepared_femnist(output_dir)
        if len(prepared.writer_ids) != writer_count:
            raise RuntimeError("Existing prepared FEMNIST cohort has a different writer count")
        _validate_source_compatibility(
            prepared.manifest, local_parquet, source_revision, expected_raw_sha256
        )
        return prepared
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Non-empty target {output_dir} has no complete prepared data; preserving it")
    if (local_parquet is None) != (source_revision is None):
        raise ValueError("local_parquet and source_revision must be supplied together")

    from datasets import load_dataset

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    working_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.preparing-", dir=output_dir.parent)
    )
    try:
        if local_parquet is not None:
            local_parquet = local_parquet.resolve()
            if not local_parquet.is_file():
                raise FileNotFoundError(f"Local Parquet file not found: {local_parquet}")
            raw_sha256 = sha256_file(local_parquet)
            if expected_raw_sha256 is not None and raw_sha256 != expected_raw_sha256:
                raise RuntimeError(
                    f"Raw FEMNIST hash mismatch: expected {expected_raw_sha256}, found {raw_sha256}"
                )
            revision = str(source_revision)
            loading_route = "local_parquet"
            raw_source = {
                "path": str(local_parquet),
                "sha256": raw_sha256,
                "revision_provenance": "supplied by user; not retrieved online during preparation",
            }
            dataset = load_dataset(
                "parquet",
                data_files={"train": str(local_parquet)},
                split="train",
                cache_dir=str(working_dir / "datasets-cache"),
            )
        else:
            from huggingface_hub import dataset_info

            info = dataset_info(DATASET_SOURCE)
            revision = info.sha
            loading_route = "huggingface_repository"
            raw_source = None
            dataset = load_dataset(DATASET_SOURCE, split="train", revision=revision)
        prepared = _prepare_dataset(
            dataset=dataset,
            working_dir=working_dir,
            revision=revision,
            loading_route=loading_route,
            raw_source=raw_source,
            writer_count=writer_count,
        )
        if output_dir.exists():
            # Only an already-verified empty directory is removed; partial or
            # incompatible directories are rejected above and preserved.
            output_dir.rmdir()
        os.replace(working_dir, output_dir)
        return load_prepared_femnist(output_dir)
    except Exception as error:
        raise RuntimeError(
            f"FEMNIST preparation failed; working data preserved at {working_dir}"
        ) from error


def _prepare_dataset(
    *,
    dataset: Any,
    working_dir: Path,
    revision: str,
    loading_route: str,
    raw_source: dict[str, Any] | None,
    writer_count: int = NUM_WRITERS,
) -> PreparedFEMNIST:
    required = {"image", "writer_id", "character"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise RuntimeError(f"Unexpected FEMNIST schema; missing fields: {sorted(missing)}")
    label_feature = dataset.features["character"]
    label_names = list(getattr(label_feature, "names", []))
    if len(label_names) != 62:
        raise RuntimeError(f"Expected 62 character classes, found {len(label_names)}")

    writer_rows: dict[str, list[int]] = defaultdict(list)
    for index, writer_id in enumerate(dataset["writer_id"]):
        writer_rows[str(writer_id)].append(index)
    eligible = sorted(writer for writer, rows in writer_rows.items() if len(rows) >= MIN_EXAMPLES)
    if len(eligible) < writer_count:
        raise RuntimeError(f"Only {len(eligible)} writers have at least {MIN_EXAMPLES} examples")

    rng = np.random.default_rng(PREPARATION_SEED)
    selected = [eligible[index] for index in rng.permutation(len(eligible))[:writer_count]]
    images: list[np.ndarray] = []
    labels: list[int] = []
    writer_positions: list[int] = []
    split_codes: list[int] = []
    source_indices: list[int] = []
    writer_manifest: dict[str, Any] = {}

    for writer_position, writer_id in enumerate(selected):
        candidates = np.asarray(writer_rows[writer_id], dtype=np.int64)
        retained = rng.permutation(candidates)[: min(MAX_EXAMPLES, len(candidates))]
        train_size, validation_size, _ = _split_sizes(len(retained))
        boundaries = (0, train_size, train_size + validation_size, len(retained))
        split_manifest: dict[str, Any] = {}
        for split_index, split_name in enumerate(SPLIT_NAMES):
            rows = retained[boundaries[split_index] : boundaries[split_index + 1]]
            split_labels: list[int] = []
            for source_index in rows.tolist():
                sample = dataset[int(source_index)]
                image = np.asarray(sample["image"].convert("L"), dtype=np.uint8)
                if image.shape != (28, 28):
                    raise RuntimeError(f"Unexpected image shape at row {source_index}: {image.shape}")
                label = int(sample["character"])
                images.append(image)
                labels.append(label)
                writer_positions.append(writer_position)
                split_codes.append(split_index)
                source_indices.append(source_index)
                split_labels.append(label)
            split_manifest[split_name] = {
                "size": len(rows),
                "class_counts": _class_counts(split_labels),
                "source_row_indices": rows.tolist(),
            }
        writer_manifest[writer_id] = {
            "available_before_sampling": len(candidates),
            "retained": len(retained),
            "splits": split_manifest,
        }

    data_path = working_dir / "femnist_prepared.npz"
    np.savez_compressed(
        data_path,
        images=np.stack(images),
        labels=np.asarray(labels, dtype=np.int64),
        writer_positions=np.asarray(writer_positions, dtype=np.int16),
        split_codes=np.asarray(split_codes, dtype=np.int8),
        source_indices=np.asarray(source_indices, dtype=np.int64),
    )
    manifest = {
        "format_version": 1,
        "description": "Fixed FEMNIST writer subset with newly created within-writer splits; not the original LEAF split.",
        "dataset_source": DATASET_SOURCE,
        "dataset_revision": revision,
        "source_loading_route": loading_route,
        "raw_source": raw_source,
        "source_split": "train",
        "source_schema": {name: str(feature) for name, feature in dataset.features.items()},
        "label_names": label_names,
        "settings": {
            "seed": PREPARATION_SEED,
            "num_writers": writer_count,
            "minimum_examples_before_split": MIN_EXAMPLES,
            "maximum_retained_per_writer": MAX_EXAMPLES,
            "split_fractions": {"train": 0.70, "validation": 0.10, "test": 0.20},
            "image_shape": [1, 28, 28],
            "image_scale": "uint8 converted to float32 [0,1] at load time",
        },
        "selected_writer_ids": selected,
        "writers": writer_manifest,
        "prepared_data_file": data_path.name,
        "prepared_data_sha256": sha256_file(data_path),
    }
    cache_dir = working_dir / "datasets-cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    manifest_path = working_dir / "manifest.json"
    write_json(manifest_path, manifest)
    return load_prepared_femnist(working_dir)


def _validate_source_compatibility(
    manifest: dict[str, Any],
    local_parquet: Path | None,
    source_revision: str | None,
    expected_raw_sha256: str | None,
) -> None:
    if local_parquet is None and source_revision is None and expected_raw_sha256 is None:
        return
    if local_parquet is None or source_revision is None:
        raise ValueError("local_parquet and source_revision must be supplied together")
    if manifest.get("source_loading_route") != "local_parquet":
        raise RuntimeError("Existing prepared data did not use the requested local-Parquet route")
    if manifest.get("dataset_revision") != source_revision:
        raise RuntimeError("Existing prepared data uses a different supplied source revision")
    raw_source = manifest.get("raw_source") or {}
    current_hash = sha256_file(local_parquet.resolve())
    if raw_source.get("sha256") != current_hash:
        raise RuntimeError("Existing prepared data does not match the current local Parquet file")
    if expected_raw_sha256 is not None and current_hash != expected_raw_sha256:
        raise RuntimeError("Current local Parquet file does not match the expected SHA-256")


def load_prepared_femnist(root: Path) -> PreparedFEMNIST:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = root / manifest["prepared_data_file"]
    actual_hash = sha256_file(data_path)
    if actual_hash != manifest["prepared_data_sha256"]:
        raise RuntimeError(f"Prepared data hash mismatch for {data_path}")
    if manifest["settings"]["seed"] != PREPARATION_SEED:
        raise RuntimeError("Prepared data uses an incompatible preparation seed")
    arrays_file = np.load(data_path, allow_pickle=False)
    arrays = {name: arrays_file[name] for name in arrays_file.files}
    _validate_prepared(manifest, arrays)
    return PreparedFEMNIST(root, manifest, arrays, sha256_file(manifest_path))


def _validate_prepared(manifest: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    required_arrays = {"images", "labels", "writer_positions", "split_codes", "source_indices"}
    if set(arrays) != required_arrays:
        raise RuntimeError(f"Prepared arrays differ from expected schema: {sorted(arrays)}")
    length = len(arrays["labels"])
    if any(len(value) != length for value in arrays.values()):
        raise RuntimeError("Prepared arrays have inconsistent lengths")
    if arrays["images"].shape != (length, 28, 28) or arrays["images"].dtype != np.uint8:
        raise RuntimeError("Prepared images must be uint8 [N,28,28]")
    writer_ids = manifest["selected_writer_ids"]
    if len(writer_ids) != manifest["settings"]["num_writers"] or not writer_ids or len(set(writer_ids)) != len(writer_ids):
        raise RuntimeError("Prepared manifest writer IDs disagree with its declared cohort")
    if len(np.unique(arrays["source_indices"])) != length:
        raise RuntimeError("A source sample occurs in more than one prepared split")
    if arrays["labels"].min() < 0 or arrays["labels"].max() >= 62:
        raise RuntimeError("Prepared labels are outside the 62-class mapping")
    for writer_position, writer_id in enumerate(manifest["selected_writer_ids"]):
        per_writer = arrays["writer_positions"] == writer_position
        for split_name, split_code in SPLIT_TO_CODE.items():
            actual = int(np.sum(per_writer & (arrays["split_codes"] == split_code)))
            expected = manifest["writers"][writer_id]["splits"][split_name]["size"]
            if actual != expected:
                raise RuntimeError(f"Split size mismatch for {writer_id}/{split_name}")
