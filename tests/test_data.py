from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from datasets import ClassLabel, Dataset, Features, Image, Value
from PIL import Image as PILImage

import fcs.data as data_module
from fcs.data import PreparedFEMNIST, SPLIT_NAMES, _validate_prepared, prepare_femnist
from fcs.reproducibility import sha256_file


def test_split_separation_and_client_identity() -> None:
    writers = [f"writer-{index:02d}" for index in range(50)]
    images = np.zeros((150, 28, 28), dtype=np.uint8)
    labels = np.arange(150, dtype=np.int64) % 62
    writer_positions = np.repeat(np.arange(50, dtype=np.int16), 3)
    split_codes = np.tile(np.arange(3, dtype=np.int8), 50)
    source_indices = np.arange(1000, 1150, dtype=np.int64)
    arrays = {
        "images": images,
        "labels": labels,
        "writer_positions": writer_positions,
        "split_codes": split_codes,
        "source_indices": source_indices,
    }
    manifest = {
        "selected_writer_ids": writers,
        "writers": {
            writer: {
                "splits": {split: {"size": 1} for split in SPLIT_NAMES},
            }
            for writer in writers
        },
    }
    _validate_prepared(manifest, arrays)
    prepared = PreparedFEMNIST(Path("unused"), manifest, arrays, "fixture")

    first_labels = [int(prepared.dataset(writers[0], split).labels[0]) for split in SPLIT_NAMES]
    second_labels = [int(prepared.dataset(writers[1], split).labels[0]) for split in SPLIT_NAMES]
    assert first_labels == [0, 1, 2]
    assert second_labels == [3, 4, 5]
    split_sources = [set(source_indices[split_codes == code].tolist()) for code in range(3)]
    assert split_sources[0].isdisjoint(split_sources[1])
    assert split_sources[0].isdisjoint(split_sources[2])
    assert split_sources[1].isdisjoint(split_sources[2])


def _tiny_local_parquet(path: Path) -> None:
    features = Features(
        {
            "image": Image(),
            "writer_id": Value("string"),
            "hsf_id": Value("int64"),
            "character": ClassLabel(names=list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")),
        }
    )
    dataset = Dataset.from_dict(
        {
            "image": [PILImage.new("L", (28, 28), color=index) for index in range(4)],
            "writer_id": ["writer-a", "writer-a", "writer-b", "writer-b"],
            "hsf_id": [0, 0, 1, 1],
            "character": [0, 1, 2, 3],
        },
        features=features,
    )
    dataset.to_parquet(path)


def test_local_parquet_preparation_is_offline_and_accepts_empty_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_path = tmp_path / "raw.parquet"
    _tiny_local_parquet(raw_path)
    output_dir = tmp_path / "prepared"
    output_dir.mkdir()
    monkeypatch.setattr(data_module, "NUM_WRITERS", 2)
    monkeypatch.setattr(data_module, "MIN_EXAMPLES", 2)
    monkeypatch.setattr(data_module, "MAX_EXAMPLES", 2)

    with patch("huggingface_hub.dataset_info", side_effect=AssertionError("remote access attempted")):
        prepared = prepare_femnist(
            output_dir,
            local_parquet=raw_path,
            source_revision="test-revision",
            expected_raw_sha256=sha256_file(raw_path),
        )

    assert prepared.manifest["source_loading_route"] == "local_parquet"
    assert prepared.manifest["dataset_revision"] == "test-revision"
    assert prepared.manifest["raw_source"]["sha256"] == sha256_file(raw_path)
    assert prepared.manifest["label_names"] == list(
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    )
    assert prepared.arrays["images"].dtype == np.uint8
    assert prepared.arrays["images"].shape == (4, 28, 28)


def test_incompatible_target_is_preserved(tmp_path: Path) -> None:
    output_dir = tmp_path / "prepared"
    output_dir.mkdir()
    marker = output_dir / "keep-me.txt"
    marker.write_text("preserve", encoding="utf-8")
    with pytest.raises(RuntimeError, match="preserving it"):
        prepare_femnist(output_dir)
    assert marker.read_text(encoding="utf-8") == "preserve"
