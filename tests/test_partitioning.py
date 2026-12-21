from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fcs.data import PreparedFEMNIST
from fcs.gradient_coverage import (
    SimilarityMatrix,
    collect_gradient_probe,
    coverage,
    marginal_gain,
    normalize_representation,
    select_probe_sources,
)
from fcs.model import create_model
from fcs.evaluation_config import FutureFullExperimentConfig, PartitionConfig, load_partition_config
from fcs.partitioning import load_revision_partition, prepare_revision_partition


def _prepared(tmp_path: Path, *, changed: bool = False) -> PreparedFEMNIST:
    # 60 train examples plus validation/test sentinels. Tests never inspect sentinel labels.
    labels = np.tile(np.arange(3, dtype=np.int64), 20)
    split_codes = np.zeros(60, dtype=np.int8)
    images = np.arange(60 * 28 * 28, dtype=np.uint32).reshape(60, 28, 28).astype(np.uint8)
    labels = np.concatenate([labels, np.array([7, 8], dtype=np.int64)])
    split_codes = np.concatenate([split_codes, np.array([1, 2], dtype=np.int8)])
    images = np.concatenate([images, np.zeros((2, 28, 28), dtype=np.uint8)])
    arrays = {
        "images": images,
        "labels": labels,
        "writer_positions": np.zeros(62, dtype=np.int16),
        "split_codes": split_codes,
        "source_indices": np.arange(1000, 1062, dtype=np.int64),
    }
    manifest = {"prepared_data_sha256": "changed" if changed else "data-hash"}
    return PreparedFEMNIST(tmp_path, manifest, arrays, "manifest-hash")


def _config(tmp_path: Path) -> PartitionConfig:
    return PartitionConfig(1, "unused", str(tmp_path / "partition"), 0.5, 4, 5, 1000, 91)


def test_partition_conservation_determinism_split_isolation_and_reuse(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    config = _config(tmp_path)
    first = prepare_revision_partition(prepared, config)
    second = prepare_revision_partition(prepared, config)
    assert first.manifest["partition_content_sha256"] == second.manifest["partition_content_sha256"]
    all_sources = np.concatenate([first.sources_for(client) for client in first.client_ids])
    assert sorted(all_sources.tolist()) == list(range(1000, 1060))
    assert len(np.unique(all_sources)) == 60
    assert min(len(first.sources_for(client)) for client in first.client_ids) >= 5
    assert 1060 not in all_sources and 1061 not in all_sources
    assert load_revision_partition(first.root, prepared).manifest_sha256 == first.manifest_sha256
    with pytest.raises(RuntimeError, match="incompatible"):
        prepare_revision_partition(_prepared(tmp_path, changed=True), config)


def test_partition_preserves_incomplete_target(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    config = _config(tmp_path)
    target = Path(config.output_dir)
    target.mkdir()
    (target / "note.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(RuntimeError, match="preserv"):
        prepare_revision_partition(prepared, config)
    assert (target / "note.txt").read_text(encoding="utf-8") == "preserve"


def test_strict_config_and_future_full_validation(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("schema_version: 1\nunknown: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_partition_config(path)
    with pytest.raises(ValueError, match="deadline"):
        FutureFullExperimentConfig(None, None, None).validate()


def test_probe_is_deterministic_train_only_and_immutable(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    partition = prepare_revision_partition(prepared, _config(tmp_path))
    torch.manual_seed(3)
    model = create_model()
    model.train()
    first_parameter = next(model.parameters())
    first_parameter.grad = torch.ones_like(first_parameter)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    before_grad = first_parameter.grad.clone()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    client = partition.client_ids[0]
    report = collect_gradient_probe(
        model=model, prepared=prepared, partition=partition, client_id=client,
        probe_seed=123, maximum_examples=16, configuration_sha256="cfg",
    )
    assert report.source_example_ids == tuple(select_probe_sources(partition, client, 123, 16))
    assert set(report.source_example_ids) <= set(range(1000, 1060))
    assert report.dimension == 62 * 128 + 62
    assert report.tensor_payload_bytes == report.dimension * 4
    assert np.all(np.isfinite(report.raw)) and np.all(np.isfinite(report.normalized))
    assert np.isclose(np.linalg.norm(report.normalized), 1.0, atol=2e-5)
    assert model.training
    assert torch.equal(first_parameter.grad, before_grad)
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert np.array_equal(torch.random.get_rng_state(), torch_state)
    after_np = np.random.get_state()
    assert np_state[0] == after_np[0] and np.array_equal(np_state[1], after_np[1])


def test_zero_normalization_and_invalid_vectors() -> None:
    normalized, zero = normalize_representation(np.zeros(4, dtype=np.float32))
    assert zero and np.array_equal(normalized, np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        normalize_representation(np.array([np.nan], dtype=np.float32))


def test_analytical_coverage_marginals_monotonicity_and_submodularity() -> None:
    matrix = SimilarityMatrix(
        ("A", "B", "C"),
        np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]]),
    )
    assert coverage(matrix, []) == 0
    assert coverage(matrix, ["A", "B"]) == pytest.approx(0.7)
    assert coverage(matrix, ["A", "C"]) == pytest.approx(2.9 / 3)
    assert marginal_gain(matrix, [], "A") >= marginal_gain(matrix, ["B"], "A")
    clients = list(matrix.client_ids)
    for left_bits in range(1 << 3):
        left = [clients[i] for i in range(3) if left_bits & (1 << i)]
        for right_bits in range(1 << 3):
            right = [clients[i] for i in range(3) if right_bits & (1 << i)]
            if set(left) <= set(right):
                assert coverage(matrix, left) <= coverage(matrix, right) + 1e-12
                for candidate in set(clients) - set(right):
                    assert marginal_gain(matrix, left, candidate) + 1e-12 >= marginal_gain(matrix, right, candidate)
    with pytest.raises(ValueError, match="duplicates"):
        coverage(matrix, ["A", "A"])
    with pytest.raises(ValueError, match="unknown"):
        coverage(matrix, ["Z"])


def test_empty_population_and_zero_vector_similarity() -> None:
    assert coverage(SimilarityMatrix((), np.zeros((0, 0))), []) == 0
    zero_matrix = SimilarityMatrix(("zero",), np.zeros((1, 1)))
    assert coverage(zero_matrix, ["zero"]) == 0
