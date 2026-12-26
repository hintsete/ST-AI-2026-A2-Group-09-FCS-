"""Shakespeare data adapters for the revision scheduler.

The natural-role validation and test sets remain untouched.  Only the already
prepared training examples are reassigned to deterministic synthetic clients.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from .gradient_coverage import GradientProbeReport, model_state_sha256, normalize_representation
from .reproducibility import keyed_seed, sha256_file, write_json
from .shakespeare import CONTEXT_LENGTH, REVISION, SPLIT_CAPS, PreparedShakespeare


PARTITION_ALGORITHM = "shakespeare-next-character-dirichlet-multinomial-first-valid-v1"


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


class RevisionShakespeareData:
    """Prepared natural-role data plus immutable global example arrays."""

    def __init__(self, root: Path, *, include_test: bool = True):
        self.root = root.resolve()
        self.prepared = PreparedShakespeare(self.root, include_test=include_test)
        with np.load(self.root / "examples.npz", allow_pickle=False) as arrays:
            self.contexts = arrays["contexts"].astype(np.int64, copy=True)
            self.targets = arrays["targets"].astype(np.int64, copy=True)
            self.natural_clients = arrays["clients"].astype(np.int64, copy=True)
            self.splits = arrays["splits"].astype(np.int8, copy=True)
            self.source_rows = arrays["source_rows"].astype(np.int64, copy=True)
        self.manifest = self.prepared.manifest
        self.manifest_sha256 = self.prepared.manifest_sha256
        self.class_count = self.prepared.class_count
        if self.contexts.shape != (len(self.targets), CONTEXT_LENGTH):
            raise RuntimeError("invalid prepared Shakespeare array shape")

    @property
    def train_positions(self) -> np.ndarray:
        return np.flatnonzero(self.splits == 0).astype(np.int64)

    @property
    def protected_positions(self) -> np.ndarray:
        return np.flatnonzero(self.splits != 0).astype(np.int64)

    def synthetic_dataset(self, positions: np.ndarray) -> TensorDataset:
        positions = np.asarray(positions, dtype=np.int64)
        if positions.size and np.any(self.splits[positions] != 0):
            raise RuntimeError("synthetic client includes a protected evaluation example")
        return TensorDataset(
            torch.from_numpy(self.contexts[positions].copy()).long(),
            torch.from_numpy(self.targets[positions].copy()).long(),
        )


@dataclass(frozen=True)
class ShakespearePartition:
    root: Path
    manifest: dict[str, Any]
    client_positions: np.ndarray
    source_indices: np.ndarray
    manifest_sha256: str

    @property
    def client_ids(self) -> list[str]:
        return list(self.manifest["client_ids"])

    def sources_for(self, client_id: str) -> np.ndarray:
        try:
            position = self.client_ids.index(client_id)
        except ValueError as error:
            raise KeyError(f"unknown synthetic Shakespeare client: {client_id}") from error
        return self.source_indices[self.client_positions == position].copy()


def prepare_shakespeare_partition(
    data: RevisionShakespeareData,
    output: Path,
    *,
    alpha: float,
    partition_seed: int,
    client_count: int = 50,
    minimum_examples: int = 16,
    maximum_attempts: int = 1000,
) -> ShakespearePartition:
    """Create or verify a first-valid, training-only label partition."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if min(client_count, minimum_examples, maximum_attempts) <= 0:
        raise ValueError("partition counts must be positive")
    output = output.resolve()
    expected = {
        "source_manifest_sha256": data.manifest_sha256,
        "prepared_data_sha256": data.manifest["prepared_data_sha256"],
        "alpha": float(alpha),
        "client_count": int(client_count),
        "minimum_examples": int(minimum_examples),
        "maximum_attempts": int(maximum_attempts),
        "partition_seed": int(partition_seed),
        "algorithm": PARTITION_ALGORITHM,
    }
    if output.exists():
        loaded = load_shakespeare_partition(output, data)
        if any(loaded.manifest.get(key) != value for key, value in expected.items()):
            raise RuntimeError("existing Shakespeare partition has incompatible identity")
        return loaded

    train = data.train_positions
    labels = data.targets[train]
    if len(train) < client_count * minimum_examples:
        raise RuntimeError("not enough Shakespeare training examples for the minimum")
    client_ids = [f"shakespeare_revision_client_{index:03d}" for index in range(client_count)]
    accepted: list[list[int]] | None = None
    accepted_attempt = -1
    accepted_seeds: list[dict[str, int]] = []
    for attempt in range(maximum_attempts):
        allocations = [[] for _ in client_ids]
        class_seeds = []
        for label in sorted(np.unique(labels).tolist()):
            members = train[labels == label]
            shuffle_seed = keyed_seed(partition_seed, "class-shuffle", attempt, int(label))
            draw_seed = keyed_seed(partition_seed, "dirichlet-multinomial", attempt, int(label))
            shuffled = np.random.default_rng(shuffle_seed).permutation(members)
            rng = np.random.default_rng(draw_seed)
            proportions = rng.dirichlet(np.full(client_count, alpha))
            counts = rng.multinomial(len(shuffled), proportions)
            offset = 0
            for client_position, count in enumerate(counts.tolist()):
                allocations[client_position].extend(int(value) for value in shuffled[offset:offset + count])
                offset += count
            class_seeds.append({"class": int(label), "shuffle": shuffle_seed, "draw": draw_seed})
        if all(len(values) >= minimum_examples for values in allocations):
            accepted = [sorted(values) for values in allocations]
            accepted_attempt = attempt
            accepted_seeds = class_seeds
            break
    if accepted is None:
        raise RuntimeError(f"no valid Shakespeare partition in {maximum_attempts} attempts")

    assignments = dict(zip(client_ids, accepted, strict=True))
    content = {"client_ids": client_ids, "source_assignments": assignments}
    manifest = {
        "format_version": 1,
        **expected,
        "dataset_source": data.manifest["dataset_source"],
        "dataset_revision": REVISION,
        "source_sha256": data.manifest["source_sha256"],
        "context_length": CONTEXT_LENGTH,
        "vocabulary": data.manifest["vocabulary"],
        "label_semantics": "next-character target token",
        "client_semantics": "synthetic training-only clients; not natural speaking roles",
        "evaluation_boundary": "natural-role validation/test examples remain unassigned",
        "split_caps": SPLIT_CAPS,
        "accepted_attempt_index": accepted_attempt,
        "accepted_class_seeds": accepted_seeds,
        "client_ids": client_ids,
        "source_assignments": assignments,
        "client_sample_counts": {client: len(values) for client, values in assignments.items()},
        "client_class_counts": {
            client: {str(label): count for label, count in sorted(Counter(data.targets[values]).items())}
            for client, values in assignments.items()
        },
        "source_training_example_count": int(len(train)),
        "protected_evaluation_example_count": int(len(data.protected_positions)),
        "training_label_counts": {
            str(label): int(count)
            for label, count in zip(*np.unique(labels, return_counts=True), strict=True)
        },
        "partition_content_sha256": _canonical_hash(content),
        "partition_file": "partition.npz",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    working = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    try:
        flat_sources: list[int] = []
        flat_positions: list[int] = []
        for position, client in enumerate(client_ids):
            flat_sources.extend(assignments[client])
            flat_positions.extend([position] * len(assignments[client]))
        np.savez_compressed(
            working / "partition.npz",
            source_indices=np.asarray(flat_sources, dtype=np.int64),
            client_positions=np.asarray(flat_positions, dtype=np.int16),
        )
        manifest["partition_file_sha256"] = sha256_file(working / "partition.npz")
        write_json(working / "manifest.json", manifest)
        os.replace(working, output)
    except Exception as error:
        raise RuntimeError(f"partition preparation failed; preserved at {working}") from error
    return load_shakespeare_partition(output, data)


def load_shakespeare_partition(root: Path, data: RevisionShakespeareData) -> ShakespearePartition:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = root / manifest["partition_file"]
    if sha256_file(data_path) != manifest["partition_file_sha256"]:
        raise RuntimeError("Shakespeare partition file hash mismatch")
    if manifest["source_manifest_sha256"] != data.manifest_sha256:
        raise RuntimeError("Shakespeare partition source manifest mismatch")
    with np.load(data_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"source_indices", "client_positions"}:
            raise RuntimeError("unexpected Shakespeare partition schema")
        sources = arrays["source_indices"].copy()
        positions = arrays["client_positions"].copy()
    train = data.train_positions
    if len(sources) != len(train) or len(np.unique(sources)) != len(sources):
        raise RuntimeError("Shakespeare partition does not conserve unique training examples")
    if set(sources.tolist()) != set(train.tolist()):
        raise RuntimeError("Shakespeare partition leaks protected or omits training examples")
    client_ids = list(manifest["client_ids"])
    if positions.size and (positions.min() < 0 or positions.max() >= len(client_ids)):
        raise RuntimeError("invalid Shakespeare synthetic-client position")
    assignments = {}
    for position, client in enumerate(client_ids):
        values = sorted(int(value) for value in sources[positions == position])
        assignments[client] = values
        if values != manifest["source_assignments"][client]:
            raise RuntimeError("Shakespeare partition arrays and manifest disagree")
        if len(values) < manifest["minimum_examples"]:
            raise RuntimeError("Shakespeare client violates minimum-size rule")
        counts = {str(label): count for label, count in sorted(Counter(data.targets[values]).items())}
        if counts != manifest["client_class_counts"][client]:
            raise RuntimeError("Shakespeare partition label counts disagree")
    if _canonical_hash({"client_ids": client_ids, "source_assignments": assignments}) != manifest["partition_content_sha256"]:
        raise RuntimeError("Shakespeare partition content hash mismatch")
    return ShakespearePartition(root, manifest, positions, sources, sha256_file(manifest_path))


def collect_shakespeare_gradient_probe(
    *, model: nn.Module, prepared: RevisionShakespeareData,
    partition: ShakespearePartition, client_id: str, probe_seed: int,
    maximum_examples: int, configuration_sha256: str,
) -> GradientProbeReport:
    sources = np.sort(partition.sources_for(client_id))
    count = min(maximum_examples, len(sources))
    seed = keyed_seed(probe_seed, "fixed-training-probe", partition.manifest["partition_content_sha256"], client_id)
    selected = sorted(int(value) for value in np.random.default_rng(seed).permutation(sources)[:count])
    if not selected or np.any(prepared.splits[selected] != 0):
        raise RuntimeError("Shakespeare probe is empty or crosses the training boundary")
    inputs = torch.from_numpy(prepared.contexts[selected].copy()).long()
    labels = torch.from_numpy(prepared.targets[selected].copy()).long()
    linear = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    if not linear:
        raise RuntimeError("text model has no final affine classifier")
    module_name, classifier = linear[-1]
    parameters = [classifier.weight] + ([classifier.bias] if classifier.bias is not None else [])
    names = [f"{module_name}.weight"] + ([f"{module_name}.bias"] if classifier.bias is not None else [])
    before = model_state_sha256(model)
    modes = {module: module.training for module in model.modules()}
    prior_grads = [None if parameter.grad is None else parameter.grad.detach().clone() for parameter in model.parameters()]
    started = time.perf_counter()
    try:
        model.eval()
        logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        gradients = torch.autograd.grad(loss, parameters)
        tensor = torch.cat([gradient.detach().cpu().reshape(-1) for gradient in gradients]).float()
        raw = tensor.numpy().copy()
        normalized, zero = normalize_representation(raw)
    finally:
        for module, training in modes.items():
            module.training = training
    elapsed = time.perf_counter() - started
    if model_state_sha256(model) != before:
        raise RuntimeError("Shakespeare gradient probe changed model state")
    for parameter, prior in zip(model.parameters(), prior_grads, strict=True):
        if (prior is None and parameter.grad is not None) or (
            prior is not None and (parameter.grad is None or not torch.equal(parameter.grad, prior))
        ):
            raise RuntimeError("Shakespeare gradient probe contaminated gradients")
    return GradientProbeReport(
        client_id=client_id, source_example_ids=tuple(selected),
        representation_type="fresh_mean_cross_entropy_gradient_of_final_affine_weight_and_bias",
        dimension=int(tensor.numel()), dtype=str(raw.dtype), parameter_order=tuple(names),
        raw=raw, normalized=normalized, zero_vector=zero,
        mean_probe_loss=float(loss.detach()), tensor_payload_bytes=int(tensor.numel() * tensor.element_size()),
        host_probe_seconds=elapsed, model_state_sha256=before,
        partition_sha256=partition.manifest["partition_content_sha256"],
        probe_seed=probe_seed, configuration_sha256=configuration_sha256,
    )
