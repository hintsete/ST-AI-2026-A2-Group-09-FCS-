"""Fresh final-classifier probes and facility-location coverage."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import PreparedFEMNIST, SPLIT_TO_CODE
from .reproducibility import keyed_seed
from .partitioning import RevisionPartition


def normalize_representation(raw: np.ndarray) -> tuple[np.ndarray, bool]:
    if raw.ndim != 1 or not np.all(np.isfinite(raw)):
        raise ValueError("representation must be a finite vector")
    norm = float(np.linalg.norm(raw.astype(np.float64)))
    if norm == 0.0:
        return np.zeros_like(raw), True
    normalized = (raw / norm).astype(raw.dtype, copy=False)
    if not np.all(np.isfinite(normalized)):
        raise ValueError("normalized representation is nonfinite")
    return normalized, False


def model_state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _final_affine(model: nn.Module) -> tuple[str, nn.Linear]:
    matches = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    if not matches:
        raise ValueError("model has no affine classifier")
    return matches[-1]


def select_probe_sources(
    partition: RevisionPartition, client_id: str, probe_seed: int, maximum: int
) -> list[int]:
    sources = np.sort(partition.sources_for(client_id))
    count = min(maximum, len(sources))
    seed = keyed_seed(
        probe_seed, "fixed-training-probe", partition.manifest["partition_content_sha256"], client_id
    )
    chosen = np.random.default_rng(seed).permutation(sources)[:count]
    return sorted(int(value) for value in chosen)


@dataclass(frozen=True)
class GradientProbeReport:
    client_id: str
    source_example_ids: tuple[int, ...]
    representation_type: str
    dimension: int
    dtype: str
    parameter_order: tuple[str, ...]
    raw: np.ndarray
    normalized: np.ndarray
    zero_vector: bool
    mean_probe_loss: float
    tensor_payload_bytes: int
    host_probe_seconds: float
    model_state_sha256: str
    partition_sha256: str
    probe_seed: int
    configuration_sha256: str
    timing_semantics: str = "measured host time; not modeled device or protocol time"

    def metadata(self, raw_reference: str, normalized_reference: str) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "source_example_ids": list(self.source_example_ids),
            "representation_type": self.representation_type,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "parameter_order": list(self.parameter_order),
            "raw_artifact_reference": raw_reference,
            "normalized_artifact_reference": normalized_reference,
            "zero_vector": self.zero_vector,
            "mean_probe_loss": self.mean_probe_loss,
            "tensor_payload_bytes": self.tensor_payload_bytes,
            "host_probe_seconds": self.host_probe_seconds,
            "model_state_sha256": self.model_state_sha256,
            "partition_sha256": self.partition_sha256,
            "probe_seed": self.probe_seed,
            "configuration_sha256": self.configuration_sha256,
            "future_calibration_fields": [
                "modeled_device_probe_seconds",
                "modeled_probe_upload_seconds",
                "probe_deadline_seconds",
            ],
            "timing_semantics": self.timing_semantics,
        }


def collect_gradient_probe(
    *,
    model: nn.Module,
    prepared: PreparedFEMNIST,
    partition: RevisionPartition,
    client_id: str,
    probe_seed: int,
    maximum_examples: int,
    configuration_sha256: str,
) -> GradientProbeReport:
    selected = select_probe_sources(partition, client_id, probe_seed, maximum_examples)
    if not selected:
        raise ValueError("probe client has no training examples")
    source_to_position = {
        int(source): index for index, source in enumerate(prepared.arrays["source_indices"].tolist())
    }
    positions = [source_to_position[source] for source in selected]
    if any(prepared.arrays["split_codes"][index] != SPLIT_TO_CODE["train"] for index in positions):
        raise RuntimeError("probe contains a non-training example")
    images = torch.from_numpy(prepared.arrays["images"][positions].copy()).float().div_(255).unsqueeze(1)
    labels = torch.from_numpy(prepared.arrays["labels"][positions].copy()).long()
    module_name, classifier = _final_affine(model)
    parameters: list[torch.Tensor] = [classifier.weight]
    names = [f"{module_name}.weight"]
    if classifier.bias is not None:
        parameters.append(classifier.bias)
        names.append(f"{module_name}.bias")
    before_hash = model_state_sha256(model)
    modes = {module: module.training for module in model.modules()}
    prior_grads = [None if parameter.grad is None else parameter.grad.detach().clone() for parameter in model.parameters()]
    started = time.perf_counter()
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(images)
            loss = F.cross_entropy(logits, labels, reduction="mean")
            gradients = torch.autograd.grad(loss, parameters, retain_graph=False, create_graph=False)
        raw_tensor = torch.cat([gradient.detach().cpu().reshape(-1) for gradient in gradients]).to(torch.float32)
        raw = raw_tensor.numpy().copy()
        normalized, zero = normalize_representation(raw)
        loss_value = float(loss.detach().cpu())
        if not np.isfinite(loss_value):
            raise ValueError("probe loss is nonfinite")
    finally:
        for module, training in modes.items():
            module.training = training
    elapsed = time.perf_counter() - started
    if model_state_sha256(model) != before_hash:
        raise RuntimeError("gradient probe changed model parameters or buffers")
    for parameter, prior in zip(model.parameters(), prior_grads, strict=True):
        if prior is None:
            if parameter.grad is not None:
                raise RuntimeError("gradient probe contaminated parameter gradients")
        elif parameter.grad is None or not torch.equal(parameter.grad, prior):
            raise RuntimeError("gradient probe changed an existing parameter gradient")
    return GradientProbeReport(
        client_id=client_id,
        source_example_ids=tuple(selected),
        representation_type="fresh_mean_cross_entropy_gradient_of_final_affine_weight_and_bias",
        dimension=int(raw.size),
        dtype=str(raw.dtype),
        parameter_order=tuple(names),
        raw=raw,
        normalized=normalized,
        zero_vector=zero,
        mean_probe_loss=loss_value,
        tensor_payload_bytes=int(raw_tensor.numel() * raw_tensor.element_size()),
        host_probe_seconds=elapsed,
        model_state_sha256=before_hash,
        partition_sha256=partition.manifest["partition_content_sha256"],
        probe_seed=probe_seed,
        configuration_sha256=configuration_sha256,
    )


@dataclass(frozen=True)
class SimilarityMatrix:
    client_ids: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        if len(set(self.client_ids)) != len(self.client_ids):
            raise ValueError("client IDs must be unique")
        if self.values.shape != (len(self.client_ids), len(self.client_ids)):
            raise ValueError("similarity shape is invalid")
        if not np.all(np.isfinite(self.values)) or np.any(self.values < 0) or np.any(self.values > 1):
            raise ValueError("similarities must be finite and in [0,1]")


def build_similarity(reports: Sequence[GradientProbeReport]) -> SimilarityMatrix:
    ordered = sorted(reports, key=lambda report: report.client_id)
    ids = tuple(report.client_id for report in ordered)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate probe client IDs")
    if not ordered:
        return SimilarityMatrix((), np.zeros((0, 0), dtype=np.float64))
    dimensions = {report.normalized.shape for report in ordered}
    if len(dimensions) != 1 or next(iter(dimensions))[0] != ordered[0].dimension:
        raise ValueError("probe dimensions are inconsistent")
    vectors = np.stack([report.normalized for report in ordered]).astype(np.float64)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("probe vectors are nonfinite")
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isclose(norms, 0.0, atol=0.0) | np.isclose(norms, 1.0, atol=2e-5)
    if not np.all(valid):
        raise ValueError("probe vectors must be normalized or exact zero")
    values = np.clip(np.maximum(0.0, vectors @ vectors.T), 0.0, 1.0)
    zero = norms == 0.0
    values[zero, :] = 0.0
    values[:, zero] = 0.0
    return SimilarityMatrix(ids, values)


def coverage(similarity: SimilarityMatrix, group: Iterable[str]) -> float:
    members = list(group)
    if len(members) != len(set(members)):
        raise ValueError("coverage group contains duplicates")
    positions = {client: index for index, client in enumerate(similarity.client_ids)}
    unknown = set(members) - set(positions)
    if unknown:
        raise ValueError(f"unknown coverage members: {sorted(unknown)}")
    if not similarity.client_ids or not members:
        return 0.0
    selected = [positions[client] for client in members]
    return float(np.max(similarity.values[:, selected], axis=1).mean())


def marginal_gain(similarity: SimilarityMatrix, group: Iterable[str], candidate: str) -> float:
    members = list(group)
    if candidate in members:
        raise ValueError("candidate is already in group")
    return coverage(similarity, [*members, candidate]) - coverage(similarity, members)
