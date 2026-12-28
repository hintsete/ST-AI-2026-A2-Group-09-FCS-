"""Wire formats and server-side reuse for pre-selection gradient reports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from struct import Struct
from typing import Mapping, Sequence

import numpy as np

from ..deadlines import MetadataResult, TOLERANCE


INT8_HEADER = Struct("<If")  # dimension, scale
TOPK_HEADER = Struct("<II")  # dimension, retained component count
FLOAT = np.dtype("<f4")


def _index_dtype(dimension: int) -> np.dtype:
    return np.dtype("<u2" if dimension <= 2**16 else "<u4")


@dataclass(frozen=True)
class GradientReportConfig:
    mode: str = "full"
    topk_fraction: float | None = None
    refresh_rounds: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"full", "int8", "topk", "cache"}:
            raise ValueError(f"unknown gradient report mode: {self.mode}")
        if self.topk_fraction is not None and (self.mode != "topk" or not 0 < self.topk_fraction <= 1):
            raise ValueError("topk_fraction requires Top-K mode and must be in (0, 1]")
        if self.mode == "cache":
            if type(self.refresh_rounds) is not int or self.refresh_rounds < 1:
                raise ValueError("cache mode requires a positive integer refresh_rounds")
        elif self.refresh_rounds is not None:
            raise ValueError("refresh_rounds requires cache mode")

    def retained_count(self, dimension: int) -> int:
        fraction = 0.1 if self.topk_fraction is None else self.topk_fraction
        return math.ceil(dimension * fraction)

    def payload_bytes(self, full_bytes: int) -> int:
        if self.mode in {"full", "cache"}:
            return full_bytes
        dimension, remainder = divmod(full_bytes, FLOAT.itemsize)
        if dimension < 1 or remainder:
            raise ValueError("compressed reports require a nonempty float32 gradient")
        if self.mode == "int8":
            return INT8_HEADER.size + dimension
        return TOPK_HEADER.size + self.retained_count(dimension) * (FLOAT.itemsize + _index_dtype(dimension).itemsize)

    def encode(self, vector: np.ndarray) -> bytes:
        values = np.asarray(vector, dtype=FLOAT)
        if self.mode in {"full", "cache"}:
            return values.tobytes()
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        dimension = values.size
        if self.mode == "int8":
            maximum = float(np.abs(values).max())
            min_scale = float(np.nextafter(np.float32(0), np.float32(1)))
            scale = np.float32(max(maximum / 127, min_scale) if maximum else 1.0)
            codes = np.rint(values.astype(np.float64) / float(scale)).clip(-127, 127).astype(np.int8)
            return INT8_HEADER.pack(dimension, scale) + codes.tobytes()
        count = self.retained_count(dimension)
        indices = np.argsort(-np.abs(values), kind="stable")[:count]
        wire_indices = indices.astype(_index_dtype(dimension)).tobytes()
        return TOPK_HEADER.pack(dimension, count) + wire_indices + values[indices].tobytes()

    def decode(self, payload: bytes) -> np.ndarray:
        if self.mode in {"full", "cache"}:
            return np.frombuffer(payload, dtype=FLOAT)
        if self.mode == "int8":
            dimension, scale = INT8_HEADER.unpack_from(payload)
            codes = np.frombuffer(payload, dtype=np.int8, count=dimension, offset=INT8_HEADER.size)
            return codes.astype(np.float64) * scale
        dimension, count = TOPK_HEADER.unpack_from(payload)
        index_dtype = _index_dtype(dimension)
        indices = np.frombuffer(payload, dtype=index_dtype, count=count, offset=TOPK_HEADER.size)
        values = np.frombuffer(payload, dtype=FLOAT, offset=TOPK_HEADER.size + count * index_dtype.itemsize)
        reconstructed = np.zeros(dimension, dtype=FLOAT)
        reconstructed[indices] = values
        return reconstructed


class GradientReportCache:
    def __init__(self, refresh_rounds: int) -> None:
        self.refresh_rounds = refresh_rounds
        self.entries: dict[str, tuple[int, np.ndarray]] = {}

    def reusable_ages(self, online: Sequence[str], round_id: int) -> dict[str, int]:
        ages = {c: round_id - self.entries[c][0] for c in online if c in self.entries}
        return {c: age for c, age in ages.items() if 0 < age < self.refresh_rounds}

    def store(self, round_id: int, valid_reports: Mapping[str, np.ndarray]) -> None:
        self.entries.update({c: (round_id, vector) for c, vector in valid_reports.items()})


def transmitted_bytes(metadata: MetadataResult, payload_bytes: int) -> int:
    """Bytes charged to the serial link, including a partial final transfer at cutoff."""
    sent = 0
    for client in metadata.upload_order:
        item = metadata.client_results[client]
        end = item.unconstrained_receipt_seconds
        assert end is not None
        if end <= metadata.cutoff_seconds + TOLERANCE:
            sent += payload_bytes
        else:
            start = end - item.report_upload_seconds
            fraction = max(0.0, metadata.cutoff_seconds - start) / item.report_upload_seconds
            sent += math.floor(fraction * payload_bytes)
            break
    return sent
