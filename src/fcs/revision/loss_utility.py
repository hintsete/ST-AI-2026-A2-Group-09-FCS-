"""Current training-probe loss normalization and report overhead."""

from __future__ import annotations

import math
from numbers import Real
from typing import Mapping, Sequence

import numpy as np

from ..deadlines import MetadataResult, TOLERANCE


LOSS_REPORT_BYTES = 4  # One float32 scalar appended to each gradient report.
DEFAULT_LOSS_QUANTILES = (0.1, 0.9)


def validate_loss_weight(weight: float) -> None:
    if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError("loss_weight must be finite and non-negative")


def validate_loss_quantiles(quantiles: Sequence[float]) -> None:
    if (not isinstance(quantiles, (tuple, list)) or len(quantiles) != 2
            or not all(isinstance(q, Real) and not isinstance(q, bool) and math.isfinite(q) for q in quantiles)
            or not 0 <= quantiles[0] < quantiles[1] <= 1):
        raise ValueError("loss_clip_quantiles must give two increasing probabilities in [0, 1]")


def normalize_probe_losses(clients: Sequence[str], losses: Mapping[str, float] | None,
                           quantiles: Sequence[float]) -> tuple[dict[str, float | None], dict[str, float]]:
    """Winsorize current candidate losses and scale them to [0, 1]."""
    loss_map = losses or {}
    raw = {c: None for c in clients}
    for client in clients:
        value = loss_map.get(client)
        if value is not None and math.isfinite(value) and value >= 0:
            raw[client] = float(value)
    normalized = dict.fromkeys(clients, 0.0)
    valid = [value for value in raw.values() if value is not None]
    if valid:
        low, high = map(float, np.quantile(valid, quantiles, method="inverted_cdf"))
        if high > low:
            for client, value in raw.items():
                if value is not None:
                    normalized[client] = (min(max(value, low), high) - low) / (high - low)
    return raw, normalized


def loss_report_transfers(metadata: MetadataResult, full_report_bytes: int) -> tuple[int, float]:
    """Count appended scalar bytes and time that fit before the metadata cutoff."""
    wire_bytes, seconds = 0, 0.0
    for client in metadata.upload_order:
        report = metadata.client_results[client]
        end = report.unconstrained_receipt_seconds
        assert end is not None
        seconds_per_byte = report.report_upload_seconds / full_report_bytes
        scalar_seconds = LOSS_REPORT_BYTES * seconds_per_byte
        if end <= metadata.cutoff_seconds + TOLERANCE:
            wire_bytes += LOSS_REPORT_BYTES
            seconds += scalar_seconds
        else:
            partial = max(0.0, min(scalar_seconds, metadata.cutoff_seconds - (end - scalar_seconds)))
            if partial > 0:
                wire_bytes += min(LOSS_REPORT_BYTES, math.floor(partial / seconds_per_byte + TOLERANCE))
                seconds += partial
            break
    return wire_bytes, seconds
