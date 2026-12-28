"""Causal upload estimation, bounded reliability reserves, and group diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


UPLOAD_QUANTILES = (0.50, 0.75, 0.90)
MIN_UPLOAD_OBSERVATIONS = 5


class UploadTimeHistory:
    """Calibration plus completed uploads from past rounds, scoped to one run."""

    def __init__(self, quantile: float, median_seconds: Mapping[str, float],
                 calibration_seconds: Mapping[str, Sequence[float]]) -> None:
        if quantile not in UPLOAD_QUANTILES:
            raise ValueError(f"upload_quantile must be one of {UPLOAD_QUANTILES}")
        self.quantile = quantile
        self.median_seconds = median_seconds
        self.samples = {
            client: [float(value) for value in calibration_seconds.get(client, ())
                     if value is not None and math.isfinite(value) and value > 0]
            for client in median_seconds
        }

    def predict(self, client: str) -> float:
        median = self.median_seconds[client]
        samples = self.samples[client]
        if self.quantile == 0.50 or len(samples) < MIN_UPLOAD_OBSERVATIONS:
            return median
        return max(median, float(np.quantile(samples, self.quantile)))

    def observe(self, client: str, seconds: float | None) -> None:
        if seconds is not None and math.isfinite(seconds) and seconds > 0:
            self.samples[client].append(seconds)


def reserve_upload_seconds(predicted: float, budget: float, probability: float, debt: float, strength: float) -> float:
    """Reserve a bounded buffer without making a feasible singleton infeasible."""
    deficit = max(0.0, 1.0 - probability / 0.5)
    buffer = strength * predicted * deficit / (1.0 + debt)
    return predicted + min(buffer, 0.5 * max(0.0, budget - predicted))


@dataclass
class ServiceGroup:
    totals: dict[str, int] = field(default_factory=lambda: dict.fromkeys(("eligible", "candidates", "invited", "accepted"), 0))
    eligible_clients: set[str] = field(default_factory=set)
    invited_clients: set[str] = field(default_factory=set)
    accepted_clients: set[str] = field(default_factory=set)
    debt_sum: float = 0.0

    def record(self, eligible: set[str], candidates: set[str], invited: set[str], accepted: set[str],
               debt: Mapping[str, float]) -> dict:
        counts = {"eligible": len(eligible), "candidates": len(candidates), "invited": len(invited), "accepted": len(accepted)}
        for key, value in counts.items():
            self.totals[key] += value
        self.eligible_clients.update(eligible)
        self.invited_clients.update(invited)
        self.accepted_clients.update(accepted)
        debt_now = sum(debt[c] for c in eligible)
        self.debt_sum += debt_now
        return {**counts, "mean_eligible_backlog": debt_now / len(eligible) if eligible else None}

    def summary(self) -> dict:
        eligible = self.totals["eligible"]
        return {**self.totals, "invited_per_eligible": self.totals["invited"] / eligible if eligible else None,
                "accepted_per_eligible": self.totals["accepted"] / eligible if eligible else None,
                "mean_eligible_backlog": self.debt_sum / eligible if eligible else None,
                "unique_eligible_clients": len(self.eligible_clients),
                "eligible_clients_never_invited_in_group": len(self.eligible_clients - self.invited_clients),
                "eligible_clients_never_accepted_in_group": len(self.eligible_clients - self.accepted_clients)}


class UploadGroupMonitor:
    def __init__(self, median_seconds: Mapping[str, float]) -> None:
        lower, upper = np.quantile(list(median_seconds.values()), [1 / 3, 2 / 3])
        self.speed_cutoffs = [float(lower), float(upper)]
        self.speed_groups = {c: "fast" if u <= lower else "medium" if u <= upper else "slow"
                             for c, u in median_seconds.items()}
        self.groups = {family: {label: ServiceGroup() for label in labels} for family, labels in
                       (("reliability", ("low", "medium", "high")), ("upload_speed", ("fast", "medium", "slow")))}

    def record(self, eligible: set[str], candidates: set[str], invited: set[str], accepted: set[str],
               probability: Mapping[str, float], debt: Mapping[str, float]) -> dict:
        reliability = {c: "low" if p < 0.4 else "medium" if p < 0.6 else "high" for c, p in probability.items()}
        result = {}
        for family, assignment in (("reliability", reliability), ("upload_speed", self.speed_groups)):
            result[family] = {}
            for label, group in self.groups[family].items():
                members = {c for c in eligible if assignment[c] == label}
                result[family][label] = group.record(members, members & candidates, members & invited, members & accepted, debt)
        return result

    def summary(self) -> dict:
        return {family: {label: group.summary() for label, group in labels.items()}
                for family, labels in self.groups.items()}


def summarize_upload_predictions(rounds: Sequence[dict]) -> dict:
    samples = [sample for record in rounds for sample in record["upload_predictions"].values()]
    errors = [sample["error_seconds"] for sample in samples]
    result = {f"{key}_mean": float(np.mean([sample[key] for sample in samples])) if samples else None
              for key in ("predicted_seconds", "reserved_seconds", "realized_seconds", "error_seconds")}
    return {**{f"upload_{key}": value for key, value in result.items()},
            "upload_prediction_mae_seconds": float(np.mean(np.abs(errors))) if errors else None,
            "upload_underprediction_rate": sum(error > 0 for error in errors) / len(errors) if errors else None}
