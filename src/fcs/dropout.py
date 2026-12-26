"""Hidden, keyed controlled-dropout provider for revision development checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .reproducibility import keyed_seed


@dataclass(frozen=True)
class ControlledTierDropout:
    client_ids: tuple[str, ...]
    delta: float
    assignment_seed: int
    outcome_seed: int
    tiers: dict[str, str]

    @classmethod
    def create(
        cls, client_ids: Sequence[str], *, delta: float, assignment_seed: int, outcome_seed: int
    ) -> "ControlledTierDropout":
        ids = tuple(sorted(client_ids))
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("controlled dropout requires a nonempty population with unique IDs")
        if not 0 <= delta <= 2 / 3:
            raise ValueError("delta must keep all tier probabilities in [0,1]")
        shuffled = list(ids)
        np.random.default_rng(keyed_seed("revision-dropout-tier-assignment", assignment_seed)).shuffle(shuffled)
        # Equal tails preserve the population mean and the original 17/16/17 split.
        tail = (len(ids) + 1) // 3
        middle_end = len(ids) - tail
        tiers = {client: "low" for client in shuffled[:tail]}
        tiers.update({client: "medium" for client in shuffled[tail:middle_end]})
        tiers.update({client: "high" for client in shuffled[middle_end:]})
        return cls(ids, delta, assignment_seed, outcome_seed, tiers)

    def probability(self, client_id: str) -> float:
        return {"low": 0.5, "medium": 1.0, "high": 1.5}[self.tiers[client_id]] * self.delta

    def uniform(self, round_id: int, client_id: str) -> float:
        seed = keyed_seed("revision-full-update-dropout-outcome", self.outcome_seed, round_id, client_id)
        return float(np.random.default_rng(seed).random())

    def dropped(self, round_id: int, client_id: str) -> bool:
        return self.uniform(round_id, client_id) < self.probability(client_id)

    def mapping_record(self) -> dict[str, object]:
        return {
            "label": "controlled synthetic dropout; hidden from scheduling",
            "delta": self.delta,
            "assignment_seed": self.assignment_seed,
            "outcome_seed": self.outcome_seed,
            "tier_counts": {tier: list(self.tiers.values()).count(tier) for tier in ("low", "medium", "high")},
            "population_mean_probability": sum(self.probability(client) for client in self.client_ids) / len(self.client_ids),
        }
