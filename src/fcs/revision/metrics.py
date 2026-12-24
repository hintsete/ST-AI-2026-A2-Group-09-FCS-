"""Fairness of accepted updates, raw and per opportunity."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def jain(values: Sequence[float]) -> float | None:
    array = np.asarray(list(values), dtype=np.float64)
    square = len(array) * float(array @ array)
    return float(array.sum() ** 2 / square) if square > 0 else None


def fairness(accepted: Mapping[str, int], eligible: Mapping[str, int]) -> dict:
    """Raw Jain over all clients, and Jain over r_i = A_i / E_i.

    Clients with E_i = 0 could never have contributed under any method, so r_i is
    undefined for them. They are left out of the normalised index and counted.
    """
    if set(accepted) != set(eligible):
        raise ValueError("accepted and eligible counts must cover the same clients")
    if any(accepted[c] > eligible[c] for c in accepted):
        raise ValueError("a client cannot be accepted more often than it was eligible")
    reachable = [c for c in accepted if eligible[c] > 0]
    rates = [accepted[c] / eligible[c] for c in reachable]
    return {
        "jain_accepted": jain(accepted.values()),
        "jain_eligibility_normalised": jain(rates),
        "never_eligible_clients": len(accepted) - len(reachable),
        "clients_with_an_accepted_update": sum(v > 0 for v in accepted.values()),
        "mean_acceptance_rate": float(np.mean(rates)) if rates else None,
    }
