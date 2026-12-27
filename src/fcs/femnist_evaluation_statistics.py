"""Exact paired signed-rank test shared by the FEMNIST study and the revision."""

from __future__ import annotations

from typing import Any

import numpy as np


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def exact_wilcoxon(differences: list[float], tolerance: float) -> dict[str, Any]:
    nonzero = np.asarray([value for value in differences if abs(value) > tolerance], dtype=float)
    if not len(nonzero):
        return {"p_two_sided": 1.0, "zero_pairs": len(differences), "nonzero_pairs": 0,
                "handling": "all differences within tie tolerance"}
    # Exact null distribution by convolution over doubled ranks. Identical to
    # enumerating all 2**n sign assignments, but feasible for 20 blocks.
    doubled = np.rint(2 * _rankdata(np.abs(nonzero))).astype(int)
    observed = abs(int(np.sum(doubled * np.sign(nonzero))))
    distribution = {0: 1}
    for rank in doubled.tolist():
        following: dict[int, int] = {}
        for total, count in distribution.items():
            following[total + rank] = following.get(total + rank, 0) + count
            following[total - rank] = following.get(total - rank, 0) + count
        distribution = following
    extreme = sum(count for total, count in distribution.items() if abs(total) >= observed)
    return {"p_two_sided": extreme / 2 ** len(nonzero), "zero_pairs": len(differences) - len(nonzero),
            "nonzero_pairs": len(nonzero), "absolute_signed_rank_sum": observed / 2,
            "handling": "exact sign distribution; average ranks for tied magnitudes"}
