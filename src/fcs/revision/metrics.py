"""Accepted-update fairness and round telemetry summaries."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


OBJECTIVE_COMPONENTS = ("coverage", "queue_service", "weighted_coverage", "weighted_queue_service",
                        "loss_utility", "weighted_loss")
OBJECTIVE_MAGNITUDES = tuple(f"{key}_{stat}" for key in OBJECTIVE_COMPONENTS for stat in ("mean", "median", "max"))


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


def summarize_telemetry(rounds: Sequence[dict]) -> dict:
    search = [record["search"] for record in rounds if "objective_evaluations" in record["search"]]
    totals = ("gradient_report_upload_seconds", "gradient_report_attempted_bytes", "gradient_report_valid_bytes",
              "scheduler_runtime_ms", "loss_report_attempted_bytes", "loss_report_valid_bytes",
              "loss_report_wire_bytes", "loss_report_upload_seconds")
    return {
        **{f"{key}_total": sum(record[key] for record in rounds) for key in totals},
        "scheduler_runtime_ms_median": float(np.median([record["scheduler_runtime_ms"] for record in rounds])),
        "selected_count_mean": sum(record["selected_count"] for record in rounds) / len(rounds),
        "accepted_count_mean": sum(record["accepted_count"] for record in rounds) / len(rounds),
        **{f"{key}_total": sum(record[key] for record in search)
           for key in ("objective_evaluations", "repair_count", "repair_removals") if search},
        "fitness_requests_total": sum(record["fitness_requests"] for record in search)
        if search and "fitness_requests" in search[0] else None,
        "objective_value_mean": float(np.mean([record["final_fitness"] for record in search])) if search else None,
        "queue_backlog_total_mean": float(np.mean([record["queue_backlog_total"] for record in search]))
        if search else None,
        "queue_backlog_total_final": search[-1]["queue_backlog_total"] if search else None,
        "queue_backlog_max": max((record["queue_backlog_max"] for record in search), default=None),
    }


def summarize_objective_components(rounds: Sequence[dict]) -> dict:
    """Component scales for the selected cohort, including empty rounds."""
    components = {key: np.asarray([row["search"][key] for row in rounds]) for key in OBJECTIVE_COMPONENTS}
    summary = {f"{key}_{stat}": float(measure(values)) for key, values in components.items()
               for stat, measure in (("mean", np.mean), ("median", np.median), ("max", np.max))}
    coverage, queue = components["weighted_coverage"], components["weighted_queue_service"]
    loss = components["weighted_loss"]
    total = float(coverage.sum() + queue.sum() + loss.sum())
    return {**summary, "coverage_dominant_rounds": int(np.count_nonzero(coverage > queue)),
            "queue_dominant_rounds": int(np.count_nonzero(queue > coverage)),
            "objective_component_tied_rounds": int(np.count_nonzero(coverage == queue)),
            "queue_objective_share": float(queue.sum()) / total if total else None,
            "loss_objective_share": float(loss.sum()) / total if total else None}
