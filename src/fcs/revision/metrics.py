"""Accepted-update fairness and round telemetry summaries."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .search import OPERATOR_TOTALS


OPERATOR_SUMMARY_FIELDS = (
    *(f"{key}_total" for key in OPERATOR_TOTALS), "crossover_infeasible_rate", "post_mutation_infeasible_rate",
    "mutation_attempt_rate", "repair_rate", "population_unique_fraction_mean", "population_unique_fraction_final_mean",
)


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
              "scheduler_runtime_ms")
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
        **summarize_operators(search),
    }


def summarize_operators(search: Sequence[dict]) -> dict:
    measured = [record for record in search if "crossover_operations" in record]
    if not measured:
        return {}
    totals = {key: sum(record[key] for record in measured) for key in OPERATOR_TOTALS}
    requests = sum(record["fitness_requests"] for record in measured)
    diversity = [r["population_unique_fraction_mean"] for r in measured if r["population_unique_fraction_mean"] is not None]
    final_diversity = [r["population_unique_fraction_final"] for r in measured
                       if r["population_unique_fraction_final"] is not None]
    return {**{f"{k}_total": v for k, v in totals.items()},
            "crossover_infeasible_rate": totals["infeasible_after_crossover"] / totals["crossover_offspring"]
            if totals["crossover_offspring"] else None,
            "post_mutation_infeasible_rate": totals["infeasible_after_mutation"] / totals["mutated_offspring"]
            if totals["mutated_offspring"] else None,
            "mutation_attempt_rate": totals["mutation_attempts"] / totals["mutated_offspring"]
            if totals["mutated_offspring"] else None,
            "repair_rate": totals["repair_required_requests"] / requests if requests else None,
            "population_unique_fraction_mean": float(np.mean(diversity)) if diversity else None,
            "population_unique_fraction_final_mean": float(np.mean(final_diversity)) if final_diversity else None}
