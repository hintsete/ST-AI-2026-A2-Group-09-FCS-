"""Benchmark paired server scheduling on controlled client pools without training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from .baselines import BaselineClient, PolicyFeedback, adapt_native_proposal, create_baseline_policy
from .deadlines import DeadlineConfig, ResourceReservation, evaluate_update_outcomes
from .direct_ga import RevisionFitnessState, RevisionGAConfig
from .direct_scheduler import RevisionScheduler, RevisionSchedulerConfig
from .evaluation_methods import BASELINES, LABELS
from .gradient_coverage import GradientProbeReport, build_similarity
from .reproducibility import keyed_seed, sha256_file, write_json
from .rounds import ClientPublicObservation, PublicRoundObservations
from .target_accounting import RevisionAccountingLedger

PROPOSED = ("greedy_accepted", "row_c", "row_d")
METHODS = (*PROPOSED, *BASELINES)
PLOT_LABELS = {
    "greedy_accepted": "Greedy", "row_c": "GA without memory", "row_d": "Full GA",
    "random": "Random", "fedcs": "FedCS", "oort": "Oort", "powd": "Pow-d", "fedfair3": "FedFair3-S",
}


@dataclass(frozen=True)
class Fixture:
    seed: int
    population: tuple[str, ...]
    eligible: tuple[str, ...]
    clients: dict[str, BaselineClient]
    resources: dict[str, ResourceReservation]
    observations: PublicRoundObservations
    requests: np.ndarray
    reports: tuple[GradientProbeReport, ...]
    losses: dict[str, float]
    queues: dict[str, float]
    drops: dict[str, bool]


def load_config(path, smoke):
    config = yaml.safe_load(path.read_text())
    if config.pop("schema_version") != 1:
        raise ValueError("unsupported scheduler benchmark configuration")
    smoke_settings = config.pop("smoke")
    if smoke:
        config.update(smoke_settings)
    populations, fractions = config["population_sizes"], config["eligible_fractions"]
    if not populations or populations != sorted(set(populations)) or min(populations) < 1:
        raise ValueError("configured populations must be positive, distinct and ordered")
    if not fractions or fractions != sorted(set(fractions)) or any(not 0 < value <= 1 for value in fractions):
        raise ValueError("eligible fractions must be distinct and ordered within (0, 1]")
    if (config["trials_per_cell"] < 1 or config["warmups_per_cell"] < 0
            or config["gradient_dimension"] < 1 or config["archive_seed_groups"] < 1):
        raise ValueError("invalid trial, gradient or archive sizes")
    deadline = _deadline(config)
    deadline.validate()
    if not 0 <= config["metadata_seconds"] < deadline.metadata_cutoff_seconds or deadline.upload_window_seconds <= 0:
        raise ValueError("the fixture requires positive service and upload capacity after metadata")
    return config


def _deadline(config):
    return DeadlineConfig(
        3600.0, config["service_deadline_seconds"], config["upload_window_seconds"],
        config["scheduler_reserve_seconds"], config["clients_per_opportunity"],
    )


def _make_fixture(config, population_size, eligible_count, trial, smoke):
    seed = keyed_seed("scheduler-scaling", config["root_seed"], smoke, population_size, eligible_count, trial)
    rng = np.random.default_rng(seed)
    population = tuple(f"client-{index:04d}" for index in range(population_size))
    eligible = tuple(sorted(rng.choice(population, size=eligible_count, replace=False).tolist()))
    eligible_ids = set(eligible)
    deadline = _deadline(config)
    service_budget = deadline.metadata_cutoff_seconds - config["metadata_seconds"]
    upload = rng.uniform(0.05, 0.23, population_size) * min(deadline.upload_window_seconds, service_budget)
    compute = rng.uniform(0.025, 0.105, population_size) * service_budget
    samples = rng.integers(30, 300, population_size)
    clients, resources, observations, losses, queues, drops = {}, {}, {}, {}, {}, {}
    for index, key in enumerate(population):
        available = key in eligible_ids
        duration, transfer = float(compute[index]), float(upload[index])
        clients[key] = BaselineClient(key, int(samples[index]), duration, transfer)
        resources[key] = ResourceReservation(key, available, duration, transfer)
        observations[key] = ClientPublicObservation(
            "eligible" if available else "not_eligible", available, available,
            () if available else ("not_eligible",), int(samples[index]), duration, transfer,
        )
        losses[key] = float(rng.uniform(0.2, 2.5))
        queues[key] = float(rng.uniform(0, 1))
        drops[key] = bool(rng.random() < 0.2)
    dim = config["gradient_dimension"]
    vectors = rng.standard_normal((eligible_count, dim), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    reports = tuple(GradientProbeReport(
        client_id=key, source_example_ids=(), representation_type="synthetic_normalized_gradient",
        dimension=dim, dtype="float32", parameter_order=(), raw=vector, normalized=vector,
        zero_vector=False, mean_probe_loss=losses[key], tensor_payload_bytes=vector.nbytes,
        host_probe_seconds=0.0, model_state_sha256="synthetic", partition_sha256="synthetic",
        probe_seed=seed, configuration_sha256="see-benchmark-manifest",
    ) for key, vector in zip(eligible, vectors, strict=True))
    return Fixture(seed, population, eligible, clients, resources, PublicRoundObservations(population, observations),
                   np.array([0.1 if key in eligible_ids else 0.0 for key in population]), reports, losses, queues, drops)


def _make_scheduler(method, fixture, config, deadline):
    repair, memory = method != "greedy_accepted", method == "row_d"
    scheduler = RevisionScheduler(
        config=RevisionSchedulerConfig("accepted", repair, memory, greedy_only=not repair),
        ga_config=RevisionGAConfig(repair_enabled=repair), deadline=deadline,
        reference_seed=keyed_seed(fixture.seed, "reference"), ga_seed=keyed_seed(fixture.seed, "ga"),
    )
    ledger = RevisionAccountingLedger(fixture.population, request_rate=0.1, credit_mode="accepted")
    ledger.virtual_queues = dict(fixture.queues)
    if memory:
        # Construct prior feasible groups outside the timed opportunity.
        similarity = build_similarity(fixture.reports)
        candidate_queues = {key: fixture.queues[key] for key in fixture.eligible}
        initial = RevisionFitnessState(similarity, candidate_queues, dict.fromkeys(fixture.eligible, 0.5),
                                       fixture.resources, deadline, config["metadata_seconds"], 1.0)
        k = min(2, deadline.client_count_limit, len(fixture.eligible))
        groups = [tuple(fixture.eligible[(index + shift) % len(fixture.eligible)] for shift in range(k))
                  for index in range(min(config["archive_seed_groups"], len(fixture.eligible)))]
        scheduler.archive.update(initial, groups, round_id=0)
    return scheduler, ledger


def _outcomes(group, fixture, deadline, metadata, dispatch_time):
    return evaluate_update_outcomes(
        group=group, reservations=fixture.resources, metadata_seconds=metadata,
        scheduler_seconds=dispatch_time, deadline_seconds=deadline.service_deadline_seconds,
        dropped=fixture.drops, interval_available=lambda client, start, end: fixture.resources[client].candidate,
    )


def _time_proposed(method, fixture, config, deadline):
    scheduler, ledger = _make_scheduler(method, fixture, config, deadline)
    initial_archive_size = len(scheduler.archive.entries)
    metadata = config["metadata_seconds"]
    start = time.perf_counter()
    similarity = build_similarity(fixture.reports)
    similarity_done = time.perf_counter()
    plan = scheduler.plan_round(
        round_id=1, population=fixture.population, similarity=similarity, resources=fixture.resources,
        metadata_seconds=metadata, raw_requests=fixture.requests, observations=fixture.observations,
        ledger=ledger, exclusion_reasons={key: "not_eligible" for key, value in fixture.resources.items() if not value.candidate},
        dispatch_status_at=lambda key, when: fixture.observations.clients[key].current_status,
    )
    planning_done = time.perf_counter()
    selected = plan.dispatch.selected_group
    outcomes = _outcomes(selected, fixture, deadline, metadata,
                         max(plan.reference_witness.verification_scheduler_seconds, plan.scheduler_seconds))
    accepted = tuple(result.client_id for result in outcomes if result.accepted)
    statuses = {key: item.current_status if not item.eligible else "planner_not_selected"
                for key, item in fixture.observations.clients.items()}
    statuses.update({item.client_id: ("deadline_missed" if item.late_return else item.status)
                     for item in outcomes})
    ledger.commit_round(
        plan.prepared_accounting, invited_client_ids=selected, accepted_client_ids=accepted,
        terminal_statuses=statuses, invitation_feasible=dict.fromkeys(selected, True),
        witness_valid_at_dispatch=plan.target_witness_valid_at_dispatch,
    )
    accounting_done = time.perf_counter()
    scheduler.observe_plan(plan)
    stop = time.perf_counter()
    return {
        "scheduler_seconds": stop - start, "selected_count": len(selected),
        "archive_size_before": initial_archive_size, "archive_size_after": len(scheduler.archive.entries),
        "watchdog_stop": plan.ga.audit["stop_reason"] == "watchdog",
        "ga_fitness_requests": plan.ga.audit["fitness_requests"],
        "repair_removals": plan.ga.audit.get("repair_removals", 0),
        "phases_seconds": {
            **plan.component_seconds, "similarity_construction": similarity_done - start,
            "post_dispatch_accounting": accounting_done - planning_done,
            "archive_maintenance": stop - accounting_done,
        },
    }


def _feedback(fixture, clients, accepted):
    return [
        PolicyFeedback(key, True, key in accepted, "success" if key in accepted else "did_not_return",
                       fixture.clients[key].duration, fixture.losses[key] ** 2 if key in accepted else None,
                       int(key in accepted))
        for key in clients
    ]


def _time_baseline(method, fixture, config, deadline):
    policy = create_baseline_policy(method, tuple(fixture.clients.values()), keyed_seed(fixture.seed, method))
    prior = fixture.eligible[:deadline.client_count_limit]
    policy.receive_feedback(0, _feedback(fixture, prior, set(prior)))
    metadata = config["metadata_seconds"]
    start = time.perf_counter()
    request = policy.declare_reports(1, fixture.eligible, deadline.client_count_limit)
    inputs = request.client_ids if request.kind in ("current_full_loss", "fedcs_resource") else fixture.eligible
    candidates = {key: fixture.clients[key] for key in inputs}
    reports = {key: fixture.losses[key] for key in request.client_ids} if request.kind == "current_full_loss" else {}
    inputs_done = time.perf_counter()
    decision = policy.prepare_selection(1, candidates, reports, deadline, metadata)
    search_done = time.perf_counter()
    verification = max(deadline.scheduler_reserve_seconds, search_done - start + 0.005)
    dispatch = adapt_native_proposal(policy.policy_name, decision.native_proposal, candidates, deadline,
                                     metadata, decision.evidence, scheduler_seconds=verification)
    dispatch_done = time.perf_counter()
    outcomes = _outcomes(dispatch.final_group, fixture, deadline, metadata, max(verification, dispatch_done - start))
    policy.receive_feedback(1, _feedback(fixture, dispatch.final_group, {item.client_id for item in outcomes if item.accepted}))
    stop = time.perf_counter()
    return {
        "scheduler_seconds": stop - start, "selected_count": len(dispatch.final_group),
        "policy_candidate_count": len(candidates),
        "phases_seconds": {"policy_inputs": inputs_done - start, "policy_selection": search_done - inputs_done,
                           "dispatch_recheck": dispatch_done - search_done, "policy_feedback": stop - dispatch_done},
    }


def summarize(samples):
    groups = defaultdict(list)
    for row in samples:
        groups[row["population_size"], row["eligible_count"], row["method"]].append(row)
    result = []
    for (population, eligible, method), values in sorted(groups.items()):
        times = [row["scheduler_seconds"] for row in values]
        phases = defaultdict(list)
        for row in values:
            for name, seconds in row["phases_seconds"].items():
                phases[name].append(seconds)
        result.append({
            "population_size": population, "eligible_count": eligible, "method": method, "samples": len(times),
            "median_seconds": float(np.median(times)), "p95_seconds": float(np.percentile(times, 95)),
            "p95_method": "linear", "watchdog_stops": sum(row.get("watchdog_stop", False) for row in values),
            "phase_medians_seconds": {key: float(np.median(items)) for key, items in phases.items()},
        })
    return result


def plot_scaling(rows, populations, root):
    for suffix, metric, ylabel in (("median", "median_seconds", "Median scheduler time (ms)"),
                                   ("p95", "p95_seconds", "p95 scheduler time (ms)")):
        panel_rows = math.ceil(len(populations) / 2)
        figure, axes = plt.subplots(panel_rows, 2, figsize=(10.5, 1.5 + 3.1 * panel_rows),
                                    squeeze=False, sharey=True)
        for axis, population in zip(axes.flat, populations):
            points = [row for row in rows if row["population_size"] == population]
            for index, method in enumerate(METHODS):
                series = sorted((row for row in points if row["method"] == method), key=lambda row: row["eligible_count"])
                if series:
                    axis.plot([row["eligible_count"] for row in series], [1e3 * row[metric] for row in series],
                              label=PLOT_LABELS[method], color=plt.get_cmap("tab10")(index),
                              linewidth=2.2 if method in PROPOSED else 1.35,
                              linestyle="-" if method in PROPOSED else "--", marker="o", markersize=4)
            axis.set_yscale("log")
            axis.set_xticks(sorted({row["eligible_count"] for row in points}))
            axis.set_title(f"{population} configured clients")
            axis.set_xlabel("Eligible candidate count")
            axis.grid(axis="y", which="major", alpha=0.25)
        for axis in list(axes.flat)[len(populations):]:
            axis.set_visible(False)
        for axis in axes[:, 0]:
            axis.set_ylabel(ylabel)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.015))
        figure.tight_layout(rect=(0.025, 0.14, 0.995, 0.995))
        figure.savefig(root / f"scheduler_{suffix}.svg")
        figure.savefig(root / f"scheduler_{suffix}.png", dpi=180)
        plt.close(figure)


def historical_overhead():
    """Recalculate archived Table IX–XII condition-mean ratios."""
    by_dataset = {}
    for dataset in ("femnist", "shakespeare"):
        source = Path("docs/paper_evidence/tables") / f"all_methods_{dataset}.csv"
        with source.open(newline="") as stream:
            rows = {(row["alpha"], row["dropout"], row["method"]): float(row["scheduler_mean"])
                    for row in csv.DictReader(stream)}
        conditions = []
        for alpha, dropout, method in sorted(rows):
            if method != "row_d":
                continue
            total, reference = rows[alpha, dropout, method], rows[alpha, dropout, "fedfair3"]
            conditions.append({"alpha": alpha, "dropout": dropout, "row_d_seconds": total,
                               "fedfair3_selection_only_seconds": reference, "ratio": total / reference})
        totals = [row["row_d_seconds"] for row in conditions]
        adapters = [value for (_, _, method), value in rows.items() if method in BASELINES]
        ratios = [row["ratio"] for row in conditions]
        by_dataset[dataset] = {
            "source": str(source), "opportunities_per_run": 48, "row_d_seconds_range": [min(totals), max(totals)],
            "external_adapters_seconds_range": [min(adapters), max(adapters)],
            "matched_fedfair3_selection_only_ratio_range": [min(ratios), max(ratios)], "conditions": conditions,
        }
    return by_dataset


def run(config_path, root, *, smoke):
    config = load_config(config_path, smoke)
    root.mkdir(parents=True, exist_ok=False)
    deadline = _deadline(config)
    source_files = ("scheduler_scaling.py", "direct_scheduler.py", "direct_ga.py", "gradient_coverage.py",
                    "capacity_reference.py", "planner.py", "target_accounting.py", "accounting.py", "deadlines.py",
                    "baselines.py", "extended_baselines.py", "aco_ga.py", "reproducibility.py")
    write_json(root / "manifest.json", {
        "smoke": smoke, "configuration": config, "configuration_sha256": sha256_file(config_path),
        "methods": METHODS, "fixture": "seeded synthetic candidate reports, resource reservations and outcomes",
        "timing_boundary": "server input processing through dispatch and immediate post-outcome bookkeeping",
        "excluded": ["fixture creation", "client report computation and transfer", "local training",
                     "exact diagnostic group enumeration", "disk output", "plotting", "untimed warmups"],
        "host": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
                 "numpy": np.__version__, "logical_cpus": os.cpu_count(), "threads": {
                     key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
                 }},
        "source_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in source_files},
    })
    cells = sorted({(size, math.ceil(size * fraction))
                    for size, fraction in product(config["population_sizes"], config["eligible_fractions"])})
    measurements = []
    with (root / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for size, count in cells:
            for trial in range(-config["warmups_per_cell"], config["trials_per_cell"]):
                fixture = _make_fixture(config, size, count, trial, smoke)
                order = list(METHODS)
                random.Random(keyed_seed(fixture.seed, "method-order")).shuffle(order)
                for method in order:
                    measure = _time_proposed if method in PROPOSED else _time_baseline
                    result = measure(method, fixture, config, deadline)
                    if trial >= 0:
                        record = {"population_size": size, "eligible_count": count, "fixture_seed": fixture.seed,
                                  "trial": trial, "method": method, **result}
                        measurements.append(record)
                        stream.write(json.dumps(record) + "\n")
                        stream.flush()
    rows = summarize(measurements)
    aggregation = root / "aggregation.json"
    write_json(aggregation, {"smoke": smoke, "complete": len(measurements),
                             "expected": len(cells) * config["trials_per_cell"] * len(METHODS),
                             "scaling": rows, "historical_overhead": historical_overhead()})
    plot_scaling(rows, config["population_sizes"], root)
    return aggregation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/scheduler_scaling.yaml"))
    parser.add_argument("--output-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = run(args.config, args.output_root.resolve(), smoke=args.smoke)
    print(json.dumps({"aggregation": str(output), "median_plot": str(output.parent / "scheduler_median.svg"),
                      "p95_plot": str(output.parent / "scheduler_p95.svg")}, indent=2))


if __name__ == "__main__":
    main()
