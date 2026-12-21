"""Run the FEMNIST or Shakespeare assignment benchmark and exact GA pricing audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .configuration import (
    accounting_parameters, ga_config_from_mapping, load_benchmark_config, load_workload_profile,
    planner_config_from_mapping, replay_parameters,
)
from .experiment import _new_output_dir, run_replay
from .ga import GAArchiveMixturePlanner, decode_chromosome, exhaustive_best_group, repair_chromosome, run_bounded_ga, score_group
from .rounds import ClientPublicObservation, PublicRoundObservations, evaluate_group_feasibility
from .policies import FedCSGreedyPlanner, RandomFeasiblePlanner
from .planner import ArchiveMixturePlanner
from .reproducibility import keyed_seed, sha256_file, write_json

CAPACITY_METHODS = ("capacity_utility", "capacity_fixed_probability", "capacity_invitation_history")
METHODS = ("random_fedavg", "fedcs_greedy", "archive_no_ga", "archive_ga", *CAPACITY_METHODS)


def _planner(base, method, seed, profile, class_count):
    if method == "random_fedavg":
        return RandomFeasiblePlanner(keyed_seed("assignment-random", seed))
    if method == "fedcs_greedy":
        return FedCSGreedyPlanner()
    roots = {
        "archive_root_seed": keyed_seed("assignment-archive", seed),
        "execution_root_seed": keyed_seed("assignment-execution", seed),
    }
    config = planner_config_from_mapping(base)
    if method in CAPACITY_METHODS:
        from .capacity_utility import CapacityUtilityScheduler

        policy = CapacityUtilityScheduler(
            config, **roots, **{key: profile[key] for key in (
                "capacity_share", "learning_weight", "duration_weight", "loss_decay_rounds", "exact_group_limit",
            )},
            candidate_ga_config=ga_config_from_mapping(base),
            fixed_acceptance=base["acceptance_estimator_p0"] if method == "capacity_fixed_probability" else None,
            history="invited" if method == "capacity_invitation_history" else "accepted",
            class_count=class_count,
        )
        policy.policy_name = method
        return policy
    if method == "archive_no_ga":
        return ArchiveMixturePlanner(config=config, **roots)
    return GAArchiveMixturePlanner(
        planner_config=config, ga_config=ga_config_from_mapping(base),
        ga_root_seed=keyed_seed("assignment-ga", seed), **roots,
    )


def learning_metrics(path: Path, target: float, sustain_rounds: int = 1):
    rows = []
    initial_path = path / "initial_validation.json"
    if initial_path.is_file():
        initial = json.loads(initial_path.read_text(encoding="utf-8"))
        rows.append({"round": 0, "scheduled_elapsed_seconds": 0.0, "active_seconds": 0.0,
                     "accuracy": initial["sample_weighted_accuracy"], "loss": initial["loss"], "accepted": 0})
    scheduler = active = 0.0
    ga_rounds = improved_rounds = 0
    objective_improvement = 0.0
    eligible = individually_feasible = invited = 0
    operational = {}
    forecast_squared_errors = []
    exact_rounds = 0
    for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        overhead = record["mixture_planner"]["planner_runtime_seconds"]
        eligible += record.get("eligible_client_count", 0)
        invited += record.get("admitted_client_count", 0)
        planner = record["mixture_planner"]
        exact_rounds += planner.get("candidate_search") == "exact"
        for client, request in planner.get("operational_request", {}).items():
            operational[client] = operational.get(client, 0.0) + request
        accounting = record.get("participation_accounting")
        if accounting is not None:
            individually_feasible += sum(value["individually_feasible"]
                                         for value in accounting["pre_decision"]["clients"].values())
            forecasts = planner.get("estimated_acceptance", planner.get("pre_decision_acceptance_estimates", {}))
            for client, result in accounting["post_outcome"]["clients"].items():
                observation = result["estimator_observation"]
                if observation is not None and client in forecasts:
                    forecast_squared_errors.append((forecasts[client] - observation) ** 2)
        enrichment = record["mixture_planner"].get("ga_enrichment")
        if enrichment is not None:
            gain = enrichment["retained_objective_improvement"]
            ga_rounds += 1
            improved_rounds += gain > 0.0
            objective_improvement += gain
        service = record["constraints"]["reserved_completion_seconds"]
        scheduler += overhead
        active += overhead + service
        rows.append({
            "round": record["round"],
            "scheduled_elapsed_seconds": record["simulated_round_start_seconds"] + service + scheduler,
            "active_seconds": active,
            "accuracy": record["global_validation"]["sample_weighted_accuracy"],
            "loss": record["global_validation"]["loss"],
            "accepted": record["accepted_client_count"],
        })
    first_hit = next((rows[i] for i in range(sustain_rounds - 1, len(rows))
                      if all(row["accuracy"] >= target for row in rows[i - sustain_rounds + 1:i + 1])), None)
    participation = {
        "eligible": eligible, "individually_feasible": individually_feasible, "invited": invited,
        "exact_candidate_rounds": exact_rounds,
        "attempt_brier_score": float(np.mean(forecast_squared_errors)) if forecast_squared_errors else None,
        "forecast_observations": len(forecast_squared_errors),
    }
    ledger_path = path / "accounting.json"
    if ledger_path.is_file():
        clients = json.loads(ledger_path.read_text(encoding="utf-8"))["clients"]
        participation.update(
            raw_requests=sum(value["accumulated_requests"] for value in clients.values()),
            worst_raw_shortfall=max(max(0, value["signed_balance"]) for value in clients.values()),
            writers_with_accepted_update=sum(value["accepted_contributions"] > 0 for value in clients.values()),
            operational_requests=sum(operational.values()) if operational else None,
            worst_operational_shortfall=max((max(0, request - clients[client]["accepted_contributions"])
                                            for client, request in operational.items()), default=None),
        )
    return {
        "trajectory": rows, "first_hit": first_hit, "scheduler_seconds": scheduler,
        "final_accuracy": rows[-1]["accuracy"], "final_loss": rows[-1]["loss"],
        "accepted": sum(row["accepted"] for row in rows),
        "ga_rounds": ga_rounds, "ga_improved_rounds": improved_rounds,
        "ga_retained_objective_improvement": objective_improvement,
        "participation": participation,
    }


def pricing_audit(base, seed):
    """Compare proposal mechanisms on the same bounded, heterogeneous pricing instance."""
    rng = np.random.default_rng(keyed_seed("assignment-pricing-fixture", seed))
    genes = tuple(f"c{i:02}" for i in range(12))
    observations = PublicRoundObservations(genes, {
        client: ClientPublicObservation("eligible", True, True, (), 100, float(compute), float(upload))
        for client, compute, upload in zip(genes, rng.uniform(0.04, 0.18, 12), rng.uniform(0.12, 0.68, 12))
    })
    prices = dict(zip(genes, rng.uniform(0.01, 0.09, 12).tolist()))
    limits = {key: base[key] for key in ("clients_per_round", "upload_window_seconds", "round_period_seconds")}
    exact = exhaustive_best_group(genes, prices, observations, safe_client_threshold=12, **limits)
    greedy = []
    for client in sorted(genes, key=lambda c: (-prices[c] / observations.clients[c].reserved_upload_seconds, c)):
        if evaluate_group_feasibility(tuple(sorted([*greedy, client])), observations, **limits).feasible:
            greedy.append(client)
    config = ga_config_from_mapping(base)
    budget = config.population_size + config.generations * (config.population_size - config.elites)
    variants = {
        "ga": config,
        "no_mutation": replace(config, mutation_rate_scale=0.0),
        "no_crossover": replace(config, crossover_probability=0.0),
        "no_elitism": replace(config, elites=0),
    }
    initial = [tuple(sorted(greedy)), *( (client,) for client in genes), ()]
    records = {}
    ga_seed = keyed_seed("assignment-pricing-ga", seed)
    for name, variant in variants.items():
        started = time.perf_counter()
        result = run_bounded_ga(
            genes, prices, observations, initial, config=variant, seed=ga_seed,
            fitness_request_budget=budget, **limits,
        )
        records[name] = {
            "best_score": result.best_score, "best_score_by_generation": result.best_score_by_generation,
            "fitness_requests": result.fitness_requests, "runtime_seconds": time.perf_counter() - started,
        }
    started = time.perf_counter()
    proposal_rng = np.random.default_rng(keyed_seed("phase5-ga-init", ga_seed))
    warm = sorted((score_group(group, prices) for group in initial), reverse=True)
    best = 0.0
    scores = []
    for request in range(records["ga"]["fitness_requests"]):
        if request < len(warm):
            score = warm[request]
        else:
            raw = tuple(int(bit) for bit in proposal_rng.integers(0, 2, size=len(genes)))
            repaired, _ = repair_chromosome(raw, genes, prices, observations, **limits)
            score = score_group(decode_chromosome(repaired, genes), prices)
        best = max(best, score)
        scores.append(best)
    records["random_search"] = {
        "best_score": best, "best_score_by_request": scores, "fitness_requests": len(scores),
        "runtime_seconds": time.perf_counter() - started,
    }
    records["density_greedy"] = {"best_score": score_group(greedy, prices)}
    for record in records.values():
        record["gap_percent"] = 100 * (exact.best_score - record["best_score"]) / exact.best_score
    return {
        "seed": seed, "exact_score": exact.best_score, "exact_group": exact.best_group,
        "feasible_groups": len(exact.feasible_groups), "prices": prices,
        "upload_seconds": {client: observations.clients[client].reserved_upload_seconds for client in genes},
        "methods": records,
    }


def _run_seed(root, base, rounds, seed, offset, profile, target, sustain, stress,
              workload, class_count):
    accounting = accounting_parameters(base)
    results = []
    for method in METHODS[offset:] + METHODS[:offset]:
        path = root / f"{seed}-{method}"
        outcome = {"seed": seed, "method": method, "path": path.name}
        try:
            config = replay_parameters(base, profile, seed=seed, method=method, rounds=rounds, root=root)
            run_replay(
                config, output_dir=path, accounting_config=accounting,
                planner=_planner(base, method, seed, profile, class_count),
                run_metadata={"method": method, "seed": seed, "condition": "stress" if stress else "published_replay"},
                completion_stress_seed=keyed_seed("assignment-completion", seed) if stress else None,
                workload=workload,
            )
            outcome.update(status="complete", **learning_metrics(path, target, sustain))
        except Exception as error:
            outcome.update(status="failed", error=f"{type(error).__name__}: {error}")
        results.append(outcome)
        write_json(root / f"seed-{seed}.tmp", results)
        (root / f"seed-{seed}.tmp").replace(root / f"seed-{seed}.json")
    return results


def run_benchmark(
    base_path: Path,
    output_root: Path,
    *,
    smoke: bool = False,
    jobs: int = 1,
    revised_path: Path | None = None,
    stress: bool = False,
    shakespeare: Path | None = None,
):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    workload = "shakespeare" if shakespeare is not None else "femnist"
    if revised_path is None:
        revised_path = Path("configs") / (
            "assignment_shakespeare_cpu.yaml" if shakespeare is not None
            else "assignment_cpu.yaml"
        )
    base = load_benchmark_config(base_path)
    profile = load_workload_profile(revised_path)
    # Pricing and planner contexts use the same round limits as training.
    base.update({key: profile[key] for key in ("learning_rate", "clients_per_round", "upload_window_seconds")})
    target, sustain = float(profile["target_accuracy"]), profile["target_sustain_rounds"]
    first_seed = 33001 if shakespeare is not None else 32001
    seeds = tuple(range(first_seed, first_seed + 30))
    rounds = profile["rounds"]
    if smoke:
        seeds = (32911, 32912) if shakespeare is not None else (31911, 31912)
        rounds = 2
    class_count, calibration, majority_baseline = 62, None, None
    if shakespeare is not None:
        from .experiment import configure_torch_threads
        from .shakespeare import calibrate_shakespeare, load_shakespeare, majority_character_baseline

        configure_torch_threads(base["torch_num_threads"], base["torch_num_interop_threads"])
        data = load_shakespeare(shakespeare.resolve())
        majority_baseline = majority_character_baseline(data)
        calibration = calibrate_shakespeare(
            data, batch_size=base["batch_size"], learning_rate=base["learning_rate"]
        )
        base.update(data_dir=str(shakespeare.resolve()), reference_batch_seconds=calibration["reference_batch_seconds"])
        class_count = data.class_count

    mode = "smoke" if smoke else "assignment"
    condition = "stress" if stress else "published_replay"
    root = _new_output_dir(output_root, f"{workload}-{mode}" + ("-stress" if stress else ""))
    manifest = {
        "mode": mode, "seeds": seeds, "rounds": rounds, "condition": condition,
        "target_accuracy": target, "target_sustain_rounds": sustain, "methods": METHODS, "runs": [],
        "revised_config": profile, "revised_config_sha256": sha256_file(revised_path),
        "base_config_sha256": sha256_file(base_path), "base_config": base, "jobs": jobs,
        "workload": workload, "class_count": class_count, "workload_calibration": calibration,
        "majority_character_baseline": majority_baseline,
    }
    manifest_path = root / "manifest.json"
    staging = root / "manifest.tmp"
    print(f"Benchmark artifacts: {root}", flush=True)
    write_json(manifest_path, manifest)

    def record_seed(seed, results):
        manifest["runs"].extend(results)
        write_json(staging, manifest)
        staging.replace(manifest_path)
        completed = sum(row["status"] == "complete" for row in results)
        print(f"Seed {seed}: {completed}/{len(METHODS)} runs complete", flush=True)

    args = (profile, target, sustain, stress, workload, class_count)
    if jobs == 1:
        for index, seed in enumerate(seeds):
            record_seed(seed, _run_seed(root, base, rounds, seed, index % len(METHODS), *args))
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [
                pool.submit(_run_seed, root, base, rounds, seed, index % len(METHODS), *args)
                for index, seed in enumerate(seeds)
            ]
            for seed, future in zip(seeds, futures, strict=True):
                record_seed(seed, future.result())
    write_json(root / "pricing.json", {"instances": [pricing_audit(base, seed) for seed in seeds]})
    return root


def main():
    from .assignment_report import build_report
    from .plotting import plot_benchmark

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("configs/benchmark_cpu.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--smoke", action="store_true", help="Run two seeds and two rounds to check execution")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent seeds; use one for comparable host timings")
    parser.add_argument("--analyze", type=Path, help="Regenerate the report for a completed benchmark")
    parser.add_argument("--revised", type=Path, help="Override the default workload YAML profile")
    parser.add_argument("--stress", action="store_true", help="Apply synthetic completion failures after replay eligibility")
    parser.add_argument("--shakespeare", type=Path, help="Use this prepared Shakespeare cohort instead of FEMNIST")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.analyze
    if root is None:
        root = run_benchmark(
            args.base, args.output_root, smoke=args.smoke, jobs=args.jobs,
            revised_path=args.revised, stress=args.stress, shakespeare=args.shakespeare,
        )
    build_report(root)
    plot_benchmark(root)
    print(f"Report: {root / 'report.md'}")


if __name__ == "__main__":
    main()
