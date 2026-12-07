"""Shared benchmark profiles and validated planner configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from .accounting import ParticipationLedger
from .ga import GAConfig
from .planner import PlannerConfig
from .reproducibility import keyed_seed

TRAINING_KEYS = frozenset({
    "data_dir", "environment_path", "local_epochs", "batch_size", "device",
    "torch_num_threads", "torch_num_interop_threads", "dataloader_num_workers",
    "reference_batch_seconds", "round_period_seconds",
})
ACCOUNTING_KEYS = frozenset({
    "participation_request_rate", "acceptance_estimator_p0", "acceptance_estimator_alpha",
})
PLANNER_KEYS = frozenset({
    "planner_lambda_service", "planner_epsilon", "planner_random_greedy_passes",
    "planner_max_archive_size", "planner_max_iterations", "planner_tolerance",
    "planner_initial_step", "planner_backtracking_shrink", "planner_armijo_coefficient",
    "planner_minimum_step",
})
GA_KEYS = frozenset({
    "ga_enabled", "ga_population_size", "ga_generations", "ga_tournament_size",
    "ga_crossover_probability", "ga_mutation_rate_scale", "ga_elites",
    "ga_enrichment_passes", "ga_new_groups_per_pass", "ga_max_fitness_requests_per_round",
    "ga_pricing_gain_tolerance", "ga_objective_retention_tolerance", "ga_exhaustive_max_clients",
})
PROFILE_KEYS = {
    "learning_rate", "clients_per_round", "upload_window_seconds", "rounds", "target_accuracy",
    "target_sustain_rounds", "capacity_share", "learning_weight", "duration_weight",
    "loss_decay_rounds", "exact_group_limit",
}


def _load_mapping(path: Path, keys: set[str] | frozenset[str]) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    missing, extra = keys - config.keys(), config.keys() - keys
    if missing or extra:
        raise ValueError(f"{path} has missing keys {sorted(missing)} and unexpected keys {sorted(extra)}")
    return config


def load_benchmark_config(path: Path) -> dict[str, Any]:
    config = _load_mapping(path, TRAINING_KEYS | ACCOUNTING_KEYS | PLANNER_KEYS | GA_KEYS)
    if config["device"] != "cpu" or config["ga_enabled"] is not True:
        raise ValueError("The benchmark requires CPU training and GA enabled")
    if type(config["dataloader_num_workers"]) is not int or config["dataloader_num_workers"] != 0:
        raise ValueError("The benchmark requires dataloader_num_workers=0")
    for key in ("local_epochs", "batch_size", "torch_num_threads", "torch_num_interop_threads"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("reference_batch_seconds", "round_period_seconds"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    planner_config_from_mapping(config)
    ga_config_from_mapping(config)
    ParticipationLedger(["validation"], **accounting_parameters(config))
    return config


def load_workload_profile(path: Path) -> dict[str, Any]:
    config = _load_mapping(path, PROFILE_KEYS)
    for key in ("clients_per_round", "rounds", "target_sustain_rounds", "loss_decay_rounds", "exact_group_limit"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < config["target_accuracy"] <= 1 or config["target_sustain_rounds"] > config["rounds"]:
        raise ValueError("The accuracy target and sustained-round count are inconsistent")
    if not 0 < config["capacity_share"] < 1:
        raise ValueError("capacity_share must lie strictly between zero and one")
    for key in ("learning_rate", "upload_window_seconds"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ("learning_weight", "duration_weight"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be nonnegative and finite")
    return config


def accounting_parameters(config: dict[str, Any]) -> dict[str, float]:
    return {
        "request_rate": float(config["participation_request_rate"]),
        "estimator_p0": float(config["acceptance_estimator_p0"]),
        "estimator_alpha": float(config["acceptance_estimator_alpha"]),
    }


def replay_parameters(base, profile, *, seed: int, method: str, rounds: int, root: Path) -> dict:
    return {
        **{key: base[key] for key in TRAINING_KEYS},
        **{key: profile[key] for key in ("learning_rate", "clients_per_round", "upload_window_seconds")},
        "run_name": f"benchmark-{method}-{seed}",
        "output_root": str(root),
        "writers": "all",
        "rounds": rounds,
        "run_seed": seed,
        # The original seed domain is part of the recorded replay protocol.
        "environment_mapping_seed": keyed_seed("phase9-published-environment", seed),
        "evaluate_test": False,
    }


def planner_config_from_mapping(config: dict[str, Any]) -> PlannerConfig:
    for name in (
        "planner_random_greedy_passes",
        "planner_max_archive_size",
        "planner_max_iterations",
    ):
        if not isinstance(config[name], int) or isinstance(config[name], bool):
            raise ValueError(f"{name} must be an integer")
    planner = PlannerConfig(
        lambda_service=float(config["planner_lambda_service"]),
        epsilon=float(config["planner_epsilon"]),
        random_greedy_passes=int(config["planner_random_greedy_passes"]),
        max_archive_size=int(config["planner_max_archive_size"]),
        max_iterations=int(config["planner_max_iterations"]),
        tolerance=float(config["planner_tolerance"]),
        initial_step=float(config["planner_initial_step"]),
        backtracking_shrink=float(config["planner_backtracking_shrink"]),
        armijo_coefficient=float(config["planner_armijo_coefficient"]),
        minimum_step=float(config["planner_minimum_step"]),
    )
    planner.validate()
    return planner


def ga_config_from_mapping(config: dict[str, Any]) -> GAConfig:
    if not isinstance(config["ga_enabled"], bool):
        raise ValueError("ga_enabled must be Boolean")
    integer_names = (
        "ga_population_size",
        "ga_generations",
        "ga_tournament_size",
        "ga_elites",
        "ga_enrichment_passes",
        "ga_new_groups_per_pass",
        "ga_max_fitness_requests_per_round",
        "ga_exhaustive_max_clients",
    )
    for name in integer_names:
        if not isinstance(config[name], int) or isinstance(config[name], bool):
            raise ValueError(f"{name} must be an integer")
    ga = GAConfig(
        enabled=config["ga_enabled"],
        population_size=config["ga_population_size"],
        generations=config["ga_generations"],
        tournament_size=config["ga_tournament_size"],
        crossover_probability=float(config["ga_crossover_probability"]),
        mutation_rate_scale=float(config["ga_mutation_rate_scale"]),
        elites=config["ga_elites"],
        enrichment_passes=config["ga_enrichment_passes"],
        new_groups_per_pass=config["ga_new_groups_per_pass"],
        max_fitness_requests_per_round=config["ga_max_fitness_requests_per_round"],
        pricing_gain_tolerance=float(config["ga_pricing_gain_tolerance"]),
        objective_retention_tolerance=float(config["ga_objective_retention_tolerance"]),
        exhaustive_max_clients=config["ga_exhaustive_max_clients"],
    )
    ga.validate()
    return ga
