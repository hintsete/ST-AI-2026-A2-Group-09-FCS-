"""Strict, revision-only configuration and artifact identity helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import yaml

import fcs

from .reproducibility import sha256_file


T = TypeVar("T")


@dataclass(frozen=True)
class PartitionConfig:
    schema_version: int
    prepared_dir: str
    output_dir: str
    alpha: float
    client_count: int
    min_examples: int
    max_attempts: int
    partition_seed: int

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported partition configuration schema_version")
        if self.alpha <= 0 or not np.isfinite(self.alpha):
            raise ValueError("alpha must be finite and positive")
        if self.client_count <= 0 or self.min_examples <= 0 or self.max_attempts <= 0:
            raise ValueError("client_count, min_examples, and max_attempts must be positive")


@dataclass(frozen=True)
class ProbeConfig:
    schema_version: int
    prepared_dir: str
    partition_dir: str
    output_root: str
    probe_seed: int
    model_seed: int
    max_probe_examples: int
    device: str
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported probe configuration schema_version")
        if self.device != "cpu":
            raise ValueError("Phase 2A verification is CPU-only")
        if self.max_probe_examples <= 0:
            raise ValueError("max_probe_examples must be positive")
        if self.intraop_threads <= 0 or self.interop_threads <= 0:
            raise ValueError("thread counts must be positive")
        if self.dataloader_workers != 0:
            raise ValueError("Phase 2A probes require zero DataLoader workers")


@dataclass(frozen=True)
class FutureFullExperimentConfig:
    """Validation boundary for Phase 2B+; intentionally not consumed in Phase 2A."""

    deadline_seconds: float | None
    final_seeds: list[int] | None
    target_accuracy: float | None

    def validate(self) -> None:
        if self.deadline_seconds is None or self.deadline_seconds <= 0:
            raise ValueError("future full runs require a positive deadline_seconds")
        if not self.final_seeds:
            raise ValueError("future full runs require a nonempty final_seeds list")
        if self.target_accuracy is None or not 0 <= self.target_accuracy <= 1:
            raise ValueError("future full runs require target_accuracy in [0,1]")


@dataclass(frozen=True)
class Phase2BConfig:
    schema_version: int
    prepared_dir: str
    partition_dir: str
    phase2a_probe_artifact: str
    environment_path: str
    output_root: str
    alpha: float
    environment_mapping_seed: int
    reference_archive_seed: int
    probe_seed: int
    model_seed: int
    reference_client_id: str
    max_probe_examples: int
    opportunity_period_seconds: float
    provisional_service_deadline_seconds: float
    upload_window_seconds: float
    provisional_scheduler_reserve_seconds: float
    client_count_limit: int
    report_header_bytes: int
    report_serialization_convention: str
    full_update_reference_batch_seconds: float
    batch_size: int
    local_epochs: int
    request_rate: float
    estimator_p0: float
    estimator_alpha: float
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported Phase 2B configuration schema_version")
        finite = (
            self.alpha, self.opportunity_period_seconds,
            self.provisional_service_deadline_seconds, self.upload_window_seconds,
            self.provisional_scheduler_reserve_seconds,
            self.full_update_reference_batch_seconds, self.request_rate,
            self.estimator_p0, self.estimator_alpha,
        )
        if not all(np.isfinite(value) for value in finite):
            raise ValueError("Phase 2B numeric configuration must be finite")
        if self.alpha <= 0 or not 0 < self.provisional_service_deadline_seconds <= self.opportunity_period_seconds:
            raise ValueError("require alpha > 0 and 0 < D <= H")
        if self.upload_window_seconds < 0 or self.provisional_scheduler_reserve_seconds < 0:
            raise ValueError("capacity reservations must be nonnegative")
        if self.client_count_limit <= 0 or min(self.max_probe_examples, self.batch_size, self.local_epochs) <= 0:
            raise ValueError("counts must be positive")
        if self.report_header_bytes < 0 or self.report_serialization_convention != "tensor_only_header_and_container_excluded":
            raise ValueError("Phase 2B requires an explicit supported report payload convention")
        if self.full_update_reference_batch_seconds <= 0:
            raise ValueError("full-update reference batch calibration must be positive")
        if not 0 <= self.request_rate <= 1 or not 0 <= self.estimator_p0 <= 1 or not 0 < self.estimator_alpha <= 1:
            raise ValueError("request and estimator parameters must be probabilities")
        if self.intraop_threads <= 0 or self.interop_threads <= 0 or self.dataloader_workers != 0:
            raise ValueError("Phase 2B requires positive thread counts and zero DataLoader workers")


@dataclass(frozen=True)
class Phase2CConfig:
    schema_version: int
    prepared_dir: str
    partition_dir: str
    environment_path: str
    output_root: str
    alpha: float
    rounds: int
    environment_mapping_seed: int
    reference_archive_seed: int
    probe_seed: int
    model_seed: int
    ga_seed: int
    dropout_assignment_seed: int
    dropout_outcome_seed: int
    controlled_dropout_delta: float
    reference_client_id: str
    max_probe_examples: int
    opportunity_period_seconds: float
    provisional_service_deadline_seconds: float
    upload_window_seconds: float
    provisional_scheduler_reserve_seconds: float
    client_count_limit: int
    report_header_bytes: int
    report_serialization_convention: str
    full_update_reference_batch_seconds: float
    learning_rate: float
    batch_size: int
    local_epochs: int
    request_rate: float
    coverage_weight: float
    estimator_p0: float
    estimator_alpha: float
    credit_mode: str
    repair_enabled: bool
    memory_enabled: bool
    ga_population_size: int
    ga_generations: int
    ga_tournament_size: int
    ga_crossover_probability: float
    ga_elites: int
    ga_max_fitness_requests: int
    archive_cap: int
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported Phase 2C configuration schema_version")
        finite = (
            self.alpha, self.controlled_dropout_delta, self.opportunity_period_seconds,
            self.provisional_service_deadline_seconds, self.upload_window_seconds,
            self.provisional_scheduler_reserve_seconds,
            self.full_update_reference_batch_seconds, self.learning_rate,
            self.request_rate, self.coverage_weight, self.estimator_p0,
            self.estimator_alpha, self.ga_crossover_probability,
        )
        if not all(np.isfinite(value) for value in finite):
            raise ValueError("Phase 2C numeric configuration must be finite")
        if self.alpha <= 0 or self.rounds <= 0:
            raise ValueError("alpha and rounds must be positive")
        if not 0 < self.provisional_service_deadline_seconds <= self.opportunity_period_seconds:
            raise ValueError("require 0 < D <= H")
        if self.upload_window_seconds < 0 or self.provisional_scheduler_reserve_seconds < 0:
            raise ValueError("capacity reservations must be nonnegative")
        if min(self.max_probe_examples, self.batch_size, self.local_epochs, self.client_count_limit) <= 0:
            raise ValueError("training and client counts must be positive")
        if not self.reference_client_id:
            raise ValueError("reference_client_id must be nonempty")
        if self.report_header_bytes < 0 or self.report_serialization_convention != "tensor_only_header_and_container_excluded":
            raise ValueError("Phase 2C requires the supported explicit report convention")
        if self.full_update_reference_batch_seconds <= 0 or self.learning_rate <= 0 or self.coverage_weight < 0:
            raise ValueError("calibration, learning rate, and coverage weight are invalid")
        if not 0 <= self.request_rate <= 1 or not 0 <= self.estimator_p0 <= 1 or not 0 < self.estimator_alpha <= 1:
            raise ValueError("request and estimator parameters must be probabilities")
        if not 0 <= self.controlled_dropout_delta <= 2 / 3:
            raise ValueError("controlled dropout delta is invalid")
        if self.credit_mode not in ("accepted", "selection"):
            raise ValueError("credit_mode must be accepted or selection")
        ga_counts = (self.ga_population_size, self.ga_generations, self.ga_tournament_size,
                     self.ga_elites, self.ga_max_fitness_requests, self.archive_cap)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in ga_counts):
            raise ValueError("GA settings must be nonnegative integers")
        if self.ga_population_size < 1 or self.ga_tournament_size < 1 or self.ga_max_fitness_requests < 1 or self.archive_cap < 1:
            raise ValueError("GA population, tournament, request budget, and archive cap must be positive")
        if not 0 <= self.ga_elites <= self.ga_population_size or not 0 <= self.ga_crossover_probability <= 1:
            raise ValueError("GA elite/crossover settings are invalid")
        if self.intraop_threads <= 0 or self.interop_threads <= 0 or self.dataloader_workers != 0:
            raise ValueError("Phase 2C requires positive thread counts and zero workers")


@dataclass(frozen=True)
class ReadinessDiagnosticConfig:
    schema_version: int
    prepared_dir: str
    partition_alpha01_dir: str
    partition_alpha05_dir: str
    environment_path: str
    phase2c_alpha01_artifact: str
    phase2c_alpha05_artifact: str
    replay_output_root: str
    learning_output_root: str
    environment_mapping_seeds: list[int]
    model_seed: int
    central_shuffle_seed: int
    local_shuffle_seed: int
    probe_seed: int
    opportunities: int
    opportunity_period_seconds: float
    service_deadline_seconds: float
    upload_window_seconds: float
    scheduler_reserve_seconds: float
    client_count_limit: int
    report_header_bytes: int
    reference_client_id: str
    max_probe_examples: int
    reference_batch_seconds: float
    learning_rate: float
    batch_size: int
    local_epochs: int
    centralized_epochs: int
    fedavg_rounds: int
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int
    maximum_execution_seconds: float
    maximum_peak_rss_mib: float
    projection_margin: float
    exact_group_inspection_limit: int

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported readiness diagnostic schema_version")
        if len(self.environment_mapping_seeds) != 3 or len(set(self.environment_mapping_seeds)) != 3:
            raise ValueError("readiness diagnostic requires three distinct mapping seeds")
        if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in self.environment_mapping_seeds):
            raise ValueError("mapping seeds must be integers")
        counts = (
            self.opportunities, self.client_count_limit, self.max_probe_examples,
            self.batch_size, self.local_epochs, self.centralized_epochs,
            self.fedavg_rounds, self.intraop_threads, self.interop_threads,
            self.exact_group_inspection_limit,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
            raise ValueError("readiness diagnostic counts must be positive integers")
        if self.dataloader_workers != 0 or self.report_header_bytes < 0:
            raise ValueError("readiness diagnostics require zero workers and nonnegative header bytes")
        finite = (
            self.opportunity_period_seconds, self.service_deadline_seconds,
            self.upload_window_seconds, self.scheduler_reserve_seconds,
            self.reference_batch_seconds, self.learning_rate,
            self.maximum_execution_seconds, self.maximum_peak_rss_mib,
            self.projection_margin,
        )
        if not all(np.isfinite(value) and value > 0 for value in finite):
            raise ValueError("readiness timing/training/resource values must be positive finite")
        if self.service_deadline_seconds > self.opportunity_period_seconds:
            raise ValueError("service deadline cannot exceed the opportunity period")
        if not self.reference_client_id:
            raise ValueError("reference calibration client must be nonempty")


@dataclass(frozen=True)
class Phase3AConfig:
    schema_version: int
    prepared_dir: str
    partition_dir: str
    environment_path: str
    output_root: str
    alpha: float
    rounds: int
    environment_mapping_seed: int
    model_seed: int
    dropout_assignment_seed: int
    dropout_outcome_seed: int
    controlled_dropout_delta: float
    random_seed: int
    fedcs_seed: int
    oort_seed: int
    powd_seed: int
    fedfair3_seed: int
    local_shuffle_seed: int
    report_seed: int
    opportunity_period_seconds: float
    provisional_service_deadline_seconds: float
    upload_window_seconds: float
    provisional_scheduler_reserve_seconds: float
    client_count_limit: int
    report_header_bytes: int
    full_update_reference_batch_seconds: float
    forward_report_reference_batch_seconds: float
    learning_rate: float
    batch_size: int
    local_epochs: int
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int
    maximum_execution_seconds: float

    def validate(self) -> None:
        if self.schema_version != 1 or self.alpha <= 0 or self.rounds <= 0:
            raise ValueError("invalid Phase 3A schema, alpha, or rounds")
        if not 0 < self.provisional_service_deadline_seconds <= self.opportunity_period_seconds:
            raise ValueError("require 0 < D <= H")
        positive = (
            self.upload_window_seconds, self.provisional_scheduler_reserve_seconds,
            self.full_update_reference_batch_seconds, self.forward_report_reference_batch_seconds,
            self.learning_rate, self.maximum_execution_seconds,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Phase 3A positive numeric settings are invalid")
        if not 0 <= self.controlled_dropout_delta <= 2 / 3:
            raise ValueError("controlled dropout delta is invalid")
        counts = (self.client_count_limit, self.batch_size, self.local_epochs,
                  self.intraop_threads, self.interop_threads)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
            raise ValueError("Phase 3A counts must be positive integers")
        if self.report_header_bytes < 0 or self.dataloader_workers != 0:
            raise ValueError("Phase 3A requires nonnegative header and zero workers")


@dataclass(frozen=True)
class Phase3BConfig:
    schema_version: int
    prepared_dir: str
    partition_dir: str
    environment_path: str
    output_root: str
    alpha: float
    rounds: int
    method_order: list[str]
    model_seed: int
    environment_mapping_seed: int
    dropout_assignment_seed: int
    dropout_outcome_seed: int
    local_shuffle_seed: int
    probe_seed: int
    method_policy_seeds: dict[str, int]
    reference_archive_seed: int
    controlled_dropout_delta: float
    reference_client_id: str
    max_probe_examples: int
    opportunity_period_seconds: float
    provisional_service_deadline_seconds: float
    upload_window_seconds: float
    provisional_scheduler_reserve_seconds: float
    client_count_limit: int
    report_header_bytes: int
    report_serialization_convention: str
    full_update_reference_batch_seconds: float
    forward_report_reference_batch_seconds: float
    learning_rate: float
    batch_size: int
    local_epochs: int
    request_rate: float
    coverage_weight: float
    estimator_p0: float
    estimator_alpha: float
    ga_population_size: int
    ga_generations: int
    ga_tournament_size: int
    ga_crossover_probability: float
    ga_elites: int
    ga_max_fitness_requests: int
    archive_cap: int
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int
    maximum_execution_seconds: float
    maximum_peak_rss_mib: float
    exact_group_inspection_limit: int

    def validate(self) -> None:
        expected = [
            "random", "fedcs", "oort", "powd", "fedfair3",
            "row_a", "row_b", "row_c", "row_d",
        ]
        if self.schema_version != 1 or self.method_order != expected:
            raise ValueError("Phase 3B requires the frozen nine-method order")
        if set(self.method_policy_seeds) != set(expected):
            raise ValueError("Phase 3B requires one policy/search root per method")
        roots = [
            self.model_seed, self.environment_mapping_seed,
            self.dropout_assignment_seed, self.dropout_outcome_seed,
            self.local_shuffle_seed, self.probe_seed,
            self.reference_archive_seed, *self.method_policy_seeds.values(),
        ]
        if any(isinstance(value, bool) or not isinstance(value, int) for value in roots):
            raise ValueError("Phase 3B seed roots must be integers")
        if len(set(roots)) != len(roots):
            raise ValueError("Phase 3B seed roots must be distinct")
        if self.alpha != 0.5 or self.rounds != 8 or self.controlled_dropout_delta != 0.3:
            raise ValueError("Phase 3B is frozen to alpha=.5, eight rounds, delta=.3")
        if not 0 < self.provisional_service_deadline_seconds <= self.opportunity_period_seconds:
            raise ValueError("require 0 < D <= H")
        positive = (
            self.upload_window_seconds, self.provisional_scheduler_reserve_seconds,
            self.full_update_reference_batch_seconds,
            self.forward_report_reference_batch_seconds, self.learning_rate,
            self.maximum_execution_seconds, self.maximum_peak_rss_mib,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Phase 3B positive numeric settings are invalid")
        if self.maximum_execution_seconds != 900:
            raise ValueError("Phase 3B execution budget must be exactly 15 minutes")
        counts = (
            self.max_probe_examples, self.client_count_limit, self.batch_size,
            self.local_epochs, self.ga_population_size, self.ga_tournament_size,
            self.ga_max_fitness_requests, self.archive_cap, self.intraop_threads,
            self.interop_threads, self.exact_group_inspection_limit,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
            raise ValueError("Phase 3B counts must be positive integers")
        if not 0 <= self.ga_elites <= self.ga_population_size or self.ga_generations < 0:
            raise ValueError("Phase 3B GA counts are invalid")
        probabilities = (
            self.request_rate, self.estimator_p0, self.estimator_alpha,
            self.ga_crossover_probability,
        )
        if not all(np.isfinite(value) and 0 <= value <= 1 for value in probabilities):
            raise ValueError("Phase 3B probability settings are invalid")
        if self.estimator_alpha == 0 or self.coverage_weight < 0:
            raise ValueError("Phase 3B estimator/coverage settings are invalid")
        if self.report_header_bytes < 0 or self.dataloader_workers != 0:
            raise ValueError("Phase 3B requires nonnegative headers and zero workers")
        if self.report_serialization_convention != "tensor_only_header_and_container_excluded":
            raise ValueError("unsupported Phase 3B report convention")


@dataclass(frozen=True)
class Phase3CTimingConfig:
    schema_version: int
    output_root: str
    phase3b_artifact: str
    synthetic_state_seed: int
    warmups_per_state: int
    measured_repetitions: int
    reserve_multiplier: float
    reserve_rounding_seconds: float
    dispatch_allowance_seconds: float
    generous_scheduler_reserve_seconds: float
    external_safety_seconds: float
    maximum_peak_rss_mib: float
    calibration_states: list[dict[str, Any]]
    heldout_states: list[dict[str, Any]]

    def validate(self) -> None:
        if self.schema_version != 1 or self.synthetic_state_seed != 47010:
            raise ValueError("invalid Phase 3C timing schema or seed")
        if self.warmups_per_state != 1 or self.measured_repetitions != 3:
            raise ValueError("Phase 3C requires one warm-up and three repetitions")
        positive = (
            self.reserve_multiplier, self.reserve_rounding_seconds,
            self.dispatch_allowance_seconds, self.generous_scheduler_reserve_seconds,
            self.external_safety_seconds, self.maximum_peak_rss_mib,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Phase 3C timing values must be positive finite")
        if self.reserve_multiplier != 1.25 or self.reserve_rounding_seconds != 0.005:
            raise ValueError("Phase 3C reserve rule is frozen to 1.25 and 5 ms")
        required = {"id", "candidate_count", "vector_dimension", "metadata_seconds",
                    "resource_mode", "preload_memory_groups"}
        all_states = self.calibration_states + self.heldout_states
        if not self.calibration_states or not self.heldout_states:
            raise ValueError("Phase 3C needs calibration and held-out states")
        if any(set(state) != required for state in all_states):
            raise ValueError("Phase 3C timing state fields differ from the contract")
        ids = [state["id"] for state in all_states]
        if len(ids) != len(set(ids)):
            raise ValueError("Phase 3C timing state IDs must be unique")
        if any(not isinstance(state["candidate_count"], int) or state["candidate_count"] <= 0
               or not isinstance(state["vector_dimension"], int) or state["vector_dimension"] <= 0
               or not isinstance(state["preload_memory_groups"], int)
               or state["preload_memory_groups"] < 0
               or state["resource_mode"] not in ("light", "competing", "repair_heavy")
               or not np.isfinite(state["metadata_seconds"]) or state["metadata_seconds"] < 0
               for state in all_states):
            raise ValueError("invalid Phase 3C timing state")


@dataclass(frozen=True)
class Phase3CLearningConfig:
    schema_version: int
    prepared_dir: str
    partition_dir: str
    environment_path: str
    output_root: str
    timing_artifact: str
    alpha: float
    rounds: int
    method_order: list[str]
    model_seed: int
    environment_mapping_seed: int
    dropout_assignment_seed: int
    dropout_outcome_seed: int
    local_shuffle_seed: int
    probe_seed: int
    method_policy_seeds: dict[str, int]
    reference_archive_seed: int
    controlled_dropout_delta: float
    reference_client_id: str
    max_probe_examples: int
    opportunity_period_seconds: float
    provisional_service_deadline_seconds: float
    upload_window_seconds: float
    provisional_scheduler_reserve_seconds: float | None
    dispatch_allowance_seconds: float
    client_count_limit: int
    report_header_bytes: int
    report_serialization_convention: str
    full_update_reference_batch_seconds: float
    forward_report_reference_batch_seconds: float
    learning_rate: float
    batch_size: int
    local_epochs: int
    request_rate: float
    coverage_weight: float
    estimator_p0: float
    estimator_alpha: float
    ga_population_size: int
    ga_generations: int
    ga_tournament_size: int
    ga_crossover_probability: float
    ga_elites: int
    ga_max_fitness_requests: int
    archive_cap: int
    intraop_threads: int
    interop_threads: int
    dataloader_workers: int
    maximum_execution_seconds: float
    maximum_peak_rss_mib: float
    exact_group_inspection_limit: int

    def validate(self) -> None:
        if self.schema_version != 1 or self.method_order != ["random", "row_d"]:
            raise ValueError("Phase 3C requires Random then full Row D")
        if set(self.method_policy_seeds) != {"random", "row_d"}:
            raise ValueError("Phase 3C requires isolated Random and Row D roots")
        roots = [
            self.model_seed, self.environment_mapping_seed, self.dropout_assignment_seed,
            self.dropout_outcome_seed, self.local_shuffle_seed, self.probe_seed,
            self.reference_archive_seed, *self.method_policy_seeds.values(),
        ]
        if set(roots) != set(range(47001, 47010)) or len(roots) != 9:
            raise ValueError("Phase 3C learning roots must be exactly 47001--47009")
        if self.alpha != 0.5 or self.rounds != 24 or self.controlled_dropout_delta != 0.3:
            raise ValueError("Phase 3C learning scope is frozen")
        if (self.client_count_limit != 3 or self.upload_window_seconds != 1.5
                or self.provisional_service_deadline_seconds != 5.0):
            raise ValueError("Phase 3C physical settings are frozen")
        positive = (
            self.opportunity_period_seconds, self.dispatch_allowance_seconds,
            self.full_update_reference_batch_seconds,
            self.forward_report_reference_batch_seconds, self.learning_rate,
            self.maximum_execution_seconds, self.maximum_peak_rss_mib,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Phase 3C learning positive values are invalid")
        if self.maximum_execution_seconds != 600 or self.dataloader_workers != 0:
            raise ValueError("Phase 3C requires the frozen 10-minute learning sub-budget and zero workers")
        if (self.provisional_scheduler_reserve_seconds is not None
                and (not np.isfinite(self.provisional_scheduler_reserve_seconds)
                     or self.provisional_scheduler_reserve_seconds <= 0)):
            raise ValueError("resolved Phase 3C scheduler reserve is invalid")
        counts = (
            self.max_probe_examples, self.batch_size, self.local_epochs,
            self.ga_population_size, self.ga_tournament_size,
            self.ga_max_fitness_requests, self.archive_cap, self.intraop_threads,
            self.interop_threads, self.exact_group_inspection_limit,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
            raise ValueError("Phase 3C learning counts are invalid")
        if self.ga_generations < 0 or not 0 <= self.ga_elites <= self.ga_population_size:
            raise ValueError("Phase 3C GA counts are invalid")
        if not all(0 <= value <= 1 for value in (
            self.request_rate, self.estimator_p0, self.estimator_alpha,
            self.ga_crossover_probability)) or self.estimator_alpha == 0:
            raise ValueError("Phase 3C probabilities are invalid")
        if self.coverage_weight < 0 or self.report_header_bytes < 0:
            raise ValueError("Phase 3C weights/header are invalid")
        if self.report_serialization_convention != "tensor_only_header_and_container_excluded":
            raise ValueError("unsupported Phase 3C report convention")


def _load_strict(path: Path, cls: type[T]) -> T:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    expected = {field.name for field in fields(cls)}
    unknown = set(raw) - expected
    missing = expected - set(raw)
    if unknown or missing:
        raise ValueError(f"configuration fields differ; unknown={sorted(unknown)}, missing={sorted(missing)}")
    value = cls(**raw)
    value.validate()  # type: ignore[attr-defined]
    return value


def load_partition_config(path: Path) -> PartitionConfig:
    return _load_strict(path.resolve(), PartitionConfig)


def load_probe_config(path: Path) -> ProbeConfig:
    return _load_strict(path.resolve(), ProbeConfig)


def load_phase2b_config(path: Path) -> Phase2BConfig:
    return _load_strict(path.resolve(), Phase2BConfig)


def load_phase2c_config(path: Path) -> Phase2CConfig:
    return _load_strict(path.resolve(), Phase2CConfig)


def load_readiness_config(path: Path) -> ReadinessDiagnosticConfig:
    return _load_strict(path.resolve(), ReadinessDiagnosticConfig)


def load_phase3a_config(path: Path) -> Phase3AConfig:
    return _load_strict(path.resolve(), Phase3AConfig)


def load_phase3b_config(path: Path) -> Phase3BConfig:
    return _load_strict(path.resolve(), Phase3BConfig)


def load_phase3c_timing_config(path: Path) -> Phase3CTimingConfig:
    return _load_strict(path.resolve(), Phase3CTimingConfig)


def load_phase3c_learning_config(path: Path) -> Phase3CLearningConfig:
    return _load_strict(path.resolve(), Phase3CLearningConfig)


def config_sha256(config: object) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def source_identity(repo: Path) -> dict[str, Any]:
    repo = repo.resolve()

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        )
        return result.stdout.strip()

    status = git("status", "--porcelain=v1")
    return {
        "checkout_path": str(repo),
        "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "working_tree_status": status.splitlines(),
        "imported_fcs_path": str(Path(fcs.__file__).resolve()),
    }


def software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pyyaml": yaml.__version__,
    }


def prepared_identity(prepared_dir: Path) -> dict[str, str]:
    return {
        "source_manifest_sha256": sha256_file(prepared_dir / "manifest.json"),
        "prepared_data_sha256": sha256_file(prepared_dir / "femnist_prepared.npz"),
    }
