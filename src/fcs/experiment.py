"""Execute one federated run against the shared replay environment."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .accounting import ParticipationLedger
from .data import load_prepared_femnist
from .environment import PublishedReplayEnvironment
from .federation import clone_state, evaluate_clients
from .model import create_model
from .policies import CompletionStress
from .reproducibility import keyed_seed, seed_global, write_json
from .rounds import (
    EnvironmentFedAvgCoordinator, RandomOrderFeasibleAdmission, model_payload_bytes,
    validate_round_capacity,
)

_THREAD_SETTINGS: tuple[int, int] | None = None


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    return torch.device(requested)


def configure_torch_threads(num_threads: int, num_interop_threads: int) -> None:
    """Apply process-wide PyTorch CPU settings exactly once."""
    global _THREAD_SETTINGS
    requested = (num_threads, num_interop_threads)
    if num_threads <= 0 or num_interop_threads <= 0:
        raise ValueError("PyTorch thread counts must be positive")
    if _THREAD_SETTINGS is not None:
        if _THREAD_SETTINGS != requested:
            raise RuntimeError(f"PyTorch threads already configured as {_THREAD_SETTINGS}")
        return
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_interop_threads)
    _THREAD_SETTINGS = requested


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_used = raw if sys.platform == "darwin" else raw * 1024
    return bytes_used / (1024 * 1024)


def _parameter_change(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict[str, Any]:
    changed_tensors = 0
    changed_elements = 0
    squared_l2 = 0.0
    for name, before_value in before.items():
        after_value = after[name]
        if not torch.is_floating_point(before_value):
            continue
        difference = after_value.to(torch.float64) - before_value.to(torch.float64)
        changed = difference != 0
        count = int(changed.sum())
        changed_elements += count
        changed_tensors += int(count > 0)
        squared_l2 += float(torch.sum(difference * difference))
    return {
        "changed_parameter_tensors": changed_tensors,
        "changed_parameter_elements": changed_elements,
        "parameter_delta_l2": squared_l2**0.5,
    }


def _new_output_dir(root: Path, run_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"{run_name}-{timestamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def _environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "software_versions": {
            "fcs": version("fcs"),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "datasets": version("datasets"),
            "huggingface-hub": version("huggingface-hub"),
            "Pillow": version("Pillow"),
            "PyYAML": version("PyYAML"),
        },
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "selected_device": str(device),
        "selected_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "process_id": os.getpid(),
    }


def run_replay(
    config: dict[str, Any],
    *,
    planner,
    accounting_config: dict[str, float],
    run_metadata: dict[str, Any],
    output_dir: Path,
    completion_stress_seed: int | None = None,
    workload: str = "femnist",
) -> Path:
    config = dict(config)
    configure_torch_threads(
        int(config["torch_num_threads"]), int(config["torch_num_interop_threads"])
    )
    period = float(config["round_period_seconds"])
    round_limits = {
        "clients_per_round": int(config["clients_per_round"]),
        "upload_window_seconds": float(config["upload_window_seconds"]),
        "round_period_seconds": period,
    }
    model_factory = create_model
    if workload == "shakespeare":
        from .shakespeare import ShakespeareCNN, load_shakespeare

        data = load_shakespeare(Path(config["data_dir"]))
        model_factory = partial(ShakespeareCNN, data.class_count)
    elif workload == "femnist":
        data = load_prepared_femnist(Path(config["data_dir"]))
    else:
        raise ValueError(f"Unknown workload {workload}")
    if config["writers"] == "first_10":
        writer_ids = data.writer_ids[:10]
    elif config["writers"] == "all":
        writer_ids = data.writer_ids
    else:
        raise ValueError("writers must be first_10 or all")
    if round_limits["clients_per_round"] > len(writer_ids):
        raise ValueError("clients_per_round exceeds configured writers")

    device = resolve_device(str(config["device"]))
    evaluate = partial(
        evaluate_clients,
        device=device,
        batch_size=int(config["batch_size"]),
        dataloader_num_workers=int(config["dataloader_num_workers"]),
        model_factory=model_factory,
    )
    seed_global(int(config["run_seed"]))
    train_datasets = {writer: data.dataset(writer, "train") for writer in writer_ids}
    validation_datasets = {writer: data.dataset(writer, "validation") for writer in writer_ids}
    environment = PublishedReplayEnvironment(
        Path(config["environment_path"]), writer_ids,
        mapping_seed=int(config["environment_mapping_seed"]),
    )
    if environment.document.get("provider_kind") != "published_replay":
        raise RuntimeError("Benchmark training requires the published replay environment")
    admission_seed = keyed_seed("phase2-admission", int(config["run_seed"]))
    stress = CompletionStress(writer_ids, completion_stress_seed) if completion_stress_seed is not None else None
    ledger = ParticipationLedger(writer_ids, **accounting_config)
    coordinator = EnvironmentFedAvgCoordinator(
        client_ids=writer_ids,
        train_datasets=train_datasets,
        environment=environment,
        admission=RandomOrderFeasibleAdmission(admission_seed),
        device=device,
        learning_rate=float(config["learning_rate"]),
        batch_size=int(config["batch_size"]),
        local_epochs=int(config["local_epochs"]),
        run_seed=int(config["run_seed"]),
        reference_batch_seconds=float(config["reference_batch_seconds"]),
        dataloader_num_workers=int(config["dataloader_num_workers"]),
        model_factory=model_factory,
    )
    configured_compute_seconds = {
        writer: environment.computation_seconds(
            writer,
            train_examples=len(train_datasets[writer]),
            batch_size=int(config["batch_size"]),
            local_epochs=int(config["local_epochs"]),
            reference_batch_seconds=float(config["reference_batch_seconds"]),
        )
        for writer in writer_ids
    }
    validate_round_capacity(
        configured_compute_seconds,
        upload_window_seconds=round_limits["upload_window_seconds"],
        round_period_seconds=period,
    )

    output_dir.mkdir(exist_ok=False)
    run_record = {
        "benchmark_schema_version": 1,
        "workload": workload,
        "model": type(coordinator.model).__name__,
        "class_count": data.class_count if workload == "shakespeare" else 62,
        "model_payload_bytes": model_payload_bytes(coordinator.model.state_dict()),
        "config": config,
        "writer_ids": writer_ids,
        "data_manifest_sha256": data.manifest_sha256,
        "prepared_data_sha256": data.manifest["prepared_data_sha256"],
        "dataset_source": data.manifest["dataset_source"],
        "dataset_revision": data.manifest["dataset_revision"],
        "environment": environment.identity,
        "environment_mapping": environment.mapping_record(),
        "seeds": {
            "run": config["run_seed"],
            "environment_mapping_root": config["environment_mapping_seed"],
            "environment_mapping_domains": environment.mapping_seeds,
            "admission": admission_seed,
            "local_shuffle_derivation": "sha256(local-shuffle, run_seed, round_index, client_id)",
        },
        "calibration": {
            "reference_batch_seconds": config["reference_batch_seconds"],
            "meaning": "frozen target-host median optimizer-batch calibration",
            "computation_profile_use": "dimensionless FLHetBench ResNet ratio only",
        },
        "payload_convention": "sum tensor numel*element_size; serialization overhead excluded",
        "clock_semantics": {
            "simulated": "fixed exogenous round clock; environment outcomes only",
            "actual": "measured sequential host execution; never advances simulated clock",
        },
        "host_environment": _environment(device),
    }
    run_record["benchmark"] = dict(run_metadata)
    if stress is not None:
        run_record["completion_stress"] = {**stress.identity, **stress.mapping_record()}
    run_record["participation_accounting"] = {
        **ledger.to_dict()["configuration"],
        "accounting_unit": "completed fixed-period opportunity",
        "accounting_event_order": [
            "public_environment_observation",
            "availability_and_individual_feasibility",
            "read_only_pre_decision_snapshot",
            "policy_group_selection",
            "genuine_training_and_outcome_checks",
            "atomic_accounting_and_estimator_commit",
            "post_round_serialization",
        ],
    }
    effective_planner_config = getattr(planner, "config", getattr(planner, "planner_config", None))
    archive_policy = getattr(planner, "archive_planner", planner)
    archive_ga_config = getattr(planner, "ga_config", None)
    candidate_ga_config = getattr(planner, "candidate_ga_config", None)
    has_archive = effective_planner_config is not None
    run_record["mixture_planner"] = {
        "policy_name": getattr(planner, "policy_name", type(planner).__name__),
        "objective": getattr(planner, "objective_description", (
            "mean squared positive shortfall after predicted mean service "
            "minus lambda_service times mean predicted service"
        ) if has_archive else None),
        "config": (
            effective_planner_config.__dict__
            if effective_planner_config is not None else None
        ),
        "archive_root_seed": getattr(archive_policy, "archive_root_seed", None),
        "execution_root_seed": getattr(archive_policy, "execution_root_seed", None),
        "policy_root_seed": getattr(planner, "root_seed", None),
        "canonical_upload_order": "sorted_client_ids",
        "acceptance_estimate_source": (
            "fixed prior" if getattr(planner, "fixed_acceptance", None) is not None
            else "Pre-decision EWMA from prior attempts" if has_archive else None
        ),
        "execution": "sample one archive group and revalidate" if has_archive else "select one feasible group and revalidate",
        "timing": {
            "solver_runtime_logged_separately": has_archive,
            "planner_runtime_logged_separately": True,
            "client_execution_host_runtime_logged_separately": True,
            "local_execution_seconds_includes_scheduler_and_validation": True,
            "simulated_clock_excludes_scheduler_overhead": True,
        },
    }
    if archive_ga_config is not None:
        run_record["genetic_archive_enrichment"] = {
            "config": archive_ga_config.__dict__,
            "ga_root_seed": getattr(planner, "ga_root_seed", None),
            "fitness": "frozen gradient-derived group price sum; no local training",
            "repair": "remove ascending price/upload density until production feasible",
            "warm_start": "preserve prior weights and append zero weights",
            "simulated_clock_excludes_ga_and_reoptimization_overhead": True,
        }
    if candidate_ga_config is not None:
        run_record["genetic_candidate_search"] = {
            "config": candidate_ga_config.__dict__,
            "fitness": "expected accepted learning value",
            "exact_group_limit": planner.exact_group_limit,
        }
    write_json(output_dir / "run.json", run_record)
    with torch.random.fork_rng(devices=[]):
        initial = evaluate(coordinator.model.state_dict(), validation_datasets)
    write_json(output_dir / "initial_validation.json", initial.__dict__)
    metrics_path = output_dir / "metrics.jsonl"
    total_statuses: Counter[str] = Counter()
    started = time.perf_counter()
    with metrics_path.open("x", encoding="utf-8") as metrics_file:
        for round_index in range(1, int(config["rounds"]) + 1):
            local_started = time.perf_counter()
            simulated_start = (round_index - 1) * period
            before = clone_state(coordinator.model.state_dict())
            prepared_accounting = planned_group = None
            planner_runtime_seconds = 0.0

            def select_planned_group(observations):
                nonlocal prepared_accounting, planned_group, planner_runtime_seconds
                planner_started = time.perf_counter()
                prepared_accounting = ledger.prepare_round(round_index, observations)
                planned_group = planner.plan_round(
                    round_index,
                    observations,
                    prepared_accounting,
                    **round_limits,
                )
                planner_runtime_seconds = time.perf_counter() - planner_started
                return planned_group.client_ids

            result = coordinator.run_round(
                round_index,
                simulated_round_start_seconds=simulated_start,
                group_selection_callback=select_planned_group,
                completion_check=stress.outcome if stress is not None else None,
                **round_limits,
            )
            after = clone_state(coordinator.model.state_dict())
            validation = evaluate(after, validation_datasets)
            statuses = Counter(record["status"] for record in result.client_records.values())
            total_statuses.update(statuses)
            accepted = list(result.accepted_updates)
            accepted_ids = [update.client_id for update in accepted]
            accepted_examples = sum(update.num_examples for update in accepted)
            if prepared_accounting is None:
                raise RuntimeError("Accounting pre-decision snapshot was not prepared")
            pre_decision = prepared_accounting.to_dict()
            accounting_record = {
                "pre_decision": pre_decision,
                "post_outcome": ledger.commit_round(
                    prepared_accounting,
                    admitted_client_ids=result.admission.admitted,
                    accepted_client_ids=accepted_ids,
                    terminal_statuses={
                        client_id: record["status"]
                        for client_id, record in result.client_records.items()
                    },
                ),
            }
            record = {
                "round": round_index,
                "simulated_round_start_seconds": simulated_start,
                "simulated_next_round_start_seconds": simulated_start + period,
                "eligible_client_ids": list(result.eligible_client_ids),
                "eligible_client_count": len(result.eligible_client_ids),
                "admission_scan_order": list(result.admission.scan_order),
                "admitted_client_ids": list(result.admission.admitted),
                "admitted_client_count": len(result.admission.admitted),
                "accepted_client_ids": accepted_ids,
                "accepted_client_count": len(accepted),
                "client_records": result.client_records,
                "status_counts": dict(sorted(statuses.items())),
                "constraints": {
                    "client_count_limit": round_limits["clients_per_round"],
                    "client_count_utilization": len(result.admission.admitted) / round_limits["clients_per_round"],
                    "upload_window_seconds": round_limits["upload_window_seconds"],
                    "reserved_upload_seconds": result.admission.reserved_upload_seconds,
                    "upload_window_utilization": result.admission.reserved_upload_seconds / round_limits["upload_window_seconds"],
                    "upload_phase_start_seconds": result.upload_phase_start_seconds,
                    "reserved_completion_seconds": result.timing.reserved_completion_seconds,
                    "scheduled_idle_seconds": result.timing.scheduled_idle_seconds,
                    "total_round_period_seconds": period,
                },
                "payload_bytes": result.payload_bytes,
                "accepted_training_examples": {update.client_id: update.num_examples for update in accepted},
                "accepted_training_loss": None if not accepted else {
                    "per_client": {update.client_id: update.mean_training_loss for update in accepted},
                    "sample_weighted_mean": sum(
                        update.mean_training_loss * update.num_examples for update in accepted
                    ) / accepted_examples,
                },
                "global_validation": validation.__dict__,
                "global_model_change": _parameter_change(before, after),
                "local_execution_seconds": time.perf_counter() - local_started,
                "client_execution_host_seconds": result.client_execution_host_seconds,
                "peak_process_rss_mib": _peak_rss_mib(),
            }
            record["participation_accounting"] = accounting_record
            if planned_group is None:
                raise RuntimeError("Planner callback did not select a group")
            planner_record = planned_group.to_dict(writer_ids)
            planner_record["pre_decision_snapshot_sha256"] = hashlib.sha256(
                json.dumps(pre_decision, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            planner_record["planner_runtime_seconds"] = planner_runtime_seconds
            planner_record["actual_selected_client_ids"] = list(
                result.admission.admitted
            )
            planner_record["actual_accepted_client_ids"] = accepted_ids
            planner_record["realized_accepted_indicators"] = {
                client_id: int(client_id in accepted_ids)
                for client_id in writer_ids
            }
            record["mixture_planner"] = planner_record
            observe_result = getattr(planner, "observe_result", None)
            if observe_result is not None:
                observe_result(round_index, planned_group, accepted)
            metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
            metrics_file.flush()

    summary: dict[str, Any] = {
        "rounds": int(config["rounds"]),
        "final_simulated_time_seconds": int(config["rounds"]) * period,
        "terminal_status_counts": dict(sorted(total_statuses.items())),
        "local_execution_seconds": time.perf_counter() - started,
        "peak_process_rss_mib": _peak_rss_mib(),
    }
    if bool(config["evaluate_test"]):
        test_datasets = {writer: data.dataset(writer, "test") for writer in writer_ids}
        test = evaluate(clone_state(coordinator.model.state_dict()), test_datasets)
        summary["explicit_final_test"] = test.__dict__
    accounting_path = output_dir / "accounting.json"
    write_json(accounting_path, ledger.to_dict())
    summary["accounting_artifact"] = accounting_path.name
    write_json(output_dir / "summary.json", summary)
    checkpoint = {"model_state": clone_state(coordinator.model.state_dict()), "config": config}
    if workload == "shakespeare":
        checkpoint.update(workload=workload, model=run_record["model"], class_count=data.class_count)
    torch.save(checkpoint, output_dir / "final_model.pt")
    return output_dir
