"""Command-line entry points for revision Phase 2A only."""

from __future__ import annotations

import argparse
import json
import resource
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .data import load_prepared_femnist
from .gradient_coverage import build_similarity, collect_gradient_probe, coverage, marginal_gain
from .model import create_model
from .reproducibility import seed_global, sha256_file, write_json
from .evaluation_config import config_sha256, load_partition_config, load_probe_config, software_versions, source_identity
from .partitioning import load_revision_partition, prepare_revision_partition


def _parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    return parser


def prepare_partition_main() -> None:
    args = _parser("Prepare or validate a deterministic revision FEMNIST partition").parse_args()
    config = load_partition_config(args.config)
    prepared = load_prepared_femnist(Path(config.prepared_dir))
    partition = prepare_revision_partition(prepared, config)
    print(json.dumps({
        "partition_dir": str(partition.root),
        "manifest_sha256": partition.manifest_sha256,
        "partition_content_sha256": partition.manifest["partition_content_sha256"],
        "accepted_attempt_index": partition.manifest["accepted_attempt_index"],
        "client_count": len(partition.client_ids),
        "training_examples": len(partition.source_indices),
    }, indent=2, sort_keys=True))


def _fresh_output(root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root.resolve() / f"phase2a-probes-{stamp}-{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def verify_probes_main() -> None:
    parser = _parser("Verify fresh final-layer probes and coverage")
    parser.add_argument("--client", help="collect only this synthetic client")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_probe_config(config_path)
    torch.set_num_threads(config.intraop_threads)
    torch.set_num_interop_threads(config.interop_threads)
    prepared = load_prepared_femnist(Path(config.prepared_dir))
    partition = load_revision_partition(Path(config.partition_dir), prepared)
    client_ids = partition.client_ids
    if args.client is not None:
        if args.client not in client_ids:
            raise ValueError(f"unknown requested client: {args.client}")
        client_ids = [args.client]
    output = _fresh_output(Path(config.output_root))
    repo = Path(__file__).resolve().parents[2]
    cfg_hash = config_sha256(config)
    run = {
        "phase": "partition_cli_probe_coverage",
        "scope": "one_client" if args.client else "all_clients",
        "configuration": config.__dict__,
        "configuration_file": str(config_path),
        "configuration_file_sha256": sha256_file(config_path),
        "configuration_sha256": cfg_hash,
        "source": source_identity(repo),
        "software_versions": software_versions(),
        "prepared_manifest_sha256": prepared.manifest_sha256,
        "prepared_data_sha256": prepared.manifest["prepared_data_sha256"],
        "partition_manifest_sha256": partition.manifest_sha256,
        "partition_content_sha256": partition.manifest["partition_content_sha256"],
        "seeds": {"probe": config.probe_seed, "model": config.model_seed},
        "execution": {"device": "cpu", "intraop_threads": config.intraop_threads,
                      "interop_threads": config.interop_threads,
                      "dataloader_workers": config.dataloader_workers, "sequential": True},
        "claims": "metadata and facility-coverage verification only; no local training contribution",
    }
    write_json(output / "run.json", run)
    seed_global(config.model_seed)
    model = create_model().cpu()
    reports = []
    wall_started = time.perf_counter()
    for client_id in client_ids:
        reports.append(collect_gradient_probe(
            model=model, prepared=prepared, partition=partition, client_id=client_id,
            probe_seed=config.probe_seed, maximum_examples=config.max_probe_examples,
            configuration_sha256=cfg_hash,
        ))
    probe_wall_seconds = time.perf_counter() - wall_started
    raw = np.stack([report.raw for report in reports])
    normalized = np.stack([report.normalized for report in reports])
    np.savez_compressed(output / "probe_vectors.npz", raw=raw, normalized=normalized)
    vector_hash = sha256_file(output / "probe_vectors.npz")
    metadata = [report.metadata(f"probe_vectors.npz#raw[{index}]", f"probe_vectors.npz#normalized[{index}]")
                for index, report in enumerate(reports)]
    write_json(output / "reports.json", {"probe_vectors_sha256": vector_hash, "reports": metadata})
    similarity_started = time.perf_counter()
    similarity = build_similarity(reports)
    similarity_seconds = time.perf_counter() - similarity_started
    np.save(output / "similarity.npy", similarity.values, allow_pickle=False)
    coverage_summary: dict[str, object] = {"empty": coverage(similarity, [])}
    if similarity.client_ids:
        singletons = [coverage(similarity, [client]) for client in similarity.client_ids]
        greedy: list[str] = []
        greedy_path = []
        for _ in range(min(3, len(similarity.client_ids))):
            candidate = max((client for client in similarity.client_ids if client not in greedy),
                            key=lambda client: (marginal_gain(similarity, greedy, client), client))
            greedy.append(candidate)
            greedy_path.append({"group": list(greedy), "coverage": coverage(similarity, greedy)})
        off_diagonal = similarity.values[~np.eye(len(similarity.client_ids), dtype=bool)]
        coverage_summary.update({
            "singleton_min_mean_max": [min(singletons), float(np.mean(singletons)), max(singletons)],
            "greedy_path": greedy_path,
            "full_population": coverage(similarity, similarity.client_ids),
            "zero_vectors": sum(report.zero_vector for report in reports),
            "off_diagonal_similarity_min_mean_max": (
                [float(off_diagonal.min()), float(off_diagonal.mean()), float(off_diagonal.max())]
                if off_diagonal.size else None),
        })
    summary = {
        "client_count": len(reports),
        "probe_examples_total": sum(len(report.source_example_ids) for report in reports),
        "representation_dimension": reports[0].dimension,
        "per_client_tensor_payload_bytes": reports[0].tensor_payload_bytes,
        "total_tensor_payload_bytes": sum(report.tensor_payload_bytes for report in reports),
        "summed_host_probe_seconds": sum(report.host_probe_seconds for report in reports),
        "probe_wall_seconds": probe_wall_seconds,
        "similarity_seconds": similarity_seconds,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "model_state_sha256": reports[0].model_state_sha256,
        "coverage": coverage_summary,
        "artifacts": {"run_json_sha256": sha256_file(output / "run.json"),
                      "reports_json_sha256": sha256_file(output / "reports.json"),
                      "probe_vectors_sha256": vector_hash,
                      "similarity_npy_sha256": sha256_file(output / "similarity.npy")},
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({"output_dir": str(output), **summary}, indent=2, sort_keys=True))
