"""Command-line entry points for benchmark data preparation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare_femnist
from .environment import prepare_published_environment


def prepare_main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the fixed genuine FEMNIST writer subset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/femnist-50"))
    parser.add_argument("--local-parquet", type=Path, help="Use this local Parquet without remote access")
    parser.add_argument("--source-revision", help="Source revision supplied for the local Parquet")
    parser.add_argument("--expected-raw-sha256", help="Required SHA-256 for the local Parquet")
    args = parser.parse_args()
    prepared = prepare_femnist(
        args.output_dir,
        local_parquet=args.local_parquet,
        source_revision=args.source_revision,
        expected_raw_sha256=args.expected_raw_sha256,
    )
    print(f"Validated prepared FEMNIST at {prepared.root}")
    print(f"Manifest SHA-256: {prepared.manifest_sha256}")


def prepare_environment_main() -> None:
    parser = argparse.ArgumentParser(description="Validate and process pinned FLHetBench environment data")
    parser.add_argument(
        "--raw-dir", type=Path, default=Path("data/environment/raw/flhetbench")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/environment/processed/flhetbench")
    )
    parser.add_argument(
        "--provenance", type=Path, default=Path("configs/flhetbench_environment_sources.json")
    )
    args = parser.parse_args()
    output = prepare_published_environment(args.raw_dir, args.output_dir, args.provenance)
    print(f"Validated processed environment: {output}")
