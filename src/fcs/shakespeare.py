"""Prepare a natural-client Shakespeare cohort and calibrate its text model."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import platform
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from .reproducibility import sha256_file, write_json

SOURCE = "https://huggingface.co/datasets/flwrlabs/shakespeare"
REVISION = "ebff01653848dd49e292f18e7f9ffbb21dd49b00"
SHARDS = {
    "0000.parquet": "9021effd3549bf59b2740b65d178dd278355ba6f546af11756b665c431be5d70",
    "0001.parquet": "00a2480f43f27580731581f40210f70f543ce191a359af62f87952de01c991e4",
}
CONTEXT_LENGTH = 80
SPLIT_CAPS = {"train": 240, "validation": 36, "test": 48}
COHORT_SIZE = 50
COHORT_SEED = 20261207


class ShakespeareCNN(nn.Module):
    """Predict one character from the complete preceding context."""

    def __init__(self, class_count: int):
        super().__init__()
        self.embedding = nn.Embedding(class_count, 32)
        self.features = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.output = nn.Linear(128, class_count)

    def forward(self, inputs):
        features = self.features(self.embedding(inputs).transpose(1, 2))
        return self.output(torch.cat((features[:, :, -1], features.amax(dim=2)), dim=1))


def _splits(rows):
    train_end = len(rows) * 70 // 100
    validation_end = len(rows) * 85 // 100
    ranges = {
        "train": (0, train_end),
        "validation": (train_end + CONTEXT_LENGTH, validation_end),
        "test": (validation_end + CONTEXT_LENGTH, len(rows)),
    }
    previous_contexts = set()
    result = {}
    for split, (start, stop) in ranges.items():
        candidates = [i for i in range(start, stop) if rows[i][0] not in previous_contexts]
        if not candidates:
            raise ValueError(f"No usable {split} examples after window and duplicate exclusions")
        indices = [candidates[i] for i in np.linspace(0, len(candidates) - 1,
                   min(len(candidates), SPLIT_CAPS[split]), dtype=int)]
        result[split] = indices
        previous_contexts.update(rows[i][0] for i in indices)
    return result


def prepare_shakespeare(raw_dir: Path, output: Path, *, cohort_size: int = COHORT_SIZE) -> Path:
    from pyarrow import compute, parquet, array

    if output.exists():
        raise FileExistsError(f"Prepared data already exists at {output}")
    shards = [raw_dir / name for name in SHARDS]
    for shard in shards:
        if sha256_file(shard) != SHARDS[shard.name]:
            raise ValueError(f"Unexpected Shakespeare source checksum for {shard}")

    counts = Counter()
    for shard in shards:
        for batch in parquet.ParquetFile(shard).iter_batches(columns=["character_id"]):
            counts.update(batch.column(0).to_pylist())
    eligible = sorted(client for client, count in counts.items() if count >= 900)
    if not 1 <= cohort_size <= len(eligible):
        raise ValueError(f"Shakespeare cohort size must be between 1 and {len(eligible)}")
    cohort = sorted(np.random.default_rng(COHORT_SEED).choice(eligible, cohort_size, replace=False).tolist())
    ids = array(cohort)
    records = defaultdict(list)
    for shard in shards:
        for batch in parquet.ParquetFile(shard).iter_batches(columns=["character_id", "x", "y"]):
            selected = batch.filter(compute.is_in(batch.column(0), value_set=ids)).to_pydict()
            for client, context, target in zip(selected["character_id"], selected["x"], selected["y"], strict=True):
                if len(context) != CONTEXT_LENGTH or len(target) != 1:
                    raise ValueError(f"Unexpected Shakespeare example shape for {client}")
                records[client].append((context, target))
    if any(len(records[client]) != counts[client] for client in cohort):
        raise ValueError("Selected Shakespeare row counts changed between passes")

    splits = {client: _splits(records[client]) for client in cohort}
    characters = sorted({character for client in cohort for i in splits[client]["train"]
                         for character in "".join(records[client][i])})
    vocabulary = {character: i for i, character in enumerate(characters, start=1)}
    contexts, targets, client_indices, split_indices, row_indices = [], [], [], [], []
    per_client = {}
    for client_index, client in enumerate(cohort):
        per_client[client] = {"source_rows": counts[client], "splits": {}}
        for split_index, (split, indices) in enumerate(splits[client].items()):
            unknown_targets = 0
            for i in indices:
                context, target = records[client][i]
                encoded_target = vocabulary.get(target, 0)
                unknown_targets += encoded_target == 0
                contexts.append([vocabulary.get(char, 0) for char in context])
                targets.append(encoded_target)
                client_indices.append(client_index)
                split_indices.append(split_index)
                row_indices.append(i)
            per_client[client]["splits"][split] = {
                "examples": len(indices), "unknown_targets": unknown_targets,
                "first_source_row": indices[0], "last_source_row": indices[-1],
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging_dir:
        staging = Path(staging_dir) / "dataset"
        staging.mkdir()
        payload = staging / "examples.npz"
        np.savez_compressed(payload, contexts=np.asarray(contexts, dtype=np.uint16),
                            targets=np.asarray(targets, dtype=np.uint16), clients=client_indices,
                            splits=split_indices, source_rows=row_indices)
        write_json(staging / "manifest.json", {
            "format_version": 1, "dataset_source": SOURCE, "dataset_revision": REVISION,
            "source_sha256": SHARDS, "prepared_data_sha256": sha256_file(payload),
            "client_ids": cohort, "eligible_source_clients": len(eligible), "minimum_source_rows": 900,
            "cohort_seed": COHORT_SEED, "context_length": CONTEXT_LENGTH, "vocabulary": [None, *characters],
            "split_caps": SPLIT_CAPS, "per_client": per_client,
        })
        staging.rename(output)
    return output


class PreparedShakespeare:
    def __init__(self, root: Path, *, include_test: bool = True):
        manifest_path = root / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256_file(manifest_path)
        self.writer_ids = tuple(self.manifest["client_ids"])
        self.class_count = len(self.manifest["vocabulary"])
        payload = root / "examples.npz"
        if (self.manifest["format_version"] != 1 or self.manifest["dataset_revision"] != REVISION
                or self.manifest["prepared_data_sha256"] != sha256_file(payload)):
            raise ValueError("Unexpected Shakespeare dataset revision or prepared checksum")
        self.datasets = {}
        with np.load(payload, allow_pickle=False) as arrays:
            inputs = torch.from_numpy(arrays["contexts"].astype(np.int64))
            labels = torch.from_numpy(arrays["targets"].astype(np.int64))
            clients, splits = arrays["clients"], arrays["splits"]
            if inputs.shape != (len(labels), CONTEXT_LENGTH) or inputs.max() >= self.class_count or labels.max() >= self.class_count:
                raise ValueError("Invalid Shakespeare input shape or token IDs")
            for i, client in enumerate(self.writer_ids):
                for j, split in enumerate(SPLIT_CAPS):
                    mask = (clients == i) & (splits == j)
                    if not mask.any():
                        raise ValueError(f"No Shakespeare {split} examples for {client}")
                    if split == "test" and not include_test:
                        continue
                    self.datasets[client, split] = TensorDataset(inputs[mask], labels[mask])

    def dataset(self, client: str, split: str) -> TensorDataset:
        return self.datasets[client, split]


@lru_cache(maxsize=2)
def load_shakespeare(root: Path) -> PreparedShakespeare:
    return PreparedShakespeare(root)


def calibrate_shakespeare(data: PreparedShakespeare, *, batch_size: int, learning_rate: float) -> dict:
    """Measure CPU optimizer steps on a fixed batch of genuine training data."""
    from .rounds import model_payload_bytes

    reference_client = data.writer_ids[0]
    inputs, targets = (tensor[:batch_size] for tensor in data.dataset(reference_client, "train").tensors)
    if len(targets) != batch_size:
        raise ValueError("The Shakespeare calibration needs a full reference batch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(COHORT_SEED)
        model = ShakespeareCNN(data.class_count)
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        timings = []
        for step in range(20):
            started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(inputs), targets).backward()
            optimizer.step()
            if step >= 4:
                timings.append(perf_counter() - started)
    return {
        "model": "ShakespeareCNN", "class_count": data.class_count, "batch_size": batch_size,
        "payload_bytes": model_payload_bytes(model.state_dict()), "reference_batch_seconds": median(timings),
        "optimizer_batch_samples_seconds": timings, "warmup_batches": 4,
        "reference_client": reference_client,
        "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_version": str(torch.__version__), "host": platform.machine(),
        "data_manifest_sha256": data.manifest_sha256,
    }


def majority_character_baseline(data: PreparedShakespeare) -> dict:
    """Fit a constant predictor on training labels and score it on validation labels."""
    train = torch.cat([data.dataset(client, "train").tensors[1] for client in data.writer_ids])
    validation = torch.cat([data.dataset(client, "validation").tensors[1] for client in data.writer_ids])
    token = int(torch.bincount(train).argmax())
    return {
        "character": data.manifest["vocabulary"][token],
        "training_accuracy": float((train == token).sum()) / len(train),
        "validation_accuracy": float((validation == token).sum()) / len(validation),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/shakespeare"))
    parser.add_argument("--output", type=Path, default=Path("data/shakespeare-50"))
    args = parser.parse_args()
    print(f"Prepared Shakespeare data: {prepare_shakespeare(args.raw_dir, args.output)}")


if __name__ == "__main__":
    main()
