"""Datasets, models, partitions and local training for the revision experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..model import create_model
from ..reproducibility import keyed_seed, sha256_file, write_json

State = dict[str, torch.Tensor]
# The FEMNIST revision used by the published study.
FEMNIST_REVISION = "df739a2b09df2b5cc1ec93107659b9a9a8566487"
CIFAR_ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"


class CifarCNN(nn.Module):
    """32-64-64 3x3 convolutions and a 64-unit layer: the CIFAR-10 network of LongFed."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for inputs, outputs in ((3, 32), (32, 64), (64, 64)):
            layers += [nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


@dataclass(frozen=True)
class TaskSpec:
    name: str
    classes: int
    factory: Callable[[], nn.Module]
    batch_seconds: float      # reference device, one 32-example training batch
    forward_seconds: float    # one 32-example forward batch
    probe_seconds: float      # one 16-example probe
    mean: float = 0.0
    scale: float = 1.0


# FEMNIST values are the published study's frozen host measurements. CIFAR-10 is
# scaled by the ratio of multiply-accumulate counts (8,028,800 / 3,031,040), so
# no new machine-dependent timing enters the simulation.
_RATIO = 8_028_800 / 3_031_040
TASKS = {
    "femnist": TaskSpec("femnist", 62, create_model, 0.007293556001968682, 0.0024311853339895607,
                        0.0021208990),
    "cifar10": TaskSpec("cifar10", 10, CifarCNN, 0.007293556001968682 * _RATIO,
                        0.0024311853339895607 * _RATIO, 0.0021208990 * _RATIO, 0.473, 0.251),
}
TASKS["synthetic"] = TaskSpec("synthetic", 10, CifarCNN, *(
    getattr(TASKS["cifar10"], f) for f in ("batch_seconds", "forward_seconds", "probe_seconds", "mean", "scale")))


def payload_bytes(model: nn.Module) -> int:
    return sum(value.numel() * value.element_size() for value in model.state_dict().values())


def head_payload_bytes(model: nn.Module) -> int:
    head = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    return sum(value.numel() * value.element_size() for value in head.parameters())


# ---------------------------------------------------------------- prepared data

def _save(output: Path, arrays: Mapping[str, np.ndarray], manifest: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise RuntimeError(f"{output} already holds prepared data; preserving it")
    np.savez(output / "data.npz", **arrays)
    write_json(output / "manifest.json", {
        **manifest, "sizes": {k: len(v) for k, v in arrays.items()},
        "content_sha256": content_sha256(arrays), "file_sha256": sha256_file(output / "data.npz")})


def content_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{value.dtype}|{value.shape}".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _hold_out(labels: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Class-balanced validation indices taken from the official training split."""
    classes = np.unique(labels)
    chosen = [np.random.default_rng(keyed_seed("revision-validation", seed, int(c)))
              .permutation(np.flatnonzero(labels == c))[:count // len(classes)] for c in classes]
    return np.sort(np.concatenate(chosen))


def prepare_cifar10(source: Path, output: Path, validation: int = 5000, seed: int = 20261224) -> None:
    """``source``: cifar-10-python.tar.gz, or the extracted cifar-10-batches-py folder."""
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    if source.is_file():
        digest = hashlib.md5(source.read_bytes()).hexdigest()
        if digest != CIFAR_ARCHIVE_MD5:
            raise RuntimeError("CIFAR-10 archive does not match the official checksum")
        with tarfile.open(source) as archive:
            raw = {n: archive.extractfile(f"cifar-10-batches-py/{n}").read() for n in names}
    else:
        raw = {n: (source / n).read_bytes() for n in names}
    batches = {n: _CifarUnpickler.loads(value) for n, value in raw.items()}

    def stack(keys):
        x = np.concatenate([np.asarray(batches[k][b"data"], dtype=np.uint8) for k in keys]).reshape(-1, 3, 32, 32)
        return x, np.concatenate([np.asarray(batches[k][b"labels"], dtype=np.int64) for k in keys])

    x, y = stack(names[:5])
    test_x, test_y = stack(names[5:])
    if len(x) != 50000 or len(test_x) != 10000:
        raise RuntimeError("unexpected CIFAR-10 size")
    held = np.zeros(len(y), dtype=bool)
    held[_hold_out(y, validation, seed)] = True
    _save(output, {"train_x": x[~held], "train_y": y[~held], "val_x": x[held], "val_y": y[held],
                   "test_x": test_x, "test_y": test_y},
          {"task": "cifar10", "source": "CIFAR-10 python version", "validation_seed": seed,
           "split": f"official train minus {validation} class-balanced validation examples; official test"})


class _CifarUnpickler(pickle.Unpickler):
    """Only the array types that CIFAR batches contain can be loaded."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy._core.multiarray", "_reconstruct")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unexpected type {module}.{name}")

    @classmethod
    def loads(cls, value: bytes):
        import io
        return cls(io.BytesIO(value), encoding="bytes").load()


def prepare_femnist_large(output: Path, writers: int = 300, seed: int = 20261224,
                          revision: str = FEMNIST_REVISION, minimum: int = 100, maximum: int = 300) -> None:
    """As the published preparation (70/10/20 within writer), for more writers.

    One writer per simulated client, the published study's ratio (50 and 50).
    """
    from datasets import load_dataset

    dataset = load_dataset("flwrlabs/femnist", split="train", revision=revision)
    owner = np.asarray(dataset["writer_id"][:])
    names, inverse, counts = np.unique(owner, return_inverse=True, return_counts=True)
    eligible = np.flatnonzero(counts >= minimum)
    if len(eligible) < writers:
        raise RuntimeError(f"only {len(eligible)} writers have {minimum} examples")
    rng = np.random.default_rng(keyed_seed("revision-femnist-writers", seed))
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    rows: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    chosen = rng.permutation(eligible)[:writers]
    for writer in chosen:
        kept = rng.permutation(order[starts[writer]:starts[writer + 1]])[:maximum]
        a, b = int(len(kept) * 0.7), int(len(kept) * 0.7) + int(len(kept) * 0.1)
        for split, part in (("train", kept[:a]), ("val", kept[a:b]), ("test", kept[b:])):
            rows[split] += part.tolist()
    arrays = {}
    for split, index in rows.items():
        part = dataset.select(index)
        arrays[f"{split}_x"] = np.stack([np.asarray(i.convert("L"), dtype=np.uint8) for i in part["image"][:]])[:, None]
        arrays[f"{split}_y"] = np.asarray(part["character"][:], dtype=np.int64)
    _save(output, arrays, {"task": "femnist", "source": "flwrlabs/femnist", "revision": revision,
                           "writers": [str(names[w]) for w in chosen], "seed": seed,
                           "split": "70/10/20 within writer; at most 300 examples per writer"})


def synthetic_arrays(train: int = 1500, seed: int = 0) -> dict[str, np.ndarray]:
    """Easy ten-class images for tests and dry runs only."""
    rng = np.random.default_rng(seed)
    centres = rng.integers(40, 216, size=(10, 3, 4, 4))
    arrays = {}
    for split, count in (("train", train), ("val", 200), ("test", 200)):
        labels = rng.integers(0, 10, size=count)
        images = np.kron(centres[labels], np.ones((1, 1, 8, 8))) + rng.normal(0, 25, size=(count, 3, 32, 32))
        arrays[f"{split}_x"], arrays[f"{split}_y"] = np.clip(images, 0, 255).astype(np.uint8), labels.astype(np.int64)
    return arrays


class TaskData:
    def __init__(self, spec: TaskSpec, arrays: Mapping[str, np.ndarray], device: torch.device,
                 content: str) -> None:
        self.spec, self.device, self.content_sha256 = spec, device, content
        self.labels = np.asarray(arrays["train_y"])
        self.x = {s: torch.from_numpy(np.asarray(arrays[f"{s}_x"])).to(device) for s in ("train", "val", "test")}
        self.y = {s: torch.from_numpy(np.asarray(arrays[f"{s}_y"])).to(device) for s in ("train", "val", "test")}

    def batch(self, split: str, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x[split][index].to(torch.float32).div_(255.0)
        return (x - self.spec.mean) / self.spec.scale, self.y[split][index]


def load_task(name: str, folder: Path | None, device: torch.device) -> TaskData:
    if name == "synthetic":
        arrays = synthetic_arrays()
        return TaskData(TASKS[name], arrays, device, content_sha256(arrays))
    manifest = json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))
    if manifest["task"] != name:
        raise RuntimeError(f"{folder} holds {manifest['task']}, not {name}")
    with np.load(Path(folder) / "data.npz", allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    if content_sha256(arrays) != manifest["content_sha256"]:
        raise RuntimeError(f"prepared data in {folder} does not match its manifest")
    return TaskData(TASKS[name], arrays, device, manifest["content_sha256"])


# ------------------------------------------------------------------- partitions

@dataclass(frozen=True)
class Partition:
    client_ids: tuple[str, ...]
    indices: Mapping[str, np.ndarray]
    moved_examples: int
    sha256: str


def dirichlet_partition(labels: np.ndarray, *, clients: int, alpha: float, seed: int,
                        minimum: int) -> Partition:
    """Per-class Dirichlet-multinomial split, then a minimum client size.

    The published partitions redraw until every client is large enough. With many
    clients and alpha 0.1 that does not succeed, so small clients are instead
    topped up with random examples from the currently largest client. The number
    of moved examples is recorded.
    """
    if clients * minimum > len(labels):
        raise ValueError("not enough examples for the requested minimum")
    parts: list[list[int]] = [[] for _ in range(clients)]
    for label in np.unique(labels).tolist():
        rng = np.random.default_rng(keyed_seed("revision-partition", seed, alpha, clients, label))
        members = rng.permutation(np.flatnonzero(labels == label))
        counts = rng.multinomial(len(members), rng.dirichlet(np.full(clients, alpha)))
        for client, piece in enumerate(np.split(members, np.cumsum(counts)[:-1])):
            parts[client] += piece.tolist()
    rng = np.random.default_rng(keyed_seed("revision-partition-top-up", seed, alpha, clients))
    moved = 0
    for client in range(clients):
        while len(parts[client]) < minimum:
            donor = max(range(clients), key=lambda c: (len(parts[c]), -c))
            parts[client].append(parts[donor].pop(int(rng.integers(0, len(parts[donor])))))
            moved += 1
    ids = tuple(f"client_{i:03d}" for i in range(clients))
    indices = {name: np.sort(np.asarray(part, dtype=np.int64)) for name, part in zip(ids, parts)}
    digest = hashlib.sha256()
    for name in ids:
        digest.update(name.encode() + indices[name].astype("<i8").tobytes())
    return Partition(ids, indices, moved, digest.hexdigest())


# ------------------------------------------------------------ training and tests

@dataclass(frozen=True)
class LocalResult:
    state: State
    examples: int
    mean_loss: float
    loss_squared_sum: float
    observations: int


class Diverged(RuntimeError):
    pass


class Learner:
    """Shared FedAvg client work. One model object is reused for speed."""

    def __init__(self, data: TaskData, partition: Partition, *, batch_size: int, local_epochs: int,
                 learning_rate: float, probe_examples: int, probe_seed: int, model_seed: int) -> None:
        self.data, self.device = data, data.device
        self.batch_size, self.local_epochs, self.learning_rate = batch_size, local_epochs, learning_rate
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(model_seed % 2**63)
            self.model = data.spec.factory()  # always initialised on CPU, so every device starts equal
        self.model.to(self.device)
        self.head = [m for m in self.model.modules() if isinstance(m, nn.Linear)][-1]
        self.indices = {k: torch.from_numpy(v).to(self.device) for k, v in partition.indices.items()}
        self.probes = {}
        for client, index in partition.indices.items():
            rng = np.random.default_rng(keyed_seed("revision-probe", probe_seed, client))
            self.probes[client] = torch.from_numpy(np.sort(rng.permutation(index)[:probe_examples])).to(self.device)

    def state(self) -> State:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def train(self, client: str, start: State, shuffle_seed: int) -> LocalResult:
        self.model.load_state_dict(start)
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        index = self.indices[client]
        generator = torch.Generator().manual_seed(shuffle_seed)
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        squares = torch.zeros((), dtype=torch.float64, device=self.device)
        for _ in range(self.local_epochs):
            order = index[torch.randperm(len(index), generator=generator).to(self.device)]
            for rows in order.split(self.batch_size):
                x, y = self.data.batch("train", rows)
                losses = F.cross_entropy(self.model(x), y, reduction="none")
                optimizer.zero_grad(set_to_none=True)
                losses.mean().backward()
                optimizer.step()
                detail = losses.detach().double()
                total += detail.sum()
                squares += (detail * detail).sum()
        seen = len(index) * self.local_epochs
        mean, second = (float(total) / seen, float(squares))
        if not np.isfinite(mean):
            raise Diverged(f"training diverged for {client}; lower the learning rate")
        return LocalResult(self.state(), len(index), mean, second, seen)

    def losses(self, clients: Sequence[str], state: State) -> dict[str, float]:
        self.model.load_state_dict(state)
        self.model.eval()
        result = {}
        with torch.no_grad():
            for client in clients:
                total = torch.zeros((), dtype=torch.float64, device=self.device)
                for rows in self.indices[client].split(1024):
                    x, y = self.data.batch("train", rows)
                    total += F.cross_entropy(self.model(x), y, reduction="sum").double()
                result[client] = float(total) / len(self.indices[client])
        return result

    def head_gradients(self, clients: Sequence[str], state: State, *,
                       probe_losses: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """Mean cross-entropy gradient of the last layer (weight, then bias).

        For a linear head the gradient is (softmax - onehot)' h / n, so one forward
        pass serves all clients. An optional loss report reuses the same logits.
        """
        if not clients:
            return {}
        self.model.load_state_dict(state)
        self.model.eval()
        captured: list[torch.Tensor] = []
        handle = self.head.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
        try:
            with torch.no_grad():
                rows = torch.cat([self.probes[c] for c in clients])
                logits, labels = [], []
                for part in rows.split(1024):
                    x, y = self.data.batch("train", part)
                    logits.append(self.model(x))
                    labels.append(y)
        finally:
            handle.remove()
        hidden = torch.cat(captured)
        logit, label = torch.cat(logits), torch.cat(labels)
        error = torch.softmax(logit, dim=1) - F.one_hot(label, logit.shape[1])
        loss_values = F.cross_entropy(logit, label, reduction="none") if probe_losses is not None else None
        result, start = {}, 0
        for client in clients:
            stop = start + len(self.probes[client])
            e, h = error[start:stop], hidden[start:stop]
            gradient = torch.cat([(e.T @ h).reshape(-1), e.sum(0)]) / (stop - start)
            result[client] = gradient.cpu().numpy()
            if probe_losses is not None and loss_values is not None:
                probe_losses[client] = float(loss_values[start:stop].mean())
            start = stop
        return result

    def evaluate(self, state: State, split: str) -> dict[str, float]:
        self.model.load_state_dict(state)
        self.model.eval()
        labels = self.data.y[split]
        predicted, total = [], torch.zeros((), dtype=torch.float64, device=self.device)
        with torch.no_grad():
            for rows in torch.arange(len(labels), device=self.device).split(2048):
                x, y = self.data.batch(split, rows)
                logits = self.model(x)
                total += F.cross_entropy(logits, y, reduction="sum").double()
                predicted.append(logits.argmax(1))
        guess = torch.cat(predicted)
        correct = (guess == labels).cpu().numpy()
        truth = labels.cpu().numpy()
        return {"accuracy": float(correct.mean()), "loss": float(total) / len(labels),
                "class_accuracy": float(np.mean([correct[truth == c].mean() for c in np.unique(truth)])),
                "predicted_classes": int(guess.unique().numel())}


def fedavg(results: Sequence[LocalResult]) -> State:
    total = sum(r.examples for r in results)
    return {key: sum(r.state[key] * (r.examples / total) for r in results) for key in results[0].state}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a dataset once; every run then reads the same file")
    parser.add_argument("task", choices=("cifar10", "femnist"))
    parser.add_argument("--source", type=Path, help="CIFAR-10 archive or extracted folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--writers", type=int, default=300, help="use the number of clients")
    parser.add_argument("--revision", default=FEMNIST_REVISION, help="flwrlabs/femnist commit")
    arguments = parser.parse_args()
    if arguments.task == "cifar10":
        if arguments.source is None:
            parser.error("cifar10 needs --source")
        prepare_cifar10(arguments.source, arguments.output)
    else:
        prepare_femnist_large(arguments.output, arguments.writers, revision=arguments.revision)
    print((arguments.output / "manifest.json").read_text(encoding="utf-8")[:600])


if __name__ == "__main__":
    main()
