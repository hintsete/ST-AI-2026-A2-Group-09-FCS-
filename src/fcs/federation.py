"""Shared local training, FedAvg aggregation, and evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .model import create_model

StateDict = dict[str, torch.Tensor]


@dataclass(frozen=True)
class ClientUpdate:
    client_id: str
    state: StateDict
    num_examples: int
    mean_training_loss: float
    loss_squared_sum: float | None = None
    loss_observations: int = 0


@dataclass(frozen=True)
class EvaluationMetrics:
    loss: float
    sample_weighted_accuracy: float
    macro_client_accuracy: float
    num_examples: int


def clone_state(state: Mapping[str, torch.Tensor]) -> StateDict:
    return {name: tensor.detach().cpu().clone() for name, tensor in state.items()}


def train_client(
    client_id: str,
    dataset: Dataset,
    initial_state: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    learning_rate: float,
    batch_size: int,
    local_epochs: int,
    shuffle_seed: int,
    dataloader_num_workers: int = 0,
    model_factory: Callable[[], nn.Module] = create_model,
    collect_loss_second_moment: bool = False,
) -> ClientUpdate:
    if len(dataset) == 0:
        raise ValueError(f"Client {client_id} has no training examples")
    model = model_factory().to(device)
    model.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.0, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(shuffle_seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=dataloader_num_workers,
    )
    total_loss = 0.0
    examples_seen = 0
    loss_squared_sum = 0.0
    model.train()
    for _ in range(local_epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for client {client_id}")
            loss.backward()
            optimizer.step()
            batch_examples = int(targets.shape[0])
            total_loss += float(loss.detach().cpu()) * batch_examples
            if collect_loss_second_moment:
                # Keep the optimization expression above unchanged.  This second
                # source-required statistic is observational only.
                per_example = nn.functional.cross_entropy(
                    logits.detach(), targets, reduction="none"
                ).double()
                loss_squared_sum += float(torch.sum(per_example * per_example).cpu())
            examples_seen += batch_examples
    state = clone_state(model.state_dict())
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise RuntimeError(f"Non-finite parameters for client {client_id}")
    return ClientUpdate(
        client_id, state, len(dataset), total_loss / examples_seen,
        loss_squared_sum if collect_loss_second_moment else None,
        examples_seen if collect_loss_second_moment else 0,
    )


def weighted_average(updates: Sequence[ClientUpdate]) -> StateDict:
    if not updates:
        raise ValueError("At least one client update is required")
    total_examples = sum(update.num_examples for update in updates)
    if total_examples <= 0:
        raise ValueError("Total client training-example count must be positive")
    keys = tuple(updates[0].state)
    if any(tuple(update.state) != keys for update in updates):
        raise ValueError("Client state dictionaries have different keys or ordering")
    result: StateDict = {}
    for key in keys:
        reference = updates[0].state[key]
        if torch.is_floating_point(reference):
            value = torch.zeros_like(reference)
            for update in updates:
                value.add_(update.state[key], alpha=update.num_examples / total_examples)
            result[key] = value
        else:
            if not all(torch.equal(update.state[key], reference) for update in updates):
                raise ValueError(f"Non-floating state differs across clients for {key}")
            result[key] = reference.clone()
    return result


def evaluate_clients(
    state: Mapping[str, torch.Tensor],
    client_datasets: Mapping[str, Dataset],
    *,
    device: torch.device,
    batch_size: int,
    dataloader_num_workers: int = 0,
    model_factory: Callable[[], nn.Module] = create_model,
) -> EvaluationMetrics:
    model = model_factory().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    client_accuracies: list[float] = []
    with torch.no_grad():
        for client_id, dataset in client_datasets.items():
            if len(dataset) == 0:
                raise ValueError(f"Evaluation client {client_id} has no examples")
            client_correct = 0
            client_examples = 0
            for inputs, targets in DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=dataloader_num_workers,
            ):
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                total_loss += float(loss_fn(logits, targets).cpu())
                correct = int((logits.argmax(dim=1) == targets).sum().cpu())
                client_correct += correct
                client_examples += int(targets.shape[0])
            total_correct += client_correct
            total_examples += client_examples
            client_accuracies.append(client_correct / client_examples)
    metrics = EvaluationMetrics(
        loss=total_loss / total_examples,
        sample_weighted_accuracy=total_correct / total_examples,
        macro_client_accuracy=float(np.mean(client_accuracies)),
        num_examples=total_examples,
    )
    if not all(math.isfinite(value) for value in (metrics.loss, metrics.sample_weighted_accuracy, metrics.macro_client_accuracy)):
        raise RuntimeError("Evaluation produced non-finite metrics")
    return metrics


ClientTrainer = Callable[..., ClientUpdate]
