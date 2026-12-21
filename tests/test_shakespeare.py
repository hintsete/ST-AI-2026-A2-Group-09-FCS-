from math import log
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from fcs.federation import evaluate_clients, train_client
from fcs.configuration import planner_config_from_mapping
from fcs.configuration import load_benchmark_config
from fcs.capacity_utility import CapacityUtilityScheduler
from fcs.shakespeare import CONTEXT_LENGTH, ShakespeareCNN, _splits


def test_shakespeare_splits_embargo_windows_and_remove_cross_split_duplicates():
    rows = [(str(i), "a") for i in range(1000)]
    rows[780] = rows[0]
    rows[930] = rows[0]
    splits = _splits(rows)
    assert splits["train"][0] == 0
    assert splits["validation"][0] == 781
    assert splits["test"][0] == 931
    assert splits["train"][-1] + CONTEXT_LENGTH < splits["validation"][0]
    assert splits["validation"][-1] + CONTEXT_LENGTH < splits["test"][0]


def test_text_model_uses_shared_local_training_and_evaluation():
    class_count = 5

    def model():
        return ShakespeareCNN(class_count)

    inputs = torch.arange(2 * CONTEXT_LENGTH).reshape(2, CONTEXT_LENGTH) % class_count
    data = TensorDataset(inputs, torch.tensor([1, 2]))
    update = train_client(
        "role", data, model().state_dict(), device=torch.device("cpu"),
        learning_rate=0.1, batch_size=2, local_epochs=1, shuffle_seed=1, model_factory=model,
    )
    metrics = evaluate_clients(
        update.state, {"role": data}, device=torch.device("cpu"), batch_size=2, model_factory=model,
    )
    assert update.state["output.weight"].shape == (class_count, 128)
    assert metrics.num_examples == 2
    assert metrics.loss > 0


def test_revised_learning_prior_scales_with_workload_output_classes():
    config = planner_config_from_mapping(load_benchmark_config(Path("configs/benchmark_cpu.yaml")))
    for class_count in (62, 66):
        policy = CapacityUtilityScheduler(config, 1, 2, class_count=class_count)
        policy.loss_history["role"] = (1, log(class_count))
        assert policy._learning_value("role", 2) == 1.0
