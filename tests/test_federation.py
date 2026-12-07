from __future__ import annotations

import math

import torch
from torch.utils.data import TensorDataset

from fcs.federation import ClientUpdate, clone_state, train_client, weighted_average
from fcs.model import create_model


def test_hand_calculated_weighted_aggregation() -> None:
    updates = [
        ClientUpdate("a", {"weight": torch.tensor([1.0, 3.0])}, 1, 0.5),
        ClientUpdate("b", {"weight": torch.tensor([5.0, 7.0])}, 3, 0.4),
    ]
    result = weighted_average(updates)
    assert torch.allclose(result["weight"], torch.tensor([4.0, 6.0]))


def test_single_client_aggregation_is_exact_clone() -> None:
    state = {"weight": torch.tensor([2.0, -1.0])}
    result = weighted_average([ClientUpdate("only", state, 9, 0.1)])
    assert torch.equal(result["weight"], state["weight"])
    assert result["weight"].data_ptr() != state["weight"].data_ptr()


def test_tiny_local_training_has_finite_loss_and_parameters() -> None:
    generator = torch.Generator().manual_seed(4)
    dataset = TensorDataset(
        torch.rand(8, 1, 28, 28, generator=generator),
        torch.randint(0, 62, (8,), generator=generator),
    )
    initial = clone_state(create_model().state_dict())
    update = train_client(
        "tiny", dataset, initial,
        device=torch.device("cpu"), learning_rate=0.01, batch_size=4,
        local_epochs=1, shuffle_seed=99,
    )
    assert math.isfinite(update.mean_training_loss)
    assert update.num_examples == 8
    assert all(torch.isfinite(value).all() for value in update.state.values())
