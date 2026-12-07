"""Convolutional model for FEMNIST."""

from __future__ import annotations

import torch
from torch import nn

EXPECTED_PARAMETER_COUNT = 222_078


class FEMNISTCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 62),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def create_model() -> FEMNISTCNN:
    model = FEMNISTCNN()
    actual = parameter_count(model)
    if actual != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"Model has {actual} parameters, expected {EXPECTED_PARAMETER_COUNT}")
    return model
