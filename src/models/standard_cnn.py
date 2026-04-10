from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_convs: int, use_batch_norm: bool) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        current_in = in_channels
        for _ in range(n_convs):
            layers.append(
                nn.Conv2d(current_in, out_channels, kernel_size=3, stride=1, padding=1)
            )
            if use_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            current_in = out_channels
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StandardCNN(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        input_size: int,
        channels: Iterable[int],
        convs_per_block: Iterable[int],
        use_batch_norm: bool,
        classifier_pool_size: int,
        fc_hidden_dims: Iterable[int],
        dropout: float,
    ) -> None:
        super().__init__()

        channels = list(channels)
        convs_per_block = list(convs_per_block)
        if len(channels) != len(convs_per_block):
            raise ValueError("channels and convs_per_block must have the same length.")

        encoder_layers: List[nn.Module] = []
        in_channels = input_channels
        for out_channels, n_convs in zip(channels, convs_per_block):
            encoder_layers.append(ConvBlock(in_channels, out_channels, n_convs, use_batch_norm))
            in_channels = out_channels
        self.encoder = nn.Sequential(*encoder_layers)
        self.classifier_pool = nn.AdaptiveAvgPool2d((classifier_pool_size, classifier_pool_size))

        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_size, input_size)
            flattened_dim = self.classifier_pool(self.encoder(dummy)).flatten(1).shape[1]

        classifier_layers: List[nn.Module] = [nn.Flatten()]
        last_dim = flattened_dim
        for hidden_dim in fc_hidden_dims:
            classifier_layers.append(nn.Linear(last_dim, hidden_dim))
            classifier_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                classifier_layers.append(nn.Dropout(dropout))
            last_dim = hidden_dim
        classifier_layers.append(nn.Linear(last_dim, num_classes))
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.classifier_pool(x)
        return self.classifier(x)
