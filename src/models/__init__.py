from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torchvision import models

from .standard_cnn import StandardCNN


def _with_optional_dropout(linear: nn.Linear, dropout: float) -> nn.Module:
    if dropout <= 0:
        return linear
    return nn.Sequential(nn.Dropout(dropout), linear)


def build_model(config: Dict) -> nn.Module:
    model_cfg = config["model"]
    data_cfg = config["data"]
    model_name = model_cfg["name"].lower()
    num_classes = model_cfg["num_classes"]

    if model_name == "standard_cnn":
        std_cfg = model_cfg["standard_cnn"]
        return StandardCNN(
            input_channels=model_cfg["input_channels"],
            num_classes=num_classes,
            input_size=data_cfg["input_size"],
            channels=std_cfg["channels"],
            convs_per_block=std_cfg["convs_per_block"],
            use_batch_norm=std_cfg["use_batch_norm"],
            classifier_pool_size=std_cfg["classifier_pool_size"],
            fc_hidden_dims=std_cfg["fc_hidden_dims"],
            dropout=std_cfg["dropout"],
        )

    if model_name == "resnet18":
        model = models.resnet18(weights=None, num_classes=num_classes)
    elif model_name == "resnet34":
        model = models.resnet34(weights=None, num_classes=num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=None, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    dropout = model_cfg["resnet"].get("dropout", 0.0)
    if isinstance(model.fc, nn.Linear):
        replacement = nn.Linear(model.fc.in_features, num_classes)
        model.fc = _with_optional_dropout(replacement, dropout)

    weights_path = model_cfg.get("pretrained_weights_path")
    if weights_path:
        checkpoint = torch.load(weights_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Missing keys while loading pretrained weights: {missing}")
        if unexpected:
            print(f"Unexpected keys while loading pretrained weights: {unexpected}")

    return model


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    if model_name == "standard_cnn":
        return
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("fc")


def unfreeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True
