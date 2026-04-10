from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "coursework1_mame",
        "output_root": "./runs",
        "checkpoint_metric": "val_macro_f1",
        "maximize_metric": True,
    },
    "data": {
        "dataset_type": "imagefolder",
        "root": "./data/mame_256",
        "image_root": None,
        "train_dir": "train",
        "val_dir": "val",
        "test_dir": "test",
        "train_csv": None,
        "val_csv": None,
        "test_csv": None,
        "image_column": "image_path",
        "label_column": "label",
        "class_names": None,
        "num_classes": 29,
        "channels": 3,
        "input_size": 224,
        "resize_size": 256,
        "num_workers": 4,
        "pin_memory": True,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "train_augmentation": {
            "random_resized_crop": True,
            "scale": [0.8, 1.0],
            "horizontal_flip": 0.5,
            "color_jitter": [0.2, 0.2, 0.2, 0.02],
            "random_erasing_p": 0.0,
        },
        "eval_augmentation": {
            "resize": 256,
            "center_crop": 224,
        },
        "fake_samples": {
            "train": 128,
            "val": 64,
            "test": 64,
        },
    },
    "model": {
        "name": "standard_cnn",
        "num_classes": 29,
        "input_channels": 3,
        "pretrained": False,
        "pretrained_weights_path": None,
        "freeze_backbone_epochs": 0,
        "fine_tune_lr": 1e-4,
        "standard_cnn": {
            "channels": [32, 64, 128, 256],
            "convs_per_block": [2, 2, 2, 2],
            "use_batch_norm": False,
            "classifier_pool_size": 4,
            "fc_hidden_dims": [512],
            "dropout": 0.5,
        },
        "resnet": {
            "dropout": 0.0,
        },
    },
    "train": {
        "device": "auto",
        "seed": 42,
        "epochs": 40,
        "batch_size": 64,
        "mixed_precision": True,
        "grad_clip_norm": None,
        "log_interval": 50,
        "early_stopping_patience": 12,
        "label_smoothing": 0.0,
        "optimizer": {
            "name": "sgd",
            "lr": 0.01,
            "weight_decay": 1e-4,
            "momentum": 0.9,
            "nesterov": False,
        },
        "scheduler": {
            "name": "multistep",
            "milestones": [20, 30],
            "gamma": 0.1,
        },
    },
    "evaluation": {
        "topk": [1, 3],
        "save_confusion_matrix": True,
    },
}


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_path(config_dir: Path, value: Any) -> Any:
    if value in (None, "", False):
        return value
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((config_dir / path).resolve())


def _resolve_paths(config: Dict[str, Any], config_path: Path) -> Dict[str, Any]:
    config_dir = config_path.parent.resolve()

    project = config["project"]
    data = config["data"]
    model = config["model"]

    project["output_root"] = _resolve_path(config_dir, project["output_root"])
    data["root"] = _resolve_path(config_dir, data["root"])
    data["image_root"] = _resolve_path(config_dir, data["image_root"])
    data["train_csv"] = _resolve_path(config_dir, data["train_csv"])
    data["val_csv"] = _resolve_path(config_dir, data["val_csv"])
    data["test_csv"] = _resolve_path(config_dir, data["test_csv"])
    data["class_names"] = _resolve_path(config_dir, data["class_names"])
    model["pretrained_weights_path"] = _resolve_path(
        config_dir, model["pretrained_weights_path"]
    )
    return config


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = _deep_update(DEFAULT_CONFIG, raw)
    config["config_path"] = str(path)
    config["config_name"] = path.stem
    return _resolve_paths(config, path)


def save_config(config: Dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = deepcopy(config)
    path.write_text(yaml.safe_dump(serializable, sort_keys=False), encoding="utf-8")
