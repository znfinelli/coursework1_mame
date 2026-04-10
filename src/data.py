from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class CSVImageDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        image_root: Optional[str],
        image_column: str,
        label_column: str,
        transform,
        class_to_idx: Optional[Dict[str, int]] = None,
    ) -> None:
        self.frame = pd.read_csv(csv_path)
        self.image_root = Path(image_root) if image_root else None
        self.image_column = image_column
        self.label_column = label_column
        self.transform = transform

        labels = [str(label).strip() for label in self.frame[label_column].tolist()]
        if class_to_idx is None:
            classes = sorted({label for label in labels})
            class_to_idx = {label: index for index, label in enumerate(classes)}
        self.class_to_idx = class_to_idx
        self.classes = [None] * len(self.class_to_idx)
        for label, index in self.class_to_idx.items():
            self.classes[index] = label

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = Path(str(row[self.image_column]))
        if not image_path.is_absolute():
            if self.image_root is None:
                raise ValueError("Relative image paths require data.image_root in the config.")
            image_path = self.image_root / image_path
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = row[self.label_column]
        if isinstance(label, str):
            target = self.class_to_idx[str(label).strip()]
        else:
            target = int(label)
        return image, target


def _build_transforms(data_cfg: Dict, train: bool):
    norm = transforms.Normalize(
        mean=data_cfg["normalization"]["mean"],
        std=data_cfg["normalization"]["std"],
    )
    input_size = data_cfg["input_size"]
    resize_size = data_cfg["resize_size"]

    if not train:
        return transforms.Compose(
            [
                transforms.Resize(resize_size),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                norm,
            ]
        )

    aug = data_cfg["train_augmentation"]
    ops = []
    if aug.get("random_resized_crop", True):
        ops.append(
            transforms.RandomResizedCrop(
                input_size, scale=tuple(aug.get("scale", [0.8, 1.0]))
            )
        )
    else:
        ops.extend([transforms.Resize(resize_size), transforms.CenterCrop(input_size)])

    flip_prob = aug.get("horizontal_flip", 0.0)
    if flip_prob and flip_prob > 0:
        ops.append(transforms.RandomHorizontalFlip(p=flip_prob))

    jitter_values = aug.get("color_jitter")
    if jitter_values:
        ops.append(transforms.ColorJitter(*jitter_values))

    ops.extend([transforms.ToTensor(), norm])

    erasing_p = aug.get("random_erasing_p", 0.0)
    if erasing_p and erasing_p > 0:
        ops.append(transforms.RandomErasing(p=erasing_p))

    return transforms.Compose(ops)


def _discover_split_dir(root: Path, candidates: List[str]) -> Path:
    for candidate in candidates:
        split_dir = root / candidate
        if split_dir.exists():
            return split_dir
    raise FileNotFoundError(f"Could not find any split directory in {root} matching {candidates}.")


def _read_class_names(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _build_fake_datasets(data_cfg: Dict):
    num_classes = data_cfg["num_classes"]
    image_size = data_cfg["input_size"]
    fake_samples = data_cfg["fake_samples"]
    train_transform = _build_transforms(data_cfg, train=True)
    eval_transform = _build_transforms(data_cfg, train=False)
    image_shape = (data_cfg["channels"], image_size, image_size)

    datasets_by_split = {
        "train": datasets.FakeData(
            size=fake_samples["train"],
            image_size=image_shape,
            num_classes=num_classes,
            transform=train_transform,
        ),
        "val": datasets.FakeData(
            size=fake_samples["val"],
            image_size=image_shape,
            num_classes=num_classes,
            transform=eval_transform,
        ),
        "test": datasets.FakeData(
            size=fake_samples["test"],
            image_size=image_shape,
            num_classes=num_classes,
            transform=eval_transform,
        ),
    }
    class_names = [f"class_{index:02d}" for index in range(num_classes)]
    return datasets_by_split, class_names


def build_datasets(data_cfg: Dict):
    dataset_type = data_cfg["dataset_type"].lower()
    class_names = _read_class_names(data_cfg.get("class_names"))

    if dataset_type == "fake":
        return _build_fake_datasets(data_cfg)

    train_transform = _build_transforms(data_cfg, train=True)
    eval_transform = _build_transforms(data_cfg, train=False)

    if dataset_type == "imagefolder":
        root = Path(data_cfg["root"])
        train_dir = _discover_split_dir(root, [data_cfg["train_dir"], "train"])
        val_dir = _discover_split_dir(root, [data_cfg["val_dir"], "valid", "validation", "val"])
        test_dir = _discover_split_dir(root, [data_cfg["test_dir"], "test"])

        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform)
        test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

        if class_names is None:
            class_names = train_dataset.classes

        return {"train": train_dataset, "val": val_dataset, "test": test_dataset}, class_names

    if dataset_type == "csv":
        if not data_cfg["train_csv"] or not data_cfg["val_csv"] or not data_cfg["test_csv"]:
            raise ValueError("CSV mode requires train_csv, val_csv and test_csv.")

        if class_names is not None:
            class_to_idx = {str(name).strip(): index for index, name in enumerate(class_names)}
        else:
            train_frame = pd.read_csv(data_cfg["train_csv"])
            labels = sorted(
                {str(label).strip() for label in train_frame[data_cfg["label_column"]].tolist()}
            )
            class_to_idx = {label: index for index, label in enumerate(labels)}
            class_names = labels

        train_dataset = CSVImageDataset(
            csv_path=data_cfg["train_csv"],
            image_root=data_cfg["image_root"],
            image_column=data_cfg["image_column"],
            label_column=data_cfg["label_column"],
            transform=train_transform,
            class_to_idx=class_to_idx,
        )
        val_dataset = CSVImageDataset(
            csv_path=data_cfg["val_csv"],
            image_root=data_cfg["image_root"],
            image_column=data_cfg["image_column"],
            label_column=data_cfg["label_column"],
            transform=eval_transform,
            class_to_idx=class_to_idx,
        )
        test_dataset = CSVImageDataset(
            csv_path=data_cfg["test_csv"],
            image_root=data_cfg["image_root"],
            image_column=data_cfg["image_column"],
            label_column=data_cfg["label_column"],
            transform=eval_transform,
            class_to_idx=class_to_idx,
        )
        return {"train": train_dataset, "val": val_dataset, "test": test_dataset}, class_names

    raise ValueError(f"Unsupported dataset_type: {dataset_type}")


def build_dataloaders(data_cfg: Dict) -> Tuple[Dict[str, DataLoader], List[str]]:
    datasets_by_split, class_names = build_datasets(data_cfg)
    num_workers = data_cfg["num_workers"]
    if os.name == "nt" and num_workers > 0:
        print(
            f"Windows local run detected; overriding num_workers from {num_workers} to 0 "
            "to avoid multiprocessing DataLoader permission errors."
        )
        num_workers = 0
    loaders = {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=data_cfg.get("batch_size", 64),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=data_cfg["pin_memory"],
        ),
        "val": DataLoader(
            datasets_by_split["val"],
            batch_size=data_cfg.get("batch_size", 64),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=data_cfg["pin_memory"],
        ),
        "test": DataLoader(
            datasets_by_split["test"],
            batch_size=data_cfg.get("batch_size", 64),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=data_cfg["pin_memory"],
        ),
    }
    return loaders, class_names
