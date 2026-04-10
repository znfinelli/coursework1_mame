from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data import build_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute mean/std on the training split.")
    parser.add_argument("--config", required=True, help="Config file.")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    data_cfg["train_augmentation"]["random_resized_crop"] = False
    data_cfg["train_augmentation"]["horizontal_flip"] = 0.0
    data_cfg["train_augmentation"]["color_jitter"] = None
    data_cfg["train_augmentation"]["random_erasing_p"] = 0.0

    datasets_by_split, _ = build_datasets(data_cfg)
    loader = DataLoader(
        datasets_by_split["train"], batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    channel_sum = torch.zeros(data_cfg["channels"])
    channel_sq_sum = torch.zeros(data_cfg["channels"])
    total_pixels = 0

    for images, _ in loader:
        batch_pixels = images.size(0) * images.size(2) * images.size(3)
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_sq_sum += (images ** 2).sum(dim=(0, 2, 3))
        total_pixels += batch_pixels

    mean = channel_sum / total_pixels
    std = (channel_sq_sum / total_pixels - mean ** 2).sqrt()
    print({"mean": mean.tolist(), "std": std.tolist()})


if __name__ == "__main__":
    main()
