from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data import build_dataloaders
from src.metrics import (
    classification_metrics,
    save_classification_report,
    save_confusion_matrix_figure,
    save_predictions_csv,
)
from src.models import build_model
from src.trainer import build_loss, build_optimizer, run_epoch
from src.utils import ensure_dir, get_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", required=True, help="Config file used for the run.")
    parser.add_argument("--checkpoint", required=True, help="Path to the checkpoint.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", default=None, help="Optional directory for evaluation artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = get_device(config["train"]["device"])
    data_cfg = config["data"]
    data_cfg["batch_size"] = config["train"]["batch_size"]
    data_cfg["pin_memory"] = data_cfg["pin_memory"] and device.type == "cuda"
    dataloaders, class_names = build_dataloaders(data_cfg)
    config["model"]["num_classes"] = len(class_names)

    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    criterion = build_loss(config["train"])
    optimizer = build_optimizer(model, config["train"])

    metrics, targets, predictions = run_epoch(
        model=model,
        loader=dataloaders[args.split],
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_cfg=config["train"],
        eval_cfg=config["evaluation"],
        train=False,
    )
    metrics.update(classification_metrics(targets, predictions))

    output_dir = ensure_dir(args.output_dir or Path(args.checkpoint).resolve().parent / f"eval_{args.split}")
    save_json(metrics, output_dir / f"{args.split}_metrics.json")
    save_classification_report(targets, predictions, class_names, output_dir / f"{args.split}_report.csv")
    save_predictions_csv(targets, predictions, class_names, output_dir / f"{args.split}_predictions.csv")
    save_confusion_matrix_figure(
        targets, predictions, class_names, output_dir / f"{args.split}_confusion_matrix.png"
    )
    print(metrics)


if __name__ == "__main__":
    main()
