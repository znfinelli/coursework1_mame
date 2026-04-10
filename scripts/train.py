from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, save_config
from src.data import build_dataloaders
from src.models import build_model
from src.trainer import fit
from src.utils import create_run_dir, get_device, set_seed


RUN_DIR_PATTERN = re.compile(r"(?P<run_name>.+)_\d{8}_\d{6}$")
EPOCH_LOG_PATTERN = re.compile(
    r"Epoch\s+(?P<epoch>\d+)\s+\|\s+"
    r"train_loss=(?P<train_loss>[-+]?\d*\.?\d+)\s+\|\s+"
    r"val_loss=(?P<val_loss>[-+]?\d*\.?\d+)\s+\|\s+"
    r"val_acc=(?P<val_accuracy>[-+]?\d*\.?\d+)\s+\|\s+"
    r"val_macro_f1=(?P<val_macro_f1>[-+]?\d*\.?\d+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN experiments for the MAMe coursework.")
    parser.add_argument("--config", required=True, help="Path to the YAML config.")
    parser.add_argument("--run-name", default=None, help="Optional run name override.")
    parser.add_argument(
        "--resume-run-dir",
        default=None,
        help="Existing run directory to resume in place.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default=None,
        help="Optional checkpoint path. Defaults to last_checkpoint.pt, then best_model.pt inside the run dir.",
    )
    return parser.parse_args()


def _infer_log_path(run_dir: Path) -> Path | None:
    match = RUN_DIR_PATTERN.match(run_dir.name)
    if not match:
        return None
    run_name = match.group("run_name")
    return run_dir.parent / "logs" / f"{run_name}.log"


def _load_history_csv(history_path: Path, max_epoch: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with history_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            epoch = int(float(row["epoch"]))
            if max_epoch is not None and epoch > max_epoch:
                continue
            parsed: dict = {}
            for key, value in row.items():
                if value in ("", None):
                    parsed[key] = None
                else:
                    try:
                        parsed[key] = float(value)
                    except ValueError:
                        parsed[key] = value
            parsed["epoch"] = epoch
            rows.append(parsed)
    return rows


def _recover_history_from_log(log_path: Path, max_epoch: int | None = None) -> list[dict]:
    rows: list[dict] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = EPOCH_LOG_PATTERN.search(line)
        if not match:
            continue
        epoch = int(match.group("epoch"))
        if max_epoch is not None and epoch > max_epoch:
            continue
        rows.append(
            {
                "epoch": epoch,
                "learning_rate": None,
                "train_loss": float(match.group("train_loss")),
                "val_loss": float(match.group("val_loss")),
                "train_accuracy": None,
                "val_accuracy": float(match.group("val_accuracy")),
                "train_macro_f1": None,
                "val_macro_f1": float(match.group("val_macro_f1")),
                "train_balanced_accuracy": None,
                "val_balanced_accuracy": None,
                "val_top1": float(match.group("val_accuracy")),
            }
        )
    return rows


def _load_resume_history(run_dir: Path, checkpoint_epoch: int) -> list[dict]:
    history_path = run_dir / "history.csv"
    if history_path.exists():
        return _load_history_csv(history_path, max_epoch=checkpoint_epoch)
    log_path = _infer_log_path(run_dir)
    if log_path is not None and log_path.exists():
        return _recover_history_from_log(log_path, max_epoch=checkpoint_epoch)
    return []


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["train"]["seed"])

    device = get_device(config["train"]["device"])
    data_cfg = config["data"]
    data_cfg["batch_size"] = config["train"]["batch_size"]
    data_cfg["pin_memory"] = data_cfg["pin_memory"] and device.type == "cuda"
    dataloaders, class_names = build_dataloaders(data_cfg)
    if config["model"]["num_classes"] != len(class_names):
        print(
            f"Updating model.num_classes from {config['model']['num_classes']} to {len(class_names)} "
            "to match the dataset."
        )
        config["model"]["num_classes"] = len(class_names)

    model = build_model(config).to(device)
    resume_state = None
    if args.resume_run_dir:
        run_dir = Path(args.resume_run_dir).resolve()
        checkpoint_path = (
            Path(args.resume_checkpoint).resolve()
            if args.resume_checkpoint
            else run_dir / "last_checkpoint.pt"
        )
        if not checkpoint_path.exists():
            checkpoint_path = run_dir / "best_model.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No checkpoint found to resume from in {run_dir}")

        resume_state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(resume_state["state_dict"])
        resume_state["history"] = resume_state.get("history") or _load_resume_history(
            run_dir, int(resume_state.get("epoch", 0))
        )
        print(f"Resuming run directory: {run_dir}")
        print(f"Resume checkpoint: {checkpoint_path}")
    else:
        run_dir = create_run_dir(config["project"]["output_root"], config["config_name"], args.run_name)
    save_config(config, run_dir / "config_resolved.yaml")

    summary = fit(
        config=config,
        model=model,
        dataloaders=dataloaders,
        class_names=class_names,
        device=device,
        run_dir=run_dir,
        resume_state=resume_state,
    )
    print(f"Finished. Run directory: {run_dir}")
    print(summary["test_metrics"])


if __name__ == "__main__":
    main()
