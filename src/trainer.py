from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch import nn
from torch.amp import autocast
from tqdm import tqdm

from .metrics import (
    classification_metrics,
    save_classification_report,
    save_confusion_matrix_figure,
    save_predictions_csv,
    topk_accuracies,
)
from .models import freeze_backbone, unfreeze_all
from .utils import Timer, count_parameters, ensure_dir, format_seconds, save_json


def build_optimizer(model: nn.Module, train_cfg: Dict, lr_override: Optional[float] = None):
    optimizer_cfg = deepcopy(train_cfg["optimizer"])
    lr = lr_override if lr_override is not None else optimizer_cfg["lr"]
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if optimizer_cfg["name"].lower() == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=optimizer_cfg.get("momentum", 0.0),
            weight_decay=optimizer_cfg.get("weight_decay", 0.0),
            nesterov=optimizer_cfg.get("nesterov", False),
        )
    if optimizer_cfg["name"].lower() == "adamw":
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=optimizer_cfg.get("weight_decay", 0.0)
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_cfg['name']}")


def build_scheduler(optimizer, train_cfg: Dict):
    scheduler_cfg = train_cfg["scheduler"]
    name = scheduler_cfg["name"].lower()
    if name == "none":
        return None
    if name == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=scheduler_cfg["milestones"],
            gamma=scheduler_cfg.get("gamma", 0.1),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg["step_size"],
            gamma=scheduler_cfg.get("gamma", 0.1),
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_cfg["epochs"]
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_cfg['name']}")


def build_loss(train_cfg: Dict) -> nn.Module:
    return nn.CrossEntropyLoss(label_smoothing=train_cfg.get("label_smoothing", 0.0))


def _amp_enabled(device: torch.device, train_cfg: Dict) -> bool:
    return device.type == "cuda" and train_cfg.get("mixed_precision", True)


def run_epoch(
    *,
    model: nn.Module,
    loader,
    optimizer,
    criterion,
    device: torch.device,
    train_cfg: Dict,
    eval_cfg: Dict,
    train: bool,
) -> Tuple[Dict, List[int], List[int]]:
    model.train(mode=train)
    amp_enabled = _amp_enabled(device, train_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    total_loss = 0.0
    total_examples = 0
    all_targets: List[int] = []
    all_predictions: List[int] = []
    topk_sums = {f"top{k}": 0.0 for k in eval_cfg["topk"]}

    iterator = tqdm(loader, leave=False, desc="train" if train else "eval")
    for batch_index, (inputs, targets) in enumerate(iterator, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(inputs)
            loss = criterion(logits, targets)

        if train:
            scaler.scale(loss).backward()
            grad_clip_norm = train_cfg.get("grad_clip_norm")
            if grad_clip_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

        predictions = logits.argmax(dim=1)
        all_targets.extend(targets.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

        batch_topk = topk_accuracies(logits.detach(), targets.detach(), eval_cfg["topk"])
        for key, value in batch_topk.items():
            topk_sums[key] += value * batch_size / 100.0

        if train and batch_index % train_cfg["log_interval"] == 0:
            iterator.set_postfix(loss=f"{loss.item():.4f}")

    metrics = classification_metrics(all_targets, all_predictions)
    metrics["loss"] = total_loss / max(1, total_examples)
    for key, correct_count in topk_sums.items():
        metrics[key] = 100.0 * correct_count / max(1, total_examples)
    return metrics, all_targets, all_predictions


def _plot_history(history: List[Dict], path: str | Path) -> None:
    frame = pd.DataFrame(history)
    axes = frame.plot(
        x="epoch",
        y=["train_loss", "val_loss", "train_macro_f1", "val_macro_f1"],
        subplots=True,
        figsize=(10, 8),
        grid=True,
        legend=False,
    )
    for axis in axes:
        axis.set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("Loss")
    axes[2].set_ylabel("Macro-F1")
    axes[3].set_ylabel("Macro-F1")
    figure = axes[0].get_figure()
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    figure.clf()


def _save_history(history: List[Dict], run_dir: Path) -> None:
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(run_dir / "history.csv", index=False)


def _save_last_checkpoint(
    *,
    run_dir: Path,
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    best_epoch: int,
    best_metric: float,
    epochs_without_improvement: int,
    history: List[Dict],
    elapsed_seconds: float,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "elapsed_seconds": elapsed_seconds,
        },
        run_dir / "last_checkpoint.pt",
    )


def _fast_forward_scheduler(scheduler, epochs_completed: int) -> None:
    if scheduler is None or epochs_completed <= 0:
        return
    for _ in range(epochs_completed):
        scheduler.step()


def fit(
    *,
    config: Dict,
    model: nn.Module,
    dataloaders: Dict,
    class_names: List[str],
    device: torch.device,
    run_dir: str | Path,
    resume_state: Optional[Dict] = None,
) -> Dict:
    run_dir = ensure_dir(run_dir)
    project_cfg = config["project"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    eval_cfg = config["evaluation"]
    checkpoint_metric = project_cfg["checkpoint_metric"]
    maximize_metric = project_cfg["maximize_metric"]
    resume_state = resume_state or {}
    freeze_backbone_epochs = model_cfg.get("freeze_backbone_epochs", 0)

    if freeze_backbone_epochs > 0:
        freeze_backbone(model, model_cfg["name"].lower())

    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    criterion = build_loss(train_cfg)

    best_metric = float("-inf") if maximize_metric else float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history: List[Dict] = []
    start_epoch = 1

    if resume_state:
        start_epoch = int(resume_state.get("epoch", 0)) + 1
        fallback_metric = resume_state.get("metric", best_metric)
        best_metric = float(resume_state.get("best_metric", fallback_metric))
        best_epoch = int(resume_state.get("best_epoch", resume_state.get("epoch", -1)))
        epochs_without_improvement = int(resume_state.get("epochs_without_improvement", 0))
        history = deepcopy(resume_state.get("history", []))

        if freeze_backbone_epochs > 0 and start_epoch > freeze_backbone_epochs:
            unfreeze_all(model)
            optimizer = build_optimizer(
                model, train_cfg, lr_override=model_cfg.get("fine_tune_lr")
            )
            scheduler = build_scheduler(optimizer, train_cfg)

        optimizer_state = resume_state.get("optimizer_state")
        scheduler_state = resume_state.get("scheduler_state")
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state)
        if scheduler is not None:
            if scheduler_state:
                scheduler.load_state_dict(scheduler_state)
            else:
                _fast_forward_scheduler(scheduler, start_epoch - 1)

        print(
            f"Resuming training from epoch {start_epoch} "
            f"(best_epoch={best_epoch}, best_metric={best_metric:.4f})."
        )

    timer = Timer(initial_seconds=float(resume_state.get("elapsed_seconds", 0.0)))

    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        if (
            freeze_backbone_epochs > 0
            and epoch == freeze_backbone_epochs + 1
        ):
            unfreeze_all(model)
            optimizer = build_optimizer(
                model, train_cfg, lr_override=model_cfg.get("fine_tune_lr")
            )
            scheduler = build_scheduler(optimizer, train_cfg)

        train_metrics, _, _ = run_epoch(
            model=model,
            loader=dataloaders["train"],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            train=True,
        )
        val_metrics, _, _ = run_epoch(
            model=model,
            loader=dataloaders["val"],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train_cfg=train_cfg,
            eval_cfg=eval_cfg,
            train=False,
        )

        if scheduler is not None:
            scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_top1": val_metrics.get("top1", val_metrics["accuracy"]),
        }
        history.append(epoch_record)

        metric_key = checkpoint_metric.replace("val_", "")
        current_metric = float(val_metrics[metric_key])
        improved = current_metric > best_metric if maximize_metric else current_metric < best_metric
        if improved:
            best_metric = current_metric
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "metric": current_metric,
                    "best_epoch": best_epoch,
                    "best_metric": best_metric,
                },
                run_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.2f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.2f}"
        )

        _save_history(history, run_dir)
        _save_last_checkpoint(
            run_dir=run_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_epoch=best_epoch,
            best_metric=best_metric,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            elapsed_seconds=timer.elapsed(),
        )

        patience = train_cfg.get("early_stopping_patience")
        if patience and epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    _save_history(history, run_dir)
    if history:
        _plot_history(history, run_dir / "history.png")

    checkpoint = torch.load(run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    val_metrics, _, _ = run_epoch(
        model=model,
        loader=dataloaders["val"],
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_cfg=train_cfg,
        eval_cfg=eval_cfg,
        train=False,
    )
    test_metrics, test_targets, test_predictions = run_epoch(
        model=model,
        loader=dataloaders["test"],
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_cfg=train_cfg,
        eval_cfg=eval_cfg,
        train=False,
    )

    save_classification_report(
        test_targets, test_predictions, class_names, run_dir / "test_classification_report.csv"
    )
    save_predictions_csv(test_targets, test_predictions, class_names, run_dir / "test_predictions.csv")
    if eval_cfg.get("save_confusion_matrix", True):
        save_confusion_matrix_figure(
            test_targets, test_predictions, class_names, run_dir / "test_confusion_matrix.png"
        )

    total_runtime = timer.elapsed()
    summary = {
        "config_name": config["config_name"],
        "run_dir": str(run_dir),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "runtime_seconds": total_runtime,
        "runtime_hms": format_seconds(total_runtime),
        "parameters": count_parameters(model),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    save_json(summary, run_dir / "summary.json")
    return summary
