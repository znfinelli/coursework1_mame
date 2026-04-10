from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def topk_accuracies(logits: torch.Tensor, targets: torch.Tensor, ks: Sequence[int]) -> Dict[str, float]:
    max_k = min(max(ks), logits.size(1))
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    results = {}
    batch_size = targets.size(0)
    for k in ks:
        use_k = min(k, logits.size(1))
        correct_k = correct[:use_k].reshape(-1).float().sum(0).item()
        results[f"top{use_k}"] = 100.0 * correct_k / batch_size
    return results


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, float]:
    y_true = list(y_true)
    y_pred = list(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro") * 100.0),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted") * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100.0),
    }


def save_classification_report(
    y_true: Iterable[int], y_pred: Iterable[int], class_names: List[str], path: str | Path
) -> None:
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(path, index=True)


def save_confusion_matrix_figure(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    class_names: List[str],
    path: str | Path,
) -> None:
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figsize = max(8, int(len(class_names) * 0.45))
    figure, axis = plt.subplots(figsize=(figsize, figsize))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(class_names)))
    axis.set_yticks(range(len(class_names)))
    axis.set_xticklabels(class_names, rotation=90)
    axis.set_yticklabels(class_names)
    axis.set_aspect("equal")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(figure)


def save_predictions_csv(
    y_true: Iterable[int], y_pred: Iterable[int], class_names: List[str], path: str | Path
) -> None:
    frame = pd.DataFrame({"target": list(y_true), "prediction": list(y_pred)})
    frame["target_name"] = frame["target"].map(lambda value: class_names[value])
    frame["prediction_name"] = frame["prediction"].map(lambda value: class_names[value])
    frame.to_csv(path, index=False)
