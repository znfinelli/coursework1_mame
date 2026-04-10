from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "runs"
REPORT_ROOT = PROJECT_ROOT / "report"
TABLES_ROOT = REPORT_ROOT / "tables"
FIGURES_ROOT = REPORT_ROOT / "figures"

STANDARD_ORDER = [
    "standard_underfit",
    "standard_overfit",
    "standard_refined",
]

RESNET_ORDER = [
    "resnet18_underfit",
    "resnet18_overfit",
    "resnet18_refined",
]

TRANSFER_ORDER = [
    "resnet50_transfer",
]


def ensure_dirs() -> None:
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def find_latest_run_dir(config_name: str) -> Path:
    """Finds the most recent run directory for a given config name."""
    matching_dirs = list(RUNS_ROOT.glob(f"{config_name}_*"))
    if not matching_dirs:
        raise FileNotFoundError(f"No run directory found for config: {config_name}. Did you run the training script?")
    return sorted(matching_dirs)[-1]


def load_run(config_name: str) -> Dict:
    run_dir = find_latest_run_dir(config_name)
    summary = load_json(run_dir / "summary.json")
    config = load_yaml(run_dir / "config_resolved.yaml")
    history = pd.read_csv(run_dir / "history.csv")
    return {
        "config_name": config_name,
        "run_dir": run_dir,
        "summary": summary,
        "config": config,
        "history": history,
    }


def stage_label(config_name: str) -> str:
    if config_name.endswith("underfit"):
        return "Underfit"
    if config_name.endswith("overfit"):
        return "Overfit"
    if config_name.endswith("transfer"):
        return "Transfer Learning"
    return "Refined"


def family_label(config_name: str) -> str:
    if config_name.startswith("standard_"):
        return "Standard CNN"
    if config_name.startswith("resnet50"):
        return "ResNet-50"
    return "ResNet-18"


def pct(value: float) -> str:
    return f"{value:.2f}"


def fmt_list(values: Iterable) -> str:
    return "[" + ", ".join(str(v) for v in values) + "]"


def describe_optimizer(config: Dict) -> str:
    optimizer = config["train"]["optimizer"]
    parts = [optimizer["name"].upper(), f"lr={optimizer['lr']}"]
    if optimizer.get("momentum"):
        parts.append(f"mom={optimizer['momentum']}")
    if optimizer.get("nesterov"):
        parts.append("nesterov")
    parts.append(f"wd={optimizer.get('weight_decay', 0.0)}")
    return ", ".join(parts)


def describe_scheduler(config: Dict) -> str:
    scheduler = config["train"]["scheduler"]
    name = scheduler["name"].lower()
    if name == "none":
        return "None"
    if name == "step":
        return f"StepLR(step={scheduler['step_size']}, gamma={scheduler.get('gamma', 0.1)})"
    if name == "multistep":
        return f"MultiStep({fmt_list(scheduler['milestones'])}, gamma={scheduler.get('gamma', 0.1)})"
    if name == "cosine":
        return "CosineAnnealing"
    return scheduler["name"]


def describe_augmentation(config: Dict) -> str:
    augmentation = config["data"]["train_augmentation"]
    parts: List[str] = []
    if augmentation.get("random_resized_crop"):
        scale = augmentation.get("scale", [0.0, 0.0])
        parts.append(f"RRC {scale[0]}-{scale[1]}")
    else:
        parts.append("No crop aug")
    flip_p = augmentation.get("horizontal_flip", 0.0)
    if flip_p:
        parts.append(f"HFlip {flip_p}")
    else:
        parts.append("No flip")
    if augmentation.get("color_jitter"):
        parts.append("ColorJitter")
    if augmentation.get("random_erasing_p", 0.0):
        parts.append(f"RandomErasing {augmentation['random_erasing_p']}")
    return ", ".join(parts)


def describe_architecture(config: Dict) -> str:
    model_name = config["model"]["name"]
    if model_name == "standard_cnn":
        standard_cfg = config["model"]["standard_cnn"]
        return (
            f"channels={fmt_list(standard_cfg['channels'])}; "
            f"convs/block={fmt_list(standard_cfg['convs_per_block'])}; "
            f"BN={'yes' if standard_cfg['use_batch_norm'] else 'no'}; "
            f"dropout={standard_cfg['dropout']}; "
            f"FC={fmt_list(standard_cfg['fc_hidden_dims'])}"
        )
    return "Residual CNN with basic shortcut blocks"


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    align = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in headers) + " |")
    return "\n".join(lines) + "\n"


def save_table(frame: pd.DataFrame, stem: str) -> None:
    csv_path = TABLES_ROOT / f"{stem}.csv"
    md_path = TABLES_ROOT / f"{stem}.md"
    frame.to_csv(csv_path, index=False)
    md_path.write_text(dataframe_to_markdown(frame), encoding="utf-8")


def build_setup_table(reference_run: Dict) -> pd.DataFrame:
    config = reference_run["config"]
    split_root = PROJECT_ROOT / "data" / "splits"
    train_count = count_csv_rows(split_root / "train.csv")
    val_count = count_csv_rows(split_root / "val.csv")
    test_count = count_csv_rows(split_root / "test.csv")

    gpu_name = "Unknown GPU"
    try:
        import subprocess

        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        gpu_name = completed.stdout.strip().splitlines()[0]
    except Exception:
        pass

    rows = [
        {"Item": "Dataset", "Value": "MAMe 256x256"},
        {"Item": "Classes", "Value": str(config["data"]["num_classes"])},
        {
            "Item": "Official split sizes",
            "Value": f"train={train_count}, val={val_count}, test={test_count}",
        },
        {"Item": "Model selection metric", "Value": config["project"]["checkpoint_metric"]},
        {
            "Item": "Reported metrics",
            "Value": "accuracy, macro-F1, balanced accuracy, top-3 accuracy",
        },
        {
            "Item": "Normalization",
            "Value": "ImageNet mean/std",
        },
        {
            "Item": "Input sizes used",
            "Value": "160 for underfit runs; 224 for overfit/refined runs",
        },
        {
            "Item": "Evaluation policy",
            "Value": "test set evaluated once with the best validation checkpoint",
        },
        {
            "Item": "Mandatory runs",
            "Value": "7 total: standard/resnet18 x underfit/overfit/refined + resnet50 transfer",
        },
        {
            "Item": "Hardware used",
            "Value": f"Local CUDA GPU: {gpu_name}",
        },
    ]
    return pd.DataFrame(rows)


def build_stage_table(run_names: List[str]) -> pd.DataFrame:
    rows: List[Dict] = []
    for config_name in run_names:
        run = load_run(config_name)
        config = run["config"]
        summary = run["summary"]
        history = run["history"]
        rows.append(
            {
                "Stage": stage_label(config_name),
                "Input size": config["data"]["input_size"],
                "Batch size": config["train"]["batch_size"],
                "Epochs run": len(history),
                "Best epoch": summary["best_epoch"],
                "Parameters": summary["parameters"]["total"],
                "Architecture": describe_architecture(config),
                "Augmentation": describe_augmentation(config),
                "Optimizer": describe_optimizer(config),
                "Scheduler": describe_scheduler(config),
                "Label smoothing": config["train"].get("label_smoothing", 0.0),
                "Val macro-F1": pct(summary["val_metrics"]["macro_f1"]),
                "Test macro-F1": pct(summary["test_metrics"]["macro_f1"]),
                "Test accuracy": pct(summary["test_metrics"]["accuracy"]),
                "Balanced acc": pct(summary["test_metrics"]["balanced_accuracy"]),
            }
        )
    return pd.DataFrame(rows)


def build_best_models_table() -> pd.DataFrame:
    selected = ["standard_refined", "resnet18_refined", "resnet50_transfer"]
    rows: List[Dict] = []
    for config_name in selected:
        run = load_run(config_name)
        summary = run["summary"]
        rows.append(
            {
                "Model": family_label(run["config_name"]),
                "Run": run["config_name"],
                "Parameters": summary["parameters"]["total"],
                "Best epoch": summary["best_epoch"],
                "Runtime": summary["runtime_hms"],
                "Val macro-F1": pct(summary["val_metrics"]["macro_f1"]),
                "Test macro-F1": pct(summary["test_metrics"]["macro_f1"]),
                "Test accuracy": pct(summary["test_metrics"]["accuracy"]),
                "Balanced acc": pct(summary["test_metrics"]["balanced_accuracy"]),
                "Top-3 acc": pct(summary["test_metrics"]["top3"]),
            }
        )
    return pd.DataFrame(rows)


def build_best_model_class_extremes() -> pd.DataFrame:
    best_run = load_run("resnet18_refined")
    report_path = best_run["run_dir"] / "test_classification_report.csv"
    report = pd.read_csv(report_path)
    label_column = report.columns[0]
    report = report.rename(columns={label_column: "class"})
    report = report[~report["class"].isin(["accuracy", "macro avg", "weighted avg"])]
    report["support"] = report["support"].astype(float).astype(int)
    report = report[["class", "precision", "recall", "f1-score", "support"]]

    worst = report.nsmallest(5, "f1-score").copy()
    worst["Group"] = "Worst 5"
    best = report.nlargest(5, "f1-score").copy().sort_values("f1-score").copy()
    best["Group"] = "Best 5"
    combined = pd.concat([worst, best], ignore_index=True)
    combined["precision"] = combined["precision"].map(pct)
    combined["recall"] = combined["recall"].map(pct)
    combined["f1-score"] = combined["f1-score"].map(pct)
    combined = combined.rename(
        columns={
            "class": "Class",
            "precision": "Precision",
            "recall": "Recall",
            "f1-score": "F1",
            "support": "Support",
        }
    )
    return combined[["Group", "Class", "F1", "Precision", "Recall", "Support"]]


def plot_family_curves(run_names: List[str], output_path: Path, title: str) -> None:
    figure, axes = plt.subplots(nrows=3, ncols=2, figsize=(12, 12))
    for row_index, config_name in enumerate(run_names):
        run = load_run(config_name)
        history = run["history"]
        epoch = history["epoch"]

        loss_axis = axes[row_index, 0]
        f1_axis = axes[row_index, 1]

        loss_axis.plot(epoch, history["train_loss"], label="Train", color="#1f77b4", linewidth=2)
        loss_axis.plot(epoch, history["val_loss"], label="Validation", color="#d62728", linewidth=2)
        loss_axis.set_title(f"{stage_label(config_name)}: Loss")
        loss_axis.set_xlabel("Epoch")
        loss_axis.set_ylabel("Loss")
        loss_axis.grid(True, alpha=0.3)

        f1_axis.plot(
            epoch,
            history["train_macro_f1"],
            label="Train",
            color="#1f77b4",
            linewidth=2,
        )
        f1_axis.plot(
            epoch,
            history["val_macro_f1"],
            label="Validation",
            color="#d62728",
            linewidth=2,
        )
        f1_axis.set_title(f"{stage_label(config_name)}: Macro-F1")
        f1_axis.set_xlabel("Epoch")
        f1_axis.set_ylabel("Macro-F1")
        f1_axis.grid(True, alpha=0.3)

        if row_index == 0:
            loss_axis.legend(loc="best")
            f1_axis.legend(loc="best")

    figure.suptitle(title, fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def copy_best_confusion_matrix() -> None:
    best_run_dir = find_latest_run_dir("resnet18_refined")
    source = best_run_dir / "test_confusion_matrix.png"
    destination = FIGURES_ROOT / "figure3_best_confusion_matrix.png"
    shutil.copy2(source, destination)


def write_manifest() -> None:
    lines = [
        "# Report Assets",
        "",
        "Generated files are organized to match the report blueprint.",
        "",
        "## Tables",
        "",
        "- `table1_experimental_setup.csv/.md`: global setup and evaluation policy",
        "- `table2_standard_cnn_stages.csv/.md`: underfit/overfit/refined comparison for the standard CNN",
        "- `table3_resnet18_stages.csv/.md`: underfit/overfit/refined comparison for ResNet-18",
        "- `table6_resnet50_transfer.csv/.md`: standard transfer learning setup for ResNet-50",
        "- `table4_best_models.csv/.md`: final best-model comparison",
        "- `table5_best_model_class_extremes.csv/.md`: strongest and weakest classes for the best model",
        "",
        "## Figures",
        "",
        "- `figure1_standard_cnn_training_curves.png`: loss and macro-F1 curves for the three standard-CNN stages",
        "- `figure2_resnet18_training_curves.png`: loss and macro-F1 curves for the three ResNet-18 stages",
        "- `figure3_best_confusion_matrix.png`: copied confusion matrix from the best test model",
        "",
        "## Suggested usage",
        "",
        "- Use `table1_experimental_setup` in the experimental setup section.",
        "- Use `table2_standard_cnn_stages` and `figure1_standard_cnn_training_curves` in the standard-architecture section.",
        "- Use `table3_resnet18_stages` and `figure2_resnet18_training_curves` in the non-standard-architecture section.",
        "- Use `table6_resnet50_transfer` in the transfer learning extra credit section.",
        "- Use `table4_best_models` and `figure3_best_confusion_matrix` in the final comparison section.",
        "- Use `table5_best_model_class_extremes` only if you want one compact per-class analysis table.",
        "",
    ]
    (REPORT_ROOT / "report_assets_manifest.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()

    setup_table = build_setup_table(load_run("standard_refined"))
    standard_table = build_stage_table(STANDARD_ORDER)
    resnet_table = build_stage_table(RESNET_ORDER)
    transfer_table = build_stage_table(TRANSFER_ORDER)
    best_models_table = build_best_models_table()
    class_extremes_table = build_best_model_class_extremes()

    save_table(setup_table, "table1_experimental_setup")
    save_table(standard_table, "table2_standard_cnn_stages")
    save_table(resnet_table, "table3_resnet18_stages")
    save_table(transfer_table, "table6_resnet50_transfer")
    save_table(best_models_table, "table4_best_models")
    save_table(class_extremes_table, "table5_best_model_class_extremes")

    plot_family_curves(
        STANDARD_ORDER,
        FIGURES_ROOT / "figure1_standard_cnn_training_curves.png",
        "Standard CNN: underfit vs overfit vs refined",
    )
    plot_family_curves(
        RESNET_ORDER,
        FIGURES_ROOT / "figure2_resnet18_training_curves.png",
        "ResNet-18: underfit vs overfit vs refined",
    )
    copy_best_confusion_matrix()
    write_manifest()

    print(f"Saved report assets to {REPORT_ROOT}")


if __name__ == "__main__":
    main()