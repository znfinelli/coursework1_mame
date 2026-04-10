# Coursework 1: Deep Convolutional Neural Networks on MAMe

This project implements a full experimental scaffold for the UPC Deep Learning coursework on the MAMe dataset. It is designed around the course PDF taxonomy:

- `standard_cnn`: a custom VGG-style sequential CNN that matches the `Standard Architectures` part of the slides
- `resnet18` / `resnet34` / `resnet50`: `Beyond Standard Architectures`, specifically the `ResNet` family

The code supports:

- training from scratch
- underfitting / overfitting / refined experiment tracks
- optional transfer learning with locally cached pretrained weights
- balanced evaluation beyond plain accuracy
- run artifacts for the report: curves, confusion matrix, classification report, predictions, and summary JSON
- BSC / MareNostrum launcher scripts

## Environment

This project expects a Python environment with the libraries used by the training and reporting scripts:

- `torch`
- `torchvision`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `pyyaml`
- `pillow`
- `tqdm`

CUDA is optional, but strongly recommended for training.

You can install the Python dependencies with:

```bash
pip install -r requirements.txt
```

If you need GPU-enabled PyTorch, check the note at the top of `requirements.txt` and install the matching `torch` / `torchvision` wheel for your CUDA version.

## Quick start

Choose the path that matches what you want to do:

1. If you only want to inspect the finished coursework results:

```text
- open `runs_summary.csv`
- open `report/tables/`
- open `report/figures/`
```

2. If you want to regenerate the report tables and figures from the saved run folders:

```bash
python scripts/generate_report_assets.py
```

3. If you want to rerun training from scratch:

```bash
python scripts/prepare_mame_metadata.py
python scripts/train.py --config configs/standard_refined.yaml
python scripts/summarize_runs.py
python scripts/generate_report_assets.py
```

## Expected dataset layout

This project now matches the official MAMe release layout directly:

```text
coursework1_mame/
  data/
    data_256/
      100019.jpg
      100033.jpg
      ...
    mame_metadata/
      MAMe_dataset.csv
      MAMe_labels.csv
```

Generate the actual `train/val/test` split CSVs once:

```bash
python scripts/prepare_mame_metadata.py
```

This writes:

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
data/splits/class_names.txt
```

The main configs are already wired to these files.

## Current included results

The cleaned project already keeps the six final mandatory coursework runs:

- `runs/standard_underfit_or_gpu_20260322_230219`
- `runs/standard_overfit_or_gpu_20260323_164900`
- `runs/standard_refined_or_gpu_20260323_115521`
- `runs/resnet18_underfit_or_gpu_20260322_232311`
- `runs/resnet18_overfit_or_gpu_20260323_203228`
- `runs/resnet18_refined_or_gpu_20260323_215842`

The aggregated summary of those runs is:

- `runs_summary.csv`

## Main experiment configs

Mandatory coursework runs:

- `configs/standard_underfit.yaml`
- `configs/standard_overfit.yaml`
- `configs/standard_refined.yaml`
- `configs/resnet18_underfit.yaml`
- `configs/resnet18_overfit.yaml`
- `configs/resnet18_refined.yaml`

Optional extension:

- `configs/resnet50_transfer.yaml`

Smoke tests:

- `configs/smoke_standard.yaml`
- `configs/smoke_resnet18.yaml`

## Local usage

Run a smoke test first:

```bash
python scripts/train.py --config configs/smoke_standard.yaml
python scripts/train.py --config configs/smoke_resnet18.yaml
```

Then run the real coursework experiments after placing the dataset in `data/data_256` or editing the config paths:

```bash
python scripts/train.py --config configs/standard_underfit.yaml
python scripts/train.py --config configs/standard_overfit.yaml
python scripts/train.py --config configs/standard_refined.yaml

python scripts/train.py --config configs/resnet18_underfit.yaml
python scripts/train.py --config configs/resnet18_overfit.yaml
python scripts/train.py --config configs/resnet18_refined.yaml
```

Aggregate all runs into a single CSV:

```bash
python scripts/summarize_runs.py
```

Estimate training-set normalization statistics if you decide not to use ImageNet statistics:

```bash
python scripts/compute_dataset_stats.py --config configs/standard_refined.yaml
```

Evaluate a saved checkpoint locally:

```bash
python scripts/evaluate.py --config configs/resnet18_refined.yaml --checkpoint runs/<run_dir>/best_model.pt --split test
```

## BSC / MareNostrum usage

Copy the whole `coursework1_mame/` folder and the dataset to your BSC workspace, then submit:

```bash
sbatch -A nct_367 -q acc_training launchers/launcher_train.sh configs/resnet18_refined.yaml
```

Evaluate a saved checkpoint:

```bash
sbatch -A nct_367 -q acc_training launchers/launcher_eval.sh configs/resnet18_refined.yaml runs/<run_dir>/best_model.pt test
```

Important BSC note:

- the cluster has no outside internet access
- if you use `resnet50_transfer.yaml`, download and transfer the pretrained weights yourself and set `model.pretrained_weights_path`

## Recommended coursework order

1. Run the two smoke configs.
2. Test one real epoch of `standard_refined.yaml` on BSC to estimate runtime.
3. Run the six mandatory experiments.
4. If time allows, run `resnet50_transfer.yaml`.
5. Aggregate metrics with `scripts/summarize_runs.py`.
6. Use `report/report_blueprint.md` to write the final document.

## What each run produces

Each run directory contains:

- `config_resolved.yaml`
- `best_model.pt`
- `history.csv`
- `history.png`
- `test_confusion_matrix.png`
- `test_classification_report.csv`
- `test_predictions.csv`
- `summary.json`

## Report alignment

The coursework asks for:

- architecture description
- justification of decisions
- explicit underfit / overfit / refined process for each required model
- training and testing details
- figures and tables
- conclusions

This project is organized to produce exactly those artifacts.

## Clean handoff

If you want to send a trimmed version of this project to someone else, see `HANDOFF_NOTES.md`.

If you want a readable explanation of the model choices and coursework-stage design, see `ARCHITECTURE_NOTES.md`.
