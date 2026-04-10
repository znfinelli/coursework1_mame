# Handoff Notes

This file separates the project into:

- required files for a clean reproduction workflow
- optional files that are useful but not required
- safe-to-remove files that were created during local experimentation or debugging

## Keep

These files and folders are the core workflow:

- `README.md`
- `configs/`
- `launchers/`
- `scripts/train.py`
- `scripts/evaluate.py`
- `scripts/prepare_mame_metadata.py`
- `scripts/summarize_runs.py`
- `scripts/generate_report_assets.py`
- `src/`

If the goal is to reproduce the report artifacts, also keep:

- `report/report_blueprint.md`
- `report/tables/`
- `report/figures/`
- `report/report_assets_manifest.md`
- `runs_summary.csv`

If the goal is to reproduce the trained results without retraining, also keep the final mandatory run folders:

- `runs/standard_underfit_or_gpu_20260322_230219`
- `runs/standard_overfit_or_gpu_20260323_164900`
- `runs/standard_refined_or_gpu_20260323_115521`
- `runs/resnet18_underfit_or_gpu_20260322_232311`
- `runs/resnet18_overfit_or_gpu_20260323_203228`
- `runs/resnet18_refined_or_gpu_20260323_215842`

If the goal is to rerun training from scratch, keep the dataset assets:

- `data/data_256/`
- `data/mame_metadata/MAMe_dataset.csv`
- `data/mame_metadata/MAMe_labels.csv`
- `data/splits/`

## Optional

These files are valid and work with the project, but are not required for the mandatory coursework workflow:

- `configs/resnet50_transfer.yaml`
- `configs/smoke_standard.yaml`
- `configs/smoke_resnet18.yaml`
- `scripts/compute_dataset_stats.py`

Resume support is built into the main training pipeline, not a separate one-off script:

- `scripts/train.py` supports `--resume-run-dir` and `--resume-checkpoint`
- `src/trainer.py` saves `last_checkpoint.pt` so interrupted runs can continue

This resume logic is safe to keep. It does not interfere with normal training.

## Safe To Remove

These files are either machine-specific, cached, or leftovers from interrupted local runs:

- `scripts/run_remaining_cuda.ps1`
- `scripts/run_remaining_cuda.cmd`
- `tests/` if it remains empty
- every `__pycache__/` folder and every `.pyc` file
- `data/downloads/`
- `data/mame_metadata/MAMe_toy_dataset.csv`
- `runs/logs/`
- `runs/smoke_resnet18_20260322_173246`
- `runs/smoke_resnet18_check_20260322_173404`
- `runs/smoke_standard_20260322_173246`
- `runs/smoke_standard_check_20260322_173404`
- `runs/smoke_standard_or_gpu_20260322_230157`
- `runs/standard_refined_or_gpu_20260323_021735`
- `runs/standard_refined_or_gpu_20260323_021932`
- `runs/standard_refined_or_gpu_20260323_022125`
- `runs/standard_refined_or_gpu_20260323_022310`
- `runs/standard_underfit_local_20260322_204519`
- `runs/standard_underfit_local_20260322_204553`
- `runs/standard_underfit_local_20260322_204702`

Inside `runs/resnet18_refined_or_gpu_20260323_215842`, `last_checkpoint.pt` is only needed for resuming. If you are sharing final results only, it can also be removed.



