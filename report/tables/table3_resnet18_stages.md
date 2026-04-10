| Stage | Input size | Batch size | Epochs run | Best epoch | Parameters | Architecture | Augmentation | Optimizer | Scheduler | Label smoothing | Val macro-F1 | Test macro-F1 | Test accuracy | Balanced acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Underfit | 160 | 32 | 10 | 10 | 11191389 | Residual CNN with basic shortcut blocks | No crop aug, No flip | SGD, lr=0.001, mom=0.9, wd=0.0 | None | 0.0 | 64.21 | 61.22 | 62.97 | 64.84 |
| Overfit | 224 | 32 | 64 | 39 | 11191389 | Residual CNN with basic shortcut blocks | No crop aug, No flip | SGD, lr=0.01, mom=0.9, wd=0.0 | StepLR(step=30, gamma=0.1) | 0.0 | 70.80 | 68.84 | 70.43 | 71.66 |
| Refined | 224 | 32 | 80 | 76 | 11191389 | Residual CNN with basic shortcut blocks | RRC 0.8-1.0, HFlip 0.5, ColorJitter, RandomErasing 0.2 | SGD, lr=0.05, mom=0.9, nesterov, wd=0.0001 | CosineAnnealing | 0.1 | 79.10 | 77.56 | 79.06 | 79.42 |
