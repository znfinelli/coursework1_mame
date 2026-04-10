# Architecture Notes

This note explains the architecture choices used in the coursework project and how they map to the lecture taxonomy.

## 1. Project goal

The coursework compares:

- one `standard` CNN trained from scratch
- one `non-standard` CNN trained from scratch

The design follows the lecture distinction:

- `Standard Architectures`: sequential convolutional feature extractor plus classifier head
- `Beyond Standard Architectures`: architectures that add a stronger inductive design such as residual connections

In this project:

- the `standard` model is a custom-written sequential CNN
- the `non-standard` model is `ResNet-18`

## 2. Standard CNN design

Main implementation:

- `src/models/standard_cnn.py`

Builder entry point:

- `src/models/__init__.py`

The standard CNN is intentionally not a copy of VGG16 or AlexNet. It is a configurable lecture-aligned model built from the usual standard-CNN recipe:

- repeated `Conv(3x3) -> optional BatchNorm -> ReLU`
- `MaxPool` at the end of each block
- a final `AdaptiveAvgPool`
- one or more fully connected layers for classification

### Core structure

The model is composed of:

1. an `encoder`
2. a `classifier_pool`
3. a `classifier`

The encoder is a sequence of convolutional blocks. Each block:

- keeps `3x3` kernels
- preserves spatial size inside the block with padding
- ends with `MaxPool2d(2, 2)` to reduce resolution

The classifier uses:

- `AdaptiveAvgPool2d` to stabilize the feature size
- `Flatten`
- one or more `Linear -> ReLU -> optional Dropout` layers
- a final `Linear` layer with `29` outputs

### Why this design is standard

This is a standard CNN because it stays within the lecture's classical pattern:

- no residual shortcuts
- no inception branches
- no squeeze-and-excitation blocks
- no attention module
- no multi-path structure

It is a single-stream hierarchical convolutional encoder with a classifier head.

## 3. ResNet-18 design

Builder entry point:

- `src/models/__init__.py`

The non-standard model used in the coursework is `ResNet-18`.

Important implementation note:

- the model is trained from scratch with `weights=None`
- the architecture is instantiated from `torchvision.models.resnet18`
- the final classification layer is replaced so the network outputs `29` classes

### Why this design is non-standard

ResNet belongs to the lecture's `Beyond Standard Architectures` section because it uses residual shortcut connections.

Those shortcuts help optimization by letting each block learn a residual mapping instead of forcing every stack of layers to learn the full transformation directly.

That makes deeper models easier to train and is the main reason this architecture is used as the non-standard comparison.

### Classifier adaptation

The project optionally wraps the final fully connected layer with dropout when configured, but the mandatory `ResNet-18` runs use the standard residual backbone plus a task-specific `29`-class output head.

## 4. Coursework stages

Each architecture is tested in three stages:

1. underfit
2. overfit
3. refined

The purpose is not only to obtain the best number, but to show the effect of model capacity, regularization, and augmentation.

## 5. Standard CNN stage designs

### Standard underfit

Config:

- `configs/standard_underfit.yaml`

Design choices:

- smaller input size: `160`
- small channel sizes: `[16, 32, 64]`
- only one convolution per block
- no batch normalization
- no dropout
- small FC head: `[128]`
- no augmentation
- low learning rate: `0.003`
- only `12` epochs

Reasoning:

- low capacity
- weak image resolution
- short training
- minimal regularization and no augmentation because the model is already too weak to fit well

This creates a clear underfitting baseline.

### Standard overfit

Config:

- `configs/standard_overfit.yaml`

Design choices:

- input size: `224`
- large channel sizes: `[64, 128, 256, 512]`
- two convolutions per block
- no batch normalization
- no dropout
- large FC head: `[1024, 512]`
- no augmentation
- no weight decay
- longer training budget: `80` epochs with patience `25`

Reasoning:

- much higher capacity
- no meaningful regularization
- no augmentation
- enough training time to nearly memorize the training set

This is intended to produce a visible train/validation gap.

### Standard refined

Config:

- `configs/standard_refined.yaml`

Design choices:

- input size: `224`
- moderate channel sizes: `[32, 64, 128, 256]`
- two convolutions per block
- batch normalization enabled
- dropout `0.5`
- FC head: `[512]`
- `RandomResizedCrop`
- horizontal flip
- `ColorJitter`
- `RandomErasing`
- weight decay `1e-4`
- Nesterov SGD
- multistep learning-rate schedule

Reasoning:

- reduce overfitting pressure compared with the oversized model
- improve optimization stability with batch normalization
- improve generalization with augmentation and dropout
- keep enough capacity to remain competitive

## 6. ResNet-18 stage designs

### ResNet-18 underfit

Config:

- `configs/resnet18_underfit.yaml`

Design choices:

- input size: `160`
- no augmentation
- very small learning rate: `0.001`
- no weight decay
- only `10` epochs

Reasoning:

- the architecture is strong, but the training setup is intentionally too weak and too short
- this produces an underfit setting without changing the residual design itself

### ResNet-18 overfit

Config:

- `configs/resnet18_overfit.yaml`

Design choices:

- input size: `224`
- no augmentation
- learning rate `0.01`
- no weight decay
- step scheduler
- long training budget: `70` epochs with patience `25`

Reasoning:

- enough training time for the model to fit the training set extremely well
- lack of augmentation and weight decay encourages overfitting

### ResNet-18 refined

Config:

- `configs/resnet18_refined.yaml`

Design choices:

- input size: `224`
- `RandomResizedCrop`
- horizontal flip
- `ColorJitter`
- `RandomErasing`
- label smoothing `0.1`
- SGD with momentum and Nesterov
- weight decay `1e-4`
- cosine learning-rate schedule
- `80` epochs with patience `14`

Reasoning:

- keep the strong residual architecture
- improve generalization with augmentation and regularization
- improve optimization with a more aggressive but controlled schedule

This is the best mandatory model in the project.

## 7. Why the refined models outperform the others

The refined models sit between the two failure modes:

- underfit models are too weak or too poorly trained
- overfit models learn the training set too exactly
- refined models keep enough capacity while using regularization and augmentation to generalize better

That is the main experimental story of the coursework.

## 8. Files that control the architecture and results

Model code:

- `src/models/standard_cnn.py`
- `src/models/__init__.py`

Training and checkpoint logic:

- `src/trainer.py`

Experiment definitions:

- `configs/standard_underfit.yaml`
- `configs/standard_overfit.yaml`
- `configs/standard_refined.yaml`
- `configs/resnet18_underfit.yaml`
- `configs/resnet18_overfit.yaml`
- `configs/resnet18_refined.yaml`

Results summary:

- `runs_summary.csv`

Report-ready tables and figures:

- `report/tables/`
- `report/figures/`

## 9. Important honesty note

The standard CNN is custom-written.

The non-standard `ResNet-18` is trained from scratch but instantiated from `torchvision`. So the training protocol and experiment design are custom, while the residual backbone implementation itself is library-provided.
