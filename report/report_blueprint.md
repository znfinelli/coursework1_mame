# Report Blueprint

Maximum length: `9` pages including references and appendices.

## Title and objective

- State that the task is `29`-class image classification on MAMe.
- Mention the official split sizes:
  - train: `20,300`
  - validation: `1,450`
  - test: `15,657`
- State that the study compares a lecture-aligned `standard` CNN and a lecture-aligned `non-standard` CNN.

## Section 1: Experimental setup

Include:

- dataset version used
- image size and preprocessing
- training / validation / test protocol
- hardware, including MareNostrum if used
- metrics:
  - accuracy
  - macro-F1
  - balanced accuracy

Recommended figure/table:

- Table 1: global experimental setup for all runs

## Section 2: Standard architecture

Explain that the model follows the lecture's standard CNN scheme:

- sequential convolutional blocks
- ReLU nonlinearities
- pooling for spatial downsampling
- FC classifier head

Show three stages:

1. underfit configuration
2. overfit configuration
3. refined configuration

For each stage explain:

- architecture size
- optimizer
- learning rate
- regularization
- augmentation
- observed behavior in training and validation curves

Recommended figures/tables:

- Figure 1: standard CNN training curves
- Table 2: standard CNN underfit / overfit / refined comparison

## Section 3: Non-standard architecture

Explain that the model is `ResNet`, taken from the lecture's `Beyond Standard Architectures` section.

Focus on:

- residual blocks
- shortcut connections
- why they help optimization

Again, show:

1. underfit configuration
2. overfit configuration
3. refined configuration

Recommended figures/tables:

- Figure 2: ResNet training curves
- Table 3: ResNet underfit / overfit / refined comparison

## Section 4: Final comparison

Compare the best standard and best non-standard models.

Recommended content:

- parameter counts
- runtime
- validation metrics
- test metrics
- qualitative discussion of trainability and generalization

Recommended figures/tables:

- Table 4: final best-model comparison
- Figure 3: confusion matrix of the best test model

## Section 5: Optional extension

If you run transfer learning:

- explain pretrained backbone source
- explain frozen-head phase and fine-tuning phase
- discuss why it improves or does not improve over scratch training

## Section 6: Conclusions

Answer clearly:

- what underfitting looked like
- what overfitting looked like
- which refinements helped most
- whether the non-standard architecture justified its added complexity
- whether transfer learning was worth it

## Minimal result tables to include

- one table for the `3` standard-CNN stages
- one table for the `3` ResNet stages
- one final comparison table for the best models

## Strong grading signals

- every decision justified
- test set kept locked until model selection is done on validation
- discussion goes beyond accuracy
- clear link between observations and lecture concepts
- concise figures with captions that interpret the result
