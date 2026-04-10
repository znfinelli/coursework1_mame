# Report Assets

Generated files are organized to match the report blueprint.

## Tables

- `table1_experimental_setup.csv/.md`: global setup and evaluation policy
- `table2_standard_cnn_stages.csv/.md`: underfit/overfit/refined comparison for the standard CNN
- `table3_resnet18_stages.csv/.md`: underfit/overfit/refined comparison for ResNet-18
- `table4_best_models.csv/.md`: final best-model comparison
- `table5_best_model_class_extremes.csv/.md`: strongest and weakest classes for the best model

## Figures

- `figure1_standard_cnn_training_curves.png`: loss and macro-F1 curves for the three standard-CNN stages
- `figure2_resnet18_training_curves.png`: loss and macro-F1 curves for the three ResNet-18 stages
- `figure3_best_confusion_matrix.png`: copied confusion matrix from the best test model

## Suggested usage

- Use `table1_experimental_setup` in the experimental setup section.
- Use `table2_standard_cnn_stages` and `figure1_standard_cnn_training_curves` in the standard-architecture section.
- Use `table3_resnet18_stages` and `figure2_resnet18_training_curves` in the non-standard-architecture section.
- Use `table4_best_models` and `figure3_best_confusion_matrix` in the final comparison section.
- Use `table5_best_model_class_extremes` only if you want one compact per-class analysis table.
