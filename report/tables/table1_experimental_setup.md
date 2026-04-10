| Item | Value |
| --- | --- |
| Dataset | MAMe 256x256 |
| Classes | 29 |
| Official split sizes | train=20300, val=1450, test=15657 |
| Model selection metric | val_macro_f1 |
| Reported metrics | accuracy, macro-F1, balanced accuracy, top-3 accuracy |
| Normalization | ImageNet mean/std |
| Input sizes used | 160 for underfit runs; 224 for overfit/refined runs |
| Evaluation policy | test set evaluated once with the best validation checkpoint |
| Mandatory runs | 6 total: standard/resnet18 x underfit/overfit/refined |
| Hardware used | Local CUDA GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU |
