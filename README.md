# Visual Recognition of Safavid-Era Arched Forms in Iranian Architecture: A Comparative Evaluation of Deep Learning Models

This study compares models for distinguishing Safavid and non-Safavid photographs of arched forms in Iranian architecture.

## Dataset and partitions

The site-level experiment uses 4,592 photographs assigned to 639 building or site groups. Each recorded group belongs to one partition.

| Partition | Photographs | Groups |
|---|---:|---:|
| Training | 3,214 | 448 |
| Validation | 459 | 64 |
| Test | 919 | 127 |

The Safavid class is positive. Dataset metadata, the fixed site-level split, quality-control records, and the Figure 2 photo credits are deposited in Mendeley Data.

- **Phase 2 Mendeley Data DOI** — REPLACE_WITH_PHASE_2_DOI
- **Site-level split manifest SHA-256** — `b343c88a612bde56aebd9360ae9fff659a5027662fb6f6667b29481a14aa091e`

The study photographs are third-party material. Consult the source and licence information in the data deposit for their terms of use.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Fixed site-level split manifest. |
| `site_level/v6/` | Training and evaluation code, run configurations, and results for ResNet50, ConvNeXt-Tiny, and DINOv2-Small. |
| `site_level/v12_dinov2_base/` | Training and evaluation code, run configuration, and results for DINOv2-Base. |
| `site_level/hog_svm/` | HOG–SVM code, configuration, and results. |
| `site_level/report/` | Analysis code and outputs for the main test comparison, class-specific measures, group-bootstrap intervals, and ROC and precision–recall curves. |
| `image_level/` | Code, partition assignments, and results for the image-level comparison. |
| `visual_attribution/figure_4_dinov2_base/` | Code and example manifest for the site-level visual attribution figure. |
| `visual_attribution/figure_5_convnext_tiny/` | Code and example manifest for the image-level visual attribution figure. |

## Reproducing the analyses

1. Use the recorded split assignments in `data/split_manifest.csv` for the site-level runs. The image-level comparison has its own partition records.
2. To run training or model inference, make the prepared image files available in Google Colab. The original cells use Google Drive paths. Set the data and experiment paths for your copy before running a cell, keeping its companion configuration and preprocessing files with it.
3. Use the checkpoint selected by the recorded validation procedure. The site-level deep-model decision rule classifies an image as Safavid when its Safavid probability exceeds 0.5. The HOG–SVM decision rule uses a margin greater than zero.
4. To reproduce the main tables, confidence intervals, and curves from saved predictions, use the analysis code in `site_level/report/`. The reported intervals use 10,000 bootstrap resamples of the 127 test groups, with seed 20261120.
5. Use the figure-specific code and example manifest in `visual_attribution/` to trace each selected overlay to its model, input photograph, and saved prediction.

## Recorded software environment

The primary deep-learning runs were conducted in Google Colab on NVIDIA Tesla T4 with FP32 arithmetic. The recorded environment includes Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, Transformers 5.22.1, Pillow 11.3.0, NumPy 2.4.6, CUDA 13.0, and cuDNN 92800. HOG extraction and classification use scikit-image and scikit-learn. See the run-specific records for dependencies and settings associated with each experiment.

The prepared images and the selected model weights are needed for model inference. The saved predictions provide the input for recalculating the reported metrics and plots.

