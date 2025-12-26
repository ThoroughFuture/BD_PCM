
## Overview

Biliary dilatation (BD) is a rare benign biliary disorder with high misdiagnosis rates (~30%) and significant cancer conversion risk (up to 30%). This project implements **PCM (Pyramid-Cascaded Model)**, a deep learning system for accurate pathological diagnosis of BD and prognostic prediction of surgical outcomes using multi-scale whole-slide imaging analysis.

## Key Features

- **Multi-Scale Learning**: Integrates macro-level tissue architecture (100× magnification) and micro-level cellular details (400× magnification) through cascaded Vision Transformers
- **Weakly Supervised Framework**: Uses image-level labels to train patch-level models, reducing annotation burden for pathologists
- **Multi-Center Validation**: Validated on three independent medical institutions (BTCH, PLAGH, QDUAH)
- **Dual Capability**: Provides both diagnostic classification and prognostic risk stratification for post-operative complications
- **Biomarker Discovery**: Identifies three key pathological features (dense fibrous tissue, mucosal epithelium hyperplasia, lymphocyte/plasma cell infiltration) for interpretable diagnosis

## Quick Start

### Requirements

```
torch>=2.0.0
torchvision
timm
opencv-python
scikit-learn
numpy
```
### Perpare Data

```bash
python slide\camel_kfb.py
```
### Training

```bash
# Distributed training on single/multiple GPUs
python main/main_camel_DDP.py \
    --train_path ./data/train_samples.txt \
    --batch_size 8 \
    --epochs 100 \
    --lr 0.0004 \
    --save_dir ./checkpoints
```

### Inference

```bash
# Extract features and generate predictions
python eval/inference_feature.py \
    --model_path ./checkpoints/best_model.pth \
    --test_path ./data/test_samples.txt \
    --output_dir ./results

python eval/feature_train_mlp_sm.py

python eval/threshold.py
```
