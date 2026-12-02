# Training Execution Guide

## Prerequisites
1. CUDA GPU configured (see `GPU_SETUP_GUIDE.md`).
2. Datasets populated (see `DATASET_DOWNLOAD_GUIDE.md`).

## Paper Hyperparameters
- **Optimizer:** `AdamW` (`lr=1e-4`, `weight_decay=1e-4`)
- **Batch Size:** `32` (reduce to `16` or `8` if VRAM < 8 GB)
- **Epochs:** `30`
- **Dropout:** `0.3`
- **Loss:** BCE + Supervised Contrastive (`lambda=0.1`, `temperature=0.07`)
- **Seeds:** `42`, `123`, `2025`

## Running Training
```powershell
# Track B (FaceForensics++)
.\.venv\Scripts\python.exe training/train_deepfake.py --epochs 30 --batch-size 32 --lr 1e-4 --seed 42

# Track A (GenImage, once populated)
.\.venv\Scripts\python.exe training/train.py --epochs 30 --batch-size 32 --lr 1e-4 --seed 42
```

## Resuming Interrupted Training
Pass `--resume checkpoints/<run>/last_checkpoint.pt` (or the trainer's auto-resume flag) to continue from the last saved epoch without losing progress.
