# Resource Readiness Report

**State:** `WAITING_FOR_EXTERNAL_RESOURCES`  
**Last Verified:** 2026-12-02

## 1. Dataset Availability
| Dataset | Path | Status | Image Count |
| :--- | :--- | :--- | :--- |
| **FaceForensics++ (Train)** | `datasets/faceforensics/train/{real,fake}/` | **Ready** | 4,340 real + 4,340 fake (8,680) |
| **FaceForensics++ (Val)** | `datasets/faceforensics/val/{real,fake}/` | **Ready** | 1,086 real + 1,086 fake (2,172) |
| **GenImage (Track A)** | `datasets/genimage/{real,fake}/` | **Missing / Empty** | 0 |
| **Celeb-DF v2 (Eval)** | `datasets/celebdf/{real,fake}/` | **Missing** | 0 |

## 2. GPU & PyTorch CUDA Compatibility
- **Python (`.venv`):** `3.14.10`
- **PyTorch:** `2.15.0+cpu`
- **CUDA Available:** `False` (`device_count: 0`, `device: CPU`)
- **Action Required:** Install CUDA-enabled PyTorch (see `GPU_SETUP_GUIDE.md`) on a machine with an NVIDIA GPU.

## 3. Storage Requirements
- **GenImage:** ~25–50 GB (subset) or ~300+ GB (full)
- **Celeb-DF v2:** ~10–15 GB
- **Checkpoints & Logs:** ~1–2 GB

## 4. Training Readiness
- **Architecture & Tests:** Ready (`30 passed` in `pytest -q tests`).
- **Training Execution:** **Blocked** on CUDA GPU + GenImage + Celeb-DF v2. Existing `checkpoints/track_a_cross_attention/` has 1 epoch (`val_acc: 0.5`).

## 5. Remaining Execution Commands (Run Once Resources Are Ready)
```powershell
# 1. Verify CUDA
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available()"

# 2. Train Track B (FaceForensics++) & Track A (GenImage) across seeds 42, 123, 2025
.\.venv\Scripts\python.exe training/train_deepfake.py --epochs 30 --batch-size 32 --lr 1e-4 --seed 42
.\.venv\Scripts\python.exe training/train.py --epochs 30 --batch-size 32 --lr 1e-4 --seed 42

# 3. Run full evaluation & robustness suites
.\.venv\Scripts\python.exe evaluation/evaluate.py
.\.venv\Scripts\python.exe evaluation/robustness.py
```
