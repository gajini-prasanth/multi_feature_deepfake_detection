# Track B: Deepfake Face Detection Research Readiness Audit

## 1. Dataset Verification
* **FaceForensics++ (`datasets/faceforensics/`)**: `8,680` train + `2,172` val flat `.jpg` images (from `references/Deepfake/`). *Limitation*: No source-video IDs, so source-video leakage cannot be ruled out; raw FF++ `.mp4` videos require author-approved access.
* **WildDeepfake (`datasets/wilddeepfake/`)**: `68` sequences, `11,256` images (`real_train`: 14 seq / 4,270; `fake_train`: 22 seq / 2,663; `real_test`: 26 seq / 2,936; `fake_test`: 6 seq / 1,387) with sequence-level separation via [wilddeepfake_adapter.py](file:///E:/GitHub/multi_feature_deepfake_detection/data/wilddeepfake_adapter.py).
* **Celeb-DF v2 (`datasets/celebdf/`)**: Not downloaded (official access pending).

## 2. Model & Checkpoint Integration
* **Architecture**: `DeepfakeDetector` (SRM Residual + 2D FFT/DCT Frequency + Bayar/Sobel Content + 2-layer Cross Multi-Head Attention + binary head, `224×224` RGB).
* **Checkpoint**: `training/train_deepfake.py` saves `checkpoints/best_deepfake_detector.pt`, which is validated by [checkpoint_manager.py](file:///E:/GitHub/multi_feature_deepfake_detection/models/checkpoint_manager.py).

## 3. Hardware Feasibility
* **CPU (Intel i7-8650U, 8 GB RAM)**: Full 3-seed × 10-epoch WildDeepfake training takes **~44 hours** (not practical locally).
* **GPU (Colab T4)**: ~15–20 minutes via [wilddeepfake_gpu_training.ipynb](file:///E:/GitHub/multi_feature_deepfake_detection/notebooks/wilddeepfake_gpu_training.ipynb).
