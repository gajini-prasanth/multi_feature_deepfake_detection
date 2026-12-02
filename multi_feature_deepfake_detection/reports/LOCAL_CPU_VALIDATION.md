# Local CPU Validation Report

## 1. Dataset Availability
* **GenImage (`datasets/genimage/`)**: **0 samples** (unavailable; not downloaded).
* **FaceForensics / Deepfake (`datasets/faceforensics/`)**: **8,680** train samples + **2,172** val samples (`10,852` total).
* **Celeb-DF v2 (`datasets/celebdf/`)**: **0 samples** (official access pending).

## 2. Model & Pipeline Validation (CPU)
* **`DeepfakeDetector` (3-stream + Cross-Attention)** on 4 real samples from `datasets/faceforensics/train/`:
  * Forward + Backward Pass: **PASSED** (`loss = 0.7649`, finite gradients).
  * CPU Inference Latency (batch size 1, 10 runs): **396.38 ms/image** (recorded in [CPU_PERFORMANCE.json](file:///E:/GitHub/multi_feature_deepfake_detection/reports/CPU_PERFORMANCE.json)).
* **`AIImageDetector`**: Verified via core `pytest` suite (**26 passed, 0 failed**); real-data GenImage validation skipped because `datasets/genimage/` is empty.

## 3. Docker Resource Limits
* Configured `mem_limit: 5g` and `cpus: 4.0` in [docker-compose.yml](file:///E:/GitHub/multi_feature_deepfake_detection/docker-compose.yml) for an 8 GB RAM Windows 11 laptop.
