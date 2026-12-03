# Checkpoint Diagnostic Report

## 1. Checkpoint Inventory
* `checkpoints/best_ai_detector.pt` (Track A full research): **Missing**
* `checkpoints/best_deepfake_detector.pt` (Track B full research): **Missing**
* `checkpoints/wildfake_cpu_smoke/best_model.pt` (Track A 2-epoch CPU smoke): **Present**
* `checkpoints/wilddeepfake_cpu_smoke/best_model.pt` (Track B 2-epoch CPU smoke): **Present**
* `checkpoints/ffpp_cpu_smoke/best_model.pt` (Track B 2-epoch CPU smoke): **Present**

## 2. Root Cause & Fix
* Full multi-seed GPU training has not been executed yet, so `best_ai_detector.pt` and `best_deepfake_detector.pt` do not exist.
* Updated [checkpoint_manager.py](file:///E:/GitHub/multi_feature_deepfake_detection/models/checkpoint_manager.py) to report `"Smoke-test checkpoint available"` when only smoke-test checkpoints exist, while keeping research inference disabled until full-training checkpoints are generated.
