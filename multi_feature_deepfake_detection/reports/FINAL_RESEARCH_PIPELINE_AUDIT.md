# Final Research Pipeline Audit

* **Architecture Preserved**: `AIImageDetector` (Track A) and `DeepfakeDetector` (Track B) with SRM Residual, 2D FFT/DCT Frequency, Bayar/Sobel Content, 2-layer Cross Multi-Head Attention, binary head, and `MultiStreamGradCAM`.
* **Standardized Configuration**: [config.yaml](file:///E:/GitHub/multi_feature_deepfake_detection/configs/config.yaml) & [wildfake_experiment.yaml](file:///E:/GitHub/multi_feature_deepfake_detection/configs/wildfake_experiment.yaml) (`seeds=[42, 123, 2025]`, `AdamW lr=1e-4`, `wd=1e-4`, `batch_size=32`, `epochs=30`, `dropout=0.3`, `contrastive_weight=0.1`, `temperature=0.07`).
* **Streamlit UI**: Model Readiness Dashboard removed; Demonstration Mode (Smoke-Test) and Research Inference Mode remain strictly separated via [checkpoint_manager.py](file:///E:/GitHub/multi_feature_deepfake_detection/models/checkpoint_manager.py).
