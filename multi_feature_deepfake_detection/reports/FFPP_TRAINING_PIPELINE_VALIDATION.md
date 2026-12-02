# FaceForensics++ CPU Training Pipeline Validation

> [!NOTE]
> This is a **CPU pipeline smoke experiment** (32 train, 16 val, 2 epochs), **not** a final research experiment.

* **Model**: `DeepfakeDetector` (3-stream + Cross-Attention)
* **Duration**: `75.55 s` on CPU
* **Training Loss**: `0.7218` (Epoch 1) → `0.6775` (Epoch 2)
* **Validation Metrics (16 samples, `best_model.pt`)**:
  * Accuracy: `0.5000`
  * Precision: `0.5000`
  * Recall: `1.0000`
  * F1-Score: `0.6667`
  * ROC-AUC: `0.7656`
* **Checkpoint Recovery**: `checkpoints/ffpp_cpu_smoke/best_model.pt` saved and reloaded cleanly; `results/paper_results.json` untouched.
* **Full Results**: [FFPP_CPU_SMOKE_RESULTS.json](file:///E:/GitHub/multi_feature_deepfake_detection/reports/FFPP_CPU_SMOKE_RESULTS.json).
