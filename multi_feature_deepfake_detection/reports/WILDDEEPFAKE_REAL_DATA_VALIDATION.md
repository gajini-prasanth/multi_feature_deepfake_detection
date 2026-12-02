# WildDeepfake Real-Data Validation & CPU Smoke Training

> [!NOTE]
> This is a **2-epoch CPU smoke experiment** (`32` train, `16` val, `seed=42`), **not** a final research result. The official `test` partition was kept completely untouched.

* **Duration**: `73.91 s` on CPU
* **Checkpoint Save & Resume**: `best_model.pt` and `last_checkpoint.pt` saved; `load_checkpoint` returned `resume_next_epoch = 3`.
* **Training Loss**: `0.5816` (Epoch 1) → `0.2938` (Epoch 2).
* **Validation Metrics (16 samples, `best_model.pt`)**: Accuracy `0.5625`, Precision `0.5333`, Recall `1.0000`, F1 `0.6957`, ROC-AUC `1.0000`.
* **Results JSON**: [WILDDEEPFAKE_CPU_SMOKE_RESULTS.json](file:///E:/GitHub/multi_feature_deepfake_detection/reports/WILDDEEPFAKE_CPU_SMOKE_RESULTS.json).
