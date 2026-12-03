# WildFake-Sample Balanced CPU Smoke Test Report

> [!NOTE]
> This is a **2-epoch CPU smoke test** (`16` real + `16` fake train, `8` real + `8` fake val, `batch_size=4`, `seed=42`), **not** a final research result.

* **Label Mapping**: `category == 'Real'` → `0`; `Diffusion_based` / `GAN_based` / `Other_based` → `1`.
* **Memory Fix**: `ParquetFile.iter_batches(batch_size=16)` streamed balanced shards within 8 GB RAM.
* **Duration**: `97.74 s` on CPU.
* **Checkpoint Resume**: `load_checkpoint` returned `resume_next_epoch = 3`.
* **Training History**:
  * Epoch 1: `train_loss = 0.4609`, `train_acc = 0.8125`, `val_loss = 0.6189`, `val_acc = 0.5625`
  * Epoch 2: `train_loss = 0.3985`, `train_acc = 0.8750`, `val_loss = 0.4995`, `val_acc = 0.6875`
* **Validation Metrics (`best_model.pt`, 16 balanced samples)**: Accuracy `0.6875`, Precision `0.6154`, Recall `1.0000`, F1 `0.7619`, ROC-AUC `0.8906`.
* **Results JSON**: [wildfake_training_results.json](file:///E:/GitHub/multi_feature_deepfake_detection/results/wildfake_training_results.json).
