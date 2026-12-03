# WildDeepfake Experiment Plan (Track B)

* **Dataset**: `datasets/wilddeepfake/` (`68` sequences, `11,256` images).
* **Model**: `DeepfakeDetector` (SRM Residual + 2D FFT/DCT Frequency + Bayar/Sobel Content + 2-layer Cross Multi-Head Attention + binary head, `224×224` RGB).
* **Configuration**: `seeds=[42, 123, 2025]`, `epochs=10`, `patience=3`, `batch_size=16` (GPU) / `4` (CPU smoke), `AdamW(lr=1e-4, weight_decay=1e-4)`.
* **Checkpoint Target**: `checkpoints/best_deepfake_detector.pt` (validated by `CheckpointManager`).
* **CPU Smoke Validation**: Passed (`73.91 s`, `2` epochs, `seed=42`, `resume_next_epoch=3`; see [WILDDEEPFAKE_CPU_SMOKE_RESULTS.json](file:///E:/GitHub/multi_feature_deepfake_detection/reports/WILDDEEPFAKE_CPU_SMOKE_RESULTS.json)).
