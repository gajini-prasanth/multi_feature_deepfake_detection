# Track A Research Readiness Audit

## 1. Verified Items
* **Dataset**: `buxtcodes/WildFake-Sample` (`30,000` records: `10,500` Real, `19,500` Fake) with verified `category` label mapping (`Real=0`, others=`1`) and `group` metadata.
* **Model**: `AIImageDetector` (SRM Residual + 2D FFT/DCT Frequency + Bayar/Sobel Content + 2-layer Cross Multi-Head Attention + BCE/SupCon head, `224×224` RGB).
* **Configuration**: [wildfake_experiment.yaml](file:///E:/GitHub/multi_feature_deepfake_detection/configs/wildfake_experiment.yaml) (`seeds=[42, 123, 2025]`, `epochs=30`, `AdamW lr=1e-4`, `wd=1e-4`, `batch_size=32`, `dropout=0.3`, `contrastive_weight=0.1`, `temperature=0.07`, `use_amp=true`).
* **CPU Smoke Test**: Passed (`97.74 s`, `2` epochs, `batch_size=4`, `seed=42`, checkpoint resume verified).

## 2. Unverified / Hardware Requirement
* **Full 30-epoch × 3-seed training** is **not** executed (requires a CUDA GPU; CPU would take ~750 hours).
* **Identity / source-video independence** is not claimed beyond `group`-level separation.
