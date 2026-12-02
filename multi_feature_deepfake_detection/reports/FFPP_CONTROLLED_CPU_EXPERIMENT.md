# FaceForensics++ Controlled CPU Experiment

* **Script**: [run_ffpp_controlled_cpu.ps1](file:///E:/GitHub/multi_feature_deepfake_detection/scripts/run_ffpp_controlled_cpu.ps1)
* **Configuration**: `DeepfakeDetector` (3-stream + Cross-Attention), `256` train (`128` real / `128` fake), `128` val (`64` real / `64` fake), `3` epochs, `patience=2`, `batch_size=16`, `seed=42`, CPU-only.
* **Output**: `reports/FFPP_CONTROLLED_CPU_RESULTS.json` (does not overwrite `results/paper_results.json`).

Run with:
```powershell
powershell -ExecutionPolicy Bypass -File multi_feature_deepfake_detection\scripts\run_ffpp_controlled_cpu.ps1
```
