# WildDeepfake Controlled Experiment — CPU Runtime Blocker

* **Script**: [run_wilddeepfake_controlled.ps1](file:///E:/GitHub/multi_feature_deepfake_detection/scripts/run_wilddeepfake_controlled.ps1) (`seeds = [42, 123, 2025]`, `epochs = 10`, `patience = 3`, `batch_size = 16`).
* **CPU Runtime Estimate**: Based on the measured 2-epoch CPU smoke test (`73.91 s` for `48` images), running all `6,933` training images × `10` epochs × `3` seeds on CPU would require **~44 hours**.
* **Status**: Stopped safely without reducing the configuration or fabricating results. Run `scripts/run_wilddeepfake_controlled.ps1` on a GPU environment (or Colab T4) to generate `results/wilddeepfake_controlled_results.json`.
