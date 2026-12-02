# Experiment Failures and Missing Data

1. **Missing Datasets**:
   * `datasets/genimage/` is empty (`genimage_ready: false`).
   * `datasets/celebdf/` is empty (`celebdf.ready: false`).
   * `datasets/faceforensics/test/` is empty.
2. **Missing Colab Outputs**:
   * `results/smoke_results.json` has not been generated.
   * `results/paper_results.json` contains only Table III (no `table_iv`, `table_v`, `table_vi`, or `table_vii` keys).
   * `checkpoints/full/` does not exist (`0 / 30` Track A checkpoints).
