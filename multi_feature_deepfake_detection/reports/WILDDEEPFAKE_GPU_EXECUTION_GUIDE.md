# WildDeepfake GPU Execution Guide (Google Colab T4)

1. Upload `datasets/wilddeepfake/` to Google Drive (`/content/drive/MyDrive/datasets/wilddeepfake`).
2. Open [wilddeepfake_gpu_training.ipynb](file:///E:/GitHub/multi_feature_deepfake_detection/notebooks/wilddeepfake_gpu_training.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**).
3. Run the cells to execute [run_wilddeepfake_gpu.py](file:///E:/GitHub/multi_feature_deepfake_detection/scripts/run_wilddeepfake_gpu.py) across seeds `42`, `123`, and `2025`.
4. Results are saved after every seed to `results/wilddeepfake_controlled_results.json` with epoch-level resume via `checkpoints/wilddeepfake_seed<seed>/last_checkpoint.pt`.
