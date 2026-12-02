# Dataset Readiness Report

## 1. Environment & Storage Status
* **Free Disk Space**: `90.34 GB`
* **Compute**: CPU-only (`torch 2.15.0+cpu`, `CUDA available: False`)
* **Estimated Storage Requirements**:
  * Full GenImage (all 8 generators, archives + extracted): **> 500 GB** (exceeds `90.34 GB` local free space — use a generator subset or Google Drive + Colab).
  * GenImage Subset (`10,000` train + `2,000` val + `2,000` test per class): **~15–25 GB** (fits comfortably in `90.34 GB`).
  * FaceForensics++ (c23) + Celeb-DF v2 (extracted frames): **~10–20 GB**.

## 2. Dataset Status
* **GenImage (Track A)**: `Not downloaded` (`genimage_ready: false`).
* **Celeb-DF v2 (Track B)**: `Official access pending` (`celebdf.ready: false`; missing `Celeb-real`, `Celeb-synthesis`, `YouTube-real`, `List_of_testing_videos.txt`).

## 3. Completed Tasks
* Resumable/safe dataset acquisition & manifest script ([tools/acquire_datasets.py](file:///E:/GitHub/multi_feature_deepfake_detection/tools/acquire_datasets.py)).
* Official dataset layout & access guide ([DATASETS.md](file:///E:/GitHub/multi_feature_deepfake_detection/DATASETS.md)).
* Google Colab T4 GPU training & evaluation notebook ([train_paper_experiments.ipynb](file:///E:/GitHub/multi_feature_deepfake_detection/train_paper_experiments.ipynb)).
* Automated dataset acquisition & loader tests ([tests/test_dataset_acquisition.py](file:///E:/GitHub/multi_feature_deepfake_detection/tests/test_dataset_acquisition.py), [tests/data/test_dataset_edge_cases.py](file:///E:/GitHub/multi_feature_deepfake_detection/tests/data/test_dataset_edge_cases.py)) — **4 passed**.

## 4. Pending Tasks & Exact Next Action
1. Download GenImage (or a subset) from `https://github.com/GenImage-Dataset/GenImage` into `datasets/genimage_raw/` and run `python tools/acquire_datasets.py`.
2. Obtain authorized Celeb-DF v2 access from `https://github.com/yuezunli/celeb-deepfakeforensics` and place it under `datasets/celebdf/`.
3. Run [train_paper_experiments.ipynb](file:///E:/GitHub/multi_feature_deepfake_detection/train_paper_experiments.ipynb) on Google Colab (T4 GPU) to generate `results/paper_results.json`.
