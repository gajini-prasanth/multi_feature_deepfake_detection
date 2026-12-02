# Dataset Access & Official Folder Layout Guide

All datasets must be obtained from their **official** sources under their respective licenses. Never use unofficial mirrors.

## 1. GenImage (Track A)
* **Official Page**: https://github.com/GenImage-Dataset/GenImage
* **Official Layout**: Each generator folder has `train/{ai,nature}` and `val/{ai,nature}`:
```text
datasets/genimage/<GeneratorName>/
├── train/
│   ├── ai/      -> mapped to fake/
│   └── nature/  -> mapped to real/
└── val/
    ├── ai/      -> mapped to fake/
    └── nature/  -> mapped to real/
```
* **Format Bias Note**: GenImage `nature` images are ImageNet JPEGs while many `ai` images are PNGs. Always run the format/size audit (`results/dataset_audit.json`) before training.

## 2. FaceForensics++ (Track B)
* **Official Page**: https://github.com/ondyari/FaceForensics
* **Access**: Submit the official Google Form linked in the README to receive `download-FaceForensics.py` credentials by email.
* **Expected Layout** (video-wise 70/15/15 split using `data/video_processor.py`):
```text
datasets/faceforensics/
├── train/{real,fake}/
├── val/{real,fake}/
└── test/{real,fake}/
```

## 3. Celeb-DF v2 (Track B Cross-Dataset)
* **Official Page**: https://github.com/yuezunli/celeb-deepfakeforensics
* **Access**: Submit the official access request form linked in the README.
* **Official Layout**:
```text
datasets/celebdf/
├── Celeb-real/
├── Celeb-synthesis/
├── YouTube-real/
└── List_of_testing_videos.txt
```
