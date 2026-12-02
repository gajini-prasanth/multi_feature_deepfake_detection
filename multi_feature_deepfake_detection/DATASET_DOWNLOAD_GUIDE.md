# Dataset Download & Preparation Guide

> **Note:** Do not download large datasets without verifying storage capacity and accepting each dataset's license terms.

## 1. GenImage (Track A: AI-Generated Image Detection)
- **Target Directory:** `datasets/genimage/{real,fake}/`
- **Source:** Official GenImage benchmark (GitHub / Baidu / Google Drive / Hugging Face mirrors).
- **License:** Research / academic use only (check ImageNet + generator-specific terms).
- **Storage Required:** ~25–50 GB (subset) or ~300+ GB (full).
- **Verification:**
  ```powershell
  python -c "from pathlib import Path; print('real:', len(list(Path('datasets/genimage/real').glob('*'))), 'fake:', len(list(Path('datasets/genimage/fake').glob('*'))))"
  ```

## 2. FaceForensics++ (Track B: Deepfake Face Detection)
- **Target Directory:** `datasets/faceforensics/{train,val}/{real,fake}/`
- **Current Status:** Already populated (`train`: 4,340 real + 4,340 fake; `val`: 1,086 real + 1,086 fake).
- **Source:** FaceForensics++ official request form (`https://github.com/ondyari/FaceForensics`).
- **License:** FaceForensics++ Terms of Use (non-commercial research).

## 3. Celeb-DF v2 (Cross-Dataset Evaluation)
- **Target Directory:** `datasets/celebdf/{real,fake}/`
- **Source:** Celeb-DF v2 official repository (`https://github.com/yuezunli/celeb-deepfakeforensics`).
- **License:** Research-only license agreement.
- **Storage Required:** ~10–15 GB (videos/extracted frames).
