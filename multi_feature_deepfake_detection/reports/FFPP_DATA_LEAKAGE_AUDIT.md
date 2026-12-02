# FaceForensics++ Data Leakage Audit

* **Dataset**: `datasets/faceforensics/` (`8,680` train, `2,172` val — 80/20 split, seed `42`).
* **Class Balance**: Train = `4,340` real / `4,340` fake; Val = `1,086` real / `1,086` fake.
* **SHA-256 Exact-Duplicate Check**: `0` overlapping files between `train` and `val` subsets.
* **Source-Video Metadata Limitation**: The images in `datasets/faceforensics/` were sourced from `references/Deepfake/{real,fake}/` (`real_00000.jpg`..`real_05425.jpg`, `fake_00000.jpg`..`fake_05425.jpg`), which is a flat image collection without source-video IDs. **Therefore, source-video leakage cannot be ruled out** for this local split; true video-level separation requires raw FaceForensics++ videos processed via `data/video_processor.py` (`split_videos_without_leakage`).
