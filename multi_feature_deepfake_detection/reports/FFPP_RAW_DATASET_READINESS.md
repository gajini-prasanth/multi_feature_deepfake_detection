# FaceForensics++ Raw Dataset Readiness

* **Status**: **BLOCKED** — Authorized raw FaceForensics++ `.mp4` videos and official split JSONs are not present locally.
* **Free Disk Space**: `90.34 GB` (sufficient for `c23` subset extraction).
* **How to Unblock**:
  1. Submit the official access form at `https://github.com/ondyari/FaceForensics` to receive download credentials.
  2. Download `c23` videos using `references/FaceForensics/download-FaceForensics.py`.
  3. Run `data/video_processor.py` (`split_videos_without_leakage` + `extract_frames_and_faces`) to generate leakage-free `train`/`val`/`test` splits and manifests.
* **Test Suite**: `26 passed, 0 failed` (`scripts/run_local_tests.ps1`).
