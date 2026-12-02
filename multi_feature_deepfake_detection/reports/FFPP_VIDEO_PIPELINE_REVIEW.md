# FaceForensics++ Video Pipeline Review

1. **Original Videos Availability**: **Not available** locally (`datasets/faceforensics/` contains only flat `.jpg` images from `references/Deepfake/`, no `.mp4` videos or official FF++ split JSONs).
2. **Pipeline Inspection** ([video_processor.py](file:///E:/GitHub/multi_feature_deepfake_detection/data/video_processor.py)):
   * `split_videos_without_leakage(video_items, train_ratio=0.7, val_ratio=0.15, seed=42)` shuffles and splits video-level `(video_path, label)` tuples into disjoint `train`/`val`/`test` lists before `extract_frames_and_faces()` extracts 16 frames per video.
   * **Unit Test**: Verified in `tests/data/test_dataset_edge_cases.py::test_video_split_prevents_leakage`.
3. **Blocker for Publication-Grade Track B**: Authorized raw FaceForensics++ videos (`.mp4`) and official split files must be downloaded via `https://github.com/ondyari/FaceForensics` before leakage-free video-level splits can be validated on real data.
