# Recommended Track B Dataset Plan

1. **Primary Choice**: **WildDeepfake** (`https://github.com/xingjunm/wild-deepfake`) — fits within `90.34 GB` free disk, no access form required, and maps directly to `DeepfakeDetector` (`224x224` RGB) without modifying any stream or fusion layer.
2. **Leakage & Split Handling**: Use WildDeepfake's official `train` and `test` sequence folders, and split `train` by **sequence ID** into `train`/`val` so frames from the same sequence never appear in both.
3. **Fallback / Paper Protocol**: Keep FaceForensics++ + Celeb-DF v2 as the primary IEEE paper Track B benchmark once author-approved access is granted.
