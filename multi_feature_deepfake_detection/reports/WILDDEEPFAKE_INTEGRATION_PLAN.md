# WildDeepfake Integration Plan

1. **Adapter**: Use `collect_binary_folder_samples()` (or a sequence-grouped wrapper) to map `real_train`/`fake_train` -> `train`/`val` (split by sequence ID) and `real_test`/`fake_test` -> `test`.
2. **Architecture**: Keep `DeepfakeDetector` (`ResidualStream`, `FrequencyStream`, `ContentStream`, `CrossMultiHeadAttentionFusion`, `classifier`) 100% unchanged.
3. **Next Action**: Download WildDeepfake into `datasets/wilddeepfake/` when ready, verify sequence counts, and run Track B training.
