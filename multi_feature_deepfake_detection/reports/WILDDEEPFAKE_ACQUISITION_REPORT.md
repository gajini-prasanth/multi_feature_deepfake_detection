# WildDeepfake Acquisition & Integration Report

* **Adapter**: Implemented `split_wilddeepfake_sequences()` in [wilddeepfake_adapter.py](file:///E:/GitHub/multi_feature_deepfake_detection/data/wilddeepfake_adapter.py), preserving sequence-level separation across `train`, `val`, and `test`.
* **Dataset Status**: `datasets/wilddeepfake/` is not yet downloaded locally (~6 GB compressed).
* **Integration Test**: [test_wilddeepfake_adapter.py](file:///E:/GitHub/multi_feature_deepfake_detection/tests/test_wilddeepfake_adapter.py) verifies sequence-level split disjointness, `224×224` RGB loading, and `DeepfakeDetector` forward pass.
* **Reproducible Download & Training Command**:
  1. Download WildDeepfake from `https://github.com/xingjunm/wild-deepfake` into `datasets/wilddeepfake/{real_train,fake_train,real_test,fake_test}/`.
  2. Run `split_wilddeepfake_sequences('datasets/wilddeepfake')` and train `DeepfakeDetector` via `training/trainer.py`.
