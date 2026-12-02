# WildDeepfake Partial Validation Report

* **Sequence-Level Separation**: Official `train` (`36` sequences) and `test` (`32` sequences) folders are strictly disjoint.
* **Limitation**: Source-video and identity-level separation across sequences remain unverified without external identity metadata.
* **Model Compatibility**: Ready for `DeepfakeDetector` via `data/wilddeepfake_adapter.py` (`split_wilddeepfake_sequences`).
