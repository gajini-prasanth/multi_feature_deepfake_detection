# WildDeepfake Split Integrity

* **Official Split**: Sequence-level `train` and `test` partitions (7,314 face sequences total).
* **Leakage Caveat**: WildDeepfake sequences are collected from the internet without guaranteed source-video IDs or identity labels across all sequences. Therefore, **sequence-level separation** is enforced, but **identity-level / source-video-level leakage cannot be strictly ruled out** without external identity clustering.
