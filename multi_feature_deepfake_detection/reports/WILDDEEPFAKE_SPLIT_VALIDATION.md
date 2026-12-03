# WildDeepfake Split Validation (Track B)

* **Official Train Partition** (`real_train`: `14` seq / `4,270` imgs; `fake_train`: `22` seq / `2,663` imgs): Split by **sequence ID** (`val_ratio=0.15`, `seed=42`) into disjoint `train` and `val` subsets.
* **Official Test Partition** (`real_test`: `26` seq / `2,936` imgs; `fake_test`: `6` seq / `1,387` imgs): Kept completely untouched.
* **Limitation**: Sequence-level separation is enforced, but identity-level and source-video-level independence are not claimed.
