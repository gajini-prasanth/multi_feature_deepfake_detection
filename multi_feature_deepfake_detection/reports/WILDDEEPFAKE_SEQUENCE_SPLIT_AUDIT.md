# WildDeepfake Sequence Split Audit

* **Official Train Partition**: `14` real sequences (`4,270` images) + `22` fake sequences (`2,663` images), split by **sequence ID** (`val_ratio=0.15`, `seed=42`) into disjoint `train` and `val` subsets.
* **Official Test Partition**: `26` real sequences (`2,936` images) + `6` fake sequences (`1,387` images) — kept completely untouched.
* **Limitation**: Sequence-level separation is enforced, but source-video and identity-level independence are not claimed.
