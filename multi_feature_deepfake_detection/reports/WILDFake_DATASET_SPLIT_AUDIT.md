# WildFake-Sample Dataset Split Audit

* **Total Records (`manifest.csv`)**: `30,000` (`10,500` Real, `19,500` Fake).
* **Proposed Group-Aware Split**:
  * Partition by `group` (so no `group` appears in more than one split):
    * **Real groups** (`afhq`, `celebahq`, `church`, `ffhq`, `imagenet`, `laion5b` — 1,750 each): e.g., 4 groups (`7,000`) Train, 1 group (`1,750`) Val, 1 group (`1,750`) Test.
    * **Fake groups** (`BigGAN`, `starGAN`, `styleGAN`, `DF-GAN`, etc.): partitioned proportionally by `group` into Train / Val / Test.
* **Limitation**: Group-level separation prevents same-generator/collection leakage, but does not guarantee identity or source-image independence across distinct public datasets.
