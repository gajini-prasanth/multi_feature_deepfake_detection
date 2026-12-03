# WildFake-Sample Label Mapping Audit

* **Source**: `buxtcodes/WildFake-Sample` (`manifest.csv`: `30,000` rows, `8` columns: `['split', 'group', 'category', 'source_zip', 'source_path', 'local_path', 'width', 'height']`).
* **Verified Label Column (`category`)**:
  * `Real`: **10,500** images → **label `0`**
  * `Diffusion_based` (`12,000`) + `GAN_based` (`4,500`) + `Other_based` (`3,000`) = **19,500** images → **label `1`**
* **Verified Group Column (`group`)**:
  * Identifies the source/generator collection (e.g., `afhq`, `celebahq`, `church`, `ffhq`, `imagenet`, `laion5b` for Real; `BigGAN`, `starGAN`, `styleGAN`, `DF-GAN`, etc. for Fake).
  * Used for group-aware train/val splitting (not as the binary label).
