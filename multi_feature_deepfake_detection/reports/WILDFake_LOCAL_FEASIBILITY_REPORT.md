# WildFake-Sample Local CPU Feasibility Report

* **Measured Smoke Throughput**: `97.74 s` for `32` train + `16` val images × `2` epochs (`batch_size=4`, CPU-only Intel i7-8650U, 8 GB RAM).
* **Extrapolated Full Training Time (`30,000` images, `30` epochs, `3` seeds)**:
  * Assuming linear scaling (~`1.02 s` per image per epoch): `30,000 × 30 × 3 ≈ 2,700,000 s` (**~750 hours / ~31 days** on CPU).
* **Storage**: `8.84 GB` compressed Parquet + ~`10–15 GB` extracted = ~`20–24 GB` (fits in `90.34 GB` free SSD).
* **Conclusion**: **30 epochs × 3 seeds is not practical on CPU-only hardware**; run full multi-seed training on a CUDA GPU while keeping the 3-stream architecture and hyperparameters unchanged.
