# Training Reproducibility Report

* **Seeding**: Implemented `set_seed(seed)` and `seed_worker(worker_id)` in [reproducibility.py](file:///E:/GitHub/multi_feature_deepfake_detection/training/reproducibility.py) covering Python `random`, `numpy`, `torch`, `torch.cuda`, and `cudnn.deterministic`.
* **Checkpointing**: `Trainer` saves `best_model.pt` and `last_checkpoint.pt` (model, optimizer, scheduler, epoch, `best_val_loss`) with resume support.
* **Hardware**: Local laptop is CPU-only (Intel i7-8650U, 8 GB RAM); full 3-seed × 30-epoch training is prepared for CUDA GPU and not launched locally.
