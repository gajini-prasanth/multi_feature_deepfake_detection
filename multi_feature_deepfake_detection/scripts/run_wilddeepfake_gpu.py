import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.augmentation import get_train_transforms, get_val_transforms
from data.dataset_loader import create_dataloaders
from data.wilddeepfake_adapter import split_wilddeepfake_sequences
from evaluation.metrics import compute_all_metrics
from models.deepfake_detector import DeepfakeDetector
from training.losses import CombinedForensicLoss
from training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="WildDeepfake GPU/CPU Controlled 3-Seed Training")
    parser.add_argument("--data-dir", type=str, default="datasets/wilddeepfake")
    parser.add_argument("--results-file", type=str, default="results/wilddeepfake_controlled_results.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"Device: {device} ({gpu_name}) | AMP: {use_amp}")

    splits = split_wilddeepfake_sequences(args.data_dir, val_ratio=0.15, seed=42)
    assert splits["train"] and splits["val"], f"WildDeepfake train/val empty in {args.data_dir}"

    results_path = PROJECT_ROOT / args.results_file
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    results["env"] = {"torch": torch.__version__, "device": str(device), "gpu": gpu_name, "amp": use_amp}
    results.setdefault("runs", {})

    for seed in (42, 123, 2025):
        skey = str(seed)
        if skey in results["runs"]:
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr_l, va_l = create_dataloaders(
            splits["train"], splits["val"], get_train_transforms(224), get_val_transforms(224),
            batch_size=args.batch_size, num_workers=args.num_workers,
        )
        model = DeepfakeDetector(streams=["residual", "frequency", "content"], fusion_type="cross_attention")
        ckpt_dir = PROJECT_ROOT / "checkpoints" / f"wilddeepfake_seed{seed}"
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        trn = Trainer(model, CombinedForensicLoss(), opt, scheduler=sched, checkpoint_dir=str(ckpt_dir), use_amp=use_amp)
        start_ep = trn.load_checkpoint(ckpt_dir / "last_checkpoint.pt") if (ckpt_dir / "last_checkpoint.pt").exists() else 1

        t0 = time.perf_counter()
        hist = trn.fit(tr_l, va_l, epochs=args.epochs, start_epoch=start_ep, patience=args.patience)
        dur = time.perf_counter() - t0

        model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location=device)["model_state_dict"])
        model.eval()
        yt, yp = [], []
        with torch.inference_mode():
            for xb, yb in va_l:
                yp.extend(torch.sigmoid(model(xb.to(device))["logits"]).cpu().numpy().tolist())
                yt.extend(yb.numpy().tolist())
        results["runs"][skey] = {
            "duration_sec": round(dur, 2),
            "history": hist,
            "val_metrics": compute_all_metrics(yt, yp, threshold=0.5),
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Seed {seed} complete in {dur:.1f}s | Val AUC={results['runs'][skey]['val_metrics']['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
