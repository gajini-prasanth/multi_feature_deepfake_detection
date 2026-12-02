import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.augmentation import get_train_transforms, get_val_transforms
from data.dataset_loader import ImageForensicsDataset, create_dataloaders
from evaluation.ablation import ABLATION_CONFIGS
from evaluation.metrics import compute_all_metrics
from evaluation.robustness import evaluate_robustness
from models.ai_image_detector import AIImageDetector
from training.losses import CombinedForensicLoss
from training.trainer import Trainer

GENERATOR_FOLDERS = {
    "BigGAN": ["BigGAN", "imagenet_ai_0419_biggan"],
    "GLIDE": ["GLIDE", "imagenet_glide"],
    "Midjourney": ["Midjourney", "imagenet_midjourney"],
    "SDv1.4": ["SDv1.4", "imagenet_ai_0419_sdv4"],
    "SDv1.5": ["SDv1.5", "imagenet_ai_0424_sdv5"],
    "ADM": ["ADM", "imagenet_ai_0508_adm"],
    "Wukong": ["Wukong", "imagenet_ai_0424_wukong"],
    "VQDM": ["VQDM", "imagenet_ai_0419_vqdm"],
}


def resolve_generators(raw_root: Path, requested: list[str], smoke: bool) -> dict[str, Path]:
    resolved = {}
    for name in requested:
        candidates = GENERATOR_FOLDERS.get(name, [name])
        found = next((raw_root / c for c in candidates if (raw_root / c).is_dir()), None)
        if found is not None:
            resolved[name] = found
        elif not smoke:
            raise RuntimeError(f"Missing generator {name} in {raw_root} (tried {candidates})")
    if not resolved:
        raise RuntimeError(f"No requested generators found in {raw_root}")
    print("Generators used:", {k: v.name for k, v in resolved.items()})
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Local runner for paper experiments (Tables IV-VI).")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tables", type=str, default="iv,v,vi")
    parser.add_argument("--generators", type=str, default=",".join(GENERATOR_FOLDERS.keys()))
    parser.add_argument("--genimage", type=str, default="datasets/genimage")
    parser.add_argument("--ffpp", type=str, default="datasets/faceforensics")
    parser.add_argument("--celebdf", type=str, default="datasets/celebdf")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| PyTorch:", torch.__version__)

    requested_gens = [g.strip() for g in args.generators.split(",") if g.strip()]
    resolved = resolve_generators(Path(args.genimage), requested_gens, smoke=args.smoke)

    train_n = 64 if args.smoke else 10000
    val_n = 32 if args.smoke else 2000
    test_n = 32 if args.smoke else 2000
    seeds = [42] if args.smoke else [42, 123, 2025]
    epochs = 1 if args.smoke else 15

    results_file = "smoke_results.json" if args.smoke else "paper_results.json"
    ckpt_sub = "smoke" if args.smoke else "full"
    results_path = PROJECT_ROOT / "results" / results_file
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    results["generators_used"] = list(resolved.keys())

    reals, fakes, by_gen = [], [], {}
    for gname, gdir in resolved.items():
        gr, gf = [], []
        for split in ("train", "val"):
            for scls, lbl in [("nature", 0), ("ai", 1)]:
                sub = gdir / split / scls
                if not sub.exists():
                    continue
                for f in sorted(sub.iterdir()):
                    if f.is_file():
                        (gr if lbl == 0 else gf).append((str(f), lbl, split))
        random.Random(42).shuffle(gr)
        random.Random(42).shuffle(gf)
        reals.extend(gr)
        fakes.extend(gf)
        by_gen[gname] = {"real": gr, "fake": gf}

    req = train_n + val_n + test_n
    assert len(reals) >= req and len(fakes) >= req, f"Need {req}/class, got real={len(reals)}, fake={len(fakes)}"
    random.Random(42).shuffle(reals)
    random.Random(42).shuffle(fakes)
    train_pool = [(p, l) for p, l, _ in reals[:train_n] + fakes[:train_n]]
    val_pool = [(p, l) for p, l, _ in reals[train_n : train_n + val_n] + fakes[train_n : train_n + val_n]]
    test_pool = [(p, l) for p, l, _ in reals[train_n + val_n : req] + fakes[train_n + val_n : req]]
    print(f"Splits: train={len(train_pool)}, val={len(val_pool)}, test={len(test_pool)}")

    tables = {t.strip().lower() for t in args.tables.split(",")}
    if "vii" not in tables:
        print("Table VII skipped (not requested / FF++ and Celeb-DF not downloaded).")

    if "iv" in tables:
        results.setdefault("table_iv", {})
        configs = ABLATION_CONFIGS + [{"name": "Exp4_ThreeStream_CrossAttn_SupCon", "streams": ["residual", "frequency", "content"], "fusion": "cross_attention", "supcon": True}]
        for cfg in configs:
            name, use_supcon = cfg["name"], cfg.get("supcon", False)
            for seed in seeds:
                rk = f"{name}_seed{seed}"
                if rk in results["table_iv"]:
                    continue
                torch.manual_seed(seed)
                np.random.seed(seed)
                tr_l, va_l = create_dataloaders(train_pool, val_pool, get_train_transforms(224), get_val_transforms(224), batch_size=32, num_workers=0)
                te_l = torch.utils.data.DataLoader(ImageForensicsDataset(test_pool, transform=get_val_transforms(224)), batch_size=32, num_workers=0)
                model = AIImageDetector(streams=cfg["streams"], fusion_type=cfg["fusion"]).to(device)
                ckpt_dir = PROJECT_ROOT / "checkpoints" / ckpt_sub / rk
                Trainer(model, CombinedForensicLoss(use_contrastive=use_supcon), torch.optim.AdamW(model.parameters(), lr=1e-4), checkpoint_dir=str(ckpt_dir), use_amp=torch.cuda.is_available(), use_contrastive=use_supcon).fit(tr_l, va_l, epochs=epochs)
                model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location=device)["model_state_dict"])
                model.eval()
                yt, yp = [], []
                with torch.inference_mode():
                    for xb, yb in te_l:
                        yp.extend(torch.sigmoid(model(xb.to(device))["logits"]).cpu().numpy().tolist())
                        yt.extend(yb.numpy().tolist())
                m = compute_all_metrics(yt, yp, threshold=0.5)
                results["table_iv"][rk] = m
                print(f"{rk}: Acc={m['accuracy']:.4f}, AUC={m['roc_auc']:.4f}")
                results_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
