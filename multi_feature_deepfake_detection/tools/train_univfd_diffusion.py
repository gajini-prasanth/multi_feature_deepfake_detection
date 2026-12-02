import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torchvision import transforms
from transformers import CLIPVisionModelWithProjection

ROOT = Path(r"E:\GitHub\multi_feature_deepfake_detection")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    eval_hashes = set()
    for p in (ROOT / "eval_set").rglob("*"):
        if p.is_file():
            eval_hashes.add(sha256_bytes(p.read_bytes()))

    ds_name = "Hemg/AI-Generated-vs-Real-Images-Datasets"
    ds = load_dataset(ds_name, split="train", streaming=True)
    first = next(iter(ds))
    print("Dataset keys:", list(first.keys()), "| label mapping: 0=Real, 1=Fake")

    real_dir = ROOT / "data" / "train" / "real"
    fake_dir = ROOT / "data" / "train" / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(ds_name, split="train", streaming=True)
    r_cnt = len(list(real_dir.glob("*")))
    f_cnt = len(list(fake_dir.glob("*")))
    target = 5000
    print(f"Resuming from real={r_cnt}, fake={f_cnt} (target={target} per class)")
    skipped_dup = 0
    stats = {0: {"formats": Counter(), "widths": [], "heights": []}, 1: {"formats": Counter(), "widths": [], "heights": []}}
    samples = [(p, 0) for p in sorted(real_dir.glob("*"))] + [(p, 1) for p in sorted(fake_dir.glob("*"))]

    for row in ds:
        lbl = int(row["label"])
        if (lbl == 0 and r_cnt >= target) or (lbl == 1 and f_cnt >= target):
            if r_cnt >= target and f_cnt >= target:
                break
            continue
        img: Image.Image = row["image"]
        fmt = (img.format or "PNG").upper()
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG" if fmt not in ("JPEG", "JPG", "PNG") else fmt)
        raw = buf.getvalue()
        if sha256_bytes(raw) in eval_hashes:
            skipped_dup += 1
            continue

        ext = "jpg" if fmt in ("JPEG", "JPG") else "png"
        out_dir = real_dir if lbl == 0 else fake_dir
        idx = r_cnt if lbl == 0 else f_cnt
        out_path = out_dir / f"{'real' if lbl == 0 else 'fake'}_{idx:05d}.{ext}"
        out_path.write_bytes(raw)

        stats[lbl]["formats"][ext] += 1
        stats[lbl]["widths"].append(img.width)
        stats[lbl]["heights"].append(img.height)
        samples.append((out_path, lbl))

        if lbl == 0:
            r_cnt += 1
        else:
            f_cnt += 1

    print(f"Saved real={r_cnt}, fake={f_cnt}, skipped_eval_duplicates={skipped_dup}")
    for lbl, name in [(0, "Real"), (1, "Fake")]:
        print(
            f"{name}: formats={dict(stats[lbl]['formats'])}, "
            f"W_mean={np.mean(stats[lbl]['widths']):.1f}, H_mean={np.mean(stats[lbl]['heights']):.1f}"
        )

    manifest = {
        "dataset": ds_name,
        "license": "See Hugging Face dataset card",
        "label_mapping": {"0": "Real", "1": "Fake"},
        "counts": {"real": r_cnt, "fake": f_cnt},
    }
    (ROOT / "data" / "train" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tf = transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])

    def aug_load(p: Path) -> torch.Tensor:
        im = Image.open(p).convert("RGB")
        if random.random() < 0.5:
            b = io.BytesIO()
            im.save(b, format="JPEG", quality=random.randint(60, 95))
            im = Image.open(b).convert("RGB")
        if random.random() < 0.5:
            s = random.randint(160, 320)
            im = im.resize((s, s), Image.BICUBIC)
        if im.width < 224 or im.height < 224:
            im = im.resize((max(im.width, 224), max(im.height, 224)), Image.BICUBIC)
        return tf(im)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()

    X, y = [], []
    with torch.inference_mode():
        for i in range(0, len(samples), 32):
            batch = samples[i : i + 32]
            px = torch.stack([aug_load(p) for p, _ in batch]).to(device)
            emb = backbone(pixel_values=px).image_embeds.cpu().numpy()
            X.append(emb)
            y.extend([lbl for _, lbl in batch])

    X = np.concatenate(X, axis=0)
    y = np.array(y)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(X_tr, y_tr)
    va_prob = clf.predict_proba(X_va)[:, 1]
    va_acc = accuracy_score(y_va, (va_prob >= 0.5).astype(int))
    va_auc = roc_auc_score(y_va, va_prob)
    print(f"Validation Accuracy: {va_acc:.4f} | Validation ROC-AUC: {va_auc:.4f}")

    out_head = ROOT / "models" / "pretrained" / "univfd_diffusion" / "fc_weights.pth"
    out_head.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weight": torch.tensor(clf.coef_, dtype=torch.float32), "bias": torch.tensor(clf.intercept_, dtype=torch.float32)},
        out_head,
    )

    sm_path = ROOT / "checkpoints" / "source_manifest.json"
    sm = json.loads(sm_path.read_text(encoding="utf-8")) if sm_path.exists() else {}
    sm["track_a_diffusion"] = {
        "name": "UnivFD Diffusion Head (CLIP ViT-L/14)",
        "source": ds_name,
        "weights_path": str(out_head),
        "sha256": sha256_bytes(out_head.read_bytes()),
        "val_accuracy": round(float(va_acc), 4),
        "val_roc_auc": round(float(va_auc), 4),
    }
    sm_path.write_text(json.dumps(sm, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
