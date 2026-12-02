import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.augmentation import get_val_transforms
from data.dataset_loader import ImageForensicsDataset
from data.wilddeepfake_adapter import split_wilddeepfake_sequences
from models.deepfake_detector import DeepfakeDetector


def test_wilddeepfake_adapter_and_model(tmp_path):
    for split, cls_label in [("real_train", 0), ("fake_train", 1), ("real_test", 0), ("fake_test", 1)]:
        for seq in ("seq_01", "seq_02"):
            d = tmp_path / split / seq
            d.mkdir(parents=True)
            cv2.imwrite(str(d / "001.png"), np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))

    splits = split_wilddeepfake_sequences(str(tmp_path), val_ratio=0.5, seed=42)
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) == 4

    tr_paths = {p for p, _ in splits["train"]}
    va_paths = {p for p, _ in splits["val"]}
    te_paths = {p for p, _ in splits["test"]}
    assert tr_paths.isdisjoint(va_paths)
    assert tr_paths.isdisjoint(te_paths)
    assert va_paths.isdisjoint(te_paths)

    ds = ImageForensicsDataset(splits["train"], transform=get_val_transforms(224))
    xb = torch.stack([ds[0][0], ds[1][0]])
    model = DeepfakeDetector(streams=["residual", "frequency", "content"], fusion_type="cross_attention")
    out = model(xb)
    assert out["logits"].shape == (2,)
