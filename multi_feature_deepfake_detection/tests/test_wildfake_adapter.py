import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.augmentation import get_val_transforms
from data.wildfake_adapter import WildFakeSampleDataset
from models.ai_image_detector import AIImageDetector


def test_wildfake_adapter_and_ai_detector():
    samples = [
        (Image.new("RGB", (300, 300), (100, 100, 100)), 0),
        (Image.new("RGB", (128, 128), (200, 50, 50)), 1),
    ]
    ds = WildFakeSampleDataset(samples, transform=get_val_transforms(224))
    xb = torch.stack([ds[0][0], ds[1][0]])
    yb = torch.stack([ds[0][1], ds[1][1]])
    assert xb.shape == (2, 3, 224, 224)
    assert yb.tolist() == [0.0, 1.0]

    model = AIImageDetector(streams=["residual", "frequency", "content"], fusion_type="cross_attention")
    out = model(xb)
    assert out["logits"].shape == (2,)
