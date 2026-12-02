import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPImageProcessor, CLIPVisionModel, CLIPVisionModelWithProjection

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class UnivFDDetector(nn.Module):
    """Track A: UniversalFakeDetect (CLIP ViT-L/14 + pretrained fc_weights.pth)."""

    def __init__(self, fc_weights_path: Path) -> None:
        super().__init__()
        self.backbone = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14")
        self.transform = transforms.Compose([
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
        self.fc = nn.Linear(768, 1)
        state = torch.load(fc_weights_path, map_location="cpu")
        self.fc.load_state_dict(state, strict=True)
        self.eval()

    @torch.inference_mode()
    def predict_pil(self, image: Image.Image) -> float:
        w, h = image.size
        if w < 224 or h < 224:
            image = image.resize((max(w, 224), max(h, 224)), Image.BICUBIC)
        pixel_values = self.transform(image.convert("RGB")).unsqueeze(0).to(next(self.parameters()).device)
        embeds = self.backbone(pixel_values=pixel_values).image_embeds
        logits = self.fc(embeds).squeeze(-1)
        return float(torch.sigmoid(logits).item())


class HFImageDetector(nn.Module):
    """Hugging Face image-classification wrapper (e.g., Organika/sdxl-detector)."""

    def __init__(self, model_id: str = "Organika/sdxl-detector") -> None:
        super().__init__()
        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.eval()

    @torch.inference_mode()
    def predict_pil(self, image: Image.Image) -> float:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(next(self.parameters()).device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        # Map label 'artificial' / 'ai' / 'fake' -> index, fallback to index 1
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        fake_idx = next((i for i, lbl in id2label.items() if any(t in lbl for t in ("artificial", "fake", "ai"))), 1)
        return float(probs[fake_idx].item())


class MFFIDetector(nn.Module):
    """Track B: MFFI pretrained CLIP face forgery detector."""

    def __init__(self, weights_path: Path, backbone_name: str = "openai/clip-vit-base-patch16") -> None:
        super().__init__()
        self.backbone = CLIPVisionModel.from_pretrained(backbone_name)
        self.backbone.embeddings.patch_embedding = nn.Conv2d(2, 768, kernel_size=16, stride=16, bias=False)
        self.processor = CLIPImageProcessor.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden, 2),
        )

        sd = torch.load(weights_path, map_location="cpu")
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        self.load_state_dict(sd, strict=True)
        self.eval()

    @torch.inference_mode()
    def predict_pil(self, image: Image.Image) -> float:
        import numpy as np
        gray = np.asarray(image.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
        t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
        fft = torch.fft.fft2(t, norm="ortho")
        complex_in = torch.cat([fft.real, fft.imag], dim=1).to(next(self.parameters()).device)
        pooled = self.backbone(pixel_values=complex_in).pooler_output
        logits = self.classifier(pooled)
        return float(torch.softmax(logits, dim=-1)[0, 1].item())


class PretrainedModelManager:
    """Centralized manager for Track A (UnivFD) and Track B (MFFI) pretrained models."""

    UNIVFD_PATH = PROJECT_ROOT / "models" / "pretrained" / "univfd_diffusion" / "fc_weights.pth"
    MFFI_PATH = (
        PROJECT_ROOT / "models" / "pretrained" / "mffi" / "clip" / "complex" / "finetune" / "seed_42" / "weights" / "best.pth"
    )
    MANIFEST_PATH = PROJECT_ROOT / "checkpoints" / "source_manifest.json"

    @classmethod
    def write_manifest(cls) -> Dict[str, object]:
        manifest = {
            "track_a": {
                "name": "UniversalFakeDetect (UnivFD)",
                "source": "https://github.com/WisconsinAIVision/UniversalFakeDetect",
                "backbone": "openai/clip-vit-large-patch14",
                "weights_path": str(cls.UNIVFD_PATH),
                "sha256": sha256_file(cls.UNIVFD_PATH) if cls.UNIVFD_PATH.exists() else None,
            },
            "track_b": {
                "name": "MFFI (clip/complex/finetune/seed_42)",
                "source": "https://huggingface.co/lucasoc/MFFI-Models",
                "backbone": "openai/clip-vit-base-patch16",
                "weights_path": str(cls.MFFI_PATH),
                "sha256": sha256_file(cls.MFFI_PATH) if cls.MFFI_PATH.exists() else None,
            },
        }
        cls.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        cls.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    @classmethod
    def load_track_a(cls, device: str = "cpu") -> Tuple[UnivFDDetector, Dict[str, object]]:
        if not cls.UNIVFD_PATH.exists():
            raise FileNotFoundError(f"Missing UnivFD weights at {cls.UNIVFD_PATH}")
        model = UnivFDDetector(cls.UNIVFD_PATH).to(device)
        meta = {
            "name": "UniversalFakeDetect (CLIP ViT-L/14)",
            "source": "WisconsinAIVision/UniversalFakeDetect",
            "input_size": "224x224 RGB",
        }
        return model, meta

    @classmethod
    def load_track_b(cls, device: str = "cpu") -> Tuple[MFFIDetector, Dict[str, object]]:
        if not cls.MFFI_PATH.exists():
            raise FileNotFoundError(f"Missing MFFI weights at {cls.MFFI_PATH}")
        model = MFFIDetector(cls.MFFI_PATH).to(device)
        meta = {
            "name": "MFFI Face Forgery Detector (CLIP)",
            "source": "lucasoc/MFFI-Models",
            "input_size": "224x224 RGB",
        }
        return model, meta
