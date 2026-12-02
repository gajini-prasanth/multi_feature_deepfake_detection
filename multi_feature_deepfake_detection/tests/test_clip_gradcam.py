import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explainability.gradcam import CLIPViTGradCAM, overlay_heatmap
from models.pretrained_model_manager import PretrainedModelManager


def test_clip_gradcam_3_real_3_fake():
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "gradcam_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_a, _ = PretrainedModelManager.load_track_a("cpu")
    proc_a = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
    model_b, _ = PretrainedModelManager.load_track_b("cpu")

    samples = [("real", i) for i in range(3)] + [("fake", i) for i in range(3)]
    for label, idx in samples:
        arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr)

        # Track A Grad-CAM
        cam_a = CLIPViTGradCAM(model_a, layer_indices=(5, 11, 23))
        res_a = cam_a.generate(
            pil_img,
            lambda img: model_a.fc(
                model_a.backbone(pixel_values=proc_a(images=img, return_tensors="pt")["pixel_values"]).image_embeds
            ).squeeze(),
        )
        cam_a.close()
        assert res_a["combined_cam"].shape == (224, 224)
        cv2.imwrite(str(out_dir / f"track_a_{label}_{idx}_combined.png"), cv2.cvtColor(overlay_heatmap(arr, res_a["combined_cam"]), cv2.COLOR_RGB2BGR))

        # Track B Grad-CAM
        cam_b = CLIPViTGradCAM(model_b, layer_indices=(2, 5, 11))

        def logit_b(img):
            gray = np.asarray(img.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
            t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
            fft = torch.fft.fft2(t, norm="ortho")
            cin = torch.cat([fft.real, fft.imag], dim=1)
            return model_b.classifier(model_b.backbone(pixel_values=cin).pooler_output)[0, 1]

        res_b = cam_b.generate(pil_img, logit_b)
        cam_b.close()
        assert res_b["combined_cam"].shape == (224, 224)
        cv2.imwrite(str(out_dir / f"track_b_{label}_{idx}_combined.png"), cv2.cvtColor(overlay_heatmap(arr, res_b["combined_cam"]), cv2.COLOR_RGB2BGR))
