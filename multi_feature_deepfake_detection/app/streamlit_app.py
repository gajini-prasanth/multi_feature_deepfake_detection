import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explainability.gradcam import CLIPViTGradCAM, overlay_heatmap
from models.pretrained_model_manager import PretrainedModelManager

UNIVFD_TRANSFORM = transforms.Compose([
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
])


st.set_page_config(page_title="Multi-Feature Deepfake & AI Image Detector", layout="wide")
st.title("Multi-Feature Deep Learning Forensic Detector")

task = st.sidebar.radio(
    "Select Detection Track",
    ["Track A: AI-Generated Image Detection", "Track B: Deepfake Face Detection"],
)
threshold = st.sidebar.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05)
uncertain_margin = st.sidebar.slider("Uncertain Margin (+/-)", 0.0, 0.25, 0.10, 0.05)


@st.cache_resource
def get_pretrained_model(track_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "Track A" in track_name:
        return PretrainedModelManager.load_track_a(device=device)
    return PretrainedModelManager.load_track_b(device=device)


try:
    model, meta = get_pretrained_model(task)
    st.sidebar.success(f"Loaded: {meta['name']}")
    st.sidebar.info(f"Source: {meta['source']} | Input: {meta['input_size']}")
except Exception as exc:
    st.error(f"Failed to load pretrained model: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")
    rgb_224 = np.asarray(pil_img.resize((224, 224)), dtype=np.uint8)
    fake_prob = model.predict_pil(pil_img)
    real_prob = 1.0 - fake_prob
    confidence = max(fake_prob, real_prob)

    if abs(fake_prob - threshold) < uncertain_margin:
        pred_label = "Uncertain"
    elif fake_prob >= threshold:
        pred_label = "Fake / Manipulated"
    else:
        pred_label = "Real / Authentic"

    st.subheader(f"Prediction: {pred_label} (Confidence: {confidence:.2%})")

    if "Track A" in task:
        cam_gen = CLIPViTGradCAM(model, layer_indices=(5, 11, 23))

        def logit_fn(img):
            w, h = img.size
            if w < 224 or h < 224:
                img = img.resize((max(w, 224), max(h, 224)), Image.BICUBIC)
            pv = UNIVFD_TRANSFORM(img).unsqueeze(0).to(next(model.parameters()).device)
            embeds = model.backbone(pixel_values=pv).image_embeds
            return model.fc(embeds).squeeze()
    else:
        cam_gen = CLIPViTGradCAM(model, layer_indices=(2, 5, 11))

        def logit_fn(img):
            gray = np.asarray(img.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
            t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
            fft = torch.fft.fft2(t, norm="ortho")
            cin = torch.cat([fft.real, fft.imag], dim=1).to(next(model.parameters()).device)
            pooled = model.backbone(pixel_values=cin).pooler_output
            return model.classifier(pooled)[0, 1]

    cam_res = cam_gen.generate(pil_img, logit_fn)
    cam_gen.close()

    cols = st.columns(5)
    cols[0].image(rgb_224, caption="Original (224x224)", use_container_width=True)
    cols[1].image(overlay_heatmap(rgb_224, cam_res["cams"]["early"]), caption="Early-layer Grad-CAM", use_container_width=True)
    cols[2].image(overlay_heatmap(rgb_224, cam_res["cams"]["middle"]), caption="Middle-layer Grad-CAM", use_container_width=True)
    cols[3].image(overlay_heatmap(rgb_224, cam_res["cams"]["last"]), caption="Last-layer Grad-CAM", use_container_width=True)
    cols[4].image(overlay_heatmap(rgb_224, cam_res["combined_cam"]), caption="Combined Grad-CAM", use_container_width=True)

    report = {
        "track": task,
        "model": meta["name"],
        "source": meta["source"],
        "prediction": pred_label,
        "confidence": round(confidence, 4),
        "fake_probability": round(fake_prob, 4),
        "threshold": threshold,
    }
    st.download_button(
        "Download Prediction Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name="prediction_report.json",
        mime="application/json",
    )
