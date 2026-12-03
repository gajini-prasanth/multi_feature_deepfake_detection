import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.augmentation import get_val_transforms
from explainability.gradcam import MultiStreamGradCAM, overlay_heatmap
from models.checkpoint_manager import CheckpointManager, DEFAULT_CHECKPOINTS


st.set_page_config(page_title="Multi-Feature Deepfake & AI Image Detector", layout="wide")
st.title("Multi-Feature Deep Learning Forensic Detector")


@st.cache_resource
def get_status(track_key: str, custom_path: str, demo_mode: bool = False):
    if demo_mode:
        return CheckpointManager.load_smoke_for_demo(track_key, map_location="cpu")
    return CheckpointManager.load_and_validate(track_key, custom_path=custom_path, map_location="cpu")


mode = st.sidebar.radio("Application Mode", ["Demonstration Mode (Smoke-Test)", "Research Inference Mode"])
demo_mode = "Demonstration" in mode
task = st.sidebar.radio(
    "Select Detection Track",
    ["Track A: AI-Generated Image Detection", "Track B: Deepfake Face Detection"],
)
track_key = "track_a" if "Track A" in task else "track_b"
ckpt_input = st.sidebar.text_input("Checkpoint Path", value=str(DEFAULT_CHECKPOINTS[track_key]))
threshold = st.sidebar.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05)
uncertain_margin = st.sidebar.slider("Uncertain Margin (+/-)", 0.0, 0.25, 0.10, 0.05)

active = get_status(track_key, ckpt_input, demo_mode)
if not active.ready:
    st.error(f"{active.status}: {active.message}")
    st.stop()

st.sidebar.success(f"Status: {active.status} | SHA-256: `{active.sha256[:12]}...`")
uploaded = st.file_uploader("Upload an image (JPG, JPEG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Unsupported or corrupted image file.")
        st.stop()

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    tensor = get_val_transforms(224)(image=rgb_224)["image"].unsqueeze(0)

    with torch.inference_mode():
        raw_logit = float(active.model(tensor)["logits"].item())
        fake_prob = float(torch.sigmoid(torch.tensor(raw_logit)).item())
    real_prob = 1.0 - fake_prob
    confidence = max(fake_prob, real_prob)

    if abs(fake_prob - threshold) < uncertain_margin:
        pred_label = "Uncertain"
    elif fake_prob >= threshold:
        pred_label = "Fake / Manipulated"
    else:
        pred_label = "Real / Authentic"

    cam_gen = MultiStreamGradCAM(active.model)
    cam_res = cam_gen.generate(tensor)
    cam_gen.close()

    st.subheader(f"Prediction: {pred_label} (Confidence: {confidence:.2%})")
    cols = st.columns(5)
    cols[0].image(rgb_224, caption="Original (224x224)", use_container_width=True)
    cols[1].image(overlay_heatmap(rgb_224, cam_res["cams"]["residual"]), caption="Residual Grad-CAM", use_container_width=True)
    cols[2].image(overlay_heatmap(rgb_224, cam_res["cams"]["frequency"]), caption="Frequency Grad-CAM", use_container_width=True)
    cols[3].image(overlay_heatmap(rgb_224, cam_res["cams"]["content"]), caption="Content/Edge Grad-CAM", use_container_width=True)
    cols[4].image(overlay_heatmap(rgb_224, cam_res["combined_cam"]), caption="Combined Grad-CAM", use_container_width=True)

    diagnostics = {
        "track": task,
        "checkpoint_path": str(active.path),
        "checkpoint_sha256": active.sha256,
        "raw_logit": round(raw_logit, 6),
        "real_probability": round(real_prob, 4),
        "fake_probability": round(fake_prob, 4),
        "prediction": pred_label,
        "threshold": threshold,
    }
    st.download_button(
        "Download Prediction Report (JSON)",
        data=json.dumps(diagnostics, indent=2),
        file_name="prediction_report.json",
        mime="application/json",
    )
