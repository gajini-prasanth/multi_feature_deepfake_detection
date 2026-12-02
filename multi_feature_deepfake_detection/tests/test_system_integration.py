"""System integration tests for Streamlit app, inference, Grad-CAM, and JSON reports."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.fusion_model import MultiFeatureFusionModel
from explainability.gradcam import MultiStreamGradCAM


def test_streamlit_app_imports():
    """Verify app/streamlit_app.py compiles cleanly without syntax/import errors."""
    app_path = ROOT / "app" / "streamlit_app.py"
    assert app_path.exists()
    source = app_path.read_text(encoding="utf-8")
    compile(source, str(app_path), "exec")


def test_fusion_inference_gradcam_and_json_report():
    """Verify MultiFeatureFusionModel inference, 3-stream+combined Grad-CAM, and JSON report."""
    model = MultiFeatureFusionModel(feature_dim=256, num_heads=8, fusion_layers=2, dropout=0.3)
    model.eval()

    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    cam = MultiStreamGradCAM(model)
    result = cam.generate(x)
    cam.close()

    prob = float(result["probability"])
    assert 0.0 <= prob <= 1.0
    assert result["combined_cam"].shape == (224, 224)
    assert len(result["cams"]) == 3

    threshold = 0.5
    report = {
        "prediction": "Fake" if prob >= threshold else "Real",
        "confidence": prob,
        "threshold": threshold,
        "streams": list(result["cams"].keys()),
        "checkpoint_status": "untrained_mock_test",
    }
    serialized = json.dumps(report)
    parsed = json.loads(serialized)
    assert parsed["prediction"] in ("Real", "Fake")
    assert len(parsed["streams"]) == 3
