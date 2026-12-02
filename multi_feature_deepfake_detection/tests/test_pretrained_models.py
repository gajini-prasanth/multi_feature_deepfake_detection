import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.pretrained_model_manager import PretrainedModelManager


def test_pretrained_track_a_and_track_b():
    manifest = PretrainedModelManager.write_manifest()
    assert manifest["track_a"]["sha256"] is not None
    assert manifest["track_b"]["sha256"] is not None

    img = Image.new("RGB", (224, 224), color=(128, 128, 128))

    model_a, meta_a = PretrainedModelManager.load_track_a("cpu")
    prob_a = model_a.predict_pil(img)
    assert 0.0 <= prob_a <= 1.0
    assert "UniversalFakeDetect" in meta_a["name"]

    model_b, meta_b = PretrainedModelManager.load_track_b("cpu")
    prob_b = model_b.predict_pil(img)
    assert 0.0 <= prob_b <= 1.0
    assert "MFFI" in meta_b["name"]
