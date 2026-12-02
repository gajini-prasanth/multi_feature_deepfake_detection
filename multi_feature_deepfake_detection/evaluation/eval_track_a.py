import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset_loader import collect_binary_folder_samples
from evaluation.metrics import compute_all_metrics
from models.pretrained_model_manager import HFImageDetector, UnivFDDetector


MODEL_LICENSES = {
    "univfd_progan": "MIT (WisconsinAIVision/UniversalFakeDetect)",
    "univfd_diffusion_2k": "MIT + Hemg/AI-Generated-vs-Real-Images-Datasets (1k+1k)",
    "organika_sdxl": "Apache-2.0 (Organika/sdxl-detector)",
    "haywoodsloan_ai": "MIT (haywoodsloan/ai-image-detector-deploy)",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    eval_dir = Path("eval_set")
    samples = collect_binary_folder_samples(str(eval_dir))
    if not samples:
        raise RuntimeError("eval_set/ is empty.")

    progan_path = Path("models/pretrained/univfd/fc_weights.pth")
    diff_path = Path("models/pretrained/univfd_diffusion/fc_weights.pth")
    print("univfd_progan SHA-256:      ", sha256_file(progan_path))
    print("univfd_diffusion_2k SHA-256:", sha256_file(diff_path))

    models = {
        "univfd_progan": UnivFDDetector(progan_path),
        "univfd_diffusion_2k": UnivFDDetector(diff_path),
        "organika_sdxl": HFImageDetector("Organika/sdxl-detector"),
        "haywoodsloan_ai": HFImageDetector("haywoodsloan/ai-image-detector-deploy"),
    }

    for k in ("organika_sdxl", "haywoodsloan_ai"):
        print(f"{k} id2label:", models[k].model.config.id2label)

    report = {}
    for name, mdl in models.items():
        y_true, y_prob = [], []
        for path, label in samples:
            y_true.append(label)
            y_prob.append(mdl.predict_pil(Image.open(path).convert("RGB")))
        m = compute_all_metrics(y_true, y_prob, threshold=0.5)
        m["license"] = MODEL_LICENSES[name]
        report[name] = m

    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/univfd_baseline.json").write_text(json.dumps(report["univfd_progan"], indent=2), encoding="utf-8")
    hf_only = {k: report[k] for k in ("organika_sdxl", "haywoodsloan_ai", "univfd_diffusion_2k")}
    Path("results/hf_models.json").write_text(json.dumps(hf_only, indent=2), encoding="utf-8")

    print("\n| Model | Accuracy | ROC-AUC | License |")
    print("| :--- | :---: | :---: | :--- |")
    for name, m in report.items():
        print(f"| {name} | {m['accuracy']:.4f} | {m['roc_auc']:.4f} | {m['license']} |")


if __name__ == "__main__":
    main()
