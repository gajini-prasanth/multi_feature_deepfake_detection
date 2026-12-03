import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from models.ai_image_detector import AIImageDetector
from models.deepfake_detector import DeepfakeDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINTS = {
    "track_a": PROJECT_ROOT / "checkpoints" / "best_ai_detector.pt",
    "track_b": PROJECT_ROOT / "checkpoints" / "best_deepfake_detector.pt",
}

SMOKE_CHECKPOINTS = {
    "track_a": PROJECT_ROOT / "checkpoints" / "wildfake_cpu_smoke" / "best_model.pt",
    "track_b": PROJECT_ROOT / "checkpoints" / "wilddeepfake_cpu_smoke" / "best_model.pt",
}


@dataclass
class CheckpointStatus:
    track: str
    path: Path
    status: str  # "Ready", "Training required", "Checkpoint corrupted", "Checkpoint incompatible"
    ready: bool
    message: str
    sha256: Optional[str] = None
    model: Optional[torch.nn.Module] = None
    metadata: Optional[dict] = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointManager:
    """Centralized checkpoint validation and loading for Track A and Track B."""

    @staticmethod
    def resolve_path(track: str, custom_path: str | Path | None = None) -> Path:
        if custom_path:
            p = Path(custom_path)
            return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
        return DEFAULT_CHECKPOINTS[track]

    @classmethod
    def load_and_validate(
        cls,
        track: str,
        custom_path: str | Path | None = None,
        map_location: str = "cpu",
    ) -> CheckpointStatus:
        ckpt_path = cls.resolve_path(track, custom_path)
        if not ckpt_path.exists():
            smoke_path = SMOKE_CHECKPOINTS.get(track)
            if custom_path is None and smoke_path and smoke_path.exists():
                return CheckpointStatus(
                    track=track,
                    path=smoke_path,
                    status="Smoke-test checkpoint available",
                    ready=False,
                    message=f"Smoke-test checkpoint found at {smoke_path}. Full research training is still required.",
                )
            return CheckpointStatus(
                track=track,
                path=ckpt_path,
                status="Training required",
                ready=False,
                message=f"Checkpoint not found at {ckpt_path}. Complete training first.",
            )

        try:
            payload = torch.load(ckpt_path, map_location=map_location)
        except Exception as exc:
            return CheckpointStatus(
                track=track,
                path=ckpt_path,
                status="Checkpoint corrupted",
                ready=False,
                message=f"Failed to read checkpoint: {exc}",
            )

        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            return CheckpointStatus(
                track=track,
                path=ckpt_path,
                status="Checkpoint incompatible",
                ready=False,
                message="Checkpoint missing 'model_state_dict'.",
            )

        model_cls = AIImageDetector if track == "track_a" else DeepfakeDetector
        model = model_cls(streams=["residual", "frequency", "content"], fusion_type="cross_attention")
        try:
            model.load_state_dict(payload["model_state_dict"], strict=True)
        except Exception as exc:
            return CheckpointStatus(
                track=track,
                path=ckpt_path,
                status="Checkpoint incompatible",
                ready=False,
                message=f"State dict incompatible with {model_cls.__name__}: {exc}",
            )

        model.eval()
        return CheckpointStatus(
            track=track,
            path=ckpt_path,
            status="Ready",
            ready=True,
            message="Checkpoint validated and loaded.",
            sha256=_sha256(ckpt_path),
            model=model,
            metadata={k: v for k, v in payload.items() if k != "model_state_dict"},
        )

    @classmethod
    def load_smoke_for_demo(cls, track: str, map_location: str = "cpu") -> CheckpointStatus:
        """Load a smoke-test checkpoint strictly for Demonstration Mode (never Research Mode)."""
        smoke_path = SMOKE_CHECKPOINTS.get(track)
        if not smoke_path or not smoke_path.exists():
            return CheckpointStatus(
                track=track,
                path=smoke_path or DEFAULT_CHECKPOINTS[track],
                status="Training required",
                ready=False,
                message="No smoke-test checkpoint available.",
            )
        st_res = cls.load_and_validate(track, custom_path=smoke_path, map_location=map_location)
        if st_res.ready:
            st_res.status = "Demonstration (Smoke-Test)"
            st_res.message = "DEMONSTRATION ONLY - NOT RESEARCH VALIDATED"
        return st_res
