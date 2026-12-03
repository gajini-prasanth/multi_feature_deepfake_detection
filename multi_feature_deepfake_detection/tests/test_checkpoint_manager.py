import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.ai_image_detector import AIImageDetector
from models.checkpoint_manager import CheckpointManager


def test_missing_corrupted_incompatible_and_valid_checkpoints(tmp_path):
    # 1. Missing
    st_missing = CheckpointManager.load_and_validate("track_a", tmp_path / "missing.pt")
    assert st_missing.status == "Training required"
    assert st_missing.ready is False

    # 2. Corrupted
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a torch file")
    st_corrupt = CheckpointManager.load_and_validate("track_a", corrupt)
    assert st_corrupt.status == "Checkpoint corrupted"
    assert st_corrupt.ready is False

    # 3. Incompatible
    incompat = tmp_path / "incompat.pt"
    torch.save({"model_state_dict": {"bad_key": torch.zeros(1)}}, incompat)
    st_incompat = CheckpointManager.load_and_validate("track_a", incompat)
    assert st_incompat.status == "Checkpoint incompatible"
    assert st_incompat.ready is False

    # 4. Valid
    valid = tmp_path / "valid.pt"
    m = AIImageDetector(streams=["residual", "frequency", "content"], fusion_type="cross_attention")
    torch.save({"model_state_dict": m.state_dict(), "epoch": 1}, valid)
    st_valid = CheckpointManager.load_and_validate("track_a", valid)
    assert st_valid.status == "Ready"
    assert st_valid.ready is True
    assert st_valid.sha256 is not None
