import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.acquire_datasets import check_celebdf_ready, check_disk_space_gb, prepare_genimage_splits, write_readiness_report


def test_genimage_mapping_and_readiness(tmp_path):
    assert check_disk_space_gb(tmp_path, min_free_gb=0.01) > 0.0

    raw = tmp_path / "raw"
    (raw / "SDv1.4" / "train" / "nature").mkdir(parents=True)
    (raw / "SDv1.4" / "train" / "ai").mkdir(parents=True)
    (raw / "SDv1.4" / "val" / "nature").mkdir(parents=True)
    (raw / "SDv1.4" / "val" / "ai").mkdir(parents=True)

    (raw / "SDv1.4" / "train" / "nature" / "r1.jpg").write_bytes(b"real1")
    (raw / "SDv1.4" / "train" / "ai" / "f1.png").write_bytes(b"fake1")
    (raw / "SDv1.4" / "val" / "nature" / "r2.jpg").write_bytes(b"real2")
    (raw / "SDv1.4" / "val" / "ai" / "f2.png").write_bytes(b"fake2")

    out = tmp_path / "genimage"
    manifest = prepare_genimage_splits(raw, out)
    assert manifest["generators"]["SDv1.4"]["train"] == {"real": 1, "fake": 1}
    assert manifest["generators"]["SDv1.4"]["val"] == {"real": 1, "fake": 1}
    assert (out / "SDv1.4" / "train" / "real" / "r1.jpg").exists()
    assert (out / "SDv1.4" / "val" / "fake" / "f2.png").exists()

    rep = write_readiness_report(out, tmp_path / "celebdf", tmp_path / "readiness.json")
    assert rep["genimage_ready"] is True
    assert rep["celebdf"]["ready"] is False
