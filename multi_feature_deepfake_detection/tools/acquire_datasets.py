import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List


def check_disk_space_gb(path: Path, min_free_gb: float = 10.0) -> float:
    """Return free disk space in GB and raise if below min_free_gb."""
    path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(path).free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Insufficient disk space at {path}: {free_gb:.2f} GB < {min_free_gb:.2f} GB")
    return float(free_gb)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_archive(archive_path: Path, out_dir: Path) -> None:
    """Extract a .zip archive safely (preventing path traversal)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.namelist():
            target = (out_dir / member).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"Blocked unsafe zip path: {member}")
        zf.extractall(out_dir)


def prepare_genimage_splits(raw_root: Path, out_root: Path) -> Dict[str, object]:
    """Map nature->real and ai->fake per generator without mixing train/val splits."""
    manifest: Dict[str, object] = {"generators": {}}
    for gen_dir in sorted([d for d in raw_root.iterdir() if d.is_dir()]):
        gen_stats: Dict[str, Dict[str, int]] = {}
        for split in ("train", "val"):
            gen_stats[split] = {"real": 0, "fake": 0}
            for src_cls, dst_cls in [("nature", "real"), ("ai", "fake")]:
                src = gen_dir / split / src_cls
                if not src.exists():
                    continue
                dst = out_root / gen_dir.name / split / dst_cls
                dst.mkdir(parents=True, exist_ok=True)
                for f in sorted(src.iterdir()):
                    if f.is_file():
                        target = dst / f.name
                        if not target.exists():
                            shutil.copy2(f, target)
                        gen_stats[split][dst_cls] += 1
        manifest["generators"][gen_dir.name] = gen_stats

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def check_celebdf_ready(celeb_root: Path) -> Dict[str, object]:
    """Check whether the user's authorized Celeb-DF v2 download is present."""
    required = ["Celeb-real", "Celeb-synthesis", "YouTube-real", "List_of_testing_videos.txt"]
    missing = [r for r in required if not (celeb_root / r).exists()]
    return {"ready": len(missing) == 0, "missing": missing}


def write_readiness_report(genimage_root: Path, celebdf_root: Path, report_path: Path) -> Dict[str, object]:
    report = {
        "genimage_ready": (genimage_root / "manifest.json").exists(),
        "celebdf": check_celebdf_ready(celebdf_root),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset acquisition & readiness helper.")
    parser.add_argument("--genimage-raw", type=str, default="datasets/genimage_raw")
    parser.add_argument("--genimage-out", type=str, default="datasets/genimage")
    parser.add_argument("--celebdf-dir", type=str, default="datasets/celebdf")
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    args = parser.parse_args()

    free_gb = check_disk_space_gb(Path("datasets"), min_free_gb=args.min_free_gb)
    print(f"Free disk space: {free_gb:.2f} GB")

    raw = Path(args.genimage_raw)
    if raw.exists() and any(raw.iterdir()):
        prepare_genimage_splits(raw, Path(args.genimage_out))

    rep = write_readiness_report(Path(args.genimage_out), Path(args.celebdf_dir), Path("reports/dataset_readiness.json"))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
