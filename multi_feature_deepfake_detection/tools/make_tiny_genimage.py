import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy a tiny random GenImage subset for smoke testing.")
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--dst", type=str, required=True)
    parser.add_argument("--per_class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    rng = random.Random(args.seed)

    gen_dirs = sorted([d for d in src_root.iterdir() if d.is_dir()])
    print("Generator folders found:", [d.name for d in gen_dirs])

    total_files = 0
    total_bytes = 0
    for gen_dir in gen_dirs:
        for split in ("train", "val"):
            for cls_name in ("ai", "nature"):
                s_dir = gen_dir / split / cls_name
                if not s_dir.exists():
                    print(f"WARNING: missing folder {s_dir}")
                    continue
                files = sorted(f for f in s_dir.iterdir() if f.is_file())
                if len(files) < args.per_class:
                    print(f"WARNING: {s_dir} has only {len(files)} files (< {args.per_class})")
                chosen = rng.sample(files, min(len(files), args.per_class))
                d_dir = dst_root / gen_dir.name / split / cls_name
                d_dir.mkdir(parents=True, exist_ok=True)
                for f in chosen:
                    shutil.copy2(f, d_dir / f.name)
                    total_files += 1
                    total_bytes += f.stat().st_size

    if total_files == 0:
        raise SystemExit("ERROR: no files copied. Check the --src layout.")
    print(f"Copied {total_files} files ({total_bytes / (1024 * 1024):.2f} MB) to {dst_root}")


if __name__ == "__main__":
    main()
