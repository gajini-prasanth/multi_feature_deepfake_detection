import argparse
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect downloaded GenImage generator folders.")
    parser.add_argument("--root", type=str, required=True, help="Root GenImage directory")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise SystemExit(f"ERROR: Root directory does not exist: {root}")

    gen_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    complete_gens = 0

    for gen_dir in gen_dirs:
        print(f"\nGenerator: {gen_dir.name}")
        total_bytes = 0
        exts = Counter()
        all_ok = True
        for split in ("train", "val"):
            for cls_name in ("ai", "nature"):
                sub = gen_dir / split / cls_name
                if not sub.exists():
                    print(f"  [MISSING] {split}\\{cls_name}")
                    all_ok = False
                    continue
                files = [f for f in sub.iterdir() if f.is_file()]
                if not files:
                    print(f"  [EMPTY]   {split}\\{cls_name}: 0 files")
                    all_ok = False
                else:
                    print(f"  [OK]      {split}\\{cls_name}: {len(files)} files")
                    for f in files:
                        total_bytes += f.stat().st_size
                        exts[f.suffix.lower()] += 1
        print(f"  Total size: {total_bytes / (1024 ** 3):.3f} GB | Formats: {dict(exts)}")
        if all_ok:
            complete_gens += 1

    if complete_gens == 0:
        raise SystemExit("ERROR: No complete generator folder found.")
    print(f"\nSummary: {complete_gens} complete generator(s) found.")


if __name__ == "__main__":
    main()
