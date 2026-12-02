import os
from pathlib import Path
from datasets import load_dataset

ROOT = Path(r"E:\GitHub\multi_feature_deepfake_detection")


def save(ds, folder: Path, prefix: str, n: int, key: str = "image") -> int:
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for row in ds:
        img = row[key].convert("RGB")
        img.save(folder / f"{prefix}_{count:05d}.png")
        count += 1
        if count >= n:
            break
    print(f"{folder}: {count} images")
    return count


def main() -> None:
    ds = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets", split="train", streaming=True)
    real_dir = ROOT / "eval_set" / "real"
    fake_dir = ROOT / "eval_set" / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    r_cnt, f_cnt = 0, 0
    for row in ds:
        lbl = int(row["label"])
        img = row["image"].convert("RGB")
        if lbl == 0 and r_cnt < 50:
            img.save(real_dir / f"real_{r_cnt:05d}.png")
            r_cnt += 1
        elif lbl == 1 and f_cnt < 50:
            img.save(fake_dir / f"fake_{f_cnt:05d}.png")
            f_cnt += 1
        if r_cnt >= 50 and f_cnt >= 50:
            break
    print(f"Saved real={r_cnt}, fake={f_cnt}")


if __name__ == "__main__":
    main()
