import random
from pathlib import Path
from typing import Dict, List, Tuple


def split_wilddeepfake_sequences(
    root_dir: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, int]]]:
    """Load WildDeepfake preserving sequence-level separation across train/val/test."""
    root = Path(root_dir)
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def _collect_sequences(split_dir: Path, label: int) -> Dict[str, List[Tuple[str, int]]]:
        seqs: Dict[str, List[Tuple[str, int]]] = {}
        if not split_dir.exists():
            return seqs
        for p in sorted(split_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                seq_id = str(p.parent.relative_to(split_dir))
                seqs.setdefault(seq_id, []).append((str(p), label))
        return seqs

    real_tr = _collect_sequences(root / "real_train", 0)
    fake_tr = _collect_sequences(root / "fake_train", 1)
    real_te = _collect_sequences(root / "real_test", 0)
    fake_te = _collect_sequences(root / "fake_test", 1)

    rng = random.Random(seed)
    train_samples, val_samples = [], []
    for seq_map in (real_tr, fake_tr):
        seq_ids = sorted(seq_map.keys())
        rng.shuffle(seq_ids)
        n_val = max(1, int(len(seq_ids) * val_ratio)) if len(seq_ids) > 1 else 0
        for sid in seq_ids[:n_val]:
            val_samples.extend(seq_map[sid])
        for sid in seq_ids[n_val:]:
            train_samples.extend(seq_map[sid])

    test_samples = []
    for seq_map in (real_te, fake_te):
        for sid in sorted(seq_map.keys()):
            test_samples.extend(seq_map[sid])

    return {"train": train_samples, "val": val_samples, "test": test_samples}
