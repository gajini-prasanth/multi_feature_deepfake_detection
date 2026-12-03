import io
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


def extract_wildfake_parquet_batches(
    parquet_path: str | Path,
    out_dir: str | Path,
    max_per_class: int = 24,
    batch_size: int = 16,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Stream a Parquet shard in small batches to avoid PyArrow OOM on 8 GB RAM."""
    pf = pq.ParquetFile(parquet_path)
    out = Path(out_dir)
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "fake").mkdir(parents=True, exist_ok=True)

    reals: List[Tuple[str, int]] = []
    fakes: List[Tuple[str, int]] = []
    for batch in pf.iter_batches(batch_size=batch_size, columns=["image_bytes", "category", "group"]):
        d = batch.to_pydict()
        for raw, cat, grp in zip(d["image_bytes"], d["category"], d["group"]):
            lbl = 0 if str(cat).strip().lower() == "real" else 1
            if (lbl == 0 and len(reals) >= max_per_class) or (lbl == 1 and len(fakes) >= max_per_class):
                continue
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                fname = f"{grp}_{'real' if lbl == 0 else 'fake'}_{len(reals) if lbl == 0 else len(fakes):05d}.png"
                p = out / ("real" if lbl == 0 else "fake") / fname
                img.save(p)
                (reals if lbl == 0 else fakes).append((str(p), lbl))
            except Exception:
                continue
        if len(reals) >= max_per_class and len(fakes) >= max_per_class:
            break
    return reals, fakes


class WildFakeSampleDataset(Dataset):
    """Adapter for buxtcodes/WildFake-Sample (0=real, 1=fake) -> 224x224 RGB."""

    def __init__(
        self,
        samples: List[Tuple[Image.Image | str, int]],
        transform: Optional[Callable] = None,
        image_size: int = 224,
    ) -> None:
        self.samples = samples
        self.transform = transform
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item, label = self.samples[idx]
        if isinstance(item, (str, Path)):
            img = Image.open(item).convert("RGB")
        else:
            img = item.convert("RGB")
        arr = np.asarray(img.resize((self.image_size, self.image_size)), dtype=np.uint8)
        if self.transform is not None:
            tensor = self.transform(image=arr)["image"]
        else:
            tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        return tensor, torch.tensor(float(label), dtype=torch.float32)
