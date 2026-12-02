$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

.\.venv\Scripts\python.exe -c "
import json, time
from pathlib import Path
import numpy as np
import torch
from data.augmentation import get_train_transforms, get_val_transforms
from data.dataset_loader import create_dataloaders
from data.wilddeepfake_adapter import split_wilddeepfake_sequences
from evaluation.metrics import compute_all_metrics
from models.deepfake_detector import DeepfakeDetector
from training.losses import CombinedForensicLoss
from training.trainer import Trainer

splits = split_wilddeepfake_sequences('datasets/wilddeepfake', val_ratio=0.15, seed=42)
seeds = [42, 123, 2025]
results = {'seeds': seeds, 'runs': {}}

for seed in seeds:
    torch.manual_seed(seed); np.random.seed(seed)
    tr_l, va_l = create_dataloaders(splits['train'], splits['val'], get_train_transforms(224), get_val_transforms(224), batch_size=16, num_workers=0)
    m = DeepfakeDetector(streams=['residual','frequency','content'], fusion_type='cross_attention')
    ckpt_dir = f'checkpoints/wilddeepfake_seed{seed}'
    trn = Trainer(m, CombinedForensicLoss(), torch.optim.AdamW(m.parameters(), lr=1e-4), checkpoint_dir=ckpt_dir, use_amp=False)
    t0 = time.perf_counter()
    hist = trn.fit(tr_l, va_l, epochs=10, patience=3)
    dur = time.perf_counter() - t0
    m.load_state_dict(torch.load(f'{ckpt_dir}/best_model.pt', map_location='cpu')['model_state_dict'])
    m.eval(); yt, yp = [], []
    with torch.inference_mode():
        for xb, yb in va_l:
            yp.extend(torch.sigmoid(m(xb)['logits']).numpy().tolist()); yt.extend(yb.numpy().tolist())
    results['runs'][str(seed)] = {'duration_sec': round(dur, 2), 'history': hist, 'val_metrics': compute_all_metrics(yt, yp, threshold=0.5)}
    Path('results/wilddeepfake_controlled_results.json').write_text(json.dumps(results, indent=2))
"
