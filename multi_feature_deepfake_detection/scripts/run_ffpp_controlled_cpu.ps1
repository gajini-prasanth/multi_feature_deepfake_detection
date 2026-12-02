$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

.\.venv\Scripts\python.exe -c "
import json, time
from pathlib import Path
import torch
from data.augmentation import get_train_transforms, get_val_transforms
from data.dataset_loader import collect_binary_folder_samples, create_dataloaders
from evaluation.metrics import compute_all_metrics
from models.deepfake_detector import DeepfakeDetector
from training.losses import CombinedForensicLoss
from training.trainer import Trainer

tr = collect_binary_folder_samples('datasets/faceforensics/train')
va = collect_binary_folder_samples('datasets/faceforensics/val')
tr_sub = [s for s in tr if s[1]==0][:128] + [s for s in tr if s[1]==1][:128]
va_sub = [s for s in va if s[1]==0][:64] + [s for s in va if s[1]==1][:64]
tr_l, va_l = create_dataloaders(tr_sub, va_sub, get_train_transforms(224), get_val_transforms(224), batch_size=16, num_workers=0)

torch.manual_seed(42)
m = DeepfakeDetector(streams=['residual','frequency','content'], fusion_type='cross_attention')
trn = Trainer(m, CombinedForensicLoss(), torch.optim.AdamW(m.parameters(), lr=1e-4), checkpoint_dir='checkpoints/ffpp_controlled_cpu', use_amp=False)
t0 = time.perf_counter()
hist = trn.fit(tr_l, va_l, epochs=3, patience=2)
dur = time.perf_counter() - t0

m.load_state_dict(torch.load('checkpoints/ffpp_controlled_cpu/best_model.pt', map_location='cpu')['model_state_dict'])
m.eval()
yt, yp = [], []
with torch.inference_mode():
    for xb, yb in va_l:
        yp.extend(torch.sigmoid(m(xb)['logits']).numpy().tolist())
        yt.extend(yb.numpy().tolist())
res = {'note': 'Controlled CPU experiment (256 train, 128 val, 3 epochs)', 'duration_sec': round(dur, 2), 'history': hist, 'val_metrics': compute_all_metrics(yt, yp, threshold=0.5)}
Path('reports/FFPP_CONTROLLED_CPU_RESULTS.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
"
