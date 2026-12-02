# GPU Setup Guide (CUDA PyTorch)

## Current Environment
- **Python:** `3.14.10` (`.venv`)
- **PyTorch:** `2.15.0+cpu` (`torch.cuda.is_available() == False`)

## Installing CUDA-Enabled PyTorch
1. Verify your NVIDIA driver and supported CUDA version:
   ```powershell
   nvidia-smi
   ```
2. Install the matching CUDA PyTorch wheel into `.venv` (example for CUDA 12.4):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   ```
3. Verify CUDA availability:
   ```powershell
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```
