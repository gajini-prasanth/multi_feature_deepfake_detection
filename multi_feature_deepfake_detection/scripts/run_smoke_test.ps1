$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

.\.venv\Scripts\python.exe tools\acquire_datasets.py
.\.venv\Scripts\pytest.exe tests\test_training.py tests\test_fusion.py tests\test_gradcam.py -v
