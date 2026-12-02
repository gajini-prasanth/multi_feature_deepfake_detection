$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

.\.venv\Scripts\pytest.exe tests\test_dataset_acquisition.py tests\data tests\unit tests\model tests\integration tests\ui tests\security tests\test_calibration.py tests\test_evaluation.py tests\test_fusion.py tests\test_gradcam.py tests\test_streams.py tests\test_training.py tests\test_data_pipeline.py -q
