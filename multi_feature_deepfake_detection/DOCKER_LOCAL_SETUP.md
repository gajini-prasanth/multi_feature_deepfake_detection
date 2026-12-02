# Local CPU-Only Docker Setup (Windows 11, 8 GB RAM)

## 1. Prerequisites
1. Enable WSL 2 in PowerShell (Admin): `wsl --install -d Ubuntu`
2. Install **Docker Desktop for Windows** and enable **Use the WSL 2 based engine**.
3. Limit WSL 2 RAM in `%UserProfile%\.wslconfig` so Windows stays responsive on 8 GB RAM:
```ini
[wsl2]
memory=5GB
processors=4
```

## 2. Build & Run
```powershell
cd e:\GitHub\multi_feature_deepfake_detection
docker compose build
docker compose up -d
```
Open **http://localhost:8501** in your browser.

## 3. Run Tests & Smoke Test
```powershell
.\scripts\run_local_tests.ps1
.\scripts\run_smoke_test.ps1
```
