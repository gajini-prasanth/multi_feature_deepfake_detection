# Streamlit Checkpoint Root Cause & Verification

## 1. Exact Root Cause
* **Research Inference Mode** displays `Training required` because `checkpoints/best_ai_detector.pt` and `checkpoints/best_deepfake_detector.pt` do not exist yet (full multi-seed GPU training has not been run).
* **Demonstration Mode (Smoke-Test)** loads `checkpoints/wildfake_cpu_smoke/best_model.pt` (Track A) and `checkpoints/wilddeepfake_cpu_smoke/best_model.pt` (Track B) with `strict=True` architecture validation and displays `DEMONSTRATION ONLY - NOT RESEARCH VALIDATED`.

## 2. Verified 4-Combination Matrix
| Mode | Track | Status | Ready |
| :--- | :--- | :--- | :---: |
| Research | Track A | `Training required` | `False` |
| Research | Track B | `Training required` | `False` |
| Demonstration | Track A | `Demonstration (Smoke-Test)` | `True` |
| Demonstration | Track B | `Demonstration (Smoke-Test)` | `True` |
