# PitchVision

**Open-source football tactical tracking, 2D pitch projection, and spatial analytics engine.**

Designed to run on **any computer** (CPU, Apple Silicon MPS, or NVIDIA CUDA) using permissive open-source licenses (MIT / Apache 2.0).

## Key Features
- **Hardware-Agnostic Inference:** Auto-detects `CUDA`, `MPS`, or `CPU` (with dynamic frame striding and linear interpolation for smooth 60 FPS playback).
- **Scene Cut Detection:** Automatically resets tracker IDs across TV camera cuts and replays so player identities never bleed across scenes.
- **CIELAB Team Clustering:** Automatically separates Home, Away, Goalkeepers, and Referees using perceptual color space clustering + spatial pitch heuristics.
- **Automatic Pitch Calibration:** Click at least five visible pitch markings in the video only; `backend/app/cv/calibration_auto.py` matches their geometry and white-line evidence to 35 pitch landmarks while `frontend/calibration.js` manages stable click IDs, request cancellation, manual radar anchors, and ambiguous-half selection.
- **Tactical Overlays:** Live 2D radar, velocity vectors (Kalman-smoothed `km/h`), ball trajectory trail, and uncertainty rings for occluded tracks.

## Quickstart

```bash
# 1. Create virtual environment & install Python dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

# 2. Start the server (serves both API and Web UI)
python run.py
```

Open **http://localhost:8000** in your browser.
