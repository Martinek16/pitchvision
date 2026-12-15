# PitchVision

**Open-source football tactical tracking, 2D pitch projection, and spatial analytics engine.**

Designed to run on **any computer** (CPU, Apple Silicon MPS, or NVIDIA CUDA) using permissive open-source licenses (MIT / Apache 2.0).

## Key Features
- **Hardware-Agnostic Inference:** Auto-detects `CUDA`, `MPS`, or `CPU` (with dynamic frame striding and linear interpolation for smooth 60 FPS playback).
- **Scene Cut Detection:** Automatically resets tracker IDs across TV camera cuts and replays so player identities never bleed across scenes.
- **CIELAB Team Clustering:** Automatically separates Home, Away, Goalkeepers, and Referees using perceptual color space clustering + spatial pitch heuristics.
- **Interactive 4-Point Pitch Calibration:** Click 4 known landmarks on the video frame to project player coordinates onto a `105m x 68m` 2D tactical radar.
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
