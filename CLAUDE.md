# PitchVision - Engineering & Architecture Rules

## Overview
Open-source (MIT / Apache 2.0 compatible) football tactical tracking and 2D pitch projection engine designed to run reliably on consumer CPUs as well as Apple Silicon (MPS) and NVIDIA GPUs.

## Architecture Principles
1. **Decoupled Processing & Playback:** Never block the UI trying to run heavy CV at 60 FPS on CPU. Extract tracking data into structured JSON/Parquet first, then render at 60 FPS using HTML5 `<canvas>` synced via `requestVideoFrameCallback` / `currentTime`.
2. **Permissive Licensing:** Default detectors and trackers MUST remain Apache 2.0 / MIT compatible (`rfdetr`, `roboflow/trackers`, `supervision`, `opencv`, `scikit-learn`).
3. **Explicit Uncertainty:** When a player is occluded (predicted by Kalman filter without active detection) or homography confidence drops, render hollow/dashed indicators rather than pretending ground-truth accuracy.
4. **Strict Schema Sync:** Any change in `backend/app/schemas.py` must be mirrored in `frontend/index.html`.
