import uuid
import asyncio
import threading
import json
import re
from pathlib import Path
from typing import Optional, Dict, Literal

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.cv.calibration import (
    auto_match_landmarks,
    detect_local_pitch_feature,
    validate_calibration_points,
)
from app.cv.cache import load_tracks_cache, save_tracks_cache
from app.cv.pipeline import (
    TacticalAnalyzer,
    get_detection_cache_config,
    reanchor_tracking_analysis,
)
from app.schemas import (
    AutoCalibrationRequest,
    AutoCalibrationResult,
    CalibrationRequest,
    CalibrationValidationResult,
    MatchAnalysis,
    PitchDimensions,
)

app = FastAPI(title="PitchVision Open Tactical Analytics")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WORKSPACE = Path("workspace")
WORKSPACE.mkdir(exist_ok=True)
LOGO_PATH = Path(__file__).resolve().parents[2] / "img.png"
FAVICON_PATH = Path(__file__).resolve().parents[2] / "favicon.png"
STYLESHEET_PATH = Path(__file__).resolve().parents[2] / "frontend" / "styles.css"
app.mount("/media", StaticFiles(directory=str(WORKSPACE)), name="media")

JOB_STATUS: Dict[str, dict] = {}
CANCEL_EVENTS: Dict[str, threading.Event] = {}


def _parse_calibration(calibration_json: str) -> CalibrationRequest:
    try:
        calibration = CalibrationRequest.model_validate_json(calibration_json)
        if calibration.image_points is not None and calibration.pitch_points is not None:
            validate_calibration_points(
                calibration.image_points,
                calibration.pitch_points,
                calibration.pitch_length_m,
                calibration.pitch_width_m,
            )
        return calibration
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid calibration data: {exc}") from exc


@app.post("/api/upload")
async def upload_clip(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex[:8]
    job_dir = WORKSPACE / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / "input.mp4"
    content = await file.read()
    video_path.write_bytes(content)

    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise HTTPException(status_code=400, detail="Invalid video file.")

    preview_path = job_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), frame)

    metadata = {
        "job_id": job_id,
        "video_url": f"/media/{job_id}/input.mp4",
        "preview_url": f"/media/{job_id}/preview.jpg",
        "width": frame.shape[1],
        "height": frame.shape[0],
        "file_name": file.filename or "match-video",
    }
    (job_dir / "job.json").write_text(json.dumps(metadata), encoding="utf-8")
    return metadata


@app.get("/api/job/{job_id}")
async def restore_job(job_id: str):
    if not re.fullmatch(r"[a-f0-9]{8}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    job_dir = WORKSPACE / job_id
    metadata_path = job_dir / "job.json"
    if not (job_dir / "input.mp4").exists() or not metadata_path.exists():
        raise HTTPException(status_code=404, detail="Saved job not found.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Saved job metadata is unreadable.") from exc
    return metadata


async def _run_analysis_job(
    job_id: str,
    video_path: Path,
    img_pts,
    pitch_pts,
    quality_mode: Literal["fast", "accurate"],
    anchor_time_sec: float,
    pitch_length_m: float,
    pitch_width_m: float,
    detector_config: Dict[str, object],
    force_reprocess: bool,
    cancel_event: threading.Event,
):
    def on_progress(processed: int, total: int, eta_sec: float):
        pct = min(99, int((processed / total) * 100)) if total > 0 else 0
        JOB_STATUS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress_pct": pct,
            "processed_frames": processed,
            "total_frames": total,
            "eta_sec": eta_sec,
            "result": None,
            "error": None,
        }

    def worker():
        cache_path = video_path.parent / "tracks_cache.json"
        if not force_reprocess:
            cached_tracks = load_tracks_cache(cache_path, detector_config)
            if cached_tracks is not None:
                cached = cached_tracks.analysis
                cached_dimensions_changed = (
                    cached.pitch_length_m != pitch_length_m
                    or cached.pitch_width_m != pitch_width_m
                )
                if img_pts is not None and pitch_pts is not None:
                    cached = reanchor_tracking_analysis(
                        video_path,
                        cached,
                        img_pts,
                        pitch_pts,
                        0.0 if cached_dimensions_changed else anchor_time_sec,
                        PitchDimensions(
                            pitch_length_m=pitch_length_m,
                            pitch_width_m=pitch_width_m,
                        ),
                    )
                elif cached_dimensions_changed:
                    raise ValueError(
                        "A new calibration is required when pitch dimensions change."
                    )
                return cached, True, cached_tracks.detections

        analyzer = TacticalAnalyzer(
            calib_image_pts=img_pts,
            calib_pitch_pts=pitch_pts,
            quality_mode=quality_mode,
            anchor_time_sec=anchor_time_sec,
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
        )
        result = analyzer.process_video(
                video_path,
                job_id,
                f"/media/{job_id}/input.mp4",
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )
        return result, False, analyzer.detection_cache

    try:
        result, cache_used, detections = await asyncio.to_thread(worker)
        out_path = video_path.parent / "tracking.json"
        out_path.write_text(result.model_dump_json())
        save_tracks_cache(
            video_path.parent / "tracks_cache.json",
            detector_config,
            result,
            detections,
        )
        JOB_STATUS[job_id] = {
            "job_id": job_id,
            "status": "done",
            "progress_pct": 100,
            "processed_frames": result.total_frames,
            "total_frames": result.total_frames,
            "eta_sec": 0.0,
            "result": result.model_dump(),
            "error": None,
            "cache_used": cache_used,
        }
    except Exception as exc:
        JOB_STATUS[job_id] = {
            "job_id": job_id,
            "status": "error",
            "progress_pct": JOB_STATUS.get(job_id, {}).get("progress_pct", 0),
            "processed_frames": JOB_STATUS.get(job_id, {}).get("processed_frames", 0),
            "total_frames": JOB_STATUS.get(job_id, {}).get("total_frames", 0),
            "eta_sec": None,
            "result": None,
            "error": str(exc),
        }
    finally:
        CANCEL_EVENTS.pop(job_id, None)


@app.post("/api/analyze/{job_id}")
async def analyze_clip(
    job_id: str,
    calibration_json: Optional[str] = Form(None),
    quality_mode: str = Form("fast"),
    pitch_length_m: Optional[float] = Form(None, gt=0),
    pitch_width_m: Optional[float] = Form(None, gt=0),
    force_reprocess: bool = Form(False),
):
    job_dir = WORKSPACE / job_id
    video_path = job_dir / "input.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Job not found.")

    mode: Literal["fast", "accurate"] = "accurate" if quality_mode == "accurate" else "fast"

    calibration = None
    if calibration_json:
        calibration = _parse_calibration(calibration_json)
    dimensions = PitchDimensions(
        pitch_length_m=(
            pitch_length_m if pitch_length_m is not None
            else calibration.pitch_length_m if calibration else 105.0
        ),
        pitch_width_m=(
            pitch_width_m if pitch_width_m is not None
            else calibration.pitch_width_m if calibration else 68.0
        ),
    )
    img_pts = calibration.image_points if calibration else None
    pitch_pts = calibration.pitch_points if calibration else None
    anchor_time_sec = calibration.anchor_time_sec if calibration else 0.0
    detector_config = get_detection_cache_config(mode)

    # Cancel any previously running analysis so CPU isn't shared with abandoned jobs
    for prev_id, ev in list(CANCEL_EVENTS.items()):
        if prev_id != job_id:
            ev.set()

    cancel_event = threading.Event()
    CANCEL_EVENTS[job_id] = cancel_event

    JOB_STATUS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "progress_pct": 0,
        "processed_frames": 0,
        "total_frames": 0,
        "eta_sec": None,
        "result": None,
        "error": None,
    }

    asyncio.create_task(
        _run_analysis_job(
            job_id,
            video_path,
            img_pts,
            pitch_pts,
            mode,
            anchor_time_sec,
            dimensions.pitch_length_m,
            dimensions.pitch_width_m,
            detector_config,
            force_reprocess,
            cancel_event,
        )
    )
    return {"job_id": job_id, "status": "running"}


@app.post("/api/reanchor/{job_id}")
async def reanchor_pitch(
    job_id: str,
    calibration_json: str = Form(...),
    pitch_length_m: Optional[float] = Form(None, gt=0),
    pitch_width_m: Optional[float] = Form(None, gt=0),
):
    job_dir = WORKSPACE / job_id
    video_path = job_dir / "input.mp4"
    tracking_path = job_dir / "tracking.json"
    if not video_path.exists() or not tracking_path.exists():
        raise HTTPException(status_code=404, detail="Analyzed job not found.")

    calibration = _parse_calibration(calibration_json)
    img_pts = calibration.image_points
    pitch_pts = calibration.pitch_points
    anchor_time_sec = calibration.anchor_time_sec
    if not img_pts or not pitch_pts or len(img_pts) < 4:
        raise HTTPException(
            status_code=400,
            detail="At least 4 matching image and pitch points are required.",
        )

    existing = MatchAnalysis.model_validate_json(tracking_path.read_text())
    dimensions = PitchDimensions(
        pitch_length_m=(
            pitch_length_m if pitch_length_m is not None
            else calibration.pitch_length_m
            if "pitch_length_m" in calibration.model_fields_set
            else existing.pitch_length_m
        ),
        pitch_width_m=(
            pitch_width_m if pitch_width_m is not None
            else calibration.pitch_width_m
            if "pitch_width_m" in calibration.model_fields_set
            else existing.pitch_width_m
        ),
    )
    try:
        updated = await asyncio.to_thread(
            reanchor_tracking_analysis,
            video_path,
            existing,
            img_pts,
            pitch_pts,
            anchor_time_sec,
            dimensions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    tracking_path.write_text(updated.model_dump_json())
    cache_path = job_dir / "tracks_cache.json"
    if cache_path.exists():
        cache_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cache_payload, dict) and isinstance(cache_payload.get("detector_config"), dict):
            detections = cache_payload.get("detections", [])
            if not isinstance(detections, list):
                raise HTTPException(status_code=500, detail="Saved detection cache is invalid.")
            save_tracks_cache(
                cache_path,
                cache_payload["detector_config"],
                updated,
                detections,
            )
    if job_id in JOB_STATUS:
        JOB_STATUS[job_id]["result"] = updated.model_dump()
    return updated


def _estimate_auto_calibration(
    video_path: Path,
    request: AutoCalibrationRequest,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("The uploaded video could not be opened for calibration.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_index = max(0, int(round(request.anchor_time_sec * (fps if fps > 0 else 30.0))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()
        if not success or frame is None:
            raise ValueError("Could not read the selected video frame for calibration.")

        height, width = frame.shape[:2]
        if any(x >= width or y >= height for x, y in request.image_points):
            raise ValueError("A calibration click lies outside the video frame.")

        features = []
        for x, y in request.image_points:
            detected = detect_local_pitch_feature(frame, x, y)
            features.append({
                **(detected or {}),
                "image_point": (float(x), float(y)),
                "topology": detected["topology"] if detected else None,
                "arms": detected["arms"] if detected else (),
                "nearby_junctions": detected["nearby_junctions"] if detected else [],
            })
        result = auto_match_landmarks(
            features,
            request.pitch_length_m,
            request.pitch_width_m,
        )
        estimates = result["points"]
        if len(estimates) != len(request.image_points):
            estimates = [{} for _ in request.image_points]
        result["points"] = [
            {
                **estimate,
                "image_point": request.image_points[index],
                "pitch_point": estimate.get("pitch_point"),
                "landmark_id": estimate.get("landmark_id"),
                "status": estimate.get("status", "predicted"),
                "confidence": estimate.get(
                    "confidence",
                    feature.get("confidence", 0.0),
                ),
                "feature_type": feature.get("topology"),
            }
            for index, (estimate, feature) in enumerate(zip(estimates, features))
        ]
        return result
    finally:
        cap.release()


@app.post(
    "/api/calibration/auto/{job_id}",
    response_model=AutoCalibrationResult,
)
async def auto_calibrate_pitch(
    job_id: str,
    request: AutoCalibrationRequest,
):
    if not re.fullmatch(r"[a-f0-9]{8}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    video_path = WORKSPACE / job_id / "input.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Job not found.")
    try:
        result = await asyncio.to_thread(_estimate_auto_calibration, video_path, request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@app.post(
    "/api/calibration/validate/{job_id}",
    response_model=CalibrationValidationResult,
)
async def validate_pitch_calibration(
    job_id: str,
    request: CalibrationRequest,
):
    if not re.fullmatch(r"[a-f0-9]{8}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    if not (WORKSPACE / job_id / "input.mp4").exists():
        raise HTTPException(status_code=404, detail="Job not found.")
    image_points = request.image_points or []
    pitch_points = request.pitch_points or []
    pair_count = len(image_points)
    if pair_count < 4 or len(pitch_points) != pair_count:
        raise HTTPException(status_code=422, detail="At least 4 matching point pairs are required.")

    try:
        image, pitch = validate_calibration_points(
            image_points,
            pitch_points,
            request.pitch_length_m,
            request.pitch_width_m,
        )
    except ValueError:
        return {
            "status": "predicted",
            "message": "Use at least 4 non-collinear video and pitch points.",
            "pair_count": pair_count,
            "inlier_count": 0,
            "confidence": 0.0,
            "inliers": [False] * pair_count,
            "homography": None,
        }

    try:
        homography, inliers = cv2.findHomography(image, pitch, cv2.RANSAC, 5.0)
    except cv2.error:
        homography, inliers = None, None
    inlier_count = int(cv2.countNonZero(inliers)) if inliers is not None else 0
    inlier_ratio = inlier_count / pair_count
    confidence = inlier_ratio if pair_count >= 5 else inlier_ratio * 0.5
    reliable = (
        homography is not None
        and homography.shape == (3, 3)
        and np.isfinite(homography).all()
        and pair_count >= 5
        and inlier_count >= 4
        and inlier_ratio >= 0.75
        and np.linalg.matrix_rank(homography) == 3
    )
    return {
        "status": "confirmed" if reliable else "predicted",
        "message": (
            f"{inlier_count}/{pair_count} pairs are RANSAC inliers · "
            f"{round(confidence * 100)}% confidence."
            if reliable
            else (
                f"{inlier_count}/{pair_count} pairs fit, but a fifth point is needed "
                "to confirm RANSAC reliability."
                if pair_count == 4
                else f"{inlier_count}/{pair_count} pairs fit; adjust or add points."
            )
        ),
        "pair_count": pair_count,
        "inlier_count": inlier_count,
        "confidence": confidence,
        "inliers": (
            [bool(value) for value in inliers.reshape(-1)]
            if inliers is not None
            else [False] * pair_count
        ),
        "homography": homography.tolist() if reliable else None,
    }


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in JOB_STATUS:
        raise HTTPException(status_code=404, detail="Job status not found.")
    return JOB_STATUS[job_id]


@app.get("/api/export/{job_id}")
async def export_json(job_id: str):
    tracking_path = WORKSPACE / job_id / "tracking.json"
    if not tracking_path.exists():
        raise HTTPException(status_code=404, detail="Export not ready or job not found.")
    filename = f"pitchvision_{job_id}.json"
    return FileResponse(
        path=str(tracking_path),
        media_type="application/json",
        filename=filename,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/")
async def serve_ui():
    return FileResponse("frontend/index.html")


@app.get("/img.png", include_in_schema=False)
async def serve_logo():
    return FileResponse(path=str(LOGO_PATH), media_type="image/png")


@app.get("/favicon.png", include_in_schema=False)
async def serve_favicon():
    return FileResponse(path=str(FAVICON_PATH), media_type="image/png")


@app.get("/styles.css", include_in_schema=False)
async def serve_stylesheet():
    return FileResponse(path=str(STYLESHEET_PATH), media_type="text/css")
