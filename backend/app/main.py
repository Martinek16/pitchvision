import uuid
import json
import asyncio
import threading
from pathlib import Path
from typing import Optional, Dict, Literal

import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.cv.pipeline import TacticalAnalyzer, reanchor_tracking_analysis
from app.schemas import MatchAnalysis

app = FastAPI(title="PitchVision Open Tactical Analytics")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WORKSPACE = Path("workspace")
WORKSPACE.mkdir(exist_ok=True)
app.mount("/media", StaticFiles(directory=str(WORKSPACE)), name="media")

JOB_STATUS: Dict[str, dict] = {}
CANCEL_EVENTS: Dict[str, threading.Event] = {}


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

    return {
        "job_id": job_id,
        "video_url": f"/media/{job_id}/input.mp4",
        "preview_url": f"/media/{job_id}/preview.jpg",
        "width": frame.shape[1],
        "height": frame.shape[0],
    }


async def _run_analysis_job(
    job_id: str,
    video_path: Path,
    img_pts,
    pitch_pts,
    quality_mode: Literal["fast", "accurate"],
    anchor_time_sec: float,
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
        analyzer = TacticalAnalyzer(
            calib_image_pts=img_pts,
            calib_pitch_pts=pitch_pts,
            quality_mode=quality_mode,
            anchor_time_sec=anchor_time_sec,
        )
        return analyzer.process_video(
            video_path,
            job_id,
            f"/media/{job_id}/input.mp4",
            progress_callback=on_progress,
            cancel_event=cancel_event,
        )

    try:
        result = await asyncio.to_thread(worker)
        out_path = video_path.parent / "tracking.json"
        out_path.write_text(result.model_dump_json())
        JOB_STATUS[job_id] = {
            "job_id": job_id,
            "status": "done",
            "progress_pct": 100,
            "processed_frames": result.total_frames,
            "total_frames": result.total_frames,
            "eta_sec": 0.0,
            "result": result.model_dump(),
            "error": None,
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
):
    job_dir = WORKSPACE / job_id
    video_path = job_dir / "input.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Job not found.")

    mode: Literal["fast", "accurate"] = "accurate" if quality_mode == "accurate" else "fast"

    img_pts, pitch_pts = None, None
    anchor_time_sec = 0.0
    if calibration_json:
        data = json.loads(calibration_json)
        img_pts = data.get("image_points")
        pitch_pts = data.get("pitch_points")
        anchor_time_sec = float(data.get("anchor_time_sec") or 0.0)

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
        _run_analysis_job(job_id, video_path, img_pts, pitch_pts, mode, anchor_time_sec, cancel_event)
    )
    return {"job_id": job_id, "status": "running"}


@app.post("/api/reanchor/{job_id}")
async def reanchor_pitch(
    job_id: str,
    calibration_json: str = Form(...),
):
    job_dir = WORKSPACE / job_id
    video_path = job_dir / "input.mp4"
    tracking_path = job_dir / "tracking.json"
    if not video_path.exists() or not tracking_path.exists():
        raise HTTPException(status_code=404, detail="Analyzed job not found.")

    data = json.loads(calibration_json)
    img_pts = data.get("image_points")
    pitch_pts = data.get("pitch_points")
    anchor_time_sec = float(data.get("anchor_time_sec") or 0.0)
    if not img_pts or not pitch_pts or len(img_pts) < 4:
        raise HTTPException(status_code=400, detail="4 pitch corners are required.")

    existing = MatchAnalysis.model_validate_json(tracking_path.read_text())
    updated = await asyncio.to_thread(
        reanchor_tracking_analysis,
        video_path,
        existing,
        img_pts,
        pitch_pts,
        anchor_time_sec,
    )
    tracking_path.write_text(updated.model_dump_json())
    if job_id in JOB_STATUS:
        JOB_STATUS[job_id]["result"] = updated.model_dump()
    return updated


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
