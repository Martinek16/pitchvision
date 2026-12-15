import uuid
import json
import asyncio
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.cv.pipeline import TacticalAnalyzer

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

JOB_PROGRESS: dict[str, dict] = {}


@app.get("/api/progress/{job_id}")
async def get_progress(job_id: str):
    return JOB_PROGRESS.get(
        job_id,
        {"status": "idle", "percent": 0, "processed_frames": 0, "total_frames": 0},
    )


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


@app.post("/api/analyze/{job_id}")
async def analyze_clip(
    job_id: str,
    calibration_json: Optional[str] = Form(None),
):
    job_dir = WORKSPACE / job_id
    video_path = job_dir / "input.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Job not found.")

    img_pts, pitch_pts = None, None
    if calibration_json:
        data = json.loads(calibration_json)
        img_pts = data.get("image_points")
        pitch_pts = data.get("pitch_points")

    JOB_PROGRESS[job_id] = {
        "status": "loading",
        "percent": 0,
        "processed_frames": 0,
        "total_frames": 0,
    }

    def on_progress(processed: int, total: int):
        pct = min(99, int((processed / total) * 100)) if total > 0 else 0
        JOB_PROGRESS[job_id] = {
            "status": "running",
            "percent": pct,
            "processed_frames": processed,
            "total_frames": total,
        }

    def run_pipeline():
        analyzer = TacticalAnalyzer(calib_image_pts=img_pts, calib_pitch_pts=pitch_pts)
        return analyzer.process_video(
            video_path,
            job_id,
            f"/media/{job_id}/input.mp4",
            progress_cb=on_progress,
        )

    try:
        result = await asyncio.to_thread(run_pipeline)
    except Exception:
        JOB_PROGRESS[job_id]["status"] = "error"
        raise

    JOB_PROGRESS[job_id] = {
        "status": "done",
        "percent": 100,
        "processed_frames": result.total_frames,
        "total_frames": result.total_frames,
    }

    out_path = job_dir / "tracking.json"
    out_path.write_text(result.model_dump_json())
    return result


@app.get("/")
async def serve_ui():
    return FileResponse("frontend/index.html")
