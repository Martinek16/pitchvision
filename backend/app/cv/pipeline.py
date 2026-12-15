import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Callable

import cv2
import numpy as np
import torch
import supervision as sv
from trackers import ByteTrackTracker
from sklearn.cluster import KMeans
from rfdetr import RFDETRNano

from app.schemas import MatchAnalysis, FrameRecord, PlayerFrameState, BallFrameState

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


def get_compute_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SceneCutDetector:
    """Detects camera cuts using HSV histogram correlation so tracker IDs reset cleanly."""

    def __init__(self, threshold: float = 0.65):
        self.threshold = threshold
        self.prev_hist: Optional[np.ndarray] = None

    def is_cut(self, frame: np.ndarray) -> bool:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if self.prev_hist is None:
            self.prev_hist = hist
            return False
        score = cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL)
        self.prev_hist = hist
        return bool(score < self.threshold)


class TeamClusterer:
    """Separates teams in perceptual CIELAB space with spatial outlier heuristics."""

    def __init__(self):
        self.kmeans: Optional[KMeans] = None

    @staticmethod
    def _sample_jersey_lab(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = map(int, bbox)
        h, w = y2 - y1, x2 - x1
        cy1 = max(0, y1 + int(h * 0.15))
        cy2 = max(cy1 + 1, y1 + int(h * 0.50))
        cx1 = max(0, x1 + int(w * 0.25))
        cx2 = max(cx1 + 1, x2 - int(w * 0.25))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return np.array([128.0, 128.0, 128.0])
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        return lab.reshape(-1, 3).mean(axis=0)

    def fit(self, frame: np.ndarray, bboxes: np.ndarray) -> None:
        if len(bboxes) < 6:
            return
        colors = np.array([self._sample_jersey_lab(frame, b) for b in bboxes])
        km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(colors)
        delta_e = float(np.linalg.norm(km.cluster_centers_[0] - km.cluster_centers_[1]))
        if delta_e >= 10.0:
            self.kmeans = km

    def predict(self, frame: np.ndarray, bbox: np.ndarray, pitch_xy: Optional[Tuple[float, float]]) -> str:
        if self.kmeans is None:
            return "UNKNOWN"
        lab = self._sample_jersey_lab(frame, bbox)
        dists = np.linalg.norm(self.kmeans.cluster_centers_ - lab, axis=1)
        min_dist = float(np.min(dists))
        if min_dist > 38.0:
            if pitch_xy and (pitch_xy[0] < 16.5 or pitch_xy[0] > PITCH_LENGTH - 16.5):
                return "GOALKEEPER"
            return "REFEREE"
        return "HOME" if int(np.argmin(dists)) == 0 else "AWAY"


class PitchHomography:
    """Maps pixel coordinates to 105x68m pitch coordinates."""

    def __init__(self, image_pts: Optional[List[Tuple[float, float]]] = None, pitch_pts: Optional[List[Tuple[float, float]]] = None):
        self.H: Optional[np.ndarray] = None
        if image_pts and pitch_pts and len(image_pts) >= 4:
            src = np.array(image_pts, dtype=np.float32)
            dst = np.array(pitch_pts, dtype=np.float32)
            self.H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    def to_pitch(self, pixel_xy: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        if self.H is None:
            return None
        pt = np.array([[[float(pixel_xy[0]), float(pixel_xy[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)[0][0]
        x = float(np.clip(mapped[0], -2.0, PITCH_LENGTH + 2.0))
        y = float(np.clip(mapped[1], -2.0, PITCH_WIDTH + 2.0))
        return (round(x, 2), round(y, 2))


class TacticalAnalyzer:
    def __init__(
        self,
        calib_image_pts: Optional[List[Tuple[float, float]]] = None,
        calib_pitch_pts: Optional[List[Tuple[float, float]]] = None,
    ):
        self.device = get_compute_device()
        self.stride = 1 if self.device in ("cuda", "mps") else 2
        self.model = RFDETRNano(resolution=768)
        self.tracker = ByteTrackTracker(frame_rate=30)
        self.cut_detector = SceneCutDetector()
        self.clusterer = TeamClusterer()
        self.homography = PitchHomography(calib_image_pts, calib_pitch_pts)
        self.prev_pitch_pos: Dict[int, Tuple[float, float]] = {}
        self.prev_speed: Dict[int, float] = {}

    def _compute_speed_kmh(self, track_id: int, pitch_xy: Optional[Tuple[float, float]], dt: float) -> float:
        if pitch_xy is None or dt <= 0:
            return 0.0
        if track_id not in self.prev_pitch_pos:
            self.prev_pitch_pos[track_id] = pitch_xy
            self.prev_speed[track_id] = 0.0
            return 0.0
        px, py = self.prev_pitch_pos[track_id]
        dist_m = float(np.hypot(pitch_xy[0] - px, pitch_xy[1] - py))
        raw_kmh = (dist_m / dt) * 3.6
        if raw_kmh > 37.5:
            raw_kmh = self.prev_speed[track_id]
        smooth = 0.3 * raw_kmh + 0.7 * self.prev_speed[track_id]
        self.prev_pitch_pos[track_id] = pitch_xy
        self.prev_speed[track_id] = smooth
        return round(smooth, 1)

    def process_video(
        self,
        video_path: Path,
        job_id: str,
        video_url: str,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> MatchAnalysis:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        expected_total = max(1, (raw_total + self.stride - 1) // self.stride) if raw_total > 0 else 0
        dt = self.stride / fps

        records: List[FrameRecord] = []
        frame_idx = 0
        fitted = False

        if progress_cb:
            progress_cb(0, expected_total)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.stride != 0:
                frame_idx += 1
                continue

            is_cut = self.cut_detector.is_cut(frame)
            if is_cut:
                self.tracker.reset()
                self.prev_pitch_pos.clear()

            t0 = time.perf_counter()
            detections = self.model.predict(frame, threshold=0.15)
            t_det = (time.perf_counter() - t0) * 1000

            person_mask = (detections.class_id == 1) & (detections.confidence >= 0.30)
            ball_mask = (detections.class_id == 37) & (detections.confidence >= 0.15)

            t1 = time.perf_counter()
            tracked = self.tracker.update(detections[person_mask])
            t_trk = (time.perf_counter() - t1) * 1000

            if not fitted and len(tracked) >= 6:
                self.clusterer.fit(frame, tracked.xyxy)
                fitted = True

            ball_state: Optional[BallFrameState] = None
            balls = detections[ball_mask]
            if len(balls) > 0:
                idx = int(np.argmax(balls.confidence))
                bx1, by1, bx2, by2 = map(int, balls.xyxy[idx])
                cxy = ((bx1 + bx2) // 2, (by1 + by2) // 2)
                ball_state = BallFrameState(
                    bbox=(bx1, by1, bx2, by2),
                    center_xy=cxy,
                    pitch_xy=self.homography.to_pitch(cxy),
                    confidence=round(float(balls.confidence[idx]), 3),
                )

            players_out: List[PlayerFrameState] = []
            for xyxy, tid in zip(tracked.xyxy, tracked.tracker_id):
                x1, y1, x2, y2 = map(int, xyxy)
                foot_xy = ((x1 + x2) // 2, y2)
                pitch_xy = self.homography.to_pitch(foot_xy)
                team = self.clusterer.predict(frame, xyxy, pitch_xy)
                speed = self._compute_speed_kmh(int(tid), pitch_xy, dt)

                has_ball = False
                if ball_state is not None:
                    d_px = np.hypot(foot_xy[0] - ball_state.center_xy[0], foot_xy[1] - ball_state.center_xy[1])
                    if d_px < 36:
                        has_ball = True

                players_out.append(
                    PlayerFrameState(
                        track_id=int(tid),
                        team=team,
                        bbox=(x1, y1, x2, y2),
                        foot_xy=foot_xy,
                        pitch_xy=pitch_xy,
                        speed_kmh=speed,
                        has_ball=has_ball,
                    )
                )

            records.append(
                FrameRecord(
                    frame_idx=frame_idx,
                    timestamp_sec=round(frame_idx / fps, 3),
                    is_scene_cut=is_cut,
                    ball=ball_state,
                    players=players_out,
                    latency_ms={"detection": round(t_det, 2), "tracking": round(t_trk, 2)},
                )
            )
            if progress_cb:
                progress_cb(len(records), expected_total)
            frame_idx += 1

        cap.release()
        return MatchAnalysis(
            job_id=job_id,
            video_url=video_url,
            fps=fps,
            width=width,
            height=height,
            device=self.device,
            stride=self.stride,
            total_frames=len(records),
            frames=records,
        )
