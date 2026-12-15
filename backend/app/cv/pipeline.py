import time
import threading
from collections import Counter, deque
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Callable, Literal

import cv2
import numpy as np
import torch
import supervision as sv
from trackers import ByteTrackTracker
from sklearn.cluster import KMeans
from rfdetr import RFDETRNano

from app.schemas import MatchAnalysis, FrameRecord, PlayerFrameState, BallFrameState, PitchDimensions
from app.cv.calibration import fit_pitch_homography

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
MAX_TRACK_GAP_SEC = 0.3
SPEED_WINDOW = 7


def get_compute_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_detection_cache_config(
    quality_mode: Literal["fast", "accurate"],
    device: Optional[str] = None,
) -> Dict[str, object]:
    selected_device = device or get_compute_device()
    resolution = 768 if quality_mode == "accurate" else 512
    stride = 1 if selected_device in ("cuda", "mps") else (2 if quality_mode == "accurate" else 3)
    return {
        "version": 1,
        "model": "RFDETRNano",
        "tracker": "ByteTrack",
        "quality_mode": quality_mode,
        "resolution": resolution,
        "stride": stride,
        "device": selected_device,
        "person_threshold": 0.30,
        "nms_iou_threshold": 0.45,
        "ball_threshold": 0.15,
    }


def _lerp(a: float, b: float, alpha: float) -> float:
    return a + (b - a) * alpha


def _interpolate_player(
    first: PlayerFrameState,
    second: PlayerFrameState,
    alpha: float,
    predicted: bool,
) -> PlayerFrameState:
    bbox = tuple(
        int(round(_lerp(a, b, alpha)))
        for a, b in zip(first.bbox, second.bbox)
    )
    foot_xy = tuple(
        int(round(_lerp(a, b, alpha)))
        for a, b in zip(first.foot_xy, second.foot_xy)
    )
    if first.pitch_xy is not None and second.pitch_xy is not None:
        pitch_xy = tuple(
            round(_lerp(a, b, alpha), 2)
            for a, b in zip(first.pitch_xy, second.pitch_xy)
        )
    else:
        pitch_xy = first.pitch_xy if alpha < 0.5 else second.pitch_xy
    return PlayerFrameState(
        track_id=first.track_id,
        team=first.team if alpha < 0.5 else second.team,
        bbox=bbox,
        foot_xy=foot_xy,
        pitch_xy=pitch_xy,
        speed_kmh=round(_lerp(first.speed_kmh, second.speed_kmh, alpha), 1),
        is_predicted=predicted,
        has_ball=first.has_ball if alpha < 0.5 else second.has_ball,
    )


def _interpolate_ball(
    first: BallFrameState,
    second: BallFrameState,
    alpha: float,
) -> BallFrameState:
    bbox = tuple(
        int(round(_lerp(a, b, alpha)))
        for a, b in zip(first.bbox, second.bbox)
    )
    center_xy = tuple(
        int(round(_lerp(a, b, alpha)))
        for a, b in zip(first.center_xy, second.center_xy)
    )
    if first.pitch_xy is not None and second.pitch_xy is not None:
        pitch_xy = tuple(
            round(_lerp(a, b, alpha), 2)
            for a, b in zip(first.pitch_xy, second.pitch_xy)
        )
    else:
        pitch_xy = first.pitch_xy if alpha < 0.5 else second.pitch_xy
    return BallFrameState(
        bbox=bbox,
        center_xy=center_xy,
        pitch_xy=pitch_xy,
        confidence=round(_lerp(first.confidence, second.confidence, alpha), 3),
        is_interpolated=True,
    )


def _interpolate_skipped_frames(
    records: List[FrameRecord],
    fps: float,
    max_gap_sec: float = MAX_TRACK_GAP_SEC,
) -> List[FrameRecord]:
    """Interpolate sparse frames and bridge only short same-track detection gaps."""
    if not records:
        return records

    result: List[FrameRecord] = []
    for i in range(len(records) - 1):
        prev_rec = records[i]
        next_rec = records[i + 1]
        result.append(prev_rec)

        gap = next_rec.frame_idx - prev_rec.frame_idx
        if gap <= 1 or prev_rec.is_scene_cut or next_rec.is_scene_cut:
            continue
        if fps <= 0 or gap / fps > max_gap_sec:
            continue

        prev_players = {p.track_id: p for p in prev_rec.players}
        next_players = {p.track_id: p for p in next_rec.players}

        for step in range(1, gap):
            alpha = step / gap
            interp_idx = prev_rec.frame_idx + step
            interp_ts = round(interp_idx / fps, 3)
            interp_conf = round(_lerp(prev_rec.homography_confidence, next_rec.homography_confidence, alpha), 3)

            interp_players: List[PlayerFrameState] = []
            for tid in prev_players.keys() | next_players.keys():
                p0 = prev_players.get(tid)
                p1 = next_players.get(tid)
                if p0 is not None and p1 is not None:
                    interp_players.append(_interpolate_player(p0, p1, alpha, True))
                elif (step if p0 is not None else gap - step) / fps <= max_gap_sec:
                    nearby_player = p0 if p0 is not None else p1
                    interp_players.append(nearby_player.model_copy(update={"is_predicted": True}))

            interp_ball: Optional[BallFrameState] = None
            if prev_rec.ball is not None and next_rec.ball is not None:
                interp_ball = _interpolate_ball(prev_rec.ball, next_rec.ball, alpha)
            elif (step if prev_rec.ball is not None else gap - step) / fps <= max_gap_sec:
                nearby_ball = prev_rec.ball if prev_rec.ball is not None else next_rec.ball
                if nearby_ball is not None:
                    interp_ball = nearby_ball.model_copy(update={"is_interpolated": True})

            result.append(
                FrameRecord(
                    frame_idx=interp_idx,
                    timestamp_sec=interp_ts,
                    is_scene_cut=False,
                    homography_confidence=interp_conf,
                    ball=interp_ball,
                    players=interp_players,
                    latency_ms=prev_rec.latency_ms,
                )
            )

    result.append(records[-1])

    track_positions: Dict[int, List[Tuple[int, PlayerFrameState]]] = {}
    ball_positions: List[Tuple[int, BallFrameState]] = []
    for index, record in enumerate(result):
        for player in record.players:
            track_positions.setdefault(player.track_id, []).append((index, player))
        if record.ball is not None:
            ball_positions.append((index, record.ball))

    def crosses_scene_cut(first_index: int, second_index: int) -> bool:
        return any(result[index].is_scene_cut for index in range(first_index + 1, second_index + 1))

    for positions in track_positions.values():
        for (first_index, first), (second_index, second) in zip(positions, positions[1:]):
            if second_index <= first_index + 1 or crosses_scene_cut(first_index, second_index):
                continue
            elapsed = result[second_index].timestamp_sec - result[first_index].timestamp_sec
            if elapsed <= 0 or elapsed > max_gap_sec:
                continue
            for index in range(first_index + 1, second_index):
                record = result[index]
                if any(player.track_id == first.track_id for player in record.players):
                    continue
                alpha = (
                    (record.timestamp_sec - result[first_index].timestamp_sec) / elapsed
                )
                record.players.append(_interpolate_player(first, second, alpha, True))

        first_index, first = positions[0]
        for index in range(first_index - 1, -1, -1):
            if result[index].is_scene_cut or result[index + 1].is_scene_cut:
                break
            elapsed = first.timestamp_sec - result[index].timestamp_sec
            if elapsed > max_gap_sec:
                break
            result[index].players.append(first.model_copy(update={"is_predicted": True}))

        last_index, last = positions[-1]
        for index in range(last_index + 1, len(result)):
            if result[index].is_scene_cut:
                break
            elapsed = result[index].timestamp_sec - last.timestamp_sec
            if elapsed > max_gap_sec:
                break
            result[index].players.append(last.model_copy(update={"is_predicted": True}))

    for (first_index, first), (second_index, second) in zip(ball_positions, ball_positions[1:]):
        if second_index <= first_index + 1 or crosses_scene_cut(first_index, second_index):
            continue
        elapsed = result[second_index].timestamp_sec - result[first_index].timestamp_sec
        if elapsed <= 0 or elapsed > max_gap_sec:
            continue
        for index in range(first_index + 1, second_index):
            if result[index].ball is not None:
                continue
            alpha = (result[index].timestamp_sec - result[first_index].timestamp_sec) / elapsed
            result[index].ball = _interpolate_ball(first, second, alpha)

    if ball_positions:
        first_index, first_ball = ball_positions[0]
        for index in range(first_index - 1, -1, -1):
            if result[index].is_scene_cut or result[index + 1].is_scene_cut:
                break
            elapsed = result[first_index].timestamp_sec - result[index].timestamp_sec
            if elapsed > max_gap_sec:
                break
            result[index].ball = first_ball.model_copy(update={"is_interpolated": True})

        last_index, last_ball = ball_positions[-1]
        for index in range(last_index + 1, len(result)):
            if result[index].is_scene_cut:
                break
            elapsed = result[index].timestamp_sec - result[last_index].timestamp_sec
            if elapsed > max_gap_sec:
                break
            result[index].ball = last_ball.model_copy(update={"is_interpolated": True})

    return result


def _compute_smoothed_speed_kmh(
    track_id: int,
    pitch_xy: Optional[Tuple[float, float]],
    dt: float,
    previous_positions: Dict[int, Tuple[float, float]],
    speed_history: Dict[int, deque],
) -> float:
    if pitch_xy is None or dt <= 0:
        return 0.0
    previous = previous_positions.get(track_id)
    previous_positions[track_id] = pitch_xy
    history = speed_history.setdefault(track_id, deque(maxlen=SPEED_WINDOW))
    if previous is None:
        return 0.0

    raw_kmh = float(np.hypot(pitch_xy[0] - previous[0], pitch_xy[1] - previous[1])) / dt * 3.6
    if raw_kmh <= 37.5:
        history.append(raw_kmh)
    if not history:
        return 0.0
    return round(float(np.mean(history)), 1)


def _clean_ball_trajectory(
    records: List[FrameRecord],
    fps: float,
    pitch_length_m: float = PITCH_LENGTH,
    pitch_width_m: float = PITCH_WIDTH,
) -> None:
    """Post-processes ball detections in place: removes static pitch spots/marks and interpolates short gaps (<= 0.4s)."""
    if not records:
        return

    pitch_spots = (
        (pitch_length_m / 2.0, pitch_width_m / 2.0),
        (11.0, pitch_width_m / 2.0),
        (pitch_length_m - 11.0, pitch_width_m / 2.0),
    )

    # 1. Drop ball detections within 1.0m of centre/penalty spots if no player is within 2.5m
    for rec in records:
        if rec.ball is None or rec.ball.pitch_xy is None:
            continue
        bx, by = rec.ball.pitch_xy
        near_spot = any(np.hypot(bx - sx, by - sy) <= 1.0 for sx, sy in pitch_spots)
        if not near_spot:
            continue
        player_near = any(
            p.pitch_xy is not None and np.hypot(bx - p.pitch_xy[0], by - p.pitch_xy[1]) <= 2.5
            for p in rec.players
        )
        if not player_near:
            rec.ball = None

    # 2. Drop consecutive ball detections where total displacement over a >= 0.8s window is < 0.6m
    static_indices: set[int] = set()
    n = len(records)
    i = 0
    while i < n:
        if records[i].ball is None or records[i].ball.pitch_xy is None or records[i].is_scene_cut:
            i += 1
            continue

        # Gather a contiguous segment of ball-present frames (no scene cuts)
        j = i
        while j < n and records[j].ball is not None and records[j].ball.pitch_xy is not None and not (j > i and records[j].is_scene_cut):
            j += 1

        # Sliding window inside [i, j) checking windows of duration >= 0.8s
        for start in range(i, j):
            t_start = records[start].timestamp_sec
            end = start
            while end + 1 < j and (records[end].timestamp_sec - t_start) < 0.8:
                end += 1
            if (records[end].timestamp_sec - t_start) >= 0.8:
                total_disp = 0.0
                for k in range(start + 1, end + 1):
                    x0, y0 = records[k - 1].ball.pitch_xy  # type: ignore[union-attr]
                    x1, y1 = records[k].ball.pitch_xy  # type: ignore[union-attr]
                    total_disp += float(np.hypot(x1 - x0, y1 - y0))
                if total_disp < 0.6:
                    for k in range(start, end + 1):
                        static_indices.add(k)
        i = j

    for idx in static_indices:
        records[idx].ball = None

    # 3. Linearly interpolate short missing ball gaps up to 0.4s (not across scene cuts)
    prev_ball_idx: Optional[int] = None
    for idx in range(n):
        rec = records[idx]
        if rec.is_scene_cut:
            prev_ball_idx = idx if rec.ball is not None else None
            continue

        if rec.ball is not None:
            if prev_ball_idx is not None and idx - prev_ball_idx > 1:
                b0 = records[prev_ball_idx].ball
                b1 = rec.ball
                t0 = records[prev_ball_idx].timestamp_sec
                t1 = rec.timestamp_sec
                dt_gap = t1 - t0
                if b0 is not None and 0.0 < dt_gap <= 0.4:
                    for k in range(prev_ball_idx + 1, idx):
                        alpha = (records[k].timestamp_sec - t0) / dt_gap
                        b_bbox = (
                            int(round(_lerp(b0.bbox[0], b1.bbox[0], alpha))),
                            int(round(_lerp(b0.bbox[1], b1.bbox[1], alpha))),
                            int(round(_lerp(b0.bbox[2], b1.bbox[2], alpha))),
                            int(round(_lerp(b0.bbox[3], b1.bbox[3], alpha))),
                        )
                        b_center = (
                            int(round(_lerp(b0.center_xy[0], b1.center_xy[0], alpha))),
                            int(round(_lerp(b0.center_xy[1], b1.center_xy[1], alpha))),
                        )
                        if b0.pitch_xy is not None and b1.pitch_xy is not None:
                            b_pitch: Optional[Tuple[float, float]] = (
                                round(_lerp(b0.pitch_xy[0], b1.pitch_xy[0], alpha), 2),
                                round(_lerp(b0.pitch_xy[1], b1.pitch_xy[1], alpha), 2),
                            )
                        else:
                            b_pitch = b0.pitch_xy if alpha < 0.5 else b1.pitch_xy

                        records[k].ball = BallFrameState(
                            bbox=b_bbox,
                            center_xy=b_center,
                            pitch_xy=b_pitch,
                            confidence=round(_lerp(b0.confidence, b1.confidence, alpha), 3),
                            is_interpolated=True,
                        )
            prev_ball_idx = idx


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

    def __init__(self, pitch_length_m: float = PITCH_LENGTH):
        self.kmeans: Optional[KMeans] = None
        self.pitch_length_m = pitch_length_m
        self.team_votes: Dict[int, deque] = {}
        self.stable_teams: Dict[int, str] = {}

    def reset_votes(self) -> None:
        self.team_votes.clear()
        self.stable_teams.clear()

    def smooth_team(self, track_id: int, team: str) -> str:
        if team not in ("HOME", "AWAY"):
            return team

        votes = self.team_votes.setdefault(track_id, deque(maxlen=7))
        votes.append(team)
        counts = Counter(votes)
        winner = counts.most_common(1)[0][0]
        stable = self.stable_teams.get(track_id)
        if stable is None and counts[winner] >= 2:
            self.stable_teams[track_id] = winner
        elif stable is not None and winner != stable and counts[winner] >= 4:
            self.stable_teams[track_id] = winner
        return self.stable_teams.get(track_id, team)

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
            if pitch_xy and (pitch_xy[0] < 16.5 or pitch_xy[0] > self.pitch_length_m - 16.5):
                return "GOALKEEPER"
            return "REFEREE"
        return "HOME" if int(np.argmin(dists)) == 0 else "AWAY"


def _filter_off_pitch_detections(
    detections: sv.Detections,
    homography: "PitchHomography",
) -> sv.Detections:
    if homography.H is None or len(detections) == 0:
        return detections

    boxes = detections.xyxy
    feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3])).astype(np.float32)
    projected = cv2.perspectiveTransform(feet.reshape(-1, 1, 2), homography.H).reshape(-1, 2)
    keep = (
        (projected[:, 0] >= -2.0)
        & (projected[:, 0] <= homography.pitch_length_m + 2.0)
        & (projected[:, 1] >= -2.0)
        & (projected[:, 1] <= homography.pitch_width_m + 2.0)
    )
    return detections[keep]


def _prepare_person_detections(
    detections: sv.Detections,
    homography: "PitchHomography",
) -> sv.Detections:
    deduplicated = detections.with_nms(threshold=0.45, class_agnostic=False)
    return _filter_off_pitch_detections(deduplicated, homography)


class PitchHomography:
    """Maps pixel coordinates into configurable metric pitch coordinates."""

    def __init__(
        self,
        image_pts: Optional[List[Tuple[float, float]]] = None,
        pitch_pts: Optional[List[Tuple[float, float]]] = None,
        pitch_length_m: float = PITCH_LENGTH,
        pitch_width_m: float = PITCH_WIDTH,
    ):
        self.pitch_length_m = pitch_length_m
        self.pitch_width_m = pitch_width_m
        self.H: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_mask: Optional[np.ndarray] = None
        self.confidence: float = 0.0
        if image_pts is not None or pitch_pts is not None:
            if not image_pts and not pitch_pts:
                return
            if image_pts is None or pitch_pts is None:
                raise ValueError("Calibration requires matching image and pitch points.")
            self.set_anchor(image_pts, pitch_pts)

    def set_anchor(
        self,
        image_pts: List[Tuple[float, float]],
        pitch_pts: List[Tuple[float, float]],
    ) -> None:
        homography, inliers = fit_pitch_homography(
            image_pts,
            pitch_pts,
            self.pitch_length_m,
            self.pitch_width_m,
        )
        self.H = homography
        self.prev_gray = None
        self.prev_mask = None
        self.confidence = float(np.count_nonzero(inliers) / len(inliers))

    def reset(self) -> None:
        self.H = None
        self.prev_gray = None
        self.prev_mask = None
        self.confidence = 0.0

    @staticmethod
    def _build_grass_mask(
        frame_bgr: np.ndarray,
        exclusion_bboxes: List[Tuple[int, int, int, int]],
        padding: int = 12,
    ) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([35, 40, 40], dtype=np.uint8)
        upper = np.array([85, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        h, w = mask.shape[:2]
        for x1, y1, x2, y2 in exclusion_bboxes:
            ex1 = max(0, int(x1) - padding)
            ey1 = max(0, int(y1) - padding)
            ex2 = min(w, int(x2) + padding)
            ey2 = min(h, int(y2) + padding)
            mask[ey1:ey2, ex1:ex2] = 0
        return mask

    def update_with_optical_flow(
        self,
        frame_bgr: np.ndarray,
        exclusion_bboxes: List[Tuple[int, int, int, int]],
    ) -> float:
        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        curr_mask = self._build_grass_mask(frame_bgr, exclusion_bboxes, padding=12)

        if self.H is None:
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return 0.0

        if self.prev_gray is None or self.prev_mask is None:
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 1.0
            return 1.0

        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=15,
            mask=self.prev_mask,
        )

        if p0 is None or len(p0) < 15:
            self.H = None
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return 0.0

        # Bidirectional Lucas-Kanade optical flow (forward + backward consistency check)
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, p0, None)
        if p1 is None or st_fwd is None:
            self.H = None
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return 0.0

        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, self.prev_gray, p1, None)
        if p0_back is None or st_bwd is None:
            self.H = None
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return 0.0

        fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
        valid = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < 1.5)

        pts_prev = p0.reshape(-1, 2)[valid]
        pts_curr = p1.reshape(-1, 2)[valid]

        # Exclude points that landed inside a masked-out player/ball region in the current frame
        h_img, w_img = curr_mask.shape[:2]
        if len(pts_curr) > 0:
            ix = np.clip(np.round(pts_curr[:, 0]).astype(int), 0, w_img - 1)
            iy = np.clip(np.round(pts_curr[:, 1]).astype(int), 0, h_img - 1)
            on_grass = curr_mask[iy, ix] > 0
            pts_prev = pts_prev[on_grass]
            pts_curr = pts_curr[on_grass]

        if len(pts_prev) < 15:
            self.H = None
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return 0.0

        H_delta, inliers = cv2.findHomography(pts_prev, pts_curr, cv2.RANSAC, 3.0)
        if H_delta is None or inliers is None:
            self.H = None
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return 0.0

        inlier_count = int(inliers.sum())
        inlier_ratio = float(np.clip(inlier_count / float(len(p0)), 0.0, 1.0))

        if inlier_ratio < 0.45 or inlier_count < 15:
            self.H = None
            self.prev_gray = curr_gray
            self.prev_mask = curr_mask
            self.confidence = 0.0
            return round(inlier_ratio, 3)

        try:
            H_delta_inv = np.linalg.inv(H_delta)
            updated = self.H @ H_delta_inv
            if abs(updated[2, 2]) > 1e-9:
                updated = updated / updated[2, 2]
            self.H = updated
            self.confidence = round(inlier_ratio, 3)
        except np.linalg.LinAlgError:
            self.H = None
            self.confidence = 0.0

        self.prev_gray = curr_gray
        self.prev_mask = curr_mask
        return self.confidence

    def to_pitch(self, pixel_xy: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        if self.H is None:
            return None
        pt = np.array([[[float(pixel_xy[0]), float(pixel_xy[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H.astype(np.float32))[0][0]
        x = float(np.clip(mapped[0], -2.0, self.pitch_length_m + 2.0))
        y = float(np.clip(mapped[1], -2.0, self.pitch_width_m + 2.0))
        return (round(x, 2), round(y, 2))


def reanchor_tracking_analysis(
    video_path: Path,
    analysis: MatchAnalysis,
    image_pts: List[Tuple[float, float]],
    pitch_pts: List[Tuple[float, float]],
    anchor_time_sec: float,
    pitch_dimensions: Optional[PitchDimensions] = None,
) -> MatchAnalysis:
    """Re-anchors homography at anchor_time_sec and propagates forward with optical flow on existing detections."""
    if not analysis.frames:
        return analysis
    if pitch_dimensions is None:
        pitch_dimensions = PitchDimensions(
            pitch_length_m=analysis.pitch_length_m,
            pitch_width_m=analysis.pitch_width_m,
        )
    dimensions_changed = (
        pitch_dimensions.pitch_length_m != analysis.pitch_length_m
        or pitch_dimensions.pitch_width_m != analysis.pitch_width_m
    )
    if dimensions_changed:
        anchor_time_sec = 0.0

    # Find nearest frame record to anchor_time_sec
    anchor_pos = min(
        range(len(analysis.frames)),
        key=lambda i: abs(analysis.frames[i].timestamp_sec - anchor_time_sec),
    )
    anchor_frame_idx = analysis.frames[anchor_pos].frame_idx
    stride = max(1, analysis.stride)
    fps = analysis.fps or 30.0
    dt = stride / fps

    # Select keyframe indices to propagate optical flow over (matching original stride)
    key_records: Dict[int, FrameRecord] = {}
    for rec in analysis.frames[anchor_pos:]:
        if rec.frame_idx == anchor_frame_idx or (rec.frame_idx - anchor_frame_idx) % stride == 0:
            key_records[rec.frame_idx] = rec

    homography = PitchHomography(
        image_pts,
        pitch_pts,
        pitch_dimensions.pitch_length_m,
        pitch_dimensions.pitch_width_m,
    )
    prev_pitch_pos: Dict[int, Tuple[float, float]] = {}
    speed_history: Dict[int, deque] = {}

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_frame_idx)
    cur_idx = anchor_frame_idx
    max_idx = analysis.frames[-1].frame_idx

    updated_keys: List[FrameRecord] = []

    while cap.isOpened() and cur_idx <= max_idx:
        ret, frame = cap.read()
        if not ret:
            break

        rec = key_records.get(cur_idx)
        if rec is not None:
            if rec.is_scene_cut and cur_idx != anchor_frame_idx:
                homography.reset()
                prev_pitch_pos.clear()
                speed_history.clear()

            excl: List[Tuple[int, int, int, int]] = [p.bbox for p in rec.players]
            if rec.ball is not None:
                excl.append(rec.ball.bbox)

            conf = homography.update_with_optical_flow(frame, excl)

            new_ball = None
            if rec.ball is not None:
                new_ball = rec.ball.model_copy(
                    update={"pitch_xy": homography.to_pitch(rec.ball.center_xy)}
                )

            new_players: List[PlayerFrameState] = []
            for p in rec.players:
                pxy = homography.to_pitch(p.foot_xy)
                spd = _compute_smoothed_speed_kmh(
                    p.track_id,
                    pxy,
                    dt,
                    prev_pitch_pos,
                    speed_history,
                )

                new_players.append(
                    p.model_copy(update={"pitch_xy": pxy, "speed_kmh": spd})
                )

            updated_keys.append(
                rec.model_copy(
                    update={
                        "homography_confidence": round(conf, 3),
                        "ball": new_ball,
                        "players": new_players,
                    }
                )
            )
        cur_idx += 1

    cap.release()

    propagated = _interpolate_skipped_frames(updated_keys, fps)
    _clean_ball_trajectory(
        propagated,
        fps,
        pitch_dimensions.pitch_length_m,
        pitch_dimensions.pitch_width_m,
    )
    combined = list(analysis.frames[:anchor_pos]) + propagated
    return analysis.model_copy(
        update={
            "frames": combined,
            "total_frames": len(combined),
            **pitch_dimensions.model_dump(),
        }
    )


class TacticalAnalyzer:
    def __init__(
        self,
        calib_image_pts: Optional[List[Tuple[float, float]]] = None,
        calib_pitch_pts: Optional[List[Tuple[float, float]]] = None,
        quality_mode: Literal["fast", "accurate"] = "fast",
        anchor_time_sec: float = 0.0,
        pitch_length_m: float = PITCH_LENGTH,
        pitch_width_m: float = PITCH_WIDTH,
    ):
        pitch_dimensions = PitchDimensions(
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
        )
        self.pitch_length_m = pitch_dimensions.pitch_length_m
        self.pitch_width_m = pitch_dimensions.pitch_width_m
        self.device = get_compute_device()
        self.quality_mode = quality_mode
        self.detector_config = get_detection_cache_config(quality_mode, self.device)
        resolution = int(self.detector_config["resolution"])
        self.stride = int(self.detector_config["stride"])

        self.calib_image_pts = calib_image_pts
        self.calib_pitch_pts = calib_pitch_pts
        self.anchor_time_sec = max(0.0, float(anchor_time_sec or 0.0))

        self.model = RFDETRNano(resolution=resolution)
        self.tracker = ByteTrackTracker(frame_rate=30)
        self.cut_detector = SceneCutDetector()
        self.clusterer = TeamClusterer(self.pitch_length_m)
        self.homography = PitchHomography(
            calib_image_pts if self.anchor_time_sec == 0.0 else None,
            calib_pitch_pts if self.anchor_time_sec == 0.0 else None,
            self.pitch_length_m,
            self.pitch_width_m,
        )
        self.prev_pitch_pos: Dict[int, Tuple[float, float]] = {}
        self.speed_history: Dict[int, deque] = {}
        self.detection_cache: List[Dict[str, object]] = []

    def _compute_speed_kmh(self, track_id: int, pitch_xy: Optional[Tuple[float, float]], dt: float) -> float:
        return _compute_smoothed_speed_kmh(
            track_id,
            pitch_xy,
            dt,
            self.prev_pitch_pos,
            self.speed_history,
        )

    def process_video(
        self,
        video_path: Path,
        job_id: str,
        video_url: str,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> MatchAnalysis:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        expected_total = max(1, (raw_total + self.stride - 1) // self.stride) if raw_total > 0 else 0
        dt = self.stride / fps

        anchor_frame_idx = int(round(self.anchor_time_sec * fps))
        anchored = self.anchor_time_sec == 0.0

        records: List[FrameRecord] = []
        frame_times: deque[float] = deque(maxlen=20)
        frame_idx = 0
        fitted = False

        while cap.isOpened():
            if cancel_event is not None and cancel_event.is_set():
                cap.release()
                raise RuntimeError("Analysis cancelled")

            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.stride != 0:
                frame_idx += 1
                continue

            frame_start = time.perf_counter()

            is_cut = self.cut_detector.is_cut(frame)
            if is_cut:
                self.tracker.reset()
                self.homography.reset()
                self.prev_pitch_pos.clear()
                self.speed_history.clear()
                self.clusterer.reset_votes()

            if (
                not anchored
                and self.calib_image_pts
                and self.calib_pitch_pts
                and frame_idx >= anchor_frame_idx
            ):
                self.homography.set_anchor(self.calib_image_pts, self.calib_pitch_pts)
                anchored = True

            t0 = time.perf_counter()
            detections = self.model.predict(frame, threshold=0.15)
            t_det = (time.perf_counter() - t0) * 1000

            person_mask = (detections.class_id == 1) & (detections.confidence >= 0.30)
            ball_mask = (detections.class_id == 37) & (detections.confidence >= 0.15)
            cache_mask = person_mask | ball_mask
            self.detection_cache.append(
                {
                    "frame_idx": frame_idx,
                    "detections": [
                        {
                            "class_id": int(detections.class_id[index]),
                            "confidence": round(float(detections.confidence[index]), 4),
                            "bbox": [round(float(value), 2) for value in detections.xyxy[index]],
                        }
                        for index in np.flatnonzero(cache_mask)
                    ],
                }
            )

            t1 = time.perf_counter()
            person_detections = _prepare_person_detections(
                detections[person_mask],
                self.homography,
            )
            tracked = self.tracker.update(person_detections)
            t_trk = (time.perf_counter() - t1) * 1000

            if not fitted and len(tracked) >= 6:
                self.clusterer.fit(frame, tracked.xyxy)
                fitted = True

            balls = detections[ball_mask]

            # Build exclusion bboxes for players, referees, and ball before updating grass optical flow
            exclusion_bboxes: List[Tuple[int, int, int, int]] = [
                tuple(map(int, xyxy)) for xyxy in tracked.xyxy
            ]
            for bxyxy in balls.xyxy:
                exclusion_bboxes.append(tuple(map(int, bxyxy)))

            homog_conf = self.homography.update_with_optical_flow(frame, exclusion_bboxes)

            ball_state: Optional[BallFrameState] = None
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
                team = self.clusterer.smooth_team(
                    int(tid),
                    self.clusterer.predict(frame, xyxy, pitch_xy),
                )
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
                    homography_confidence=round(homog_conf, 3),
                    ball=ball_state,
                    players=players_out,
                    latency_ms={"detection": round(t_det, 2), "tracking": round(t_trk, 2)},
                )
            )

            frame_times.append(time.perf_counter() - frame_start)
            done = len(records)
            avg_sec = sum(frame_times) / len(frame_times)
            remaining = max(0, expected_total - done) if expected_total > 0 else 0
            eta_sec = round(remaining * avg_sec, 1)
            pct = min(99, int((done / expected_total) * 100)) if expected_total > 0 else 0
            print(
                f"[PitchVision] {job_id} ({self.quality_mode}): {done}/{expected_total} ({pct}%) | ETA: {eta_sec:.1f}s | H-conf: {homog_conf:.2f}",
                flush=True,
            )
            if progress_callback is not None:
                progress_callback(done, expected_total, eta_sec)

            frame_idx += 1

        cap.release()

        final_records = _interpolate_skipped_frames(records, fps)
        _clean_ball_trajectory(
            final_records,
            fps,
            self.pitch_length_m,
            self.pitch_width_m,
        )

        return MatchAnalysis(
            job_id=job_id,
            video_url=video_url,
            fps=fps,
            width=width,
            height=height,
            device=self.device,
            stride=self.stride,
            total_frames=len(final_records),
            frames=final_records,
            pitch_length_m=self.pitch_length_m,
            pitch_width_m=self.pitch_width_m,
        )
