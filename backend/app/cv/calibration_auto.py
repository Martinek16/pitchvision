from itertools import combinations
from math import cos, radians, sin
from pathlib import Path
from threading import Event
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, linear_sum_assignment

from app.cv.calibration import calculate_pitch_homography
from app.schemas import AutoCalibrationRequest

DISTANCE_CLIP_PX = 25.0
MAX_SEARCH_WIDTH = 960
AUTO_MATCH_REQUIRED = 5


def _pitch_landmark_candidates(pitch_length_m: float, pitch_width_m: float) -> List[dict]:
    length = float(pitch_length_m)
    width = float(pitch_width_m)
    middle_y = width / 2.0
    candidates = []

    def add(landmark_id: str, x: float, y: float, topology: str = "P") -> None:
        candidates.append({
            "landmark_id": landmark_id,
            "pitch_point": (float(x), float(y)),
            "topology": topology,
        })

    add("corner-0-0", 0, 0, "L")
    add("corner-L-0", length, 0, "L")
    add("corner-L-W", length, width, "L")
    add("corner-0-W", 0, width, "L")
    add("halfway-0", length / 2, 0, "T")
    add("halfway-W", length / 2, width, "T")

    for prefix, x1, x2, half_width in (
        ("left-penalty", 0, 16.5, 20.16),
        ("right-penalty", length - 16.5, length, 20.16),
        ("left-goal", 0, 5.5, 9.16),
        ("right-goal", length - 5.5, length, 9.16),
    ):
        near_y = middle_y - half_width
        far_y = middle_y + half_width
        near_type = "T"
        add(f"{prefix}-near-top", x1, near_y, near_type)
        add(f"{prefix}-far-top", x2, near_y, "L")
        add(f"{prefix}-far-bottom", x2, far_y, "L")
        add(f"{prefix}-near-bottom", x1, far_y, near_type)

    add("center", length / 2, middle_y)
    add("penalty-0", 11.0, middle_y)
    add("penalty-L", length - 11.0, middle_y)
    for label, angle in (
        ("right", 0), ("bottom-right", 45), ("bottom", 90), ("bottom-left", 135),
        ("left", 180), ("top-left", 225), ("top", 270), ("top-right", 315),
    ):
        angle_radians = radians(angle)
        add(
            f"center-circle-{label}",
            length / 2 + 9.15 * cos(angle_radians),
            middle_y + 9.15 * sin(angle_radians),
        )
    add("left-penalty-arc-apex", 20.15, middle_y)
    add("right-penalty-arc-apex", length - 20.15, middle_y)
    return [
        item for item in candidates
        if 0 <= item["pitch_point"][0] <= length
        and 0 <= item["pitch_point"][1] <= width
    ]


def extract_pitch_line_distance(frame_bgr: np.ndarray) -> dict:
    """Build a clipped distance transform from white pixels adjacent to grass."""
    height, width = frame_bgr.shape[:2]
    scale = min(1.0, MAX_SEARCH_WIDTH / max(width, height))
    if scale < 1.0:
        working = cv2.resize(
            frame_bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        working = frame_bgr

    hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
    grass = cv2.inRange(
        hsv,
        np.array([25, 30, 25], dtype=np.uint8),
        np.array([100, 255, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, kernel)
    grass_nearby = cv2.dilate(
        grass,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
    )

    white = (
        (lab[:, :, 0] >= 175)
        & (hsv[:, :, 1] <= 115)
        & (hsv[:, :, 2] >= 165)
        & (grass_nearby > 0)
    ).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)

    rows_with_grass = np.flatnonzero(np.count_nonzero(grass, axis=1) > working.shape[1] * 0.015)
    if len(rows_with_grass):
        first_grass_row = int(rows_with_grass[0])
        white[:max(0, first_grass_row - 3)] = 0

    inverse = cv2.bitwise_not(white)
    distance = cv2.distanceTransform(inverse, cv2.DIST_L2, 3)
    np.minimum(distance, DISTANCE_CLIP_PX, out=distance)
    segments = cv2.HoughLinesP(
        white,
        rho=1,
        theta=np.pi / 180,
        threshold=16,
        minLineLength=10,
        maxLineGap=6,
    )
    return {
        "distance": distance.astype(np.float32),
        "line_mask": white,
        "line_segments": (
            segments.reshape(-1, 4).astype(np.float64)
            if segments is not None
            else np.empty((0, 4), dtype=np.float64)
        ),
        "scale": scale,
        "image_size": (working.shape[1], working.shape[0]),
    }


def _line_intersection(first: np.ndarray, second: np.ndarray) -> Optional[np.ndarray]:
    p = first[:2]
    r = first[2:] - p
    q = second[:2]
    s = second[2:] - q
    denominator = float(r[0] * s[1] - r[1] * s[0])
    if abs(denominator) < 1e-6:
        return None
    offset = q - p
    t = float(offset[0] * s[1] - offset[1] * s[0]) / denominator
    u = float(offset[0] * r[1] - offset[1] * r[0]) / denominator
    if not (0 <= t <= 1 and 0 <= u <= 1):
        return None
    return p + t * r


def detect_local_pitch_feature(
    frame_bgr: np.ndarray,
    x_px: float,
    y_px: float,
    search_radius_px: int = 25,
    *,
    line_segments: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
) -> Optional[dict]:
    """Snap a click to a nearby clear, non-parallel line intersection if present."""
    if line_segments is None or scale is None:
        evidence = extract_pitch_line_distance(frame_bgr)
        line_segments = evidence["line_segments"]
        scale = evidence["scale"]
    point = np.array([x_px * scale, y_px * scale], dtype=np.float64)
    if line_segments is None or len(line_segments) < 2:
        return None
    radius = search_radius_px * scale
    intersections = []
    for first, second in combinations(line_segments, 2):
        first_direction = first[2:] - first[:2]
        second_direction = second[2:] - second[:2]
        cross = abs(float(
            first_direction[0] * second_direction[1]
            - first_direction[1] * second_direction[0]
        ))
        if cross < 0.3 * np.linalg.norm(first_direction) * np.linalg.norm(second_direction):
            continue
        intersection = _line_intersection(first, second)
        if intersection is None or np.linalg.norm(intersection - point) > radius:
            continue
        intersections.append((intersection, first, second))
    if not intersections:
        return None
    nearest, first, second = min(
        intersections,
        key=lambda item: np.linalg.norm(item[0] - point),
    )
    at_endpoint = lambda segment: min(
        np.linalg.norm(nearest - segment[:2]),
        np.linalg.norm(nearest - segment[2:]),
    ) <= max(4.0, 4.0 * scale)
    endpoint_count = int(at_endpoint(first)) + int(at_endpoint(second))
    return {
        "detected_point": (float(nearest[0] / scale), float(nearest[1] / scale)),
        "confidence": 0.7,
        "topology": "L" if endpoint_count == 2 else "T" if endpoint_count == 1 else "X",
    }


def _pitch_line_samples(pitch_length_m: float, pitch_width_m: float) -> np.ndarray:
    length, width = pitch_length_m, pitch_width_m
    middle_y = width / 2
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = [
        ((0, 0), (length, 0)),
        ((length, 0), (length, width)),
        ((length, width), (0, width)),
        ((0, width), (0, 0)),
        ((length / 2, 0), (length / 2, width)),
    ]
    for x1, x2, half_width in (
        (0, 16.5, 20.16),
        (length - 16.5, length, 20.16),
        (0, 5.5, 9.16),
        (length - 5.5, length, 9.16),
    ):
        y1, y2 = middle_y - half_width, middle_y + half_width
        segments.extend([
            ((x1, y1), (x2, y1)),
            ((x2, y1), (x2, y2)),
            ((x2, y2), (x1, y2)),
            ((x1, y2), (x1, y1)),
        ])

    samples = []
    for start, end in segments:
        for alpha in np.linspace(0, 1, 18):
            samples.append((
                start[0] + (end[0] - start[0]) * alpha,
                start[1] + (end[1] - start[1]) * alpha,
            ))
    for alpha in np.linspace(0, 2 * np.pi, 96, endpoint=False):
        samples.append((
            length / 2 + 9.15 * cos(float(alpha)),
            middle_y + 9.15 * sin(float(alpha)),
        ))
    return np.asarray(samples, dtype=np.float64)


def _camera_bounds(image_size: Tuple[int, int], pitch_length_m: float) -> Tuple[np.ndarray, np.ndarray]:
    width, height = image_size
    lower = np.asarray([
        0.0, -45.0, 10.0, -55.0, 8.0, width * 0.35,
        width * 0.40, height * 0.35, -3.0,
    ])
    upper = np.asarray([
        pitch_length_m, -15.0, 30.0, 55.0, 65.0, width * 3.0,
        width * 0.60, height * 0.65, 3.0,
    ])
    return lower, upper


def project_broadcast_camera(
    pitch_points: np.ndarray,
    pose: Sequence[float],
    flip_half: bool = False,
    pitch_length_m: float = 105.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project pitch-plane points through the bounded sideline PTZ camera model."""
    points = np.asarray(pitch_points, dtype=np.float64).reshape(-1, 2).copy()
    if flip_half:
        points[:, 0] = pitch_length_m - points[:, 0]
    camera_x, camera_y, camera_z, pan_deg, tilt_deg, focal, principal_x, principal_y, roll_deg = pose
    pan, tilt, roll = radians(pan_deg), radians(tilt_deg), radians(roll_deg)
    forward = np.asarray([
        sin(pan) * cos(tilt),
        cos(pan) * cos(tilt),
        -sin(tilt),
    ])
    right = np.asarray([cos(pan), -sin(pan), 0.0])
    up = np.cross(right, forward)
    rolled_right = cos(roll) * right + sin(roll) * up
    rolled_up = -sin(roll) * right + cos(roll) * up

    relative = np.column_stack((
        points[:, 0] - camera_x,
        points[:, 1] - camera_y,
        np.full(len(points), -camera_z),
    ))
    depth = relative @ forward
    horizontal = relative @ rolled_right
    vertical = relative @ rolled_up
    valid = depth > 0.1
    projected = np.full((len(points), 2), np.nan, dtype=np.float64)
    projected[valid, 0] = focal * horizontal[valid] / depth[valid] + principal_x
    projected[valid, 1] = principal_y - focal * vertical[valid] / depth[valid]
    valid &= np.isfinite(projected).all(axis=1)
    return projected, valid


def _flip_candidates(points: np.ndarray, locked: Dict[int, np.ndarray], pitch_length_m: float):
    remaining = set(range(len(points)))
    output = points.copy()
    for index, pitch_point in locked.items():
        if index < 0 or index >= len(points):
            continue
        if pitch_length_m - pitch_point[0] < pitch_point[0]:
            output[index, 0] = pitch_length_m - pitch_point[0]
        remaining.discard(index)
    return output, remaining


def _assign_landmarks(
    pose: Sequence[float],
    clicks: np.ndarray,
    candidates: List[dict],
    locked_by_index: Dict[int, np.ndarray],
    image_size: Tuple[int, int],
    pitch_length_m: float,
    flip_half: bool,
) -> Optional[Tuple[Dict[int, int], np.ndarray]]:
    candidate_points = np.asarray([item["pitch_point"] for item in candidates], dtype=np.float64)
    projected, valid = project_broadcast_camera(
        candidate_points,
        pose,
        flip_half=flip_half,
        pitch_length_m=pitch_length_m,
    )
    width, height = image_size
    valid &= (
        (projected[:, 0] >= -width * 0.15)
        & (projected[:, 0] <= width * 1.15)
        & (projected[:, 1] >= -height * 0.15)
        & (projected[:, 1] <= height * 1.15)
    )
    available = np.flatnonzero(valid)
    if len(available) < len(clicks) - len(locked_by_index):
        return None

    reserved = set()
    assignments: Dict[int, int] = {}
    for click_index, pitch_point in locked_by_index.items():
        assignments[click_index] = -1
        if not len(available):
            continue
        nearest = available[np.argmin(np.linalg.norm(candidate_points[available] - pitch_point, axis=1))]
        if np.linalg.norm(candidate_points[nearest] - pitch_point) <= 1.5:
            reserved.add(int(nearest))
    free_clicks = [index for index in range(len(clicks)) if index not in locked_by_index]
    free_candidates = np.asarray([index for index in available if int(index) not in reserved], dtype=int)
    if len(free_candidates) < len(free_clicks):
        return None
    if free_clicks:
        costs = np.linalg.norm(
            clicks[free_clicks, None, :] - projected[None, free_candidates, :],
            axis=2,
        )
        rows, columns = linear_sum_assignment(costs)
        for row, column in zip(rows, columns):
            assignments[free_clicks[int(row)]] = int(free_candidates[int(column)])
    return assignments, projected


def _sample_chamfer(
    pose: Sequence[float],
    line_samples: np.ndarray,
    distance_map: np.ndarray,
    image_size: Tuple[int, int],
    pitch_length_m: float,
    flip_half: bool,
) -> Tuple[float, np.ndarray]:
    projected, valid_depth = project_broadcast_camera(
        line_samples,
        pose,
        flip_half=flip_half,
        pitch_length_m=pitch_length_m,
    )
    width, height = image_size
    visible = (
        valid_depth
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width - 1)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height - 1)
    )
    values = np.full(len(projected), DISTANCE_CLIP_PX, dtype=np.float64)
    if np.any(visible):
        coordinates = projected[visible].T
        values[visible] = map_coordinates(
            distance_map,
            coordinates[[1, 0]],
            order=1,
            mode="constant",
            cval=DISTANCE_CLIP_PX,
        )
    visible_fraction = float(np.count_nonzero(visible) / max(len(projected), 1))
    if visible_fraction < 0.12:
        return DISTANCE_CLIP_PX, projected
    # Use the visible portion: occluded/out-of-frame markings are not evidence.
    return float(np.mean(np.minimum(values[visible], DISTANCE_CLIP_PX))), projected


def _point_targets(
    clicks: np.ndarray,
    assignments: Dict[int, int],
    candidates: List[dict],
    locked_by_index: Dict[int, np.ndarray],
    flip_half: bool,
    pitch_length_m: float,
) -> np.ndarray:
    targets = np.empty_like(clicks)
    for index, candidate_index in assignments.items():
        if candidate_index < 0:
            target = locked_by_index[index].copy()
            if flip_half:
                target[0] = pitch_length_m - target[0]
            targets[index] = target
        else:
            targets[index] = candidates[candidate_index]["pitch_point"]
            if flip_half:
                targets[index, 0] = pitch_length_m - targets[index, 0]
    return targets


def _fit_pose(
    initial_pose: np.ndarray,
    clicks: np.ndarray,
    targets: np.ndarray,
    locked_indices: set,
    line_samples: np.ndarray,
    distance_map: np.ndarray,
    image_size: Tuple[int, int],
    pitch_length_m: float,
    flip_half: bool,
    bounds: Tuple[np.ndarray, np.ndarray],
    cancel_event: Optional[Event] = None,
) -> np.ndarray:
    lower, upper = bounds
    locked_mask = np.asarray([index in locked_indices for index in range(len(clicks))])

    def residuals(pose):
        if cancel_event is not None and cancel_event.is_set():
            return np.full(2 * len(clicks) + len(line_samples), 1e3, dtype=np.float64)
        projected, valid = project_broadcast_camera(
            targets,
            pose,
            flip_half=False,
            pitch_length_m=pitch_length_m,
        )
        point_residual = np.nan_to_num(projected - clicks, nan=1000.0, posinf=1000.0, neginf=-1000.0)
        point_weights = np.where(locked_mask, 2.5, 1.0)[:, None]
        point_residual = (point_residual * point_weights).reshape(-1)
        chamfer, line_projection = _sample_chamfer(
            pose,
            line_samples,
            distance_map,
            image_size,
            pitch_length_m,
            flip_half,
        )
        valid_line = (
            np.isfinite(line_projection).all(axis=1)
            & (line_projection[:, 0] >= 0)
            & (line_projection[:, 0] < image_size[0] - 1)
            & (line_projection[:, 1] >= 0)
            & (line_projection[:, 1] < image_size[1] - 1)
        )
        line_values = np.full(len(line_projection), DISTANCE_CLIP_PX, dtype=np.float64)
        if np.any(valid_line):
            line_values[valid_line] = map_coordinates(
                distance_map,
                line_projection[valid_line].T[[1, 0]],
                order=1,
                mode="constant",
                cval=DISTANCE_CLIP_PX,
            )
        return np.concatenate((point_residual, line_values * 0.65))

    result = least_squares(
        residuals,
        np.clip(initial_pose, lower + 1e-6, upper - 1e-6),
        bounds=bounds,
        loss="soft_l1",
        f_scale=5.0,
        x_scale="jac",
        max_nfev=45,
    )
    return result.x


def _empty_result(
    clicks: Sequence[dict],
    message: str,
    required: int = AUTO_MATCH_REQUIRED,
    request_seq: int = 0,
) -> dict:
    return {
        "status": "collecting",
        "message": message,
        "collected_points": len(clicks),
        "required_points": required,
        "confidence": 0.0,
        "ambiguous_side": False,
        "request_seq": request_seq,
        "visible_pitch_outline": [],
        "points": [
            {
                "click_id": str(item.get("click_id", index)),
                "image_point": item["image_point"],
                "pitch_point": None,
                "landmark_id": None,
                "status": "predicted",
                "confidence": 0.0,
                "feature_type": None,
            }
            for index, item in enumerate(clicks)
        ],
        "homography": None,
    }


def auto_match_landmarks(
    features: List[Optional[dict]],
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    *,
    distance_map: Optional[np.ndarray] = None,
    image_size: Optional[Tuple[int, int]] = None,
    locked_pairs: Optional[Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    flip_half: bool = False,
    side_resolved: bool = False,
    request_seq: int = 0,
    cancel_event: Optional[Event] = None,
) -> dict:
    """Match arbitrary video clicks to field landmarks under a bounded sideline PTZ model."""
    clicks = [
        item if item is not None else {"image_point": (float("nan"), float("nan"))}
        for item in features
    ]
    locked_pairs = locked_pairs or {}
    usable = [
        index for index, item in enumerate(clicks)
        if np.isfinite(item["image_point"]).all()
    ]
    locked_by_index = {}
    for index in usable:
        click_id = str(clicks[index].get("click_id", index))
        if click_id in locked_pairs:
            locked_by_index[index] = np.asarray(locked_pairs[click_id][1], dtype=np.float64)
    eligible_count = max(len(usable), len(locked_by_index))
    if eligible_count < AUTO_MATCH_REQUIRED and len(locked_by_index) < 4:
        remaining = max(0, AUTO_MATCH_REQUIRED - eligible_count)
        return _empty_result(
            clicks,
            f"Click {AUTO_MATCH_REQUIRED} visible pitch landmarks ({eligible_count}/{AUTO_MATCH_REQUIRED}); {remaining} more needed.",
            request_seq=request_seq,
        )
    if len(usable) < 4:
        return _empty_result(clicks, "Add at least 4 non-collinear video points.", request_seq=request_seq)

    image_points = np.asarray([
        clicks[index].get("detected_point") or clicks[index]["image_point"]
        for index in usable
    ], dtype=np.float64)
    if np.linalg.matrix_rank(np.column_stack((image_points, np.ones(len(image_points))))) < 3:
        return _empty_result(
            clicks,
            "The selected points are nearly collinear; click landmarks spread across the visible pitch.",
            request_seq=request_seq,
        )
    if distance_map is None or image_size is None:
        return _empty_result(
            clicks,
            "A grass-and-line distance map is required to score camera hypotheses.",
            request_seq=request_seq,
        )

    global_to_local = {global_index: local_index for local_index, global_index in enumerate(usable)}
    click_ids = [str(clicks[index].get("click_id", index)) for index in usable]
    local_locked = {
        global_to_local[index]: pitch_point
        for index, pitch_point in locked_by_index.items()
        if index in global_to_local
    }
    candidates = _pitch_landmark_candidates(pitch_length_m, pitch_width_m)
    candidate_points = np.asarray([candidate["pitch_point"] for candidate in candidates])
    line_samples = _pitch_line_samples(pitch_length_m, pitch_width_m)
    lower, upper = _camera_bounds(image_size, pitch_length_m)
    width, _ = image_size
    pose_grid = []
    for camera_x in (0.18 * pitch_length_m, 0.5 * pitch_length_m, 0.82 * pitch_length_m):
        for camera_y in (-20.0, -35.0, -50.0):
            for camera_z in (13.0, 25.0):
                for pan in (-35.0, 0.0, 35.0):
                    for tilt in (14.0, 28.0, 44.0, 58.0):
                        for focal in (0.55 * width, 1.25 * width, 2.5 * width):
                            pose_grid.append(np.asarray([
                                camera_x, camera_y, camera_z, pan, tilt, focal,
                                width * 0.5, image_size[1] * 0.5, 0.0,
                            ]))

    coarse = []
    for pose in pose_grid:
        if cancel_event is not None and cancel_event.is_set():
            return _empty_result(clicks, "Superseded by newer calibration clicks.", request_seq=request_seq)
        assignment_result = _assign_landmarks(
            pose,
            image_points,
            candidates,
            local_locked,
            image_size,
            pitch_length_m,
            flip_half,
        )
        if assignment_result is None:
            continue
        assignments, projected = assignment_result
        targets = _point_targets(
            image_points,
            assignments,
            candidates,
            local_locked,
            flip_half,
            pitch_length_m,
        )
        point_cost = 0.0
        for index, candidate_index in assignments.items():
            prediction = (
                projected[assignments[index]]
                if candidate_index >= 0
                else project_broadcast_camera(
                    targets[index:index + 1],
                    pose,
                    pitch_length_m=pitch_length_m,
                )[0][0]
            )
            point_cost += min(float(np.linalg.norm(prediction - image_points[index])), 150.0)
        point_cost /= max(len(assignments), 1)
        chamfer, _ = _sample_chamfer(
            pose,
            line_samples,
            distance_map,
            image_size,
            pitch_length_m,
            flip_half,
        )
        coarse.append((point_cost + chamfer * 1.35, pose, assignments, targets))
    if not coarse:
        return _empty_result(
            clicks,
            "The clicks do not fit the supported sideline-camera view; add points or adjust a radar anchor.",
            request_seq=request_seq,
        )

    refined_hypotheses = []
    for _, initial_pose, initial_assignments, _ in sorted(coarse, key=lambda item: item[0])[:10]:
        if cancel_event is not None and cancel_event.is_set():
            return _empty_result(clicks, "Superseded by newer calibration clicks.", request_seq=request_seq)
        assignments = initial_assignments
        pose = initial_pose
        for _ in range(2):
            targets = _point_targets(
                image_points,
                assignments,
                candidates,
                local_locked,
                flip_half,
                pitch_length_m,
            )
            pose = _fit_pose(
                pose,
                image_points,
                targets,
                set(local_locked),
                line_samples,
                distance_map,
                image_size,
                pitch_length_m,
                flip_half,
                (lower, upper),
                cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                return _empty_result(clicks, "Superseded by newer calibration clicks.", request_seq=request_seq)
            reassigned = _assign_landmarks(
                pose,
                image_points,
                candidates,
                local_locked,
                image_size,
                pitch_length_m,
                flip_half,
            )
            if reassigned is None:
                break
            assignments = reassigned[0]

        targets = _point_targets(
            image_points,
            assignments,
            candidates,
            local_locked,
            flip_half,
            pitch_length_m,
        )
        projected, valid = project_broadcast_camera(
            targets,
            pose,
            pitch_length_m=pitch_length_m,
        )
        point_errors = np.linalg.norm(projected - image_points, axis=1)
        point_inliers = valid & (point_errors <= max(18.0, image_size[0] * 0.018))
        inlier_count = int(np.count_nonzero(point_inliers))
        if inlier_count < 4:
            continue
        try:
            homography, ransac_inliers = calculate_pitch_homography(
                image_points.tolist(),
                targets.tolist(),
                pitch_length_m,
                pitch_width_m,
                reprojection_threshold_m=3.0,
            )
        except ValueError:
            homography, ransac_inliers = None, None
        chamfer, _ = _sample_chamfer(
            pose,
            line_samples,
            distance_map,
            image_size,
            pitch_length_m,
            flip_half,
        )
        if homography is None:
            continue
        inlier_count = int(np.count_nonzero(ransac_inliers))
        inlier_ratio = inlier_count / len(image_points)
        point_rmse = float(np.sqrt(np.mean(np.square(point_errors))))
        # Line evidence prevents a geometrically plausible but visually misplaced fit.
        score = point_rmse + chamfer * 1.5
        refined_hypotheses.append({
            "pose": pose,
            "assignments": assignments,
            "targets": targets,
            "homography": homography,
            "inliers": ransac_inliers.reshape(-1).astype(bool),
            "inlier_count": inlier_count,
            "inlier_ratio": inlier_ratio,
            "point_rmse": point_rmse,
            "chamfer": chamfer,
            "score": score,
        })
    if not refined_hypotheses:
        return _empty_result(
            clicks,
            "No reliable PTZ/line match yet. Add another visible landmark or manually correct a radar point.",
            request_seq=request_seq,
        )
    best = min(refined_hypotheses, key=lambda item: item["score"])
    homography = best["homography"]
    residual_gate = best["inlier_count"] >= max(5, int(np.ceil(len(image_points) * 0.70)))
    line_gate = best["chamfer"] <= 10.0
    pose_gate = best["point_rmse"] <= 18.0
    has_asymmetric_manual_anchor = any(
        abs(float(point[0]) - pitch_length_m / 2.0) > 1.0
        for point in locked_by_index.values()
    )
    side_ambiguous = not (side_resolved or has_asymmetric_manual_anchor)
    confirmed = residual_gate and line_gate and pose_gate and not side_ambiguous
    confidence = float(np.clip(
        best["inlier_ratio"] * np.exp(-best["chamfer"] / 25.0)
        * np.exp(-best["point_rmse"] / 45.0),
        0.0,
        1.0,
    ))

    output_by_global: Dict[int, dict] = {}
    for local_index, global_index in enumerate(usable):
        if local_index in local_locked:
            pitch_point = local_locked[local_index].copy()
            landmark_id = None
            source = "manual"
        else:
            candidate_index = best["assignments"].get(local_index)
            if candidate_index is None or candidate_index < 0:
                continue
            pitch_point = np.asarray(candidates[candidate_index]["pitch_point"], dtype=np.float64)
            if flip_half:
                pitch_point[0] = pitch_length_m - pitch_point[0]
            landmark_id = candidates[candidate_index]["landmark_id"]
            source = "auto"
        local_inlier = bool(best["inliers"][local_index])
        output_by_global[global_index] = {
            "click_id": click_ids[local_index],
            "image_point": clicks[global_index]["image_point"],
            "pitch_point": tuple(float(value) for value in pitch_point),
            "landmark_id": landmark_id,
            "source": source,
            "status": "confirmed" if confirmed and local_inlier else "predicted",
            "confidence": confidence if confirmed and local_inlier else 0.0,
            "feature_type": clicks[global_index].get("topology"),
        }

    for index, click in enumerate(clicks):
        output_by_global.setdefault(index, {
            "click_id": str(click.get("click_id", index)),
            "image_point": click["image_point"],
            "pitch_point": None,
            "landmark_id": None,
            "source": "auto",
            "status": "predicted",
            "confidence": 0.0,
            "feature_type": click.get("topology"),
        })

    width_px, height_px = image_size
    image_corners = np.asarray(
        [[[0, 0], [width_px - 1, 0], [width_px - 1, height_px - 1], [0, height_px - 1]]],
        dtype=np.float32,
    )
    try:
        inverse = np.linalg.inv(homography)
        outline = cv2.perspectiveTransform(image_corners, inverse.astype(np.float32))[0]
        outline[:, 0] = np.clip(outline[:, 0], 0, pitch_length_m)
        outline[:, 1] = np.clip(outline[:, 1], 0, pitch_width_m)
        visible_outline = [tuple(float(value) for value in point) for point in outline]
    except (np.linalg.LinAlgError, cv2.error):
        visible_outline = []

    message = (
        "Pitch side is symmetric; choose the orientation with Flip Half."
        if side_ambiguous and residual_gate and line_gate and pose_gate
        else "The camera pose or white-line match is uncertain. Add a visible point or correct a radar anchor."
        if not confirmed
        else (
            f"{best['inlier_count']}/{len(image_points)} landmarks fit; "
            f"line distance {best['chamfer']:.1f}px."
        )
    )
    return {
        "status": "confirmed" if confirmed else "predicted",
        "message": message,
        "collected_points": len(clicks),
        "required_points": AUTO_MATCH_REQUIRED,
        "confidence": confidence,
        "ambiguous_side": side_ambiguous,
        "request_seq": request_seq,
        "visible_pitch_outline": visible_outline,
        "points": [output_by_global[index] for index in range(len(clicks))],
        "homography": homography.tolist() if confirmed else None,
    }


def estimate_auto_calibration(
    video_path: Path,
    request: AutoCalibrationRequest,
    cancel_event: Optional[Event] = None,
) -> dict:
    """Extract one anchor frame and score its clicks against grass-line evidence."""
    click_ids = request.click_ids or [str(index) for index in range(len(request.image_points))]
    locked_by_id = {
        pair.click_id: (pair.image_point, pair.pitch_point)
        for pair in request.locked_pairs
    }
    if len(request.image_points) < AUTO_MATCH_REQUIRED and len(locked_by_id) < 4:
        return _empty_result(
            [
                {"click_id": click_id, "image_point": point}
                for click_id, point in zip(click_ids, request.image_points)
            ],
            f"Click {AUTO_MATCH_REQUIRED} visible pitch landmarks ({len(request.image_points)}/{AUTO_MATCH_REQUIRED}); {AUTO_MATCH_REQUIRED - len(request.image_points)} more needed.",
            request_seq=request.request_seq,
        )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("The uploaded video could not be opened for calibration.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_index = max(
            0,
            int(round(request.anchor_time_sec * (fps if fps > 0 else 30.0))),
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()
        if not success or frame is None:
            raise ValueError("Could not read the selected video frame for calibration.")
        height, width = frame.shape[:2]
        if any(x >= width or y >= height for x, y in request.image_points):
            raise ValueError("A calibration click lies outside the video frame.")

        evidence = extract_pitch_line_distance(frame)
        scale = evidence["scale"]
        features = []
        for click_id, point in zip(click_ids, request.image_points):
            image_point = np.asarray(point, dtype=np.float64)
            click_scaled = image_point * scale
            detected = detect_local_pitch_feature(
                frame,
                point[0],
                point[1],
                line_segments=evidence["line_segments"],
                scale=scale,
            )
            snapped = detected["detected_point"] if detected else None
            features.append({
                "click_id": click_id,
                "image_point": tuple(float(value) for value in image_point),
                "detected_point": tuple(float(value) * scale for value in snapped) if snapped else tuple(click_scaled),
                "topology": detected.get("topology") if detected else None,
            })
        locked_scaled = {
            click_id: (np.asarray(image_xy, dtype=np.float64) * scale, pitch_xy)
            for click_id, (image_xy, pitch_xy) in locked_by_id.items()
        }
        result = auto_match_landmarks(
            features,
            request.pitch_length_m,
            request.pitch_width_m,
            distance_map=evidence["distance"],
            image_size=evidence["image_size"],
            locked_pairs=locked_scaled,
            flip_half=request.flip_half,
            side_resolved=request.side_resolved or request.flip_half,
            request_seq=request.request_seq,
            cancel_event=cancel_event,
        )
        if result["status"] == "confirmed":
            pitch_points = [point["pitch_point"] for point in result["points"]]
            try:
                homography, inliers = calculate_pitch_homography(
                    request.image_points,
                    pitch_points,
                    request.pitch_length_m,
                    request.pitch_width_m,
                )
            except ValueError:
                homography, inliers = None, None
            if homography is None or inliers is None:
                result["status"] = "predicted"
                result["message"] = (
                    "The matched points do not validate at the original click locations. "
                    "Add another visible landmark or correct a radar point."
                )
                result["confidence"] = 0.0
                result["homography"] = None
                for point in result["points"]:
                    point["status"] = "predicted"
                    point["confidence"] = 0.0
            else:
                result["homography"] = homography.tolist()
                for point, inlier in zip(result["points"], inliers.reshape(-1)):
                    if not inlier:
                        point["status"] = "predicted"
                        point["confidence"] = 0.0
        return result
    finally:
        cap.release()
