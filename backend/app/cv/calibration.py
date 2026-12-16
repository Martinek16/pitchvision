from itertools import combinations
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _has_nondegenerate_quad(points: np.ndarray) -> bool:
    scale = max(float(np.ptp(points, axis=0).max()), 1.0)
    area_tolerance = max(1e-8, scale * scale * 1e-10)

    for quad in combinations(points, 4):
        for indices in combinations(range(4), 3):
            a, b, c = (quad[index] for index in indices)
            ab = b - a
            ac = c - a
            if abs(float(ab[0] * ac[1] - ab[1] * ac[0])) <= area_tolerance:
                break
        else:
            return True
    return False


def homography_orientation_is_valid(
    homography: np.ndarray,
    image_points: np.ndarray,
) -> bool:
    points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    denominators = (
        homography[2, 0] * points[:, 0]
        + homography[2, 1] * points[:, 1]
        + homography[2, 2]
    )
    if not np.isfinite(denominators).all() or np.any(np.abs(denominators) <= 1e-10):
        return False
    orientations = np.linalg.det(homography) / denominators ** 3
    return bool(
        np.isfinite(orientations).all()
        and np.all(np.abs(orientations) > 1e-12)
        and (np.all(orientations > 0) or np.all(orientations < 0))
    )


def validate_calibration_points(
    image_points: List[Tuple[float, float]],
    pitch_points: List[Tuple[float, float]],
    pitch_length_m: float,
    pitch_width_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        image = np.asarray(image_points, dtype=np.float64)
        pitch = np.asarray(pitch_points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Calibration coordinates must be numeric pairs.") from exc

    if (
        image.ndim != 2
        or pitch.ndim != 2
        or image.shape[1:] != (2,)
        or pitch.shape[1:] != (2,)
        or len(image) < 4
        or len(image) != len(pitch)
    ):
        raise ValueError("Calibration requires at least 4 matching image and pitch points.")

    if (
        not np.isfinite(image).all()
        or not np.isfinite(pitch).all()
        or not np.isfinite([pitch_length_m, pitch_width_m]).all()
        or pitch_length_m <= 0
        or pitch_width_m <= 0
    ):
        raise ValueError("Calibration coordinates and pitch dimensions must be finite and positive.")

    if (image < 0).any():
        raise ValueError("Image calibration coordinates cannot be negative.")
    if (
        (pitch[:, 0] < 0).any()
        or (pitch[:, 0] > pitch_length_m).any()
        or (pitch[:, 1] < 0).any()
        or (pitch[:, 1] > pitch_width_m).any()
    ):
        raise ValueError("Pitch calibration points must lie within the pitch dimensions.")

    if not _has_nondegenerate_quad(image) or not _has_nondegenerate_quad(pitch):
        raise ValueError("Calibration points must include 4 non-collinear correspondences.")

    return image.astype(np.float32), pitch.astype(np.float32)


def calculate_pitch_homography(
    image_points: List[Tuple[float, float]],
    pitch_points: List[Tuple[float, float]],
    pitch_length_m: float,
    pitch_width_m: float,
    reprojection_threshold_m: float = 3.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not np.isfinite(reprojection_threshold_m) or reprojection_threshold_m <= 0:
        raise ValueError("Homography reprojection threshold must be finite and positive.")
    image, pitch = validate_calibration_points(
        image_points,
        pitch_points,
        pitch_length_m,
        pitch_width_m,
    )
    try:
        homography, inliers = cv2.findHomography(
            image,
            pitch,
            cv2.RANSAC,
            reprojection_threshold_m,
        )
    except cv2.error:
        return None, None

    if (
        homography is None
        or homography.shape != (3, 3)
        or not np.isfinite(homography).all()
        or np.linalg.matrix_rank(homography) < 3
    ):
        return None, inliers
    homography = homography.astype(np.float64)
    if inliers is None:
        return None, None

    inlier_mask = inliers.reshape(-1).astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    minimum_inliers = 4 if len(image) == 4 else 5
    if inlier_count < minimum_inliers or inlier_count / len(image) < 0.70:
        return None, inliers

    # Reject a projective fold or horizon crossing inside the selected points;
    # either consistent orientation is valid for a manually matched pitch.
    if not homography_orientation_is_valid(homography, image):
        return None, inliers

    projected = cv2.perspectiveTransform(
        image.reshape(-1, 1, 2).astype(np.float32),
        homography.astype(np.float32),
    ).reshape(-1, 2)
    residuals = np.linalg.norm(projected - pitch, axis=1)
    if not np.isfinite(residuals).all() or np.any(residuals[inlier_mask] > 3.0):
        return None, inliers
    return homography, inliers


def fit_pitch_homography(
    image_points: List[Tuple[float, float]],
    pitch_points: List[Tuple[float, float]],
    pitch_length_m: float,
    pitch_width_m: float,
    reprojection_threshold_m: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    homography, inliers = calculate_pitch_homography(
        image_points,
        pitch_points,
        pitch_length_m,
        pitch_width_m,
        reprojection_threshold_m,
    )

    inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0
    inlier_ratio = inlier_count / len(image_points) if len(image_points) else 0.0
    minimum_inliers = 4 if len(image_points) == 4 else 5
    if homography is None or inliers is None or inlier_count < minimum_inliers or inlier_ratio < 0.70:
        raise ValueError(
            "Selected points do not produce a reliable pitch homography; check landmark matches."
        )

    return homography, inliers


def track_pitch_plane_homography(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    previous_grass_mask: np.ndarray,
    current_grass_mask: np.ndarray,
    min_features: int = 15,
) -> Tuple[Optional[np.ndarray], float]:
    """Estimate frame-to-frame pitch-plane motion using bidirectional grass-only flow."""
    previous_points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=250,
        qualityLevel=0.01,
        minDistance=12,
        mask=previous_grass_mask,
    )
    if previous_points is None or len(previous_points) < min_features:
        return None, 0.0

    current_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        None,
    )
    if current_points is None or forward_status is None:
        return None, 0.0
    returned_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current_gray,
        previous_gray,
        current_points,
        None,
    )
    if returned_points is None or backward_status is None:
        return None, 0.0

    forward_backward_error = np.linalg.norm(
        (previous_points - returned_points).reshape(-1, 2),
        axis=1,
    )
    valid = (
        (forward_status.reshape(-1) == 1)
        & (backward_status.reshape(-1) == 1)
        & (forward_backward_error < 1.5)
    )
    previous_xy = previous_points.reshape(-1, 2)[valid]
    current_xy = current_points.reshape(-1, 2)[valid]
    height, width = current_grass_mask.shape[:2]
    if len(current_xy):
        x = np.clip(np.round(current_xy[:, 0]).astype(int), 0, width - 1)
        y = np.clip(np.round(current_xy[:, 1]).astype(int), 0, height - 1)
        on_grass = current_grass_mask[y, x] > 0
        previous_xy = previous_xy[on_grass]
        current_xy = current_xy[on_grass]
    if len(previous_xy) < min_features:
        return None, 0.0

    homography, inliers = cv2.findHomography(
        previous_xy,
        current_xy,
        cv2.RANSAC,
        3.0,
    )
    if homography is None or inliers is None or not np.isfinite(homography).all():
        return None, 0.0
    inlier_count = int(np.count_nonzero(inliers))
    ratio = inlier_count / len(previous_xy)
    if inlier_count < min_features or ratio < 0.45 or np.linalg.matrix_rank(homography) < 3:
        return None, float(ratio)
    return homography.astype(np.float64), float(ratio)
