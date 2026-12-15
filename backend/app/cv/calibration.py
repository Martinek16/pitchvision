from functools import lru_cache
from itertools import combinations, permutations
from math import atan2, cos, degrees, hypot, radians, sin
from typing import Dict, List, Optional, Tuple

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


def fit_pitch_homography(
    image_points: List[Tuple[float, float]],
    pitch_points: List[Tuple[float, float]],
    pitch_length_m: float,
    pitch_width_m: float,
    reprojection_threshold_m: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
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
    except cv2.error as exc:
        raise ValueError("OpenCV could not estimate the pitch homography.") from exc

    inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0
    inlier_ratio = inlier_count / len(image) if len(image) else 0.0
    if (
        homography is None
        or homography.shape != (3, 3)
        or not np.isfinite(homography).all()
        or np.linalg.matrix_rank(homography) < 3
        or inliers is None
        or inlier_count < 4
        or inlier_ratio < 0.5
    ):
        raise ValueError(
            "Selected points do not produce a reliable pitch homography; check landmark matches."
        )

    return homography.astype(np.float64), inliers


def _pitch_landmark_candidates(pitch_length_m: float, pitch_width_m: float) -> List[dict]:
    length = float(pitch_length_m)
    width = float(pitch_width_m)
    middle_y = width / 2.0
    candidates = []

    def add(landmark_id: str, x: float, y: float, rays: Tuple[float, ...] = ()) -> None:
        candidates.append({
            "landmark_id": landmark_id,
            "pitch_point": (float(x), float(y)),
            "rays": rays,
            "topology": (
                "L" if len(rays) == 2
                else "T" if len(rays) == 3
                else "P"
            ),
        })

    add("corner-0-0", 0, 0, (0, 90))
    add("corner-L-0", length, 0, (180, 90))
    add("corner-L-W", length, width, (180, 270))
    add("corner-0-W", 0, width, (0, 270))
    add("halfway-0", length / 2, 0, (0, 180, 90))
    add("halfway-W", length / 2, width, (0, 180, 270))

    for prefix, x1, x2, half_width in (
        ("left-penalty", 0, 16.5, 20.16),
        ("right-penalty", length - 16.5, length, 20.16),
        ("left-goal", 0, 5.5, 9.16),
        ("right-goal", length - 5.5, length, 9.16),
    ):
        near_y = middle_y - half_width
        far_y = middle_y + half_width
        if x1 == 0:
            near_rays, far_rays = (0, 90, 270), (0, 90, 270)
        else:
            near_rays, far_rays = (180, 90, 270), (180, 90, 270)
        add(f"{prefix}-near-top", x1, near_y, near_rays)
        add(f"{prefix}-far-top", x2, near_y, (180 if x1 == 0 else 0, 90))
        add(f"{prefix}-far-bottom", x2, far_y, (180 if x1 == 0 else 0, 270))
        add(f"{prefix}-near-bottom", x1, far_y, far_rays)

    add("center", length / 2.0, middle_y)
    add("penalty-0", 11.0, middle_y)
    add("penalty-L", length - 11.0, middle_y)
    for label, angle in (
        ("right", 0.0),
        ("bottom-right", 45.0),
        ("bottom", 90.0),
        ("bottom-left", 135.0),
        ("left", 180.0),
        ("top-left", 225.0),
        ("top", 270.0),
        ("top-right", 315.0),
    ):
        angle_radians = radians(angle)
        add(
            f"center-circle-{label}",
            length / 2.0 + 9.15 * cos(angle_radians),
            middle_y + 9.15 * sin(angle_radians),
        )
    add("left-penalty-arc-apex", 20.15, middle_y)
    add("right-penalty-arc-apex", length - 20.15, middle_y)

    return [
        candidate
        for candidate in candidates
        if 0.0 <= candidate["pitch_point"][0] <= length
        and 0.0 <= candidate["pitch_point"][1] <= width
    ]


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
    if not (-0.15 <= t <= 1.15 and -0.15 <= u <= 1.15):
        return None
    return p + t * r


def _cluster_line_angles(lines: List[np.ndarray]) -> List[float]:
    clusters: List[List[Tuple[float, float]]] = []
    for line in lines:
        x1, y1, x2, y2 = line
        length = hypot(float(x2 - x1), float(y2 - y1))
        angle = degrees(atan2(float(y2 - y1), float(x2 - x1))) % 180.0
        matching = next(
            (
                cluster for cluster in clusters
                if min(
                    abs(angle - cluster[0][0]),
                    180.0 - abs(angle - cluster[0][0]),
                ) <= 18.0
            ),
            None,
        )
        if matching is None:
            clusters.append([(angle, length)])
        else:
            matching.append((angle, length))

    result = []
    for cluster in clusters:
        radians_weighted = [
            (radians(angle * 2.0), length) for angle, length in cluster
        ]
        x = sum(cos(angle) * weight for angle, weight in radians_weighted)
        y = sum(sin(angle) * weight for angle, weight in radians_weighted)
        result.append((degrees(atan2(y, x)) / 2.0) % 180.0)
    return result


def _arm_is_visible(
    mask: np.ndarray,
    point: np.ndarray,
    angle_degrees: float,
) -> bool:
    angle = radians(angle_degrees)
    dx, dy = cos(angle), sin(angle)
    height, width = mask.shape[:2]
    hits = 0
    for distance in (6, 9, 12, 15, 18, 22):
        x = int(round(point[0] + dx * distance))
        y = int(round(point[1] + dy * distance))
        if x < 2 or y < 2 or x >= width - 2 or y >= height - 2:
            continue
        if cv2.countNonZero(mask[y - 2:y + 3, x - 2:x + 3]) >= 3:
            hits += 1
    return hits >= 3


def detect_local_pitch_feature(
    frame_bgr: np.ndarray,
    x_px: float,
    y_px: float,
    search_radius_px: int = 42,
) -> Optional[dict]:
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or not np.isfinite([x_px, y_px]).all()
    ):
        return None

    height, width = frame_bgr.shape[:2]
    x = int(round(x_px))
    y = int(round(y_px))
    if x < 0 or y < 0 or x >= width or y >= height:
        return None

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 175], dtype=np.uint8),
        np.array([180, 115, 255], dtype=np.uint8),
    )
    x1, x2 = max(0, x - search_radius_px), min(width, x + search_radius_px + 1)
    y1, y2 = max(0, y - search_radius_px), min(height, y + search_radius_px + 1)
    roi = white_mask[y1:y2, x1:x2]
    raw_lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180.0,
        threshold=8,
        minLineLength=8,
        maxLineGap=5,
    )
    if raw_lines is None:
        return None

    lines = []
    for segment in raw_lines.reshape(-1, 4):
        segment = segment.astype(np.float64)
        segment[[0, 2]] += x1
        segment[[1, 3]] += y1
        if hypot(segment[2] - segment[0], segment[3] - segment[1]) < 8:
            continue
        lines.append(segment)
    if len(lines) < 2:
        return None

    click = np.array([float(x_px), float(y_px)])
    intersections = []
    for first, second in combinations(lines, 2):
        point = _line_intersection(first, second)
        if point is None or np.linalg.norm(point - click) > search_radius_px:
            continue
        if (
            min(first[0], first[2]) - 5 <= point[0] <= max(first[0], first[2]) + 5
            and min(first[1], first[3]) - 5 <= point[1] <= max(first[1], first[3]) + 5
            and min(second[0], second[2]) - 5 <= point[0] <= max(second[0], second[2]) + 5
            and min(second[1], second[3]) - 5 <= point[1] <= max(second[1], second[3]) + 5
        ):
            intersections.append((float(np.linalg.norm(point - click)), point))
    if not intersections:
        return None

    centers = []
    for _, point in sorted(intersections, key=lambda item: item[0]):
        if all(np.linalg.norm(point - center) > 4.0 for center in centers):
            centers.append(point)

    junctions = []
    for center in centers:
        local_lines = [
            line for line in lines
            if abs(
                (line[2] - line[0]) * (center[1] - line[1])
                - (line[3] - line[1]) * (center[0] - line[0])
            ) / max(hypot(line[2] - line[0], line[3] - line[1]), 1.0) <= 3.5
        ]
        line_angles = _cluster_line_angles(local_lines)
        if len(line_angles) < 2:
            continue
        arms = []
        for angle in line_angles:
            for direction in (angle, angle + 180.0):
                if _arm_is_visible(white_mask, center, direction):
                    arms.append(direction % 360.0)
        topology = "L" if len(arms) == 2 else "T" if len(arms) == 3 else None
        if topology in ("L", "T"):
            junctions.append({
                "image_point": (float(center[0]), float(center[1])),
                "arms": tuple(arms),
                "topology": topology,
                "confidence": min(1.0, 0.55 + 0.1 * len(local_lines)),
            })

    if not junctions:
        return None
    snapped_feature = min(
        junctions,
        key=lambda item: np.linalg.norm(np.asarray(item["image_point"]) - click),
    )
    return {
        **snapped_feature,
        "image_point": (float(x_px), float(y_px)),
        "detected_point": snapped_feature["image_point"],
        "nearby_junctions": junctions,
    }


def _transform_point(homography: np.ndarray, point: Tuple[float, float]) -> Optional[np.ndarray]:
    x, y = point
    denominator = homography[2, 0] * x + homography[2, 1] * y + homography[2, 2]
    if not np.isfinite(denominator) or abs(denominator) < 1e-10:
        return None
    transformed_x = (
        homography[0, 0] * x + homography[0, 1] * y + homography[0, 2]
    ) / denominator
    transformed_y = (
        homography[1, 0] * x + homography[1, 1] * y + homography[1, 2]
    ) / denominator
    if not np.isfinite([transformed_x, transformed_y]).all():
        return None
    return np.asarray([transformed_x, transformed_y], dtype=np.float64)


def _map_arm_angles(
    homography: np.ndarray,
    image_point: Tuple[float, float],
    arms: Tuple[float, ...],
) -> Optional[Tuple[float, ...]]:
    x, y = image_point
    denominator = homography[2, 0] * x + homography[2, 1] * y + homography[2, 2]
    denominator_squared = denominator * denominator
    if not np.isfinite(denominator_squared) or denominator_squared < 1e-20:
        return None
    numerator_x = homography[0, 0] * x + homography[0, 1] * y + homography[0, 2]
    numerator_y = homography[1, 0] * x + homography[1, 1] * y + homography[1, 2]
    jacobian = (
        (
            (homography[0, 0] * denominator - homography[2, 0] * numerator_x)
            / denominator_squared,
            (homography[0, 1] * denominator - homography[2, 1] * numerator_x)
            / denominator_squared,
        ),
        (
            (homography[1, 0] * denominator - homography[2, 0] * numerator_y)
            / denominator_squared,
            (homography[1, 1] * denominator - homography[2, 1] * numerator_y)
            / denominator_squared,
        ),
    )
    mapped = []
    for angle in arms:
        arm_x, arm_y = cos(radians(angle)), sin(radians(angle))
        delta_x = jacobian[0][0] * arm_x + jacobian[0][1] * arm_y
        delta_y = jacobian[1][0] * arm_x + jacobian[1][1] * arm_y
        if not np.isfinite(delta_x + delta_y) or hypot(delta_x, delta_y) < 1e-6:
            return None
        mapped.append(float(degrees(atan2(delta_y, delta_x)) % 360.0))
    return tuple(mapped)


def _angle_set_error(actual: Tuple[float, ...], expected: Tuple[float, ...]) -> float:
    if len(actual) != len(expected):
        return 180.0
    best_error = float("inf")
    for ordering in permutations(expected):
        error = 0.0
        for actual_angle, expected_angle in zip(actual, ordering):
            error += abs((actual_angle - expected_angle + 180.0) % 360.0 - 180.0)
        best_error = min(best_error, error)
    return best_error / len(actual)


@lru_cache(maxsize=8)
def _landmark_quad_table(pitch_length_m: float, pitch_width_m: float):
    candidates = _pitch_landmark_candidates(pitch_length_m, pitch_width_m)
    candidate_points = np.asarray(
        [candidate["pitch_point"] for candidate in candidates],
        dtype=np.float64,
    )
    quad_indices = np.asarray(
        list(combinations(range(len(candidates)), 4)),
        dtype=np.int16,
    )
    pairs = tuple(combinations(range(4), 2))
    distances = np.stack([
        np.linalg.norm(
            candidate_points[quad_indices[:, first]]
            - candidate_points[quad_indices[:, second]],
            axis=1,
        )
        for first, second in pairs
    ], axis=1)
    signatures = np.sort(distances, axis=1)
    signatures /= np.maximum(np.linalg.norm(signatures, axis=1, keepdims=True), 1e-8)
    return candidates, candidate_points, quad_indices, signatures


def _four_point_signature(points: np.ndarray) -> Optional[np.ndarray]:
    distances = np.asarray([
        np.linalg.norm(points[first] - points[second])
        for first, second in combinations(range(4), 2)
    ], dtype=np.float64)
    norm = float(np.linalg.norm(distances))
    if norm < 1e-8:
        return None
    return np.sort(distances) / norm


def _rank_geometric_mappings(
    source: np.ndarray,
    source_indices: Tuple[int, ...],
    features: List[Optional[dict]],
    candidates: List[dict],
    candidate_points: np.ndarray,
    quad_indices: np.ndarray,
    candidate_signatures: np.ndarray,
    pitch_diagonal: float,
) -> List[dict]:
    signature = _four_point_signature(source)
    design = np.column_stack((source, np.ones(4, dtype=np.float64)))
    if signature is None or np.linalg.matrix_rank(design) < 3:
        return []

    signature_errors = np.linalg.norm(candidate_signatures - signature, axis=1)
    top_count = min(2048, len(signature_errors))
    top_quads = np.argpartition(signature_errors, top_count - 1)[:top_count]
    permutations_array = np.asarray(list(permutations(range(4))), dtype=np.intp)
    selected_quads = quad_indices[top_quads]
    ordered_candidate_indices = selected_quads[:, permutations_array]
    ordered_targets = candidate_points[ordered_candidate_indices].reshape(-1, 4, 2)
    ordered_ids = ordered_candidate_indices.reshape(-1, 4)
    ordered_topologies = np.asarray(
        [candidate["topology"] for candidate in candidates],
        dtype=object,
    )[ordered_ids]
    repeated_signature_errors = np.repeat(signature_errors[top_quads], 24)

    compatible = np.ones(len(ordered_targets), dtype=bool)
    for column, source_index in enumerate(source_indices):
        feature = features[source_index]
        topology = feature.get("topology") if feature else None
        if topology in ("L", "T"):
            target_topology = ordered_topologies[:, column]
            compatible &= (target_topology == topology) | (target_topology == "P")

    inverse_design = np.linalg.pinv(design)
    coefficients = np.einsum(
        "ij,bjk->bik",
        inverse_design,
        ordered_targets,
        optimize=True,
    )
    projected = np.einsum(
        "ij,bjk->bik",
        design,
        coefficients,
        optimize=True,
    )
    affine_errors = np.sqrt(np.mean(
        np.sum((ordered_targets - projected) ** 2, axis=2),
        axis=1,
    ))
    normalized_affine_errors = affine_errors / pitch_diagonal
    scores = normalized_affine_errors + 0.35 * repeated_signature_errors
    scores[~compatible] = np.inf
    valid_count = min(64, int(np.count_nonzero(np.isfinite(scores))))
    if valid_count == 0:
        return []
    best_indices = np.argpartition(scores, valid_count - 1)[:valid_count]
    best_indices = best_indices[np.argsort(scores[best_indices])]

    mappings = []
    for mapping_index in best_indices:
        affine_error = float(affine_errors[mapping_index])
        signature_error = float(repeated_signature_errors[mapping_index])
        if affine_error > pitch_diagonal * 0.18 or signature_error > 0.3:
            continue
        mappings.append({
            "source_indices": source_indices,
            "candidate_indices": tuple(int(index) for index in ordered_ids[mapping_index]),
            "affine_error": affine_error,
            "signature_error": signature_error,
            "rank_score": float(scores[mapping_index]),
        })
    return mappings


def auto_match_landmarks(
    features: List[Optional[dict]],
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> dict:
    """Match video clicks to the fixed pitch landmarks using their geometry."""
    count = len(features)
    required = 4
    if count < required:
        remaining = required - count
        return {
            "status": "collecting",
            "message": f"{count} point(s) collected; click {remaining} more to reach 4.",
            "collected_points": count,
            "required_points": required,
            "confidence": 0.0,
            "points": [],
            "homography": None,
        }

    usable = [
        index for index, feature in enumerate(features)
        if feature is not None
        and feature.get("image_point") is not None
        and np.isfinite(feature["image_point"]).all()
    ]
    if len(usable) < required:
        return {
            "status": "collecting",
            "message": "Mark 4 valid video points before matching them to the pitch.",
            "collected_points": count,
            "required_points": required,
            "confidence": 0.0,
            "points": [],
            "homography": None,
        }

    candidates, candidate_points, quad_indices, candidate_signatures = (
        _landmark_quad_table(float(pitch_length_m), float(pitch_width_m))
    )
    image_points = np.asarray(
        [features[index]["image_point"] for index in usable],
        dtype=np.float64,
    )
    pitch_diagonal = hypot(pitch_length_m, pitch_width_m)
    seed_options = []
    for local_indices in combinations(range(len(usable)), required):
        source = image_points[list(local_indices)]
        hull = cv2.convexHull(source.astype(np.float32))
        area = abs(float(cv2.contourArea(hull)))
        original_indices = tuple(usable[index] for index in local_indices)
        geometric_key = tuple(sorted(
            tuple(round(float(value), 4) for value in point)
            for point in source
        ))
        seed_options.append((-area, geometric_key, original_indices, source))
    seed_options.sort(key=lambda option: (option[0], option[1]))
    seed_options = seed_options[:16]

    seed_mappings = []
    for _, _, source_indices, source in seed_options:
        seed_mappings.extend(_rank_geometric_mappings(
            source,
            source_indices,
            features,
            candidates,
            candidate_points,
            quad_indices,
            candidate_signatures,
            pitch_diagonal,
        ))
    seed_mappings.sort(key=lambda mapping: (
        mapping["rank_score"],
        tuple(sorted(
            (
                tuple(round(float(value), 4) for value in features[source_index]["image_point"]),
                candidates[candidate_index]["landmark_id"],
            )
            for source_index, candidate_index in zip(
                mapping["source_indices"],
                mapping["candidate_indices"],
            )
        )),
    ))

    hypotheses: Dict[Tuple[Tuple[int, str], ...], dict] = {}
    seen_seed_mappings = set()
    for mapping in seed_mappings[:600]:
        seed_indices = mapping["source_indices"]
        candidate_indices = mapping["candidate_indices"]
        seed_key = (seed_indices, candidate_indices)
        if seed_key in seen_seed_mappings:
            continue
        seen_seed_mappings.add(seed_key)

        seed_source = np.asarray(
            [features[index]["image_point"] for index in seed_indices],
            dtype=np.float32,
        )
        seed_target = candidate_points[list(candidate_indices)].astype(np.float32)
        try:
            seed_homography = cv2.getPerspectiveTransform(seed_source, seed_target)
        except cv2.error:
            continue
        if not np.isfinite(seed_homography).all() or np.linalg.matrix_rank(seed_homography) < 3:
            continue

        assigned = {
            source_index: candidate_index
            for source_index, candidate_index in zip(seed_indices, candidate_indices)
        }
        used_candidate_indices = set(candidate_indices)
        projected_points = {}
        for source_index in usable:
            if source_index in assigned:
                continue
            projected = _transform_point(
                seed_homography,
                features[source_index]["image_point"],
            )
            if projected is None:
                continue
            projected_points[source_index] = projected
        additional_matches = []
        for source_index, projected in projected_points.items():
            available = [
                candidate_index
                for candidate_index in range(len(candidates))
                if candidate_index not in used_candidate_indices
            ]
            if not available:
                continue
            distances = np.linalg.norm(candidate_points[available] - projected, axis=1)
            best_position = int(np.argmin(distances))
            distance = float(distances[best_position])
            if distance <= 5.0:
                additional_matches.append(
                    (distance, source_index, available[best_position])
                )
        for _, source_index, candidate_index in sorted(additional_matches):
            if candidate_index in used_candidate_indices:
                continue
            assigned[source_index] = candidate_index
            used_candidate_indices.add(candidate_index)

        matched_indices = sorted(assigned)
        if len(matched_indices) < required:
            continue
        matched_source = np.asarray(
            [features[index]["image_point"] for index in matched_indices],
            dtype=np.float32,
        )
        matched_target = np.asarray(
            [candidates[assigned[index]]["pitch_point"] for index in matched_indices],
            dtype=np.float32,
        )
        try:
            homography, inliers = cv2.findHomography(
                matched_source,
                matched_target,
                cv2.RANSAC,
                4.0,
            )
        except cv2.error:
            continue
        inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0
        inlier_ratio = inlier_count / len(matched_indices)
        if (
            homography is None
            or homography.shape != (3, 3)
            or not np.isfinite(homography).all()
            or np.linalg.matrix_rank(homography) < 3
            or inlier_count < required
            or inlier_ratio < 0.75
        ):
            continue

        residuals = []
        angle_errors = []
        for source_index in matched_indices:
            feature = features[source_index]
            candidate = candidates[assigned[source_index]]
            projected = _transform_point(homography, feature["image_point"])
            if projected is None:
                continue
            residuals.append(float(np.linalg.norm(
                projected - np.asarray(candidate["pitch_point"])
            )))
            if feature.get("arms") and candidate["rays"]:
                mapped_arms = _map_arm_angles(
                    homography,
                    feature["image_point"],
                    tuple(feature["arms"]),
                )
                if mapped_arms is not None:
                    angle_errors.append(_angle_set_error(mapped_arms, candidate["rays"]))
        mean_residual = float(np.mean(residuals)) if residuals else float("inf")
        mean_angle_error = float(np.mean(angle_errors)) if angle_errors else 0.0
        affine_quality = float(np.exp(-mapping["affine_error"] / max(pitch_diagonal * 0.08, 1.0)))
        shape_quality = float(np.exp(-mapping["signature_error"] / 0.12))
        residual_quality = float(np.exp(-mean_residual / 2.0))
        angle_quality = float(np.exp(-mean_angle_error / 25.0))
        coverage = len(matched_indices) / len(usable)
        confidence = float(np.clip(
            0.25 * affine_quality
            + 0.20 * shape_quality
            + 0.25 * inlier_ratio
            + 0.15 * residual_quality
            + 0.10 * angle_quality
            + 0.05 * coverage,
            0.0,
            1.0,
        ))
        mapped_coordinates = [
            (
                tuple(round(float(value), 2) for value in features[index]["image_point"]),
                candidates[assigned[index]]["pitch_point"],
            )
            for index in matched_indices
        ]
        symmetry_keys = []
        for reflect_x in (False, True):
            for reflect_y in (False, True):
                symmetry_keys.append(tuple(sorted(
                    (
                        image_point,
                        round(
                            pitch_length_m - pitch_point[0] if reflect_x else pitch_point[0],
                            2,
                        ),
                        round(
                            pitch_width_m - pitch_point[1] if reflect_y else pitch_point[1],
                            2,
                        ),
                    )
                    for image_point, pitch_point in mapped_coordinates
                )))
        mapping_key = min(symmetry_keys)
        hypothesis_result = {
            "homography": homography,
            "assigned": assigned,
            "inliers": inliers.reshape(-1).astype(bool),
            "matched_indices": matched_indices,
            "confidence": confidence,
            "affine_error": mapping["affine_error"],
            "signature_error": mapping["signature_error"],
            "mean_angle_error": mean_angle_error,
            "score": confidence - mapping["rank_score"] * 0.1,
        }
        previous = hypotheses.get(mapping_key)
        if previous is None or hypothesis_result["score"] > previous["score"]:
            hypotheses[mapping_key] = hypothesis_result

    if not hypotheses:
        return {
            "status": "predicted",
            "message": (
                "The point geometry does not match the pitch confidently. "
                "Add another point or correct a misplaced click."
            ),
            "collected_points": count,
            "required_points": required,
            "confidence": 0.0,
            "points": [
                {
                    "image_point": feature["image_point"] if feature else None,
                    "pitch_point": None,
                    "landmark_id": None,
                    "status": "predicted",
                    "confidence": 0.0,
                    "feature_type": feature.get("topology") if feature else None,
                }
                for feature in features
            ],
            "homography": None,
        }

    ranked = sorted(hypotheses.values(), key=lambda item: item["score"], reverse=True)
    best = ranked[0]
    score_margin = (
        best["score"] - ranked[1]["score"]
        if len(ranked) > 1
        else best["score"]
    )
    confirmed = (
        len(best["matched_indices"]) == len(usable)
        and
        best["confidence"] >= 0.70
        and best["affine_error"] <= pitch_diagonal * 0.12
        and best["signature_error"] <= 0.2
        and best["mean_angle_error"] <= 45.0
        and score_margin >= 0.015
    )
    inlier_indices = {
        index
        for index, is_inlier in zip(best["matched_indices"], best["inliers"])
        if is_inlier
    }
    mapped_points = []
    for index, feature in enumerate(features):
        candidate_index = best["assigned"].get(index)
        candidate = candidates[candidate_index] if candidate_index is not None else None
        is_confirmed = confirmed and index in inlier_indices
        mapped_points.append({
            "image_point": feature["image_point"] if feature else None,
            "pitch_point": candidate["pitch_point"] if candidate else None,
            "landmark_id": candidate["landmark_id"] if candidate else None,
            "status": "confirmed" if is_confirmed else "predicted",
            "confidence": best["confidence"] if candidate else 0.0,
            "feature_type": feature.get("topology") if feature else None,
        })

    return {
        "status": "confirmed" if confirmed else "predicted",
        "message": (
            f"Matched {len(best['matched_indices'])} points to the pitch."
            if confirmed
            else "The best pitch match is uncertain. Add another point or correct a misplaced click."
        ),
        "collected_points": count,
        "required_points": required,
        "confidence": best["confidence"],
        "points": mapped_points,
        "homography": best["homography"].tolist(),
    }
