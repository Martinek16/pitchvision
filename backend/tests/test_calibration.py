import asyncio
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np

from app import main
from app.cv.calibration import (
    fit_pitch_homography,
    validate_calibration_points,
)
from app.cv.calibration_auto import (
    _pitch_landmark_candidates,
    auto_match_landmarks,
    detect_local_pitch_feature,
    extract_pitch_line_distance,
    project_broadcast_camera,
)
from app.cv.calibration_auto import estimate_auto_calibration
from app.schemas import AutoCalibrationRequest, CalibrationRequest


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.image_points = [
            (100, 100),
            (500, 100),
            (500, 400),
            (100, 400),
            (300, 250),
            (250, 200),
        ]
        self.pitch_points = [
            (0, 0),
            (40, 0),
            (40, 30),
            (0, 30),
            (20, 15),
            (15, 10),
        ]

    def test_schema_accepts_more_than_four_matching_pairs(self):
        calibration = CalibrationRequest(
            image_points=self.image_points,
            pitch_points=self.pitch_points,
        )

        self.assertEqual(len(calibration.image_points), 6)

    def test_schema_rejects_too_few_or_mismatched_pairs(self):
        with self.assertRaises(ValueError):
            CalibrationRequest(
                image_points=self.image_points[:3],
                pitch_points=self.pitch_points[:3],
            )
        with self.assertRaises(ValueError):
            CalibrationRequest(
                image_points=self.image_points[:4],
                pitch_points=self.pitch_points[:3],
            )
        with self.assertRaises(ValueError):
            CalibrationRequest(
                image_points=self.image_points[:4],
                pitch_points=[(0, 0), (40, 0), (40, 70), (0, 30)],
            )
        with self.assertRaises(ValueError):
            CalibrationRequest(pitch_length_m=float("inf"))

    def test_fits_a_homography_from_five_or_more_points(self):
        image_points = self.image_points + [(400, 250)]
        pitch_points = self.pitch_points + [(98, 60)]
        homography, inliers = fit_pitch_homography(
            image_points,
            pitch_points,
            105,
            68,
            reprojection_threshold_m=0.5,
        )

        self.assertEqual(homography.shape, (3, 3))
        self.assertGreaterEqual(int(np.count_nonzero(inliers)), 6)
        mapped = cv2.perspectiveTransform(
            np.array([[[300, 250]]], dtype=np.float32),
            homography.astype(np.float32),
        )[0, 0]
        np.testing.assert_allclose(mapped, [20, 15], atol=1e-3)

    def test_fits_exactly_four_correspondences(self):
        homography, inliers = fit_pitch_homography(
            self.image_points[:4],
            self.pitch_points[:4],
            105,
            68,
        )

        self.assertEqual(homography.shape, (3, 3))
        self.assertEqual(int(np.count_nonzero(inliers)), 4)

    def test_rejects_a_low_ransac_inlier_ratio(self):
        image_points = [
            (100, 100), (500, 100), (500, 400), (100, 400),
            (160, 130), (430, 180), (380, 360), (140, 320), (300, 150), (240, 370),
        ]
        pitch_points = [
            (0, 0), (40, 0), (40, 30), (0, 30),
            (5, 28), (32, 4), (7, 9), (39, 27), (10, 3), (30, 20),
        ]

        with self.assertRaisesRegex(ValueError, "reliable pitch homography"):
            fit_pitch_homography(
                image_points,
                pitch_points,
                105,
                68,
                reprojection_threshold_m=0.1,
            )

    def test_rejects_degenerate_or_out_of_bounds_correspondences(self):
        line_points = [(10, 10), (20, 20), (30, 30), (40, 40)]
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            validate_calibration_points(line_points, line_points, 105, 68)
        with self.assertRaisesRegex(ValueError, "within the pitch"):
            validate_calibration_points(
                self.image_points[:4],
                [(0, 0), (40, 0), (40, 70), (0, 30)],
                105,
                68,
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_calibration_points(
                [(10, 10), (20, 10), (20, 20), (10, 20)],
                [(0, 0), (40, 0), (40, 30), (0, float("nan"))],
                105,
                68,
            )

    def test_auto_matching_waits_for_five_clicks(self):
        result = auto_match_landmarks([
            {"image_point": (100, 100)},
            {"image_point": (500, 100)},
        ])

        self.assertEqual(result["status"], "collecting")
        self.assertEqual(result["collected_points"], 2)
        self.assertIn("3 more", result["message"])
        self.assertIsNone(result["homography"])
        self.assertEqual(len(result["points"]), 2)

    def test_four_clicks_do_not_produce_an_automatic_match(self):
        clicks = [
            {"image_point": (100, 100)},
            {"image_point": (500, 100)},
            {"image_point": (500, 400)},
            {"image_point": (100, 400)},
        ]
        result = auto_match_landmarks(clicks)

        self.assertEqual(result["status"], "collecting")
        self.assertIn("1 more", result["message"])
        self.assertIsNone(result["homography"])

    def test_local_detector_keeps_the_exact_click_and_reports_nearby_junction(self):
        frame = np.full((240, 360, 3), (30, 100, 30), dtype=np.uint8)
        cv2.line(frame, (40, 50), (120, 50), (255, 255, 255), 3)
        cv2.line(frame, (120, 50), (120, 130), (255, 255, 255), 3)
        cv2.line(frame, (220, 50), (320, 50), (255, 255, 255), 3)
        cv2.line(frame, (270, 50), (270, 130), (255, 255, 255), 3)

        corner = detect_local_pitch_feature(frame, 116, 53)
        tee = detect_local_pitch_feature(frame, 267, 52)

        self.assertIsNotNone(corner)
        self.assertIsNotNone(tee)
        self.assertEqual(corner["topology"], "L")
        self.assertEqual(tee["topology"], "T")
        np.testing.assert_allclose(corner["detected_point"], (120, 50), atol=4)
        np.testing.assert_allclose(tee["detected_point"], (270, 50), atol=4)

    def test_fixed_pitch_landmark_list_contains_35_points(self):
        self.assertEqual(len(_pitch_landmark_candidates(105, 68)), 35)

    def test_validation_endpoint_reports_ransac_pair_confidence(self):
        image_points = [(100, 100), (500, 100), (500, 400), (100, 400), (300, 250)]
        pitch_points = [(0, 0), (105, 0), (105, 68), (0, 68), (52.5, 34)]
        request = CalibrationRequest(
            image_points=image_points,
            pitch_points=pitch_points,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            job_id = "1234abcd"
            job_dir = Path(temp_dir) / job_id
            job_dir.mkdir()
            (job_dir / "input.mp4").touch()
            with patch.object(main, "WORKSPACE", Path(temp_dir)):
                result = asyncio.run(main.validate_pitch_calibration(job_id, request, None))

        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["pair_count"], 5)
        self.assertEqual(result["inlier_count"], 5)
        self.assertEqual(result["confidence"], 1.0)

    def test_four_pairs_are_not_mistaken_for_ransac_confirmation(self):
        request = CalibrationRequest(
            image_points=self.image_points[:4],
            pitch_points=self.pitch_points[:4],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            job_id = "1234abcd"
            job_dir = Path(temp_dir) / job_id
            job_dir.mkdir()
            (job_dir / "input.mp4").touch()
            with patch.object(main, "WORKSPACE", Path(temp_dir)):
                result = asyncio.run(main.validate_pitch_calibration(job_id, request, None))

        self.assertEqual(result["status"], "predicted")
        self.assertEqual(result["inlier_count"], 4)
        self.assertEqual(result["confidence"], 0.5)
        self.assertIn("fifth point", result["message"])

    def test_validation_endpoint_warns_for_collinear_pairs(self):
        image_points = [(100, 100), (200, 200), (300, 300), (400, 400)]
        pitch_points = [(0, 0), (20, 20), (40, 40), (60, 60)]
        request = CalibrationRequest(
            image_points=image_points,
            pitch_points=pitch_points,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            job_id = "1234abcd"
            job_dir = Path(temp_dir) / job_id
            job_dir.mkdir()
            (job_dir / "input.mp4").touch()
            with patch.object(main, "WORKSPACE", Path(temp_dir)):
                result = asyncio.run(main.validate_pitch_calibration(job_id, request, None))

        self.assertEqual(result["status"], "predicted")
        self.assertIn("non-collinear", result["message"])
        self.assertEqual(result["inlier_count"], 0)

    def test_auto_matching_recovers_shuffled_landmarks_under_perspective(self):
        pose = [53, -35, 25, 0, 28, 1200, 480, 270, 0]
        candidates = _pitch_landmark_candidates(105, 68)
        frame = np.full((540, 960, 3), (30, 100, 30), dtype=np.uint8)
        segments = [
            ((0, 0), (105, 0)),
            ((105, 0), (105, 68)),
            ((105, 68), (0, 68)),
            ((0, 68), (0, 0)),
            ((52.5, 0), (52.5, 68)),
        ]
        for x1, x2, half_width in (
            (0, 16.5, 20.16),
            (88.5, 105, 20.16),
            (0, 5.5, 9.16),
            (99.5, 105, 9.16),
        ):
            y1, y2 = 34 - half_width, 34 + half_width
            segments.extend([
                ((x1, y1), (x2, y1)),
                ((x2, y1), (x2, y2)),
                ((x2, y2), (x1, y2)),
                ((x1, y2), (x1, y1)),
            ])
        for start, end in segments:
            projected, valid = project_broadcast_camera(
                np.asarray([start, end]),
                pose,
                pitch_length_m=105,
            )
            if valid.all():
                cv2.line(
                    frame,
                    tuple(np.round(projected[0]).astype(int)),
                    tuple(np.round(projected[1]).astype(int)),
                    (245, 245, 245),
                    8,
                )
        angles = np.linspace(0, 2 * np.pi, 100)
        circle = np.column_stack((
            52.5 + 9.15 * np.cos(angles),
            34 + 9.15 * np.sin(angles),
        ))
        projected, valid = project_broadcast_camera(circle, pose, pitch_length_m=105)
        cv2.polylines(frame, [np.round(projected[valid]).astype(np.int32)], False, (245, 245, 245), 8)

        chosen = [4, 22, 25, 29, 31]
        pitch_points = np.asarray([candidates[index]["pitch_point"] for index in chosen])
        image_points, valid = project_broadcast_camera(pitch_points, pose, pitch_length_m=105)
        self.assertTrue(valid.all())
        shuffled_indices = [4, 2, 0, 3, 1]
        shuffled = [
            {
                "click_id": f"click-{position}",
                "image_point": image_points[index].tolist(),
                "detected_point": image_points[index].tolist(),
            }
            for position, index in enumerate(shuffled_indices)
        ]
        evidence = extract_pitch_line_distance(frame)
        result = auto_match_landmarks(
            shuffled,
            105,
            68,
            distance_map=evidence["distance"],
            image_size=evidence["image_size"],
            side_resolved=True,
        )

        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(len(result["homography"]), 3)
        self.assertTrue(all(point["status"] == "confirmed" for point in result["points"]))
        expected_by_click = {
            f"click-{position}": candidates[chosen[index]]["pitch_point"]
            for position, index in enumerate(shuffled_indices)
        }
        actual_by_click = {
            point["click_id"]: point["pitch_point"]
            for point in result["points"]
        }
        for click_id, expected in expected_by_click.items():
            np.testing.assert_allclose(actual_by_click[click_id], expected, atol=1e-2)
        self.assertGreater(
            max(point["pitch_point"][1] for point in result["points"])
            - min(point["pitch_point"][1] for point in result["points"]),
            20,
        )

    def test_one_to_three_points_return_collection_status_without_opening_video(self):
        request = AutoCalibrationRequest(image_points=[(100, 100), (200, 200)])
        result = estimate_auto_calibration(Path("missing.mp4"), request, Event())

        self.assertEqual(result["status"], "collecting")
        self.assertEqual(result["collected_points"], 2)
        self.assertIn("3 more needed", result["message"])
        self.assertTrue(all(point["pitch_point"] is None for point in result["points"]))


if __name__ == "__main__":
    unittest.main()
