import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app import main
from app.cv.calibration import (
    _pitch_landmark_candidates,
    auto_match_landmarks,
    detect_local_pitch_feature,
    fit_pitch_homography,
    validate_calibration_points,
)
from app.schemas import CalibrationRequest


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

    def test_auto_matching_waits_for_four_clicks(self):
        result = auto_match_landmarks([None, None])

        self.assertEqual(result["status"], "collecting")
        self.assertEqual(result["collected_points"], 2)
        self.assertIn("2 more", result["message"])
        self.assertIsNone(result["homography"])
        self.assertEqual(result["points"], [])

    def test_ambiguous_geometry_asks_for_another_point(self):
        clicks = [
            {"image_point": (100, 100)},
            {"image_point": (500, 100)},
            {"image_point": (500, 400)},
            {"image_point": (100, 400)},
        ]
        result = auto_match_landmarks(clicks)

        self.assertEqual(result["status"], "predicted")
        self.assertIn("uncertain", result["message"])
        self.assertIn("Add another point", result["message"])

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
        np.testing.assert_array_equal(corner["image_point"], (116, 53))
        np.testing.assert_array_equal(tee["image_point"], (267, 52))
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
                result = asyncio.run(main.validate_pitch_calibration(job_id, request))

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
                result = asyncio.run(main.validate_pitch_calibration(job_id, request))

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
                result = asyncio.run(main.validate_pitch_calibration(job_id, request))

        self.assertEqual(result["status"], "predicted")
        self.assertIn("non-collinear", result["message"])
        self.assertEqual(result["inlier_count"], 0)

    def test_auto_matching_uses_geometry_not_click_order(self):
        pitch_to_image = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [1000, 0], [1000, 600], [0, 600]]),
            np.float32([[0, 0], [105, 0], [105, 68], [0, 68]]),
        ).astype(np.float64)
        image_to_pitch = np.linalg.inv(pitch_to_image)
        candidates = _pitch_landmark_candidates(105, 68)
        observations = []

        for candidate in (candidates[index] for index in (0, 1, 2, 3, 4, 5)):
            image_point = cv2.perspectiveTransform(
                np.asarray([[candidate["pitch_point"]]], dtype=np.float64),
                image_to_pitch,
            )[0, 0]
            image_arms = []
            for angle in candidate["rays"]:
                angle_rad = np.deg2rad(angle)
                pitch_endpoint = (
                    candidate["pitch_point"][0] + np.cos(angle_rad) * 2,
                    candidate["pitch_point"][1] + np.sin(angle_rad) * 2,
                )
                image_endpoint = cv2.perspectiveTransform(
                    np.asarray([[pitch_endpoint]], dtype=np.float64),
                    image_to_pitch,
                )[0, 0]
                delta = image_endpoint - image_point
                image_arms.append(
                    float(np.degrees(np.arctan2(delta[1], delta[0])) % 360)
                )
            point = {
                "image_point": tuple(image_point),
                "arms": tuple(image_arms),
                "topology": candidate["topology"],
            }
            point["nearby_junctions"] = [point]
            observations.append(point)

        shuffled = [observations[index] for index in (4, 2, 0, 5, 3, 1)]
        result = auto_match_landmarks(shuffled, 105, 68)
        ordered_result = auto_match_landmarks(observations, 105, 68)

        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(ordered_result["status"], "confirmed")
        self.assertEqual(len(result["homography"]), 3)
        self.assertTrue(all(point["status"] == "confirmed" for point in result["points"]))
        mapped_by_image = {
            tuple(np.round(point["image_point"], 2)): point["pitch_point"]
            for point in result["points"]
        }
        ordered_by_image = {
            tuple(np.round(point["image_point"], 2)): point["pitch_point"]
            for point in ordered_result["points"]
        }
        self.assertEqual(mapped_by_image, ordered_by_image)
        for observed, expected in zip(shuffled, result["points"]):
            mapped = cv2.perspectiveTransform(
                np.asarray([[observed["image_point"]]], dtype=np.float64),
                np.asarray(result["homography"], dtype=np.float64),
            )[0, 0]
            np.testing.assert_allclose(mapped, expected["pitch_point"], atol=1e-2)


if __name__ == "__main__":
    unittest.main()
