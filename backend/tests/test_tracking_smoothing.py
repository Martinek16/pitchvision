import unittest
from collections import deque

import numpy as np
import supervision as sv

from app.cv.pipeline import (
    PitchHomography,
    TeamClusterer,
    _compute_smoothed_speed_kmh,
    _filter_off_pitch_detections,
    _interpolate_skipped_frames,
    _prepare_person_detections,
)
from app.schemas import BallFrameState, FrameRecord, PlayerFrameState


def make_player(x, track_id=1):
    return PlayerFrameState(
        track_id=track_id,
        team="HOME",
        bbox=(x - 5, 10, x + 5, 30),
        foot_xy=(x, 30),
        pitch_xy=(float(x), 20.0),
        speed_kmh=0.0,
    )


def make_ball(x):
    return BallFrameState(
        bbox=(x - 2, 8, x + 2, 12),
        center_xy=(x, 10),
        pitch_xy=(float(x), 10.0),
        confidence=0.9,
    )


class TrackingSmoothingTests(unittest.TestCase):
    def test_interpolates_stride_and_short_detection_gaps(self):
        records = [
            FrameRecord(frame_idx=0, timestamp_sec=0.0, players=[make_player(0)], ball=make_ball(0)),
            FrameRecord(frame_idx=1, timestamp_sec=0.1),
            FrameRecord(frame_idx=2, timestamp_sec=0.2, players=[make_player(20)], ball=make_ball(20)),
        ]

        smoothed = _interpolate_skipped_frames(records, fps=10)

        self.assertEqual(len(smoothed), 3)
        self.assertEqual(smoothed[1].players[0].foot_xy, (10, 30))
        self.assertTrue(smoothed[1].players[0].is_predicted)
        self.assertEqual(smoothed[1].ball.center_xy, (10, 10))
        self.assertTrue(smoothed[1].ball.is_interpolated)

    def test_does_not_interpolate_across_scene_cut(self):
        records = [
            FrameRecord(frame_idx=0, timestamp_sec=0.0, players=[make_player(0)]),
            FrameRecord(frame_idx=1, timestamp_sec=0.1, is_scene_cut=True),
            FrameRecord(frame_idx=2, timestamp_sec=0.2, players=[make_player(20)]),
        ]

        smoothed = _interpolate_skipped_frames(records, fps=10)

        self.assertEqual(smoothed[1].players, [])

    def test_smooths_speed_and_ignores_unrealistic_spikes(self):
        previous = {}
        history = {}
        self.assertEqual(_compute_smoothed_speed_kmh(1, (0.0, 0.0), 1.0, previous, history), 0.0)
        self.assertEqual(_compute_smoothed_speed_kmh(1, (1.0, 0.0), 1.0, previous, history), 3.6)
        self.assertEqual(_compute_smoothed_speed_kmh(1, (4.0, 0.0), 1.0, previous, history), 7.2)
        self.assertEqual(_compute_smoothed_speed_kmh(1, (30.0, 0.0), 1.0, previous, history), 7.2)

    def test_team_vote_keeps_short_color_flips_stable(self):
        clusterer = TeamClusterer()
        observed = ["HOME", "HOME", "AWAY", "HOME", "AWAY", "HOME", "AWAY"]
        assigned = [clusterer.smooth_team(4, team) for team in observed]

        self.assertEqual(assigned[:6], ["HOME"] * 6)
        self.assertEqual(assigned[-1], "HOME")

    def test_suppresses_overlapping_duplicates_and_filters_off_pitch(self):
        detections = sv.Detections(
            xyxy=np.array([[20, 10, 40, 30], [21, 11, 41, 31]], dtype=np.float32),
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=np.array([1, 1]),
        )
        homography = PitchHomography()
        deduplicated = _prepare_person_detections(detections, homography)
        self.assertEqual(len(deduplicated), 1)

        homography.H = np.eye(3, dtype=np.float64)
        mixed = sv.Detections(
            xyxy=np.array([[20, 10, 40, 30], [120, 110, 140, 130]], dtype=np.float32),
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=np.array([1, 1]),
        )
        on_pitch = _filter_off_pitch_detections(mixed, homography)
        self.assertEqual(len(on_pitch), 1)


if __name__ == "__main__":
    unittest.main()
