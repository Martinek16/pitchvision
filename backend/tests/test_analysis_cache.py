import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.cv.cache import load_tracks_cache, save_tracks_cache
from app.cv.pipeline import get_detection_cache_config
from app.main import JOB_STATUS, _run_analysis_job
from app.schemas import FrameRecord, MatchAnalysis


def make_analysis():
    return MatchAnalysis(
        job_id="cache-test",
        video_url="/media/cache-test/input.mp4",
        fps=25.0,
        width=1280,
        height=720,
        device="cpu",
        stride=3,
        total_frames=1,
        frames=[FrameRecord(frame_idx=0, timestamp_sec=0.0)],
    )


class AnalysisCacheTests(unittest.TestCase):
    def test_round_trips_analysis_and_detection_outputs(self):
        config = get_detection_cache_config("fast", "cpu")
        detections = [{"frame_idx": 0, "detections": [{"class_id": 1, "confidence": 0.9}]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tracks_cache.json"
            save_tracks_cache(path, config, make_analysis(), detections)

            cached = load_tracks_cache(path, config)
            mismatch = load_tracks_cache(path, get_detection_cache_config("accurate", "cpu"))

        self.assertIsNotNone(cached)
        self.assertEqual(cached.analysis.job_id, "cache-test")
        self.assertEqual(cached.detections, detections)
        self.assertIsNone(mismatch)

    def test_second_run_uses_matching_cache_without_constructing_detector(self):
        config = get_detection_cache_config("fast", "cpu")
        analysis = make_analysis()
        detections = [{"frame_idx": 0, "detections": []}]
        with TemporaryDirectory() as directory:
            video_path = Path(directory) / "input.mp4"
            video_path.touch()
            cache_path = Path(directory) / "tracks_cache.json"
            save_tracks_cache(cache_path, config, analysis, detections)
            job_id = "cache-test"
            try:
                with patch("app.main.TacticalAnalyzer") as analyzer:
                    import asyncio

                    asyncio.run(
                        _run_analysis_job(
                            job_id,
                            video_path,
                            None,
                            None,
                            "fast",
                            0.0,
                            105.0,
                            68.0,
                            config,
                            False,
                            threading.Event(),
                        )
                    )
                    analyzer.assert_not_called()
                self.assertTrue(JOB_STATUS[job_id]["cache_used"])
                self.assertEqual(JOB_STATUS[job_id]["result"]["total_frames"], 1)
                self.assertEqual(load_tracks_cache(cache_path, config).detections, detections)
            finally:
                JOB_STATUS.pop(job_id, None)


if __name__ == "__main__":
    unittest.main()
