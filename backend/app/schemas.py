from typing import List, Optional, Tuple, Literal, Dict
from pydantic import BaseModel, Field


class PlayerFrameState(BaseModel):
    track_id: int
    team: Literal["HOME", "AWAY", "GOALKEEPER", "REFEREE", "UNKNOWN"]
    bbox: Tuple[int, int, int, int]
    foot_xy: Tuple[int, int]
    pitch_xy: Optional[Tuple[float, float]] = None
    speed_kmh: float = 0.0
    is_predicted: bool = False
    has_ball: bool = False


class BallFrameState(BaseModel):
    bbox: Tuple[int, int, int, int]
    center_xy: Tuple[int, int]
    pitch_xy: Optional[Tuple[float, float]] = None
    confidence: float
    is_interpolated: bool = False


class FrameRecord(BaseModel):
    frame_idx: int
    timestamp_sec: float
    is_scene_cut: bool = False
    homography_confidence: float = 0.0
    ball: Optional[BallFrameState] = None
    players: List[PlayerFrameState] = Field(default_factory=list)
    latency_ms: Dict[str, float] = Field(default_factory=dict)


class MatchAnalysis(BaseModel):
    job_id: str
    video_url: str
    fps: float
    width: int
    height: int
    device: str
    stride: int
    total_frames: int
    frames: List[FrameRecord]
