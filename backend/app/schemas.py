from math import isfinite
from typing import List, Optional, Tuple, Literal, Dict
from pydantic import BaseModel, Field, model_validator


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


class PitchDimensions(BaseModel):
    pitch_length_m: float = Field(default=105.0, gt=0, allow_inf_nan=False)
    pitch_width_m: float = Field(default=68.0, gt=0, allow_inf_nan=False)


class CalibrationRequest(PitchDimensions):
    image_points: Optional[List[Tuple[float, float]]] = None
    pitch_points: Optional[List[Tuple[float, float]]] = None
    click_ids: Optional[List[str]] = None
    client_id: str = Field(default="legacy", min_length=1, max_length=80)
    request_seq: int = Field(default=0, ge=0)
    anchor_time_sec: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_point_pairs(self):
        if not isfinite(self.anchor_time_sec):
            raise ValueError("Calibration anchor time must be finite.")
        if self.image_points is None and self.pitch_points is None:
            return self
        if (
            self.image_points is None
            or self.pitch_points is None
            or len(self.image_points) < 4
            or len(self.image_points) != len(self.pitch_points)
        ):
            raise ValueError("Calibration requires at least 4 matching image and pitch points.")
        if self.click_ids is not None and (
            len(self.click_ids) != len(self.image_points)
            or len(set(self.click_ids)) != len(self.click_ids)
        ):
            raise ValueError("Calibration click IDs must be unique and match the point pairs.")
        if any(not isfinite(value) or value < 0 for point in self.image_points for value in point):
            raise ValueError("Image calibration coordinates must be finite and non-negative.")
        if any(
            not isfinite(x)
            or not isfinite(y)
            or x < 0
            or x > self.pitch_length_m
            or y < 0
            or y > self.pitch_width_m
            for x, y in self.pitch_points
        ):
            raise ValueError("Pitch calibration points must lie within the pitch dimensions.")
        return self


class LockedCalibrationPair(PitchDimensions):
    click_id: str = Field(min_length=1, max_length=80)
    image_point: Tuple[float, float]
    pitch_point: Tuple[float, float]

    @model_validator(mode="after")
    def validate_locked_pair(self):
        if any(not isfinite(value) or value < 0 for value in self.image_point):
            raise ValueError("Locked image coordinates must be finite and non-negative.")
        if any(
            not isfinite(value)
            for value in self.pitch_point
        ) or not (
            0 <= self.pitch_point[0] <= self.pitch_length_m
            and 0 <= self.pitch_point[1] <= self.pitch_width_m
        ):
            raise ValueError("Locked pitch coordinates must lie within the pitch dimensions.")
        return self


class AutoCalibrationRequest(PitchDimensions):
    image_points: List[Tuple[float, float]] = Field(min_length=1, max_length=20)
    click_ids: Optional[List[str]] = None
    locked_pairs: List[LockedCalibrationPair] = Field(default_factory=list, max_length=20)
    client_id: str = Field(default="legacy", min_length=1, max_length=80)
    request_seq: int = Field(default=0, ge=0)
    flip_half: bool = False
    side_resolved: bool = False
    anchor_time_sec: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_clicks(self):
        if not isfinite(self.anchor_time_sec):
            raise ValueError("Calibration anchor time must be finite.")
        if any(
            not isfinite(value) or value < 0
            for point in self.image_points
            for value in point
        ):
            raise ValueError("Image calibration coordinates must be finite and non-negative.")
        if self.click_ids is not None and (
            len(self.click_ids) != len(self.image_points)
            or len(set(self.click_ids)) != len(self.click_ids)
        ):
            raise ValueError("Calibration click IDs must be unique and match the image points.")
        if len({pair.click_id for pair in self.locked_pairs}) != len(self.locked_pairs):
            raise ValueError("Locked calibration click IDs must be unique.")
        if self.click_ids is not None and any(
            pair.click_id not in self.click_ids for pair in self.locked_pairs
        ):
            raise ValueError("Locked calibration anchors must refer to an existing click ID.")
        return self


class AutoCalibrationPoint(BaseModel):
    click_id: Optional[str] = None
    image_point: Optional[Tuple[float, float]] = None
    pitch_point: Optional[Tuple[float, float]] = None
    landmark_id: Optional[str] = None
    status: Literal["predicted", "confirmed"]
    source: Literal["auto", "manual"] = "auto"
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    feature_type: Optional[Literal["L", "T", "X"]] = None


class AutoCalibrationResult(BaseModel):
    status: Literal["collecting", "predicted", "confirmed"]
    message: str
    collected_points: int = Field(ge=0)
    required_points: int = Field(ge=4)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    ambiguous_side: bool = False
    request_seq: int = Field(default=0, ge=0)
    visible_pitch_outline: List[Tuple[float, float]] = Field(default_factory=list)
    points: List[AutoCalibrationPoint] = Field(default_factory=list)
    homography: Optional[List[List[float]]] = None


class CalibrationValidationResult(BaseModel):
    status: Literal["predicted", "confirmed"]
    message: str
    pair_count: int = Field(ge=4)
    inlier_count: int = Field(ge=0)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    click_ids: List[str] = Field(default_factory=list)
    request_seq: int = Field(default=0, ge=0)
    reflected: bool = False
    reprojection_error_m: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    inliers: List[bool] = Field(default_factory=list)
    homography: Optional[List[List[float]]] = None


class MatchAnalysis(PitchDimensions):
    job_id: str
    video_url: str
    fps: float
    width: int
    height: int
    device: str
    stride: int
    total_frames: int
    frames: List[FrameRecord]
