import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import ValidationError

from app.schemas import MatchAnalysis


CACHE_SCHEMA_VERSION = 1


@dataclass
class CachedTracks:
    analysis: MatchAnalysis
    detections: List[Dict[str, object]]


def load_tracks_cache(path: Path, detector_config: Dict[str, object]) -> Optional[CachedTracks]:
    if not path.exists():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "The saved tracks cache is unreadable. Select Force fresh analysis to rebuild it."
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            "The saved tracks cache is invalid. Select Force fresh analysis to rebuild it."
        )
    if (
        payload.get("schema_version") != CACHE_SCHEMA_VERSION
        or payload.get("detector_config") != detector_config
    ):
        return None

    try:
        analysis = MatchAnalysis.model_validate(payload["analysis"])
        detections = payload.get("detections", [])
        if not isinstance(detections, list):
            raise TypeError("Cached detections must be a list.")
        return CachedTracks(analysis=analysis, detections=detections)
    except (KeyError, ValidationError, TypeError) as exc:
        raise ValueError(
            "The saved tracks cache is invalid. Select Force fresh analysis to rebuild it."
        ) from exc


def save_tracks_cache(
    path: Path,
    detector_config: Dict[str, object],
    analysis: MatchAnalysis,
    detections: Optional[List[Dict[str, object]]] = None,
) -> None:
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "detector_config": detector_config,
        "analysis": analysis.model_dump(mode="json"),
        "detections": detections or [],
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary_path.replace(path)
