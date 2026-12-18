"""Single-hand pinch detection with hysteresis."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np

from Src.gestures.gesture_config import GestureConfig, GestureEvent
from Src.gestures.static_gestures import palm_size


class PinchState(str, Enum):
    OPEN = "open"
    PINCHING = "pinching"


@dataclass
class PinchReading:
    pinching: bool
    ratio: float
    center: Tuple[float, float]
    event: Optional[GestureEvent] = None


class PinchDetector:
    """Detects thumb-index pinch with dual-threshold hysteresis per hand."""

    def __init__(self, config: GestureConfig | dict | None = None):
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)
        self._states: Dict[int, PinchState] = {}

    def configure(self, config: GestureConfig | dict | None) -> None:
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)

    def reset(self, hand_id: Optional[int] = None) -> None:
        if hand_id is None:
            self._states.clear()
        else:
            self._states.pop(hand_id, None)

    def update(self, hand, hand_id: int = 0) -> Optional[PinchReading]:
        if not self.config.get("pinch_enabled", True):
            return None
        if hand is None or getattr(hand, "points", None) is None or hand.points.shape[0] < 21:
            if self._states.get(hand_id) == PinchState.PINCHING:
                self._states[hand_id] = PinchState.OPEN
                return PinchReading(
                    pinching=False,
                    ratio=1.0,
                    center=(0.0, 0.0),
                    event=GestureEvent("pinch", confidence=1.0, hand_id=hand_id, phase="end", value=1.0),
                )
            return None

        pts = hand.points[:, :2]
        palm = palm_size(pts)
        dist = float(np.linalg.norm(pts[4] - pts[8]))
        ratio = dist / palm
        center = (
            float((pts[4][0] + pts[8][0]) * 0.5),
            float((pts[4][1] + pts[8][1]) * 0.5),
        )

        # Reject closed fist (rock): if all fingers are curled into the palm, it's a fist, not a pinch.
        wrist = pts[0]
        index_tucked = np.linalg.norm(pts[8] - wrist) <= np.linalg.norm(pts[6] - wrist) * 1.05
        others_curled = all(
            np.linalg.norm(pts[tip] - wrist) <= np.linalg.norm(pts[pip] - wrist) * 1.05
            for tip, pip in ((12, 10), (16, 14), (20, 18))
        )
        is_closed_fist = bool(index_tucked and others_curled)

        t_close = float(self.config.get("pinch_close_ratio", 0.42))
        t_open = max(t_close + 0.05, float(self.config.get("pinch_open_ratio", 0.62)))
        prev = self._states.get(hand_id, PinchState.OPEN)
        score = float(getattr(hand, "score", 1.0))

        event: Optional[GestureEvent] = None
        if prev == PinchState.OPEN:
            if ratio < t_close and not is_closed_fist:
                self._states[hand_id] = PinchState.PINCHING
                event = GestureEvent(
                    name="pinch",
                    confidence=score,
                    hand_id=hand_id,
                    phase="start",
                    value=ratio,
                    metadata={"center": center},
                )
                return PinchReading(True, ratio, center, event)
            return PinchReading(False, ratio, center, None)

        # prev == PinchState.PINCHING
        if ratio > t_open or is_closed_fist:
            self._states[hand_id] = PinchState.OPEN
            event = GestureEvent(
                name="pinch",
                confidence=score,
                hand_id=hand_id,
                phase="end",
                value=ratio,
                metadata={"center": center},
            )
            return PinchReading(False, ratio, center, event)

        event = GestureEvent(
            name="pinch",
            confidence=score,
            hand_id=hand_id,
            phase="update",
            value=ratio,
            metadata={"center": center},
        )
        return PinchReading(True, ratio, center, event)
