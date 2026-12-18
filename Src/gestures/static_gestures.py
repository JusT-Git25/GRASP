"""Palm-normalized static hand gesture recognition."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .gesture_config import GestureConfig, GestureEvent


def palm_size(pts: np.ndarray) -> float:
    """Compute a scale-invariant palm reference size from 21x2 landmarks."""
    width = float(np.linalg.norm(pts[5] - pts[17]))
    length = float(np.linalg.norm(pts[0] - pts[9]))
    return max(width, length, 1e-4)


class StaticGestureRecognizer:
    """Recognizes core finger-count poses and extended static gestures."""

    def __init__(self, config: GestureConfig | dict | None = None):
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)

    def configure(self, config: GestureConfig | dict | None) -> None:
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)

    def finger_states(self, pts: np.ndarray) -> Tuple[bool, bool, bool, bool, bool]:
        """Return (thumb, index, middle, ring, pinky) extension booleans."""
        wrist = pts[0]
        f_ratio = float(self.config.get("finger_extend_ratio", 1.08))
        t_ratio = float(self.config.get("thumb_extend_ratio", 1.08))

        pinky_mcp = pts[17]
        thumb = bool(
            np.linalg.norm(pts[4] - pinky_mcp) > np.linalg.norm(pts[3] - pinky_mcp) * t_ratio
            and np.linalg.norm(pts[4] - wrist) > np.linalg.norm(pts[3] - wrist)
        )
        fingers = []
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            fingers.append(
                bool(np.linalg.norm(pts[tip] - wrist) > np.linalg.norm(pts[pip] - wrist) * f_ratio)
            )
        return (thumb, fingers[0], fingers[1], fingers[2], fingers[3])

    def classify(self, hand, hand_id: int = 0) -> Optional[GestureEvent]:
        """Classify a HandLandmarks object into a GestureEvent."""
        if hand is None:
            return None
        points = getattr(hand, "points", None)
        if points is None or points.shape[0] < 21:
            return None

        pts = points[:, :2]
        palm = palm_size(pts)
        thumb, index, middle, ring, pinky = self.finger_states(pts)
        score = float(getattr(hand, "score", 1.0))

        if self.config.get("static_extended_enabled", True):
            ok_ratio = float(self.config.get("ok_pinch_ratio", 0.45))
            thumb_vert = float(self.config.get("thumb_vertical_ratio", 0.35))

            # OK sign: thumb & index tips touching while middle, ring, pinky are extended.
            pinch_dist = float(np.linalg.norm(pts[4] - pts[8]))
            if pinch_dist < ok_ratio * palm and middle and ring and pinky:
                return GestureEvent("ok_sign", confidence=score, hand_id=hand_id)

            # Thumbs up / down: only thumb extended with clear vertical orientation.
            if thumb and not index and not middle and not ring and not pinky:
                dy = float(pts[4][1] - pts[0][1])
                if dy < -thumb_vert * palm:
                    return GestureEvent("thumbs_up", confidence=score, hand_id=hand_id)
                if dy > thumb_vert * palm:
                    return GestureEvent("thumbs_down", confidence=score, hand_id=hand_id)

            # Rock / horns: index and pinky extended, middle and ring curled.
            if index and pinky and not middle and not ring and not thumb:
                return GestureEvent("rock", confidence=score, hand_id=hand_id)

            # Call me (shaka): thumb and pinky extended, other fingers curled.
            if thumb and pinky and not index and not middle and not ring:
                return GestureEvent("call_me", confidence=score, hand_id=hand_id)

        extended = int(thumb) + int(index) + int(middle) + int(ring) + int(pinky)
        name = {0: "fist", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(extended)
        if name is None:
            return None
        return GestureEvent(name=name, confidence=score, hand_id=hand_id)
