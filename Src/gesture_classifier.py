"""Translate MediaPipe landmarks into the six supported gesture identifiers."""
from __future__ import annotations

from typing import Optional

from .hand_landmark import HandLandmarks


class GestureClassifier:
    """Small stateless finger-extension classifier."""

    def classify(self, hand: Optional[HandLandmarks]) -> Optional[str]:
        if hand is None:
            return None
        points = hand.points
        if points.shape[0] < 21:
            return None

        extended = 0
        # Four fingers: tip must be above its PIP joint in image coordinates.
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            if points[tip, 1] < points[pip, 1]:
                extended += 1

        # Thumb extension is mostly horizontal. The mirrored camera means handedness
        # can vary, so compare the tip-to-IP distance with IP-to-MCP distance.
        thumb_tip, thumb_ip, thumb_mcp = points[4], points[3], points[2]
        if abs(float(thumb_tip[0] - thumb_ip[0])) > abs(float(thumb_ip[0] - thumb_mcp[0])):
            extended += 1

        return {0: "fist", 1: "one", 2: "two", 3: "three",
                4: "four", 5: "five"}.get(extended)
