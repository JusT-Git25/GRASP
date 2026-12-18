"""Translate MediaPipe landmarks into the six supported gesture identifiers."""
from __future__ import annotations

from typing import Optional
import numpy as np

from .hand_landmark import HandLandmarks


class GestureClassifier:
    """Rotation-invariant finger-extension classifier."""

    def classify(self, hand: Optional[HandLandmarks]) -> Optional[str]:
        if hand is None:
            return None
        points = hand.points
        if points.shape[0] < 21:
            return None

        pts = points[:, :2]
        wrist = pts[0]
        extended = 0

        # Four fingers: extended if tip is farther from wrist than its PIP joint.
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            if np.linalg.norm(pts[tip] - wrist) > np.linalg.norm(pts[pip] - wrist) * 1.08:
                extended += 1

        # Thumb: compare tip vs IP distance to pinky MCP (17) and wrist (0) for rotation invariance.
        pinky_mcp = pts[17]
        thumb_tip, thumb_ip = pts[4], pts[3]
        if (np.linalg.norm(thumb_tip - pinky_mcp) > np.linalg.norm(thumb_ip - pinky_mcp) * 1.08
                and np.linalg.norm(thumb_tip - wrist) > np.linalg.norm(thumb_ip - wrist)):
            extended += 1

        return {0: "fist", 1: "one", 2: "two", 3: "three",
                4: "four", 5: "five"}.get(extended)
