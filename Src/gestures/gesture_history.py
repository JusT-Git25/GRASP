"""Temporal landmark buffer and wrist-relative palm normalization."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .static_gestures import palm_size


def normalize_landmarks(points: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Return (wrist-relative palm-scaled 21x2 points, palm_scale, palm_center)."""
    pts = np.asarray(points[:, :2], dtype=np.float32)
    wrist = pts[0]
    scale = palm_size(pts)
    norm = (pts - wrist) / scale
    palm_indices = (0, 5, 9, 13, 17)
    center = pts[list(palm_indices)].mean(axis=0)
    return norm, scale, (float(center[0]), float(center[1]))


@dataclass
class GestureFrame:
    """Single timestamped snapshot of a tracked hand."""

    timestamp: float
    center: Tuple[float, float]
    palm_scale: float
    norm_points: np.ndarray
    score: float = 1.0


class GestureHistory:
    """Bounded per-hand history buffer for temporal gesture recognition."""

    def __init__(self, max_frames: int = 24, window_seconds: float = 0.85):
        self.max_frames = max(4, int(max_frames))
        self.window_seconds = max(0.1, float(window_seconds))
        self._buffers: Dict[int, Deque[GestureFrame]] = {}

    def configure(self, max_frames: int, window_seconds: float) -> None:
        self.max_frames = max(4, int(max_frames))
        self.window_seconds = max(0.1, float(window_seconds))
        for hid in list(self._buffers.keys()):
            old = self._buffers[hid]
            self._buffers[hid] = deque(old, maxlen=self.max_frames)

    def push(self, hand, timestamp: float, hand_id: int = 0) -> Optional[GestureFrame]:
        if hand is None or getattr(hand, "points", None) is None or hand.points.shape[0] < 21:
            return None
        norm, scale, center = normalize_landmarks(hand.points)
        frame = GestureFrame(
            timestamp=float(timestamp),
            center=center,
            palm_scale=scale,
            norm_points=norm,
            score=float(getattr(hand, "score", 1.0)),
        )
        buf = self._buffers.get(hand_id)
        if buf is None:
            buf = deque(maxlen=self.max_frames)
            self._buffers[hand_id] = buf
        buf.append(frame)
        self._prune(buf, timestamp)
        return frame

    def _prune(self, buf: Deque[GestureFrame], now: float) -> None:
        cutoff = now - self.window_seconds
        while buf and buf[0].timestamp < cutoff:
            buf.popleft()

    def frames(self, hand_id: int = 0, now: Optional[float] = None) -> List[GestureFrame]:
        buf = self._buffers.get(hand_id)
        if not buf:
            return []
        if now is not None:
            self._prune(buf, now)
        return list(buf)

    def clear(self, hand_id: Optional[int] = None) -> None:
        if hand_id is None:
            self._buffers.clear()
        else:
            self._buffers.pop(hand_id, None)
