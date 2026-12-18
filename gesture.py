from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class GestureState:
    raw_gesture: str
    gesture: str
    finger_count: int
    pointer: tuple[float, float] | None
    swipe: str | None


class GestureClassifier:
    """Convert hand contour/fingertip detections into debounced HCI gestures and swipes."""

    _COUNT_MAP = {
        0: "FIST",
        1: "POINT",
        2: "PEACE",
        3: "THREE",
        4: "FOUR",
    }

    def __init__(self, stable_frames: int = 3, swipe_window: int = 6,
                 swipe_thresh: float = 0.18, swipe_cooldown: int = 12,
                 swipe_gestures: tuple[str, ...] | None = ("OPEN_PALM", "PEACE")):
        self.stable_frames = max(1, stable_frames)
        self.swipe_thresh = swipe_thresh
        self.swipe_cooldown = swipe_cooldown
        self.swipe_gestures = swipe_gestures

        self._candidate = "NONE"
        self._candidate_streak = 0
        self.stable_gesture = "NONE"

        self._centers = deque(maxlen=swipe_window)
        self._cooldown = 0

    @classmethod
    def classify_static(cls, finger_count: int) -> str:
        if finger_count < 0:
            return "NONE"
        if finger_count >= 5:
            return "OPEN_PALM"
        return cls._COUNT_MAP[finger_count]

    def reset(self):
        self._candidate = "NONE"
        self._candidate_streak = 0
        self.stable_gesture = "NONE"
        self._centers.clear()
        self._cooldown = 0

    def _update_debounce(self, raw: str) -> str:
        if raw == self._candidate:
            self._candidate_streak += 1
        else:
            self._candidate = raw
            self._candidate_streak = 1

        if self._candidate_streak >= self.stable_frames:
            self.stable_gesture = raw
        return self.stable_gesture

    def _detect_swipe(self, norm_center: tuple[float, float]) -> str | None:
        self._centers.append(norm_center)
        if self._cooldown > 0:
            self._cooldown -= 1
            return None
        if len(self._centers) < self._centers.maxlen:
            return None

        dx = self._centers[-1][0] - self._centers[0][0]
        dy = self._centers[-1][1] - self._centers[0][1]
        if max(abs(dx), abs(dy)) < self.swipe_thresh:
            return None

        self._cooldown = self.swipe_cooldown
        self._centers.clear()
        if abs(dx) >= abs(dy):
            return "RIGHT" if dx > 0 else "LEFT"
        return "DOWN" if dy > 0 else "UP"

    def update(self, contour, tips, center, frame_shape) -> GestureState:
        h, w = frame_shape[:2]
        if contour is None or center is None or w <= 0 or h <= 0:
            self._centers.clear()
            if self._cooldown > 0:
                self._cooldown -= 1
            stable = self._update_debounce("NONE")
            return GestureState("NONE", stable, 0, None, None)

        finger_count = int(len(tips)) if tips is not None else 0
        raw = self.classify_static(finger_count)
        stable = self._update_debounce(raw)

        norm_center = (float(np.clip(center[0] / w, 0.0, 1.0)),
                       float(np.clip(center[1] / h, 0.0, 1.0)))

        if raw == "POINT" and tips is not None and len(tips) == 1:
            px, py = tips[0]
            pointer = (float(np.clip(px / w, 0.0, 1.0)),
                       float(np.clip(py / h, 0.0, 1.0)))
        else:
            pointer = norm_center

        if self.swipe_gestures is None or stable in self.swipe_gestures:
            swipe = self._detect_swipe(norm_center)
        else:
            self._centers.clear()
            if self._cooldown > 0:
                self._cooldown -= 1
            swipe = None
        return GestureState(raw, stable, finger_count, pointer, swipe)
