"""Stage 2: MediaPipe hand landmarks. Only called while the gate is open."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # Allow the classic detector to run without the optional model dependency.
    mp = None




MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hand_landmarker.task")


class TrackerUnavailable(RuntimeError):
    """MediaPipe or its model file could not be loaded."""


@dataclass
class HandLandmarks:
    points: np.ndarray
    world_points: np.ndarray
    handedness: str = ""
    score: float = 1.0

    def xy(self) -> List[Tuple[float, float]]:
        return [
            (float(x), float(y))
            for x, y, _ in self.points
        ]

    def bbox(
        self, pad: float = 0.04
    ) -> Tuple[float, float, float, float]:

        x0 = self.points[:, 0].min() - pad
        y0 = self.points[:, 1].min() - pad

        x1 = self.points[:, 0].max() + pad
        y1 = self.points[:, 1].max() + pad

        return (
            float(x0),
            float(y0),
            float(x1 - x0),
            float(y1 - y0)
        )


class HandTracker(ABC):
    """Interface for hand tracking implementations."""

    def prepare(self) -> None:
        """Load models up-front."""

    @abstractmethod
    def process(
        self, bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> Optional[HandLandmarks]:
        pass

    def reset(self) -> None:
        """Forget tracking state."""

    def close(self) -> None:
        """Release resources."""


class MediaPipeHandTracker(HandTracker):

    def __init__(self, model_path: str = MODEL_PATH, params: Optional[dict] = None):

        super().__init__()

        self.params = dict(params or {})
        self.model_path = model_path or self.params.get("model_path", MODEL_PATH)
        self.landmarker = None
        self._last_timestamp_ms = 0

    def prepare(self) -> None:
        """Initialize MediaPipe HandLandmarker."""

        if self.landmarker is not None:
            return

        if not os.path.isfile(self.model_path):
            raise TrackerUnavailable(
                f"Hand landmark model not found: {self.model_path}"
            )

        if mp is None:
            raise TrackerUnavailable("MediaPipe is not installed. Run: pip install mediapipe")

        try:

            base_options = mp.tasks.BaseOptions(
                model_asset_path=self.model_path
            )

            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,

                running_mode=(
                    mp.tasks.vision.RunningMode.VIDEO
                ),

                num_hands=int(self.params.get("num_hands", 1)),
                min_hand_detection_confidence=float(self.params.get("min_detection_confidence", 0.8)),
                min_hand_presence_confidence=float(self.params.get("min_hand_presence_confidence", 0.8)),
                min_tracking_confidence=float(self.params.get("min_tracking_confidence", 0.8))
            )

            self.landmarker = (
                mp.tasks.vision.HandLandmarker
                .create_from_options(options)
            )
            self._last_timestamp_ms = 0

        except Exception as e:

            raise TrackerUnavailable(
                f"Failed to initialize MediaPipe: {e}"
            ) from e

    def process_all(
        self, bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> List[HandLandmarks]:
        """Process a BGR frame and return landmarks for all detected hands."""

        if self.landmarker is None:
            self.prepare()

        if bgr is None or bgr.size == 0:
            return []

        ts = int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self.landmarker.detect_for_video(mp_image, ts)
        except Exception as e:
            raise TrackerUnavailable(f"MediaPipe processing failed: {e}") from e

        if not result.hand_landmarks:
            return []

        hands: List[HandLandmarks] = []
        world_list = result.hand_world_landmarks or []
        handed_list = result.handedness or []

        for idx, landmarks in enumerate(result.hand_landmarks):
            points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
            if idx < len(world_list):
                world_points = np.array(
                    [[lm.x, lm.y, lm.z] for lm in world_list[idx]],
                    dtype=np.float32,
                )
            else:
                world_points = np.zeros((21, 3), dtype=np.float32)

            handedness = ""
            score = 1.0
            if idx < len(handed_list) and handed_list[idx]:
                category = handed_list[idx][0]
                handedness = category.category_name
                score = category.score

            hands.append(
                HandLandmarks(
                    points=points,
                    world_points=world_points,
                    handedness=handedness,
                    score=score,
                )
            )

        # Keep hand ordering stable left-to-right by wrist x.
        hands.sort(key=lambda h: float(h.points[0][0]))
        return hands

    def process(
        self, bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> Optional[HandLandmarks]:
        """Process a BGR frame and return landmarks for the primary hand."""
        hands = self.process_all(bgr, timestamp_ms=timestamp_ms)
        return hands[0] if hands else None

    def reset(self) -> None:
        """Reset temporal tracking state by closing the VIDEO-mode landmarker."""
        self.close()
        self._last_timestamp_ms = 0

    def close(self) -> None:
        """Release MediaPipe resources."""

        if self.landmarker is not None:

            self.landmarker.close()
            self.landmarker = None
