"""Stage 2: MediaPipe hand landmarks. Only called while the gate is open."""
from __future__ import annotations

import os
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

import mediapipe as mp

from Src.params import MODELS_DIR

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")


class TrackerUnavailable(RuntimeError):
    """MediaPipe (or its model file) could not be loaded; the message tells the user what to do."""


@dataclass
class HandLandmarks:
    points: np.ndarray 
    world_points: np.ndarray             # (21, 3) normalised image coordinates (x, y, z)
    handedness: str = ""
    score: float = 1.0

    def xy(self) -> List[Tuple[float, float]]:
        return [(float(x), float(y)) for x, y, _ in self.points]

    def bbox(self, pad: float = 0.04) -> Tuple[float, float, float, float]:
        x0, y0 = self.points[:, 0].min() - pad, self.points[:, 1].min() - pad
        x1, y1 = self.points[:, 0].max() + pad, self.points[:, 1].max() + pad
        return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


class HandTracker(ABC):
    """Anything that turns a BGR frame into hand landmarks (lets tests inject a fake)."""

    def prepare(self) -> None:
        """Load models up-front (optional). Raise TrackerUnavailable on failure."""

    @abstractmethod
    def process(self, bgr: np.ndarray) -> Optional[HandLandmarks]: ...

    def reset(self) -> None:
        """Forget tracking state (called when the gate closes)."""

    def close(self) -> None:
        """Release resources."""


class MediaPipeHandTracker(HandTracker):



    def __init__(self):
        super().__init__()
        self.hand=mp.tasks.vision.HandLandmarker
        self.options= mp.tasks.vision.HandLandmarkerOptions





