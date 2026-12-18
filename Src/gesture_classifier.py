"""Translate MediaPipe landmarks into supported gesture identifiers."""
from __future__ import annotations

from typing import Optional

from .gestures.static_gestures import StaticGestureRecognizer
from .hand_landmark import HandLandmarks


class GestureClassifier:
    """Rotation-invariant finger-extension and pose classifier."""

    def __init__(self, config: Optional[dict] = None):
        self._recognizer = StaticGestureRecognizer(config)

    def configure(self, config: Optional[dict]) -> None:
        self._recognizer.configure(config)

    def classify(self, hand: Optional[HandLandmarks]) -> Optional[str]:
        event = self._recognizer.classify(hand)
        return event.name if event is not None else None
