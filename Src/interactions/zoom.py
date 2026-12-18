"""Two-hand pinch-to-zoom state machine."""
from __future__ import annotations

import math
from enum import Enum
from typing import Optional

from Src.gestures.gesture_config import GestureConfig, GestureEvent
from Src.interactions.pinch import PinchReading


class ZoomState(str, Enum):
    IDLE = "idle"
    TRACKING = "tracking"
    ZOOM_ACTIVE = "zoom_active"
    ZOOMING = "zooming"
    COOLDOWN = "cooldown"


class TwoHandZoomController:
    """State machine for two-hand pinch-to-zoom."""

    def __init__(self, config: GestureConfig | dict | None = None):
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)
        self.state = ZoomState.IDLE
        self.zoom_factor = 1.0
        self._prev_dist: Optional[float] = None
        self._cooldown_until = 0.0
        self._pinch_streak = 0

    def configure(self, config: GestureConfig | dict | None) -> None:
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)

    def reset(self) -> None:
        self.state = ZoomState.IDLE
        self.zoom_factor = 1.0
        self._prev_dist = None
        self._cooldown_until = 0.0
        self._pinch_streak = 0

    def update(
        self,
        pinch_0: Optional[PinchReading],
        pinch_1: Optional[PinchReading],
        now: float,
    ) -> Optional[GestureEvent]:
        if not self.config.get("two_hand_zoom_enabled", True):
            return None

        if self.state == ZoomState.COOLDOWN:
            if now < self._cooldown_until:
                return None
            self.state = ZoomState.IDLE

        both_present = pinch_0 is not None and pinch_1 is not None
        if not both_present:
            if self.state in (ZoomState.ZOOM_ACTIVE, ZoomState.ZOOMING):
                self._enter_cooldown(now)
                return GestureEvent("pinch_zoom", confidence=1.0, hand_id=0, phase="end", value=self.zoom_factor)
            self.state = ZoomState.IDLE
            self._prev_dist = None
            return None

        both_pinching = pinch_0.pinching and pinch_1.pinching
        if not both_pinching:
            self._pinch_streak = 0
            if self.state in (ZoomState.ZOOM_ACTIVE, ZoomState.ZOOMING):
                self._enter_cooldown(now)
                return GestureEvent("pinch_zoom", confidence=1.0, hand_id=0, phase="end", value=self.zoom_factor)
            self.state = ZoomState.TRACKING
            self._prev_dist = None
            return None

        dist = math.hypot(
            pinch_0.center[0] - pinch_1.center[0],
            pinch_0.center[1] - pinch_1.center[1],
        )
        min_sep = float(self.config.get("zoom_min_hand_separation", 0.12))
        if self.state in (ZoomState.IDLE, ZoomState.TRACKING) and dist < min_sep:
            self._pinch_streak = 0
            self.state = ZoomState.TRACKING
            return None
        dist = max(dist, 1e-4)

        if self.state in (ZoomState.IDLE, ZoomState.TRACKING):
            self._pinch_streak += 1
            confirm = max(1, int(self.config.get("zoom_confirm_frames", 2)))
            if self._pinch_streak < confirm:
                self.state = ZoomState.TRACKING
                return None
            self.state = ZoomState.ZOOM_ACTIVE
            self._prev_dist = dist
            return GestureEvent(
                "pinch_zoom",
                confidence=1.0,
                hand_id=0,
                phase="start",
                value=self.zoom_factor,
                metadata={"distance": dist},
            )

        # ZOOM_ACTIVE -> ZOOMING
        self.state = ZoomState.ZOOMING
        prev = max(self._prev_dist or dist, 1e-4)
        raw_ratio = dist / prev
        self._prev_dist = dist

        alpha = float(self.config.get("zoom_smoothing", 0.35))
        smoothed_ratio = 1.0 + alpha * (raw_ratio - 1.0)

        min_z = float(self.config.get("zoom_min_scale", 0.5))
        max_z = float(self.config.get("zoom_max_scale", 3.0))
        self.zoom_factor = max(min_z, min(max_z, self.zoom_factor * smoothed_ratio))

        return GestureEvent(
            "pinch_zoom",
            confidence=1.0,
            hand_id=0,
            phase="update",
            value=self.zoom_factor,
            metadata={"delta_ratio": smoothed_ratio, "distance": dist},
        )

    def _enter_cooldown(self, now: float) -> None:
        self.state = ZoomState.COOLDOWN
        self._prev_dist = None
        self._pinch_streak = 0
        self._cooldown_until = now + float(self.config.get("zoom_cooldown_s", 0.35))
