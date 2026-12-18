"""Orchestrates classic detection, gating, landmark inference and action dispatch."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .action_dispatcher import ActionDispatcher
from .gesture_classifier import GestureClassifier
from .hand_gate import ClassicHandDetector, HandGate, HandObservation
from .hand_landmark import MediaPipeHandTracker


@dataclass
class PipelineResult:
    observation: Optional[HandObservation]
    gate_active: bool
    hand: object = None
    gesture: Optional[str] = None
    action_text: str = ""
    error: str = ""
    pending_gesture: Optional[str] = None
    confirm_progress: float = 0.0
    confirm_remaining: float = 0.0


class GesturePipeline:
    """No Qt dependencies; receives BGR frames and returns plain result data."""

    def __init__(self, params: dict):
        self.params = params
        self.detector = ClassicHandDetector(params)
        model = params["model"]
        self.gate = HandGate(model["gate_enabled"], model["gate_active_seconds"])
        self.tracker = None
        self.classifier = GestureClassifier()
        self.dispatcher = ActionDispatcher(params)
        self._last_gesture = None
        self._stable_count = 0
        self._gesture_since = 0.0
        self._absent_frames = 0
        self._last_dispatched = None
        self._last_scroll_time = 0.0
        self._last_gate_check = 0.0
        self._last_observation: Optional[HandObservation] = None
        self._was_gate_active = False

    def reconfigure(self, params: dict) -> None:
        self.params = params
        self.detector.reconfigure(params)
        model = params["model"]
        self.gate.configure(model["gate_enabled"], model["gate_active_seconds"])
        self.dispatcher.update(params)
        if self.tracker:
            self.tracker.close()
            self.tracker = None
        self._reset_stability()
        self.dispatcher.reset_cursor()
        self._last_gate_check = 0.0
        self._last_observation = None
        self._was_gate_active = False

    def _ensure_tracker(self):
        if self.tracker is None:
            from .hand_landmark import MediaPipeHandTracker
            model = self.params["model"]
            from pathlib import Path
            model_path = Path(model["model_path"]).expanduser()
            if not model_path.is_absolute():
                model_path = Path(__file__).resolve().parent.parent / model_path
            self.tracker = MediaPipeHandTracker(
                model_path=str(model_path),
                params=model,
            )
            self.tracker.prepare()

    def process(
        self, frame, now: Optional[float] = None, need_visuals: bool = False
    ) -> PipelineResult:
        if (frame is None or not isinstance(frame, np.ndarray)
                or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0):
            self._reset_stability()
            self.dispatcher.reset_cursor()
            return PipelineResult(
                observation=None,
                gate_active=False,
                error="Invalid input frame: expected non-empty HxWx3 BGR ndarray.",
            )

        now = time.monotonic() if now is None else now
        try:
            if self.params["model"]["gate_enabled"]:
                interval = 0.15 if self._was_gate_active else 0.08
                if need_visuals or self._last_observation is None or (now - self._last_gate_check) >= interval:
                    observation = self.detector.observe(frame, compute_visuals=need_visuals)
                    self._last_gate_check = now
                    self._last_observation = observation
                    active = self.gate.update(observation.present, now=now)
                else:
                    observation = self._last_observation
                    active = self.gate.update(False, now=now)
                self._was_gate_active = active
            else:
                observation = None
                active = True
                self._was_gate_active = True

            result = PipelineResult(
                observation=observation,
                gate_active=active,
            )
            if not self.params["model"].get("enabled", True) or not active:
                self._reset_stability()
                self.dispatcher.reset_cursor()
                return result

            self._ensure_tracker()
            hand = self.tracker.process(frame, timestamp_ms=int(now * 1000))
            result.hand = hand
            gesture = self.classifier.classify(hand)

            model_cfg = self.params["model"]
            required = max(1, int(model_cfg.get("gesture_stable_frames", 3)))
            absent_reset = max(required, int(model_cfg.get("absent_reset_frames", 5)))
            hold_seconds = max(0.0, float(model_cfg.get("action_hold_seconds", 0.4)))
            scroll_interval = max(0.0, float(model_cfg.get("scroll_interval", 0.15)))

            if gesture is None:
                self._absent_frames += 1
                self._last_gesture = None
                self._stable_count = 0
                if self._absent_frames >= absent_reset:
                    self._last_dispatched = None
                    self.dispatcher.reset_cursor()
                return result

            self._absent_frames = 0
            if gesture == self._last_gesture:
                self._stable_count += 1
            else:
                self._last_gesture = gesture
                self._stable_count = 1
                self._gesture_since = now

            result.gesture = gesture

            if self._stable_count >= required:
                if self._last_dispatched is not None and self._last_dispatched != gesture:
                    self._last_dispatched = None
                result.action_text = self.dispatcher.describe(gesture)
                mapping = self.dispatcher.mapping_for(gesture) or {}
                action = mapping.get("action")

                if action == "move_mouse":
                    self.dispatcher.move_cursor(
                        hand,
                        (frame.shape[1], frame.shape[0]),
                    )
                else:
                    self.dispatcher.reset_cursor()
                    if action in ("scroll_up", "scroll_down"):
                        elapsed = now - self._gesture_since
                        if elapsed < hold_seconds:
                            result.pending_gesture = gesture
                            result.confirm_progress = min(1.0, elapsed / max(hold_seconds, 1e-6))
                            result.confirm_remaining = max(0.0, hold_seconds - elapsed)
                        elif (now - self._last_scroll_time) >= scroll_interval:
                            if self.dispatcher.dispatch(gesture):
                                self._last_scroll_time = now
                    elif action and action != "none" and self._last_dispatched != gesture:
                        elapsed = now - self._gesture_since
                        if elapsed < hold_seconds:
                            result.pending_gesture = gesture
                            result.confirm_progress = min(1.0, elapsed / max(hold_seconds, 1e-6))
                            result.confirm_remaining = max(0.0, hold_seconds - elapsed)
                        else:
                            if self.dispatcher.dispatch(gesture):
                                self._last_dispatched = gesture

        except Exception as exc:
            return PipelineResult(observation=None, gate_active=False, error=str(exc))

        return result

    def _reset_stability(self):
        self._last_gesture = None
        self._stable_count = 0
        self._gesture_since = 0.0
        self._absent_frames = 0
        self._last_dispatched = None

    def close(self):
        if self.tracker:
            self.tracker.close()
            self.tracker = None