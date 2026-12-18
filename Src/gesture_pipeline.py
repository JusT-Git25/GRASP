"""Orchestrates classic detection, gating, landmark inference and action dispatch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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
        self._last_dispatched = None

    def reconfigure(self, params: dict) -> None:
        self.params = params
        self.detector.reconfigure(params)
        model = params["model"]
        self.gate.configure(model["gate_enabled"], model["gate_active_seconds"])
        self.dispatcher.update(params)
        if self.tracker:
            self.tracker.close()
            self.tracker = None
        self._last_gesture = None
        self._stable_count = 0
        self._last_dispatched = None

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

    def process(self, frame) -> PipelineResult:
        if self.params["model"]["gate_enabled"]:
            observation = self.detector.observe(frame)
            active = self.gate.update(observation.present)
        else:
            observation = None
            active = True

        result = PipelineResult(
        observation=observation,
        gate_active=active
    )
        if not self.params["model"].get("enabled", True) or not active:
            self._reset_stability()
            return result

        try:
            self._ensure_tracker()
            hand = self.tracker.process(frame)
            result.hand = hand
            gesture = self.classifier.classify(hand)

            if gesture == self._last_gesture and gesture is not None:
                self._stable_count += 1
            else:
                self._last_gesture = gesture
                self._stable_count = 1 if gesture else 0
                if gesture is None:
                    self._last_dispatched = None

            result.gesture = gesture
            required = max(
                1,
                int(self.params["model"].get("gesture_stable_frames", 3)),
            )

            if gesture and self._stable_count >= required:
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
                elif action in ("scroll_up", "scroll_down"):
                    self.dispatcher.dispatch(gesture)
                elif self._last_dispatched != gesture:
                    self.dispatcher.dispatch(gesture)
                    self._last_dispatched = gesture

        except Exception as exc:
            result.error = str(exc)

        return result

    def _reset_stability(self):
        self._last_gesture = None
        self._stable_count = 0
        self._last_dispatched = None

    def close(self):
        if self.tracker:
            self.tracker.close()
            self.tracker = None