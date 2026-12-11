"""Classic detector and time-window gate for the MediaPipe stage.

The detector and gate are independent of Qt. The GUI only consumes observations
and pipeline results; it does not own vision or timing logic.
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass
class HandObservation:
    skin: np.ndarray
    seed: np.ndarray
    mask: np.ndarray
    contours: List[List[Point]] = field(default_factory=list)
    lines: List[Tuple[Point, Point]] = field(default_factory=list)
    points: List[Tuple[Point, str]] = field(default_factory=list)
    found: int = 0
    biggest: float = 0.0
    min_area: float = 0.0

    @property
    def present(self) -> bool:
        return self.found > 0

    def describe(self) -> str:
        if self.present:
            return f"{self.found} hand blob(s) found"
        return f"no hand: biggest blob {int(self.biggest)} < MIN_AREA {int(self.min_area)}"


class ClassicHandDetector:
    """Skin colour + motion detection; emits a GUI-neutral HandObservation."""

    def __init__(self, params: dict):
        self.reconfigure(params)

    def reconfigure(self, params: dict) -> None:
        import Src.skinDetect as skin_mod
        import Src.classic_detector as cd
        importlib.reload(skin_mod)
        importlib.reload(cd)
        tracking = params["tracking"]
        self._cd = cd
        self._skin = skin_mod.SkinDetector()
        self._blur = max(1, int(tracking["blur_kernel"]))
        if self._blur % 2 == 0:
            self._blur += 1
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=int(tracking["motion_history"]),
            varThreshold=int(tracking["motion_var_threshold"]),
            detectShadows=False,
        )

    def observe(self, frame: np.ndarray) -> HandObservation:
        cd = self._cd
        h, w = frame.shape[:2]
        blur = cv2.GaussianBlur(frame, (self._blur, self._blur), 0)
        skin, _ = self._skin.process(blur)
        seed = cv2.dilate(self._bg.apply(blur, learningRate=-1), cd.K_SEED)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cd.K_SKIN)
        combined = cv2.morphologyEx(cv2.bitwise_and(skin, seed), cv2.MORPH_CLOSE, cd.K_SKIN)
        mask = cd.clean_hand_contour(combined)
        obs = HandObservation(skin=skin, seed=seed, mask=mask, min_area=cd.MIN_AREA)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            area = cv2.contourArea(contour)
            obs.biggest = max(obs.biggest, area)
            if area < cd.MIN_AREA:
                continue
            obs.found += 1
            contour = cd.smooth_contour(contour, cd.OUTLINE_SIGMA)
            obs.contours.append([(float(p[0][0]) / w, float(p[0][1]) / h) for p in contour])
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
            obs.points.append(((cx / w, cy / h), "centroid"))
            hull = cv2.convexHull(contour, returnPoints=False)
            try:
                defects = cv2.convexityDefects(contour, hull) if len(hull) > 3 else None
            except cv2.error:
                defects = None
            if defects is None:
                continue
            for start_i, end_i, far_i, depth in defects.reshape(-1, 4):
                if depth / 256.0 < 5:
                    continue
                start, end, far = contour[start_i][0], contour[end_i][0], contour[far_i][0]
                if start[1] > cy or end[1] > cy:
                    continue
                a = (float(start[0]) / w, float(start[1]) / h)
                b = (float(end[0]) / w, float(end[1]) / h)
                f = (float(far[0]) / w, float(far[1]) / h)
                obs.lines.append((a, b))
                obs.points.extend(((f, "far"), (a, "tip"), (b, "tip")))
        return obs


class HandGate:
    """Opens a timed model-activation window after classic hand presence."""

    def __init__(self, enabled: bool = True, active_seconds: float = 3.0):
        self.configure(enabled, active_seconds)

    def configure(self, enabled: bool, active_seconds: float) -> None:
        self.enabled = bool(enabled)
        self.active_seconds = max(0.0, float(active_seconds))
        self._active_until = 0.0

    def update(self, hand_present: bool, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if not self.enabled:
            return True
        if hand_present:
            self._active_until = now + self.active_seconds
        return now < self._active_until

    @property
    def active(self) -> bool:
        return not self.enabled or time.monotonic() < self._active_until

    def reset(self) -> None:
        self._active_until = 0.0
