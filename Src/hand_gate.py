"""Stage 1 of the pipeline: the classic (skin + motion) detector and the gate it controls.

ClassicHandDetector  frame -> HandObservation   (the same maths as classic_detector.main(), no GUI/Qt)
HandGate             decides when the expensive MediaPipe stage is allowed to run
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass
class HandObservation:
    """Everything the classic detector found in one frame (shapes are normalised 0..1)."""
    skin: np.ndarray
    seed: np.ndarray                         # motion mask
    mask: np.ndarray                         # final hand mask
    contours: List[List[Point]] = field(default_factory=list)
    lines: List[Tuple[Point, Point]] = field(default_factory=list)
    points: List[Tuple[Point, str]] = field(default_factory=list)   # (xy, "centroid"|"tip"|"far")
    found: int = 0                           # blobs >= min_area
    biggest: float = 0.0
    min_area: float = 0.0

    @property
    def present(self) -> bool:
        return self.found > 0

    def describe(self) -> str:
        if self.found:
            return f"{self.found} hand blob(s) found"
        return f"no hand: biggest blob {int(self.biggest)} < MIN_AREA {int(self.min_area)}"


class ClassicHandDetector:
    """Skin colour AND motion -> cleaned hand mask -> contour / hull / defect shapes."""

    def __init__(self, params: dict):
        self.reconfigure(params)

    def reconfigure(self, params: dict) -> None:
        """(Re)build everything from the parameters. The two backend modules read user_params.json
        themselves, so the caller must have saved the json first; they are re-imported here."""
        import Src.skinDetect as skin_mod
        import Src.classic_detector as cd
        importlib.reload(skin_mod)
        importlib.reload(cd)
        t = params["tracking"]
        self._cd = cd
        self._skin = skin_mod.SkinDetector()
        self._blur = t["blur_kernel"] + 1 - t["blur_kernel"] % 2          # GaussianBlur needs an odd size
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=t["motion_history"], varThreshold=t["motion_var_threshold"], detectShadows=False)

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
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            obs.biggest = max(obs.biggest, area)
            if area < cd.MIN_AREA:
                continue
            obs.found += 1