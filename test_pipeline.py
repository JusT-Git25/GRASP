import os
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from skinDetect import SkinDetector
from bgsub import FrozenBackground
from hand_utils import (
    fill_enclosed,
    grow_from_seed,
    clean_hand_mask,
    largest_contour,
    find_fingertips,
    find_convexity_defects,
)
from gesture import GestureClassifier
from experiments import HandPipeline


def make_synthetic_hand(num_fingers: int, size=(240, 240)) -> np.ndarray:
    """Create a synthetic binary hand mask with a palm circle and 0..5 finger rays."""
    mask = np.zeros(size, dtype=np.uint8)
    cx, cy = size[1] // 2, int(size[0] * 0.62)
    palm_r = 32
    cv2.circle(mask, (cx, cy), palm_r, 255, thickness=cv2.FILLED)

    angles = np.linspace(-135, -45, num_fingers) if num_fingers > 1 else [-90]
    if num_fingers == 0:
        angles = []
    for deg in angles:
        rad = np.deg2rad(deg)
        tip_x = int(cx + np.cos(rad) * 85)
        tip_y = int(cy + np.sin(rad) * 85)
        cv2.line(mask, (cx, cy), (tip_x, tip_y), 255, thickness=12)
    return mask


class TestSkinDetector(unittest.TestCase):
    def test_freeze_method_not_shadowed(self):
        det = SkinDetector()
        self.assertFalse(det.is_frozen)
        det.freeze(True)
        self.assertTrue(det.is_frozen)
        det.freeze(False)
        self.assertFalse(det.is_frozen)

    def test_params_blending_preserved(self):
        det = SkinDetector(rebuild_interval=1)
        # First frame: dark-ish skin-like frame
        f1 = np.full((60, 60, 3), (90, 130, 185), dtype=np.uint8)
        _, p1 = det.process(f1)
        # Second frame: different color; blended params should not equal raw new params
        f2 = np.full((60, 60, 3), (120, 110, 160), dtype=np.uint8)
        raw_new = det._build_params(cv2.cvtColor(f2, cv2.COLOR_BGR2YCrCb))
        _, p2 = det.process(f2)
        expected_cr = int(round(0.2 * raw_new["cr_max"] + 0.8 * p1["cr_max"]))
        self.assertEqual(p2["cr_max"], expected_cr)


class TestFrozenBackground(unittest.TestCase):
    def test_median_k_removes_isolated_specks(self):
        bg = FrozenBackground(alpha=0.01, diff_thresh=20, protect_k=15, median_k=5)
        base = np.zeros((100, 100, 3), dtype=np.uint8)
        bg.apply(base)

        noisy = base.copy()
        noisy[50, 50] = (255, 255, 255)  # single-pixel speck
        motion, _ = bg.apply(noisy)
        self.assertEqual(np.count_nonzero(motion), 0)

    def test_protected_region_freezes_background(self):
        bg = FrozenBackground(alpha=0.5, diff_thresh=20, protect_k=15, median_k=3)
        base = np.zeros((80, 80, 3), dtype=np.uint8)
        bg.apply(base)

        protect = np.zeros((80, 80), dtype=np.uint8)
        cv2.circle(protect, (40, 40), 10, 255, -1)

        bright = np.full((80, 80, 3), 200, dtype=np.uint8)
        bg.apply(bright, hand_mask=protect)
        # Inside protected circle, background should stay near 0
        self.assertLess(bg._bg[40, 40].mean(), 1.0)
        # Outside protected circle, background should adapt toward 200
        self.assertGreater(bg._bg[5, 5].mean(), 50.0)


class TestHandUtils(unittest.TestCase):
    def test_fill_enclosed_and_grow_from_seed(self):
        skin = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(skin, (10, 10), (40, 40), 255, -1)
        cv2.rectangle(skin, (60, 60), (90, 90), 255, -1)
        # Punch a hole in the first blob
        skin[20:25, 20:25] = 0
        filled = fill_enclosed(skin)
        self.assertEqual(filled[22, 22], 255)

        seed = np.zeros_like(skin)
        seed[15:25, 15:25] = 255  # 100 px inside first blob only
        grown = grow_from_seed(filled, seed, min_seed=20)
        self.assertEqual(grown[15, 15], 255)
        self.assertEqual(grown[75, 75], 0)

    def test_find_fingertips_synthetic_hands(self):
        for n in (0, 1, 2, 5):
            mask = clean_hand_mask(make_synthetic_hand(n))
            cnt = largest_contour(mask, min_area=500)
            self.assertIsNotNone(cnt)
            tips, center, radius = find_fingertips(
                cnt, mask, smooth_sigma=3, min_reach=1.5, prominence=0.4,
                min_distance=max(5, len(cnt) // 20),
            )
            self.assertEqual(len(tips), n, f"Expected {n} tips, got {len(tips)}")
            self.assertGreater(radius, 10.0)

    def test_find_convexity_defects_handles_small_or_convex_contour(self):
        # Strictly convex circle -> convexityDefects returns None
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 25, 255, -1)
        cnt = largest_contour(mask, min_area=100)
        self.assertEqual(find_convexity_defects(cnt, cy=50), [])


class TestGestureClassifier(unittest.TestCase):
    def test_debounce_and_static_mapping(self):
        clf = GestureClassifier(stable_frames=3)
        cnt = np.array([[[10, 10]], [[20, 10]], [[20, 20]], [[10, 20]]])
        tips_2 = np.array([[10, 5], [20, 5]])

        s1 = clf.update(cnt, tips_2, (15, 15), (100, 100, 3))
        self.assertEqual(s1.raw_gesture, "PEACE")
        self.assertEqual(s1.gesture, "NONE")  # not yet debounced

        clf.update(cnt, tips_2, (15, 15), (100, 100, 3))
        s3 = clf.update(cnt, tips_2, (15, 15), (100, 100, 3))
        self.assertEqual(s3.gesture, "PEACE")

    def test_swipe_detection(self):
        clf = GestureClassifier(stable_frames=1, swipe_window=4, swipe_thresh=0.2, swipe_cooldown=5)
        cnt = np.array([[[10, 10]], [[20, 10]], [[20, 20]], [[10, 20]]])
        tips = np.empty((0, 2))
        swipes = []
        for x in (20, 35, 50, 65):
            state = clf.update(cnt, tips, (x, 50), (100, 100, 3))
            if state.swipe:
                swipes.append(state.swipe)
        self.assertEqual(swipes, ["RIGHT"])


class TestOfflinePipeline(unittest.TestCase):
    def test_pipeline_runs_on_repo_images(self):
        repo_dir = os.path.dirname(__file__)
        jpegs = [f for f in os.listdir(repo_dir) if f.lower().endswith(".jpeg")]
        self.assertGreater(len(jpegs), 0)
        for name in jpegs:
            img = cv2.imread(os.path.join(repo_dir, name))
            self.assertIsNotNone(img)
            pipe = HandPipeline(use_bgsub=False)
            out, masks, state = pipe.step(img)
            self.assertEqual(out.shape, img.shape)
            self.assertIn("hand_mask", masks)
            self.assertIsNotNone(state.gesture)


if __name__ == "__main__":
    unittest.main()
