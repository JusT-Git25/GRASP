"""Unit tests for single-hand pinch detection with hysteresis."""
import unittest
import numpy as np

from Src.hand_landmark import HandLandmarks
from Src.interactions.pinch import PinchDetector


def pinch_hand(tip_dist: float) -> HandLandmarks:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.5, 0.0]
    pts[5] = [0.43, 0.35, 0.0]
    pts[6] = [0.42, 0.31, 0.0]
    pts[9] = [0.48, 0.34, 0.0]
    pts[17] = [0.58, 0.37, 0.0]  # palm ~ 0.16
    pts[4] = [0.40, 0.25, 0.0]
    pts[8] = [0.40 + tip_dist, 0.25, 0.0]
    return HandLandmarks(points=pts, world_points=pts.copy(), score=0.95)


def closed_fist_hand() -> HandLandmarks:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.5, 0.0]
    pts[5] = [0.43, 0.35, 0.0]
    pts[9] = [0.48, 0.34, 0.0]
    pts[13] = [0.53, 0.35, 0.0]
    pts[17] = [0.58, 0.37, 0.0]
    for pip, tip, x in ((6, 8, 0.43), (10, 12, 0.48), (14, 16, 0.53), (18, 20, 0.58)):
        pts[pip] = [x, 0.30, 0.0]
        pts[tip] = [x, 0.40, 0.0]  # curled closer to wrist than PIP
    pts[4] = [0.44, 0.40, 0.0]  # thumb right next to curled index tip
    return HandLandmarks(points=pts, world_points=pts.copy(), score=0.95)


class TestPinch(unittest.TestCase):
    def test_hysteresis_transitions(self):
        det = PinchDetector({"pinch_close_ratio": 0.40, "pinch_open_ratio": 0.65})
        # Open initially
        r1 = det.update(pinch_hand(0.12))
        self.assertFalse(r1.pinching)
        self.assertIsNone(r1.event)

        # Enter pinch below close threshold
        r2 = det.update(pinch_hand(0.04))
        self.assertTrue(r2.pinching)
        self.assertEqual(r2.event.phase, "start")

        # Hover in hysteresis band -> stays pinching
        r3 = det.update(pinch_hand(0.08))
        self.assertTrue(r3.pinching)
        self.assertEqual(r3.event.phase, "update")

        # Release above open threshold -> ends pinch
        r4 = det.update(pinch_hand(0.13))
        self.assertFalse(r4.pinching)
        self.assertEqual(r4.event.phase, "end")

    def test_closed_fist_rejected(self):
        det = PinchDetector({"pinch_close_ratio": 0.40, "pinch_open_ratio": 0.65})
        r = det.update(closed_fist_hand())
        self.assertFalse(r.pinching)
        self.assertIsNone(r.event)

    def test_handed_pinch_zoom(self):
        from unittest.mock import MagicMock
        from Src.interactions.interaction_manager import InteractionManager

        disp = MagicMock()
        mgr = InteractionManager(disp)
        det = PinchDetector({"pinch_close_ratio": 0.40, "pinch_open_ratio": 0.65})

        left_h = pinch_hand(0.04)
        left_h.handedness = "Right"  # mirrored webcam -> physical left hand
        r_left = det.update(left_h, hand_id=0)
        label_in = mgr.handle_handed_pinch_zoom(left_h, r_left, now=1.0, interval=0.15)
        self.assertEqual(label_in, "Zoom in (left pinch)")
        disp.zoom_step.assert_called_with(1)

        right_h = pinch_hand(0.04)
        right_h.handedness = "Left"  # mirrored webcam -> physical right hand
        r_right = det.update(right_h, hand_id=1)
        label_out = mgr.handle_handed_pinch_zoom(right_h, r_right, now=1.2, interval=0.15)
        self.assertEqual(label_out, "Zoom out (right pinch)")
        disp.zoom_step.assert_called_with(-1)


if __name__ == "__main__":
    unittest.main()
