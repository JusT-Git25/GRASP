"""Unit tests for palm-normalized static gestures."""
import unittest
import numpy as np

from Src.gestures.static_gestures import StaticGestureRecognizer
from Src.hand_landmark import HandLandmarks


def make_hand(
    thumb_ext=False,
    index_ext=False,
    middle_ext=False,
    ring_ext=False,
    pinky_ext=False,
    thumb_dy=0.0,
    pinch_ok=False,
    scale=1.0,
    offset=(0.5, 0.5),
):
    """Build a synthetic 21x3 hand landmark array."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.0, 0.0, 0.0]  # wrist
    # MCPs
    pts[1] = [-0.06, -0.04, 0.0]
    pts[2] = [-0.10, -0.09, 0.0]
    pts[5] = [-0.07, -0.15, 0.0]
    pts[9] = [-0.02, -0.16, 0.0]
    pts[13] = [0.03, -0.15, 0.0]
    pts[17] = [0.08, -0.13, 0.0]

    # Thumb (3, 4)
    if thumb_ext:
        pts[3] = [-0.14, -0.14 + thumb_dy * 0.5, 0.0]
        pts[4] = [-0.22, -0.18 + thumb_dy, 0.0]
    else:
        pts[3] = [-0.04, -0.10, 0.0]
        pts[4] = [0.01, -0.12, 0.0]

    # Four fingers (mcp, pip, tip)
    specs = [
        (5, 6, 8, -0.07, index_ext),
        (9, 10, 12, -0.02, middle_ext),
        (13, 14, 16, 0.03, ring_ext),
        (17, 18, 20, 0.08, pinky_ext),
    ]
    for _, pip, tip, x, ext in specs:
        if ext:
            pts[pip] = [x, -0.24, 0.0]
            pts[tip] = [x, -0.36, 0.0]
        else:
            pts[pip] = [x, -0.20, 0.0]
            pts[tip] = [x, -0.12, 0.0]

    if pinch_ok:
        pts[4] = [-0.07, -0.22, 0.0]
        pts[8] = [-0.06, -0.22, 0.0]

    pts[:, 0] = pts[:, 0] * scale + offset[0]
    pts[:, 1] = pts[:, 1] * scale + offset[1]
    return HandLandmarks(points=pts, world_points=pts.copy(), score=0.95)


class TestStaticGestures(unittest.TestCase):
    def setUp(self):
        self.rec = StaticGestureRecognizer()

    def test_core_counts(self):
        self.assertEqual(self.rec.classify(make_hand()).name, "fist")
        self.assertEqual(self.rec.classify(make_hand(index_ext=True)).name, "one")
        self.assertEqual(self.rec.classify(make_hand(index_ext=True, middle_ext=True)).name, "two")
        self.assertEqual(self.rec.classify(make_hand(index_ext=True, middle_ext=True, ring_ext=True)).name, "three")
        self.assertEqual(self.rec.classify(make_hand(index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True)).name, "four")
        self.assertEqual(self.rec.classify(make_hand(thumb_ext=True, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True)).name, "five")

    def test_thumbs_up_and_down(self):
        up = make_hand(thumb_ext=True, thumb_dy=-0.10)
        down = make_hand(thumb_ext=True, thumb_dy=0.35)
        self.assertEqual(self.rec.classify(up).name, "thumbs_up")
        self.assertEqual(self.rec.classify(down).name, "thumbs_down")

    def test_ok_sign(self):
        ok = make_hand(middle_ext=True, ring_ext=True, pinky_ext=True, pinch_ok=True)
        self.assertEqual(self.rec.classify(ok).name, "ok_sign")

    def test_rock_and_call_me(self):
        rock = make_hand(index_ext=True, pinky_ext=True)
        call = make_hand(thumb_ext=True, pinky_ext=True)
        self.assertEqual(self.rec.classify(rock).name, "rock")
        self.assertEqual(self.rec.classify(call).name, "call_me")

    def test_scale_invariance(self):
        small = make_hand(middle_ext=True, ring_ext=True, pinky_ext=True, pinch_ok=True, scale=0.4, offset=(0.2, 0.3))
        large = make_hand(middle_ext=True, ring_ext=True, pinky_ext=True, pinch_ok=True, scale=1.8, offset=(0.7, 0.7))
        self.assertEqual(self.rec.classify(small).name, "ok_sign")
        self.assertEqual(self.rec.classify(large).name, "ok_sign")


if __name__ == "__main__":
    unittest.main()
