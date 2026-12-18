"""Unit tests for two-hand pinch-to-zoom state machine."""
import unittest

from Src.interactions.pinch import PinchReading
from Src.interactions.zoom import TwoHandZoomController, ZoomState


class TestTwoHandZoom(unittest.TestCase):
    def test_zoom_in_out_and_cooldown(self):
        ctrl = TwoHandZoomController({"zoom_smoothing": 1.0, "zoom_cooldown_s": 0.3, "zoom_confirm_frames": 1})
        self.assertEqual(ctrl.state, ZoomState.IDLE)

        # Both hands present, not pinching -> TRACKING
        ev = ctrl.update(
            PinchReading(False, 0.8, (0.3, 0.5)),
            PinchReading(False, 0.8, (0.7, 0.5)),
            now=1.0,
        )
        self.assertIsNone(ev)
        self.assertEqual(ctrl.state, ZoomState.TRACKING)

        # Both hands pinch -> ZOOM_ACTIVE (start)
        ev = ctrl.update(
            PinchReading(True, 0.2, (0.4, 0.5)),
            PinchReading(True, 0.2, (0.6, 0.5)),
            now=1.1,
        )
        self.assertEqual(ev.phase, "start")
        self.assertEqual(ctrl.state, ZoomState.ZOOM_ACTIVE)

        # Hands move apart (0.2 -> 0.4) -> zoom in (2.0x)
        ev = ctrl.update(
            PinchReading(True, 0.2, (0.3, 0.5)),
            PinchReading(True, 0.2, (0.7, 0.5)),
            now=1.2,
        )
        self.assertEqual(ev.phase, "update")
        self.assertEqual(ctrl.state, ZoomState.ZOOMING)
        self.assertAlmostEqual(ev.value, 2.0, places=3)

        # Release pinch -> COOLDOWN
        ev = ctrl.update(
            PinchReading(False, 0.8, (0.3, 0.5)),
            PinchReading(True, 0.2, (0.7, 0.5)),
            now=1.3,
        )
        self.assertEqual(ev.phase, "end")
        self.assertEqual(ctrl.state, ZoomState.COOLDOWN)

        # During cooldown, ignores re-pinch
        self.assertIsNone(
            ctrl.update(
                PinchReading(True, 0.2, (0.3, 0.5)),
                PinchReading(True, 0.2, (0.7, 0.5)),
                now=1.4,
            )
        )

        # After cooldown -> returns to IDLE then ZOOM_ACTIVE
        ev = ctrl.update(
            PinchReading(True, 0.2, (0.3, 0.5)),
            PinchReading(True, 0.2, (0.7, 0.5)),
            now=1.7,
        )
        self.assertEqual(ev.phase, "start")


if __name__ == "__main__":
    unittest.main()
