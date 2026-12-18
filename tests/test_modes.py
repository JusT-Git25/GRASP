import os
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from Src.mode_detector import is_video_player_title, VideoModeDetector
from Src.action_dispatcher import ActionDispatcher
from Src.gesture_pipeline import GesturePipeline
from Src.params import load_parameters


class TestVideoModeAndAppShortcuts(unittest.TestCase):
    def test_video_player_title_matching(self):
        self.assertTrue(is_video_player_title("Lecture 04 - VLC media player", "VLC"))
        self.assertTrue(is_video_player_title("YouTube - Google Chrome", "Google Chrome"))
        self.assertTrue(is_video_player_title("Stranger Things - Netflix", "Safari"))
        self.assertTrue(is_video_player_title("", "IINA"))
        self.assertFalse(is_video_player_title("main.py - Visual Studio Code", "Code"))
        self.assertFalse(is_video_player_title("", "Finder"))

    def test_video_mode_detector_throttles_polls(self):
        calls = []

        def fake_win():
            calls.append(1)
            return ("VLC", "video.mp4")

        det = VideoModeDetector(poll_interval=1.0, window_fn=fake_win)
        self.assertTrue(det.is_video_active(now=0.0))
        self.assertTrue(det.is_video_active(now=0.4))
        self.assertEqual(len(calls), 1)
        self.assertTrue(det.is_video_active(now=1.1))
        self.assertEqual(len(calls), 2)

    def test_params_include_katkoot_modes(self):
        params = load_parameters()
        self.assertIn("applications", params)
        self.assertIn("video_player", params)
        self.assertTrue(params["general"]["auto_video_mode"])
        self.assertEqual(params["general"]["active_mode"], "system_actions")

    def test_dispatcher_video_player_keys(self):
        params = load_parameters()
        disp = ActionDispatcher(params)
        pressed = []

        class StubPG:
            def press(self, key):
                pressed.append(key)

        disp._pyautogui = StubPG()
        self.assertTrue(disp.dispatch_mode("five", "video_player"))
        self.assertTrue(disp.dispatch_mode("one", "video_player"))
        self.assertTrue(disp.dispatch_mode("two", "video_player"))
        self.assertTrue(disp.dispatch_mode("fist", "video_player"))
        self.assertEqual(pressed, ["space", "right", "left", "f"])

    @patch("Src.action_dispatcher.subprocess.Popen")
    def test_dispatcher_applications_launch(self, mock_popen):
        params = load_parameters()
        disp = ActionDispatcher(params)
        with patch("Src.action_dispatcher.sys.platform", "darwin"):
            ok = disp.dispatch_mode("five", "applications")
            self.assertTrue(ok)
            mock_popen.assert_called_once_with(["open", "-a", "Chrome"])

    def test_pipeline_auto_switches_to_video_player_mode(self):
        params = load_parameters()
        params["model"]["gate_enabled"] = False
        params["model"]["gesture_stable_frames"] = 1
        params["model"]["action_hold_seconds"] = 0.0

        pipe = GesturePipeline(params)
        active_flag = {"video": True}
        pipe.mode_detector = VideoModeDetector(
            poll_interval=0.1,
            window_fn=lambda: ("VLC", "clip.mp4") if active_flag["video"] else ("Code", "main.py"),
        )

        dispatched = []
        pipe.dispatcher.dispatch_mode = lambda g, m: dispatched.append((g, m)) or True

        class StubTracker:
            def process_all(self, frame, timestamp_ms=None):
                return ["five"]

            def close(self):
                pass

        pipe.tracker = StubTracker()
        pipe.classifier.classify = lambda h: "five"
        pipe.history.push = lambda *a, **k: None
        pipe.pinch.update = lambda *a, **k: None
        pipe.zoom.update = lambda *a, **k: None
        pipe.interactions.handle_drag = lambda *a, **k: None
        pipe.dynamic.recognize = lambda *a, **k: None

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        r1 = pipe.process(frame, now=1.0)
        self.assertEqual(r1.active_mode, "video_player")
        self.assertEqual(dispatched, [("five", "video_player")])

        active_flag["video"] = False
        r2 = pipe.process(frame, now=1.5)
        self.assertEqual(r2.active_mode, "system_actions")
        self.assertEqual(dispatched[-1], ("five", "system_actions"))


if __name__ == "__main__":
    unittest.main()
