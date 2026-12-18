"""GestureGui: creates all windows and wires them to the parameters.
This is the only object the rest of the project needs to talk to."""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QPoint, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage

from Gui.dev_settings import DeveloperSettingsDialog
from Gui.overlay import CameraPreviewWindow, GestureMapWindow, HudWindow, ToastWindow
from Src.params import load_parameters, save_parameters
from Gui.user_settings import UserSettingsDialog


class GestureGui(QObject):
    parametersApplied = Signal(dict)
    quitRequested = Signal()

    def __init__(self, params=None):
        super().__init__()
        self.params = params or load_parameters()
        locked = lambda: self.params["general"]["lock_windows"]

        self.hud, self.gmap = HudWindow(), GestureMapWindow()
        self.preview, self.toast = CameraPreviewWindow(), ToastWindow()
        self.user_dlg = UserSettingsDialog(self.params)
        self.dev_dlg = DeveloperSettingsDialog(self.params)

        for w in (self.hud, self.gmap, self.preview, self.toast):
            w.enable_drag(locked)

        self.hud.userSettingsRequested.connect(lambda: self._open("user"))
        self.hud.developerSettingsRequested.connect(lambda: self._open("dev"))
        self.hud.quitRequested.connect(self.quitRequested)
        self.user_dlg.applied.connect(self._on_applied)
        self.dev_dlg.applied.connect(self._on_applied)
        self.user_dlg.closed.connect(self._dialog_closed)
        self.dev_dlg.closed.connect(self._dialog_closed)
        self.user_dlg.modeChanged.connect(lambda m: self.gmap.set_legend(m, self.params))
        self.hud.moved.connect(lambda p: self._remember("hud_pos", p))
        self.preview.moved.connect(lambda p: self._remember("camera_pos", p))
        self.gmap.moved.connect(lambda p: self._remember("map_pos", p))
        self._backend = None
        self._apply_params()

    def show(self):
        scr = QGuiApplication.primaryScreen().availableGeometry()
        w = self.params["windows"]
        self.hud.move(self._pos(w["hud_pos"], QPoint(scr.left() + 24, scr.top() + 24)))
        self.preview.move(
            self._pos(
                w["camera_pos"],
                QPoint(scr.right() - self.preview.width() - 24, scr.top() + 24),
            )
        )
        self.gmap.move(
            self._pos(w["map_pos"], QPoint(scr.left() + 24, scr.top() + 24 + 80))
        )
        self.hud.show()
        self._update_map_visibility()
        self._update_preview_visibility()

    def set_frame(self, img: QImage):
        self.preview.view.set_frame(img)
        self.dev_dlg.view.set_frame(img)

    def set_mask(self, img: QImage):
        self.dev_dlg.test.set_masks(hand=img)

    def set_masks(self, skin=None, motion=None, hand=None):
        self.dev_dlg.test.set_masks(skin, motion, hand)

    def set_test_status(self, text: str):
        self.dev_dlg.test.set_status(text)

    def set_fps(self, fps: float):
        self.preview.view.set_fps(fps)
        self.dev_dlg.view.set_fps(fps)

    def set_shapes(self, contours=None, lines=None, points=None):
        for v in (self.preview.view, self.dev_dlg.view):
            v.set_shapes(contours, lines, points)

    def set_detection(self, box=None, landmarks=None, confidence=None, label=""):
        for v in (self.preview.view, self.dev_dlg.view):
            v.set_detection(box, landmarks, confidence, label)

    def set_mode(self, mode=None):
        self.gmap.set_legend("system_actions", self.params)

    def show_gesture(self, gesture_id, action_text, hold_seconds):
        if self.params["general"]["show_confirmation"]:
            self.toast.show_gesture(gesture_id, action_text, hold_seconds)

    def update_countdown(self, remaining):
        self.toast.set_remaining(remaining)

    def hide_gesture(self):
        self.toast.hide_toast()

    @staticmethod
    def _pos(saved, default):
        if saved:
            p = QPoint(*saved)
            for s in QGuiApplication.screens():
                if s.availableGeometry().contains(p):
                    return p
        return default

    def _remember(self, key, pos):
        self.params["windows"][key] = [pos.x(), pos.y()]

    def save_now(self):
        save_parameters(self.params)

    def _open(self, which):
        dlg, other = (
            (self.user_dlg, self.dev_dlg)
            if which == "user"
            else (self.dev_dlg, self.user_dlg)
        )
        other.hide()
        dlg.open_dialog()
        self.hud.set_active_item(which)
        self.hud.raise_()
        self._update_preview_visibility()

    def _dialog_closed(self):
        if not (self.user_dlg.isVisible() or self.dev_dlg.isVisible()):
            self.hud.set_menu_open(False)
        self._apply_params()
        self._update_preview_visibility()

    def _on_applied(self, _):
        self._apply_params()
        if self._backend:
            self._apply_backend()
        self.parametersApplied.emit(self.params)

    def _update_map_visibility(self):
        on = self.params["general"]["show_gesture_map"]
        self.gmap.setVisible(on and self.hud.isVisible())

    def _update_preview_visibility(self):
        show = (
            not self.params["general"]["hide_camera"]
            and not self.dev_dlg.isVisible()
        )
        self.preview.setVisible(show and self.hud.isVisible())

    def _apply_params(self):
        c = self.params["camera"]
        for v in (self.preview.view, self.dev_dlg.view):
            v.set_options(c["show_fps"], c["show_landmarks"], c["show_hand_box"])
        self.gmap.set_legend(self.gmap.mode, self.params)
        self._update_map_visibility()
        self._update_preview_visibility()

    def start_backend(self):
        """Start the camera loop. Vision and action logic live in Src.GesturePipeline."""
        import cv2
        from Gui.widgets import bgr_to_qimage, gray_to_qimage
        from Src.gesture_pipeline import GesturePipeline

        try:
            pipeline = GesturePipeline(self.params)
        except Exception as exc:
            pipeline = None
            self.set_test_status(f"Pipeline init error: {exc}")

        self._backend = {
            "cv2": cv2,
            "cap": None,
            "cam": None,
            "t": time.time(),
            "fps": 0.0,
            "pipeline": pipeline,
            "to_img": bgr_to_qimage,
            "to_gray": gray_to_qimage,
            "last_toast": None,
            "last_cam_retry": 0.0,
        }
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._backend_frame)
        self._open_camera()
        self._timer.start(1)

    def _open_camera(self):
        b = self._backend
        if not b:
            return
        c = self.params["camera"]
        cam = (c["index"], c["auto_white_balance"], c["auto_exposure"])
        if cam == b["cam"] and b["cap"] is not None and b["cap"].isOpened():
            return
        if b["cap"]:
            b["cap"].release()
        cap = b["cv2"].VideoCapture(c["index"])
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            b["cap"] = None
            b["cam"] = None
            b["last_cam_retry"] = time.monotonic()
            return
        b["cam"] = cam
        b["cap"] = cap
        b["cap"].set(
            b["cv2"].CAP_PROP_AUTO_WB,
            1 if c["auto_white_balance"] else 0,
        )
        b["cap"].set(
            b["cv2"].CAP_PROP_AUTO_EXPOSURE,
            0.75 if c["auto_exposure"] else 0.25,
        )

    def stop_backend(self):
        if not self._backend:
            return
        if getattr(self, "_timer", None):
            self._timer.stop()
        if self._backend["cap"]:
            self._backend["cap"].release()
        if self._backend["pipeline"] is not None:
            self._backend["pipeline"].close()

    def _apply_backend(self):
        if not self._backend:
            return
        self.save_now()
        try:
            if self._backend["pipeline"] is None:
                from Src.gesture_pipeline import GesturePipeline
                self._backend["pipeline"] = GesturePipeline(self.params)
            else:
                self._backend["pipeline"].reconfigure(self.params)
        except Exception as exc:
            self.set_test_status(f"Config error: {exc}")
        self._backend["last_toast"] = None
        self._open_camera()

    def _backend_frame(self):
        b = self._backend
        if not b:
            return
        if not b["cap"] or not b["cap"].isOpened():
            if time.monotonic() - b["last_cam_retry"] >= 2.0:
                self._open_camera()
            if not b["cap"] or not b["cap"].isOpened():
                self.set_test_status(
                    "Camera unavailable — check the camera index and connection."
                )
                return
        if b["pipeline"] is None:
            return

        ok, frame = b["cap"].read()
        if not ok:
            return

        cv2 = b["cv2"]
        frame = cv2.flip(frame, 1)

        try:
            result = b["pipeline"].process(frame)
        except Exception as exc:
            self.set_test_status(f"Pipeline error: {exc}")
            return

        obs = result.observation
        self.set_frame(b["to_img"](frame))

        if obs is not None:
            self.set_masks(
        b["to_gray"](obs.skin),
        b["to_gray"](obs.seed),
        b["to_gray"](obs.mask),
    )
            self.set_shapes(obs.contours, obs.lines, obs.points)
        else:
            self.set_masks()
            self.set_shapes()

        hand = result.hand
        if hand is not None:
            self.set_detection(hand.bbox(), hand.xy(), hand.score, hand.handedness)
        else:
            self.set_detection()

        now = time.time()
        b["fps"] = 0.9 * b["fps"] + 0.1 / max(now - b["t"], 1e-3)
        b["t"] = now
        self.set_fps(b["fps"])

        status = obs.describe() if obs is not None else "Classic detector disabled"
        if result.error:
            status += f" | model: {result.error}"
        else:
            status += " | model active" if result.gate_active else " | model gated"

        if result.gesture:
            status += f" | gesture: {result.gesture}"

        self.set_test_status(status)

        if result.pending_gesture and result.action_text:
            hold_total = max(0.05, float(self.params["model"].get("action_hold_seconds", 0.4)))
            if b["last_toast"] != result.pending_gesture:
                self.show_gesture(
                    result.pending_gesture,
                    result.action_text,
                    hold_total,
                )
                b["last_toast"] = result.pending_gesture
            self.update_countdown(result.confirm_remaining)
        elif result.gesture and result.action_text and b["last_toast"] != result.gesture:
            self.show_gesture(
                result.gesture,
                result.action_text,
                self.params["model"]["gate_active_seconds"],
            )
            self.update_countdown(0.0)
            b["last_toast"] = result.gesture
        elif not result.gesture:
            b["last_toast"] = None
            self.hide_gesture()