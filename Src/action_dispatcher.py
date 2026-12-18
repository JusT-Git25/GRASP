"""Map recognized gestures to operating-system input actions (no GUI dependency)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


class ActionDispatcher:
    ACTIONS = {
        "move_mouse": "Move mouse",
        "left_click": "Left click",
        "right_click": "Right click",
        "double_click": "Double click",
        "scroll_up": "Scroll up",
        "scroll_down": "Scroll down",
        "take_screenshot": "Take screenshot",
        "press_enter": "Press Enter",
        "press_escape": "Press Escape",
        "press_space": "Press Space",
        "copy": "Copy (Ctrl+C)",
        "paste": "Paste (Ctrl+V)",
        "volume_up": "Volume up",
        "volume_down": "Volume down",
        "drag": "Drag & drop",
        "zoom": "Pinch zoom",
        "none": "No action",
    }

    def __init__(self, params: dict, cursor_margin: float = 0.12, cursor_smoothing: float = 0.35):
        self.update(params)
        self._pyautogui = None
        self.cursor_margin = max(0.0, min(0.4, float(cursor_margin)))
        self.cursor_smoothing = max(0.05, min(1.0, float(cursor_smoothing)))
        self._smooth_cursor: Optional[tuple[float, float]] = None

    def reset_cursor(self) -> None:
        self._smooth_cursor = None

    def update(self, params: dict) -> None:
        self.params = params

    def mapping_for(self, gesture: str) -> Optional[dict]:
        item = next(
            (
                item
                for item in self.params.get("system_actions", [])
                if item.get("gesture") == gesture
            ),
            None,
        )
        if item is not None:
            return item
        ext_action = self.params.get("gestures", {}).get("actions", {}).get(gesture)
        if ext_action:
            return {"gesture": gesture, "action": ext_action}
        return None

    def describe(self, gesture: str) -> str:
        item = self.mapping_for(gesture)

        if not item:
            return "No action mapped"

        return self.ACTIONS.get(
            item.get("action", "none"),
            "No action",
        )

    def _input(self):
        if self._pyautogui is None:
            try:
                import pyautogui
            except ImportError as exc:
                raise RuntimeError(
                    "Install pyautogui to control the mouse and keyboard."
                ) from exc

            self._pyautogui = pyautogui
            self._pyautogui.PAUSE = 0

        return self._pyautogui

    KEY_MAP = {
        "space": "space",
        "→": "right",
        "right": "right",
        "←": "left",
        "left": "left",
        "↑": "up",
        "up": "up",
        "↓": "down",
        "down": "down",
        "enter": "enter",
        "esc": "esc",
        "escape": "esc",
    }

    def _normalize_key(self, key: str) -> str:
        raw = (key or "").strip()
        return self.KEY_MAP.get(raw.lower(), raw.lower())

    def mapping_for_mode(self, gesture: str, mode: str = "system_actions") -> Optional[dict]:
        if mode == "video_player":
            return next(
                (item for item in self.params.get("video_player", [])
                 if item.get("gesture") == gesture),
                None,
            )
        if mode == "applications":
            return next(
                (item for item in self.params.get("applications", [])
                 if item.get("gesture") == gesture),
                None,
            )
        return self.mapping_for(gesture)

    def describe_mode(self, gesture: str, mode: str = "system_actions") -> str:
        if mode == "video_player":
            item = self.mapping_for_mode(gesture, mode)
            if not item:
                return "No video shortcut"
            return f"{item.get('action', 'Key')} ({item.get('key', '')})"
        if mode == "applications":
            item = self.mapping_for_mode(gesture, mode)
            if not item:
                return "No app shortcut"
            return f"Open {item.get('name', 'app')}"
        return self.describe(gesture)

    def dispatch_mode(self, gesture: str, mode: str = "system_actions") -> bool:
        if mode == "video_player":
            item = self.mapping_for_mode(gesture, mode)
            if not item:
                return False
            key = self._normalize_key(item.get("key", ""))
            if not key:
                return False
            self._input().press(key)
            return True
        if mode == "applications":
            item = self.mapping_for_mode(gesture, mode)
            if not item:
                return False
            return self.launch_app(item.get("name", ""), item.get("path", ""))
        return self.dispatch(gesture)

    def launch_app(self, name: str, path: str = "") -> bool:
        target = (path or "").strip()
        app_name = (name or "").strip()
        if target:
            p = Path(target).expanduser()
            if sys.platform == "darwin" and p.suffix == ".app":
                subprocess.Popen(["open", str(p)])
                return True
            if p.exists():
                subprocess.Popen([str(p)])
                return True
            found = shutil.which(target)
            if found:
                subprocess.Popen([found])
                return True
            return False
        if not app_name:
            return False
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-a", app_name])
            return True
        found = shutil.which(app_name.lower())
        if found:
            subprocess.Popen([found])
            return True
        return False

    def dispatch(self, gesture: str) -> bool:
        item = self.mapping_for(gesture)
        action = item.get("action", "none") if item else "none"
        return self.execute_action(action)

    def execute_action(self, action: str) -> bool:
        if action in ("none", "move_mouse"):
            return False

        pg = self._input()

        if action == "left_click":
            pg.click()

        elif action == "right_click":
            pg.click(button="right")

        elif action == "double_click":
            pg.doubleClick()

        elif action == "scroll_up":
            pg.scroll(3)

        elif action == "scroll_down":
            pg.scroll(-3)

        elif action == "take_screenshot":
            folder = Path(
                self.params.get("general", {}).get(
                    "screenshot_dir",
                    "screenshots",
                )
            )

            if not folder.is_absolute():
                folder = Path(__file__).resolve().parent.parent / folder

            folder.mkdir(parents=True, exist_ok=True)

            filename = datetime.now().strftime(
                "screenshot_%Y%m%d_%H%M%S_%f.png"
            )

            pg.screenshot().save(str(folder / filename))

        elif action == "press_enter":
            pg.press("enter")

        elif action == "press_escape":
            pg.press("esc")

        elif action == "press_space":
            pg.press("space")

        elif action == "copy":
            mod = "command" if sys.platform == "darwin" else "ctrl"
            pg.hotkey(mod, "c")

        elif action == "paste":
            mod = "command" if sys.platform == "darwin" else "ctrl"
            pg.hotkey(mod, "v")

        elif action == "volume_up":
            pg.press("volumeup")

        elif action == "volume_down":
            pg.press("volumedown")

        else:
            return False

        return True

    def move_cursor(self, hand, frame_size) -> bool:
        if hand is None or len(hand.points) <= 8:
            return False

        pg = self._input()
        width, height = pg.size()
        if width < 3 or height < 3:
            return False

        raw_x = float(hand.points[8][0])
        raw_y = float(hand.points[8][1])
        return self.move_normalized(raw_x, raw_y)

    def move_normalized(self, raw_x: float, raw_y: float) -> bool:
        pg = self._input()
        width, height = pg.size()
        if width < 3 or height < 3:
            return False

        # Map active camera area [margin, 1 - margin] -> [0, 1] so edges are reachable.
        m = self.cursor_margin
        span = max(1e-4, 1.0 - 2.0 * m)
        norm_x = max(0.0, min(1.0, (raw_x - m) / span))
        norm_y = max(0.0, min(1.0, (raw_y - m) / span))

        if self._smooth_cursor is None:
            sx, sy = norm_x, norm_y
        else:
            a = self.cursor_smoothing
            sx = a * norm_x + (1.0 - a) * self._smooth_cursor[0]
            sy = a * norm_y + (1.0 - a) * self._smooth_cursor[1]
        self._smooth_cursor = (sx, sy)

        # Keep a 1px margin from screen edges to avoid triggering pyautogui's (0, 0) failsafe.
        px = max(1, min(width - 2, int(round(sx * (width - 1)))))
        py = max(1, min(height - 2, int(round(sy * (height - 1)))))

        pg.moveTo(px, py, duration=0)
        return True

    def mouse_down(self) -> bool:
        self._input().mouseDown()
        return True

    def mouse_up(self) -> bool:
        self._input().mouseUp()
        return True

    def zoom_step(self, ticks: int) -> bool:
        if ticks == 0:
            return False
        pg = self._input()
        mod = "command" if sys.platform == "darwin" else "ctrl"
        pg.keyDown(mod)
        try:
            pg.scroll(int(ticks) * 120)
        finally:
            pg.keyUp(mod)
        return True