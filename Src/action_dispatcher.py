"""Map recognized gestures to operating-system input actions (no GUI dependency)."""

from __future__ import annotations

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
        "none": "No action",
    }

    def __init__(self, params: dict):
        self.update(params)
        self._pyautogui = None

    def update(self, params: dict) -> None:
        self.params = params

    def mapping_for(self, gesture: str) -> Optional[dict]:
        return next(
            (
                item
                for item in self.params.get("system_actions", [])
                if item.get("gesture") == gesture
            ),
            None,
        )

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

    def dispatch(self, gesture: str) -> bool:
        item = self.mapping_for(gesture)

        action = item.get("action", "none") if item else "none"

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

        else:
            return False

        return True

    def move_cursor(self, hand, frame_size) -> bool:
        if hand is None or len(hand.points) <= 8:
            return False

        pg = self._input()

        width, height = pg.size()

        x = max(0.0, min(1.0, float(hand.points[8][0])))
        y = max(0.0, min(1.0, float(hand.points[8][1])))

        pg.moveTo(
            int(x * width),
            int(y * height),
            duration=0,
        )

        return True