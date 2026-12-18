"""Swipe interaction helper."""
from __future__ import annotations

from typing import Optional

from Src.gestures.gesture_config import GestureConfig, GestureEvent


class SwipeController:
    """Translates swipe GestureEvents into configured action names."""

    SWIPE_NAMES = ("swipe_left", "swipe_right", "swipe_up", "swipe_down")

    def __init__(self, config: GestureConfig | dict | None = None):
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)

    def configure(self, config: GestureConfig | dict | None) -> None:
        self.config = config if isinstance(config, GestureConfig) else GestureConfig(config)

    def resolve_action(self, event: Optional[GestureEvent]) -> Optional[str]:
        if event is None or event.name not in self.SWIPE_NAMES:
            return None
        action = self.config.action_for(event.name)
        return None if action == "none" else action
