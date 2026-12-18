"""User settings: persistent gesture-to-system-action mappings."""

from __future__ import annotations

import copy
from functools import partial

from PySide6.QtCore import Qt, Signal, QTimer

from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from Src.params import DEFAULTS, GESTURES, save_parameters
from Gui.widgets import DialogWindow, GestureCombo, Toggle


ACTIONS = {
    "move_mouse": "Move mouse (index finger)",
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


class UserSettingsDialog(DialogWindow):

    applied = Signal(dict)
    modeChanged = Signal(str)

    W, H = 760, 700
    MIN = (650, 500)

    TOGGLES = [
        ("show_confirmation", "Show gesture confirmation message"),
        ("show_gesture_map", "Show gesture map"),
        ("hide_camera", "Hide camera"),
        ("lock_windows", "Lock windows in place"),
    ]

    def __init__(self, params):
        super().__init__()

        self._params = params
        self._toggles = {}

        self._load_working()
        self._build()
        self._rebuild()

    def _load_working(self):
        self._general = dict(self._params["general"])

        self._actions = copy.deepcopy(
            self._params.get(
                "system_actions",
                DEFAULTS["system_actions"],
            )
        )

    def open_dialog(self):
        self._load_working()

        for key, toggle in self._toggles.items():
            toggle.setChecked(self._general[key])

        self._rebuild()
        self.show_centered()

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        panel = QFrame()
        panel.setObjectName("panel")
        outer.addWidget(panel)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(10)

        title = QLabel("User settings — System actions")
        title.setObjectName("title")
        layout.addWidget(title)

        for key, label in self.TOGGLES:
            row = QHBoxLayout()

            text = QLabel(label)
            text.setObjectName("settingLabel")

            toggle = Toggle(self._general[key])

            toggle.toggled.connect(
                lambda on, k=key: self._general.__setitem__(k, on)
            )

            self._toggles[key] = toggle

            row.addWidget(text, 1)
            row.addWidget(toggle)

            layout.addLayout(row)

        note = QLabel(
            "Assign a system function to each gesture. "
            "Mouse movement follows the index-finger tip "
            "while its gesture is active."
        )

        note.setObjectName("note")
        note.setWordWrap(True)

        layout.addWidget(note)

        heads = QHBoxLayout()

        for label, width in (
            ("GESTURE", 210),
            ("SYSTEM FUNCTION", 1),
        ):
            item = QLabel(label)
            item.setObjectName("colHead")

            if width != 1:
                item.setFixedWidth(width)

            heads.addWidget(
                item,
                0 if width != 1 else 1,
            )

        layout.addLayout(heads)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)

        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )

        self.rows = QWidget()

        self.rv = QVBoxLayout(self.rows)
        self.rv.setContentsMargins(0, 0, 6, 0)
        self.rv.setSpacing(8)

        self.scroll.setWidget(self.rows)

        layout.addWidget(self.scroll, 1)

        foot = QHBoxLayout()

        msg = QLabel("Changes take effect after Apply")
        msg.setObjectName("note")

        foot.addWidget(msg)
        foot.addStretch()

        for label, slot in (
            ("Reset", self._reset),
            ("Close", self.close),
            ("Apply", self._apply),
        ):
            button = QPushButton(label)

            button.setObjectName(
                "primary" if label == "Apply" else "pill"
            )

            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(slot)

            foot.addWidget(button)

        layout.addLayout(foot)

    def _rebuild(self):
        while self.rv.count():
            item = self.rv.takeAt(0).widget()

            if item:
                item.deleteLater()

        for i in range(len(self._actions)):
            self.rv.addWidget(self._make_row(i))

        used = {
            item["gesture"]
            for item in self._actions
        }

        if len(used) < len(GESTURES):
            self.rv.addWidget(self._make_row(None))

        self.rv.addStretch()

    def _make_row(self, index):
        item = (
            self._actions[index]
            if index is not None
            else None
        )

        row = QFrame()
        row.setObjectName("row")
        row.setFixedHeight(54)

        h = QHBoxLayout(row)
        h.setContentsMargins(14, 0, 10, 0)
        h.setSpacing(12)

        gesture = GestureCombo(
            item["gesture"] if item else None,
            lambda: {
                x["gesture"]
                for x in self._actions
            },
        )

        gesture.setFixedSize(196, 38)

        gesture.gestureChosen.connect(
            partial(self._on_gesture, index)
        )

        h.addWidget(gesture)

        action = QComboBox()
        action.setObjectName("cell")

        for key, label in ACTIONS.items():
            action.addItem(label, key)

        if item:
            pos = action.findData(
                item.get("action", "none")
            )

            action.setCurrentIndex(max(0, pos))

            action.currentIndexChanged.connect(
                lambda _, i=index, combo=action:
                self._actions[i].__setitem__(
                    "action",
                    combo.currentData(),
                )
            )

        else:
            action.setEnabled(False)

        h.addWidget(action, 1)

        if item:
            remove = QToolButton()

            remove.setObjectName("removeBtn")
            remove.setText("✕")
            remove.setToolTip("Remove mapping")

            remove.clicked.connect(
                partial(self._remove, index)
            )

            h.addWidget(remove)

        return row

    def _on_gesture(self, index, gesture):
        if index is None:
            self._actions.append({
                "gesture": gesture,
                "action": "none",
            })

        else:
            old = self._actions[index]["gesture"]

            other = next(
                (
                    x for x in self._actions
                    if x["gesture"] == gesture
                    and x is not self._actions[index]
                ),
                None,
            )

            if other:
                other["gesture"] = old

            self._actions[index]["gesture"] = gesture

        QTimer.singleShot(0, self._rebuild)

    def _remove(self, index):
        del self._actions[index]

        QTimer.singleShot(0, self._rebuild)

    def _commit(self):
        self._params["general"].update(self._general)

        self._params["system_actions"] = copy.deepcopy(
            self._actions
        )

        save_parameters(self._params)

        self.applied.emit(self._params)

    def _apply(self):
        self._commit()

    def _reset(self):
        defaults = copy.deepcopy(DEFAULTS)

        self._general = defaults["general"]
        self._actions = defaults["system_actions"]

        for key, toggle in self._toggles.items():
            toggle.setChecked(self._general[key])

        self._rebuild()