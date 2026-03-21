import threading
import time

import keyboard
from PyQt6.QtCore import QObject, pyqtSignal


class HotkeyManager(QObject):
    """Win+Alt state machine: hold for push-to-talk, double-tap for toggle."""

    recording_started = pyqtSignal()
    recording_stopped = pyqtSignal()
    correction_requested = pyqtSignal()  # Win+Alt+Z

    HOLD_THRESHOLD = 0.3  # seconds before hold-to-talk activates
    DOUBLE_TAP_WINDOW = 0.4  # seconds between taps for toggle mode

    def __init__(self):
        super().__init__()
        self._state = "IDLE"  # IDLE, PENDING, HOLD, TOGGLE
        self._alt_down = False
        self._win_down = False
        self._combo_down = False
        self._press_time = 0.0
        self._last_release_time = 0.0
        self._hold_timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        keyboard.hook(self._on_key_event)

    def stop(self) -> None:
        keyboard.unhook_all()

    def _on_key_event(self, event) -> None:
        name = event.name
        is_down = event.event_type == "down"

        # Correction shortcut: Z while combo is held
        if name == "z" and is_down and self._alt_down and self._win_down:
            self.correction_requested.emit()
            return

        if name in ("left alt", "right alt", "alt"):
            self._alt_down = is_down
        elif name in ("left windows", "right windows"):
            self._win_down = is_down
        else:
            return

        both = self._alt_down and self._win_down

        with self._lock:
            if both and not self._combo_down:
                self._combo_down = True
                self._on_combo_press()
            elif not both and self._combo_down:
                self._combo_down = False
                self._on_combo_release()

    def _on_combo_press(self) -> None:
        now = time.time()

        if self._state == "IDLE":
            elapsed = now - self._last_release_time
            if elapsed < self.DOUBLE_TAP_WINDOW:
                # Double-tap → toggle mode
                self._state = "TOGGLE"
                self.recording_started.emit()
            else:
                # Might be a hold — wait for threshold
                self._state = "PENDING"
                self._press_time = now
                self._hold_timer = threading.Timer(
                    self.HOLD_THRESHOLD, self._on_hold_threshold
                )
                self._hold_timer.start()

        elif self._state == "TOGGLE":
            # Pressing again while in toggle → stop
            self._state = "IDLE"
            self.recording_stopped.emit()

    def _on_hold_threshold(self) -> None:
        with self._lock:
            if self._state == "PENDING":
                self._state = "HOLD"
                self.recording_started.emit()

    def _on_combo_release(self) -> None:
        if self._state == "PENDING":
            # Released before hold threshold — register as tap
            if self._hold_timer:
                self._hold_timer.cancel()
                self._hold_timer = None
            self._last_release_time = time.time()
            self._state = "IDLE"

        elif self._state == "HOLD":
            self._state = "IDLE"
            self.recording_stopped.emit()

        # TOGGLE: release doesn't stop — only next combo press does
