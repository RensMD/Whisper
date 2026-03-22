import threading
import time

import keyboard
from PyQt6.QtCore import QObject, pyqtSignal


class HotkeyManager(QObject):
    """Exact hotkey state machine for dictation, correction, and re-dictate."""

    recording_started = pyqtSignal(str)
    recording_stopped = pyqtSignal(str)
    recording_preparing = pyqtSignal(str)
    recording_cancelled = pyqtSignal(str)

    HOLD_THRESHOLD = 0.3
    DOUBLE_TAP_WINDOW = 0.4

    CTRL_KEY_NAMES = {"left ctrl", "right ctrl", "ctrl", "ctrl (left)", "ctrl (right)"}
    SHIFT_KEY_NAMES = {"left shift", "right shift", "shift"}
    TOP_ROW_ONE_SCAN_CODES = {2}
    TOP_ROW_TWO_SCAN_CODES = {3}

    MODE_TRIGGER_KEYS = {
        "normal": frozenset({"ctrl", "shift"}),
        "correction": frozenset({"ctrl", "shift", "one"}),
        "redictate": frozenset({"ctrl", "shift", "two"}),
    }
    TRIGGER_MODE_BY_KEYS = {keys: mode for mode, keys in MODE_TRIGGER_KEYS.items()}
    MODE_PRIORITY = {"normal": 0, "correction": 1, "redictate": 1}

    def __init__(self):
        super().__init__()
        self._state = "IDLE"  # IDLE, PENDING, HOLD, TOGGLE, TOGGLE_PENDING
        self._mode = "normal"
        self._pressed_ids = {
            "ctrl": set(),
            "shift": set(),
            "one": set(),
            "two": set(),
        }
        self._invalid_ids: set[object] = set()
        self._last_tap_mode: str | None = None
        self._last_release_time = 0.0
        self._pending_toggle_stop_mode: str | None = None
        self._toggle_stop_invalid = False
        self._hold_timer: threading.Timer | None = None
        self._lock = threading.Lock()
        self._hooks = []

    def start(self) -> None:
        self._hooks.append(keyboard.hook(self._on_key_event, suppress=True))

    def stop(self) -> None:
        keyboard.unhook_all()
        self._hooks.clear()

    def _on_key_event(self, event) -> bool:
        is_down = event.event_type == "down"
        logical = self._logical_key(event)

        with self._lock:
            prev_state = self._state
            prev_mode = self._current_combo_mode()
            prev_family_active = self._is_family_active(self._current_trigger_keys())

            if (
                logical is None
                and prev_state == "IDLE"
                and not prev_family_active
                and not self._invalid_ids
            ):
                return True

            self._set_key_state(event, logical, is_down)
            combo_mode = self._current_combo_mode()
            family_active = self._is_family_active(self._current_trigger_keys())

            if prev_state == "IDLE":
                if prev_mode is None and combo_mode is not None and is_down:
                    self._on_combo_press(combo_mode)
            elif prev_state == "PENDING":
                if combo_mode is not None:
                    self._mode = self._preferred_mode(self._mode, combo_mode)
                if self._invalid_ids:
                    self._cancel_pending()
                elif self._has_conflicting_trigger_keys():
                    self._cancel_pending()
                elif not self._current_trigger_keys():
                    self._finish_pending_tap()
            elif prev_state == "HOLD":
                if not self._mode_trigger_still_down():
                    self._stop_hold()
            elif prev_state == "TOGGLE":
                if is_down and logical is not None:
                    self._state = "TOGGLE_PENDING"
                    self._pending_toggle_stop_mode = combo_mode
                    self._toggle_stop_invalid = False
            elif prev_state == "TOGGLE_PENDING":
                if combo_mode is not None:
                    self._pending_toggle_stop_mode = self._preferred_mode(
                        self._pending_toggle_stop_mode,
                        combo_mode,
                    )
                if self._invalid_ids:
                    self._toggle_stop_invalid = True
                elif self._has_conflicting_trigger_keys():
                    self._toggle_stop_invalid = True
                if not self._current_trigger_keys():
                    if (
                        not self._toggle_stop_invalid
                        and self._pending_toggle_stop_mode == self._mode
                    ):
                        self._stop_toggle()
                    else:
                        self._resume_toggle()

            should_suppress = (
                prev_state != "IDLE"
                or self._state != "IDLE"
                or prev_family_active
                or family_active
                or bool(self._invalid_ids)
            )
            return not should_suppress

    def _on_combo_press(self, mode: str) -> None:
        self._mode = mode

        self._state = "PENDING"
        self.recording_preparing.emit(mode)
        self._hold_timer = threading.Timer(self.HOLD_THRESHOLD, self._on_hold_threshold)
        self._hold_timer.start()

    def _on_hold_threshold(self) -> None:
        with self._lock:
            if self._state == "PENDING":
                self._state = "HOLD"
                self.recording_started.emit(self._mode)

    def _cancel_pending(self) -> None:
        self._cancel_hold_timer()
        mode = self._mode
        self._state = "IDLE"
        self._mode = "normal"
        self.recording_cancelled.emit(mode)

    def _finish_pending_tap(self) -> None:
        self._cancel_hold_timer()
        mode = self._mode
        now = time.time()
        if (
            self._last_tap_mode == mode
            and now - self._last_release_time < self.DOUBLE_TAP_WINDOW
        ):
            self._state = "TOGGLE"
            self._mode = mode
            self.recording_started.emit(mode)
            return

        self._state = "IDLE"
        self._mode = "normal"
        self._last_release_time = now
        self._last_tap_mode = mode
        self.recording_cancelled.emit(mode)

    def _stop_hold(self) -> None:
        mode = self._mode
        self._state = "IDLE"
        self._mode = "normal"
        self.recording_stopped.emit(mode)

    def _resume_toggle(self) -> None:
        self._state = "TOGGLE"
        self._pending_toggle_stop_mode = None
        self._toggle_stop_invalid = False

    def _stop_toggle(self) -> None:
        mode = self._mode
        self._pending_toggle_stop_mode = None
        self._toggle_stop_invalid = False
        self._state = "IDLE"
        self._mode = "normal"
        self.recording_stopped.emit(mode)

    def _cancel_hold_timer(self) -> None:
        if self._hold_timer:
            self._hold_timer.cancel()
            self._hold_timer = None

    @staticmethod
    def _is_family_active(trigger_keys: frozenset[str]) -> bool:
        return {"ctrl", "shift"}.issubset(trigger_keys)

    def _mode_trigger_still_down(self) -> bool:
        return self.MODE_TRIGGER_KEYS[self._mode].issubset(self._current_trigger_keys())

    def _current_combo_mode(self) -> str | None:
        if self._invalid_ids:
            return None
        return self.TRIGGER_MODE_BY_KEYS.get(self._current_trigger_keys())

    def _has_conflicting_trigger_keys(self) -> bool:
        trigger_keys = self._current_trigger_keys()
        return {"one", "two"}.issubset(trigger_keys)

    def _current_trigger_keys(self) -> frozenset[str]:
        return frozenset(
            key for key, ids in self._pressed_ids.items() if ids
        )

    def _set_key_state(self, event, logical: str | None, is_down: bool) -> None:
        key_id = self._event_id(event)
        if logical is not None:
            ids = self._pressed_ids[logical]
            if is_down:
                ids.add(key_id)
            else:
                ids.discard(key_id)
            return

        if is_down:
            self._invalid_ids.add(key_id)
        else:
            self._invalid_ids.discard(key_id)

    def _logical_key(self, event) -> str | None:
        name = event.name
        scan_code = getattr(event, "scan_code", None)

        if name in self.CTRL_KEY_NAMES:
            return "ctrl"
        if name in self.SHIFT_KEY_NAMES:
            return "shift"
        if self._is_top_row_digit(scan_code, name, "1", self.TOP_ROW_ONE_SCAN_CODES):
            return "one"
        if self._is_top_row_digit(scan_code, name, "2", self.TOP_ROW_TWO_SCAN_CODES):
            return "two"
        return None

    @staticmethod
    def _event_id(event) -> object:
        scan_code = getattr(event, "scan_code", None)
        if scan_code is not None:
            return scan_code
        return event.name

    def _preferred_mode(
        self, current_mode: str | None, candidate_mode: str
    ) -> str:
        if current_mode is None:
            return candidate_mode
        if self.MODE_PRIORITY[candidate_mode] >= self.MODE_PRIORITY[current_mode]:
            return candidate_mode
        return current_mode

    @staticmethod
    def _is_top_row_digit(
        scan_code: int | None,
        name: str,
        digit: str,
        valid_scan_codes: set[int],
    ) -> bool:
        if scan_code is not None:
            return scan_code in valid_scan_codes
        return name == digit
