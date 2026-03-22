import pytest

from core.hotkey_manager import HotkeyManager


class _Event:
    def __init__(self, name: str, event_type: str, scan_code: int | None = None):
        self.name = name
        self.event_type = event_type
        self.scan_code = scan_code


def _send(
    manager: HotkeyManager,
    name: str,
    event_type: str,
    scan_code: int | None = None,
) -> bool:
    return manager._on_key_event(_Event(name, event_type, scan_code))


def _tap_combo(manager: HotkeyManager, keys: list[tuple[str, int | None]]) -> None:
    for name, scan_code in keys:
        _send(manager, name, "down", scan_code)
    for name, scan_code in reversed(keys):
        _send(manager, name, "up", scan_code)


def _press(manager: HotkeyManager, key: tuple[str, int | None]) -> bool:
    return _send(manager, key[0], "down", key[1])


def _release(manager: HotkeyManager, key: tuple[str, int | None]) -> bool:
    return _send(manager, key[0], "up", key[1])


CTRL = ("left ctrl", None)
SHIFT = ("left shift", None)
ONE = ("1", 2)
TWO = ("2", 3)
THREE = ("3", 4)
NUMPAD_ONE = ("1", 79)
ALT = ("left alt", None)
WIN = ("left windows", None)


class TestHotkeyManager:
    def test_ctrl_shift_starts_normal(self):
        manager = HotkeyManager()
        started: list[str] = []
        stopped: list[str] = []

        manager.recording_started.connect(lambda mode: started.append(mode))
        manager.recording_stopped.connect(lambda mode: stopped.append(mode))

        _press(manager, CTRL)
        _press(manager, SHIFT)
        manager._on_hold_threshold()
        _release(manager, SHIFT)
        _release(manager, CTRL)

        assert started == ["normal"]
        assert stopped == ["normal"]

    def test_ctrl_shift_1_starts_correction(self):
        manager = HotkeyManager()
        started: list[str] = []
        stopped: list[str] = []

        manager.recording_started.connect(lambda mode: started.append(mode))
        manager.recording_stopped.connect(lambda mode: stopped.append(mode))

        _press(manager, CTRL)
        _press(manager, SHIFT)
        _press(manager, ONE)
        manager._on_hold_threshold()
        _release(manager, ONE)
        _release(manager, SHIFT)
        _release(manager, CTRL)

        assert started == ["correction"]
        assert stopped == ["correction"]

    def test_ctrl_shift_2_starts_redictate(self):
        manager = HotkeyManager()
        started: list[str] = []
        stopped: list[str] = []

        manager.recording_started.connect(lambda mode: started.append(mode))
        manager.recording_stopped.connect(lambda mode: stopped.append(mode))

        _press(manager, CTRL)
        _press(manager, SHIFT)
        _press(manager, TWO)
        manager._on_hold_threshold()
        _release(manager, TWO)
        _release(manager, SHIFT)
        _release(manager, CTRL)

        assert started == ["redictate"]
        assert stopped == ["redictate"]

    @pytest.mark.parametrize(
        "keys",
        [
            [CTRL, SHIFT, ALT],
            [CTRL, SHIFT, WIN],
            [CTRL, SHIFT, THREE],
            [CTRL, ONE],
            [CTRL, SHIFT, NUMPAD_ONE],
        ],
    )
    def test_invalid_combos_do_not_start_modes(self, keys):
        manager = HotkeyManager()
        started: list[str] = []
        manager.recording_started.connect(lambda mode: started.append(mode))

        for name, scan_code in keys:
            _send(manager, name, "down", scan_code)
        manager._on_hold_threshold()
        for name, scan_code in reversed(keys):
            _send(manager, name, "up", scan_code)

        assert started == []

    @pytest.mark.parametrize(
        ("keys", "mode"),
        [
            ([CTRL, SHIFT], "normal"),
            ([CTRL, SHIFT, ONE], "correction"),
            ([CTRL, SHIFT, TWO], "redictate"),
        ],
    )
    def test_double_tap_toggles_each_mode(self, keys, mode):
        manager = HotkeyManager()
        started: list[str] = []
        stopped: list[str] = []
        cancelled: list[str] = []

        manager.recording_started.connect(lambda value: started.append(value))
        manager.recording_stopped.connect(lambda value: stopped.append(value))
        manager.recording_cancelled.connect(lambda value: cancelled.append(value))

        _tap_combo(manager, keys)
        _tap_combo(manager, keys)

        assert cancelled == [mode]
        assert started == [mode]
        assert stopped == []

        _tap_combo(manager, keys)

        assert stopped == [mode]

    def test_different_combo_does_not_stop_toggled_mode(self):
        manager = HotkeyManager()
        stopped: list[str] = []

        manager.recording_stopped.connect(lambda mode: stopped.append(mode))

        _tap_combo(manager, [CTRL, SHIFT, ONE])
        _tap_combo(manager, [CTRL, SHIFT, ONE])
        _tap_combo(manager, [CTRL, SHIFT])

        assert stopped == []

        _tap_combo(manager, [CTRL, SHIFT, ONE])

        assert stopped == ["correction"]

    def test_events_are_suppressed_for_active_family_only(self):
        manager = HotkeyManager()

        assert _press(manager, CTRL) is True
        assert _press(manager, SHIFT) is False
        assert _press(manager, ONE) is False
        assert _release(manager, ONE) is False
        assert _press(manager, ALT) is False
        assert _release(manager, ALT) is False
        assert _release(manager, SHIFT) is False
        assert _release(manager, CTRL) is True

        assert _press(manager, WIN) is True
        assert _release(manager, WIN) is True
