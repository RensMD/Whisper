import os
import subprocess
import sys

import sounddevice as sd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

from utils.config import get_vocabulary_path


class TrayIcon(QSystemTrayIcon):
    """System-tray icon with mic selection, launch-at-login, vocabulary, quit."""

    mic_changed = pyqtSignal(object)
    quit_requested = pyqtSignal()

    def __init__(self, config: dict):
        super().__init__()
        self._config = config
        self._build_icon()
        self._build_menu()
        self.setToolTip("Whisper Dictation")

    # -- icon --

    def _build_icon(self) -> None:
        px = QPixmap(32, 32)
        px.fill(Qt.GlobalColor.transparent)
        p = QPainter(px)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Indigo rounded square
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(99, 102, 241))
        p.drawRoundedRect(2, 2, 28, 28, 7, 7)
        # Mic capsule
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255))
        p.drawRoundedRect(12, 7, 8, 10, 4, 4)
        # Mic cradle + stand
        p.setPen(QPen(QColor(255, 255, 255), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(9, 11, 14, 10, 0, 180 * 16)
        p.drawLine(16, 21, 16, 25)
        p.drawLine(12, 25, 20, 25)
        p.end()
        self.setIcon(QIcon(px))

    # -- menu --

    def _build_menu(self) -> None:
        menu = QMenu()

        # Microphone submenu
        mic_menu = menu.addMenu("Microphone")
        self._populate_mics(mic_menu)

        menu.addSeparator()

        login_act = QAction("Launch at login", menu)
        login_act.setCheckable(True)
        login_act.setChecked(self._config.get("launch_at_login", False))
        login_act.toggled.connect(self._toggle_launch_at_login)
        menu.addAction(login_act)

        menu.addAction("Edit vocabulary\u2026", self._open_vocabulary)
        menu.addSeparator()
        menu.addAction("Quit", self.quit_requested.emit)

        self.setContextMenu(menu)

    def _populate_mics(self, menu: QMenu) -> None:
        group = QActionGroup(menu)
        group.setExclusive(True)
        current = self._config.get("microphone")

        act = QAction("Default", menu)
        act.setCheckable(True)
        act.setChecked(current is None)
        act.triggered.connect(lambda: self._set_mic(None))
        group.addAction(act)
        menu.addAction(act)

        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                a = QAction(dev["name"], menu)
                a.setCheckable(True)
                a.setChecked(current == idx)
                a.triggered.connect(lambda _c, i=idx: self._set_mic(i))
                group.addAction(a)
                menu.addAction(a)

    def _set_mic(self, device_idx: int | None) -> None:
        self._config["microphone"] = device_idx
        self.mic_changed.emit(device_idx)

    def _toggle_launch_at_login(self, enabled: bool) -> None:
        self._config["launch_at_login"] = enabled
        _set_autostart(enabled)

    @staticmethod
    def _open_vocabulary() -> None:
        subprocess.Popen(["notepad.exe", get_vocabulary_path()])


def _set_autostart(enabled: bool) -> None:
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_SET_VALUE,
        )
        name = "WhisperDictation"
        if enabled:
            if getattr(sys, "frozen", False):
                command = f'"{sys.executable}"'
            else:
                base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                exe = sys.executable.replace("python.exe", "pythonw.exe")
                script = os.path.join(base_dir, "main.py")
                command = f'"{exe}" "{script}"'
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, command)
        else:
            try:
                winreg.DeleteValue(key, name)
            except FileNotFoundError:
                pass
        winreg.CloseKey(key)
    except Exception:
        pass
