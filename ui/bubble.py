import ctypes
import math
from enum import Enum

from PyQt6.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import QApplication, QWidget


class BubbleState(Enum):
    IDLE = 0
    RECORDING = 1
    PROCESSING = 2
    READY = 3


_B_CENTER = (129, 140, 248)
_B_MID = (99, 102, 241)
_B_EDGE = (100, 80, 220)
_B_GLOW = (99, 102, 241, 25)

_R_CENTER = (225, 75, 120)
_R_MID = (185, 40, 85)
_R_EDGE = (145, 30, 100)
_R_GLOW = (185, 40, 85, 25)

_O_CENTER = (236, 146, 78)
_O_MID = (214, 108, 44)
_O_EDGE = (176, 76, 24)
_O_GLOW = (214, 108, 44, 28)

_Y_CENTER = (241, 213, 82)
_Y_MID = (224, 183, 46)
_Y_EDGE = (188, 147, 16)
_Y_GLOW = (224, 183, 46, 30)

_G_CENTER = (66, 188, 143)
_G_MID = (38, 153, 112)
_G_EDGE = (23, 120, 87)
_G_GLOW = (38, 153, 112, 28)

_MODE_PALETTES = {
    "normal": (_R_CENTER, _R_MID, _R_EDGE, _R_GLOW),
    "correction": (_O_CENTER, _O_MID, _O_EDGE, _O_GLOW),
    "redictate": (_Y_CENTER, _Y_MID, _Y_EDGE, _Y_GLOW),
}


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def mode_palette(mode: str) -> tuple[tuple[int, ...], ...]:
    return _MODE_PALETTES.get(mode, _MODE_PALETTES["normal"])


class Bubble(QWidget):
    """Floating overlay with idle, recording, processing, and ready states."""

    clicked = pyqtSignal()
    moved = pyqtSignal()
    context_menu_requested = pyqtSignal()

    SIZE = 56
    _N_LOBES = 8

    def __init__(self):
        super().__init__()
        self._state = BubbleState.IDLE
        self._mode = "normal"
        self._audio_level = 0.0
        self._phase = 0.0
        self._color_t = 0.0
        self._ready_t = 0.0
        self._lobe_levels = [0.0] * self._N_LOBES
        self._lobe_speeds = [0.12 + 0.06 * i for i in range(self._N_LOBES)]
        self._drag_start = None
        self._drag_offset = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.setFixedSize(self.SIZE, self.SIZE)
        self._position_default()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    def set_state(self, state: BubbleState) -> None:
        if self._state == state:
            return
        self._state = state
        if state in (BubbleState.IDLE, BubbleState.READY):
            self._audio_level = 0.0
            self._lobe_levels = [0.0] * self._N_LOBES

    def set_mode(self, mode: str) -> None:
        self._mode = mode if mode in _MODE_PALETTES else "normal"

    def set_audio_level(self, level: float) -> None:
        self._audio_level = min(1.0, level * 12)

    def _position_default(self) -> None:
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(
            screen.center().x() - self.width() // 2,
            screen.bottom() - self.height() - 12,
        )

    def _tick(self) -> None:
        self._phase += 0.08
        for i in range(self._N_LOBES):
            self._lobe_levels[i] += (self._audio_level - self._lobe_levels[i]) * self._lobe_speeds[i]
        if self._state == BubbleState.RECORDING:
            self._color_t += (1.0 - self._color_t) * 0.04
        else:
            self._color_t += (0.0 - self._color_t) * 0.06
        ready_target = 1.0 if self._state == BubbleState.READY else 0.0
        self._ready_t += (ready_target - self._ready_t) * 0.08
        self.update()

    def _grad(self, cx: float, cy: float, radius: float) -> QRadialGradient:
        ready = self._ready_t
        base_center = _lerp(_B_CENTER, _G_CENTER, ready)
        base_mid = _lerp(_B_MID, _G_MID, ready)
        base_edge = _lerp(_B_EDGE, _G_EDGE, ready)
        active_center, active_mid, active_edge, _ = mode_palette(self._mode)
        center = _lerp(base_center, active_center, self._color_t)
        mid = _lerp(base_mid, active_mid, self._color_t)
        edge = _lerp(base_edge, active_edge, self._color_t)
        grad = QRadialGradient(cx, cy - 3, radius)
        grad.setColorAt(0, QColor(*center))
        grad.setColorAt(0.5, QColor(*mid))
        grad.setColorAt(1, QColor(*edge))
        return grad

    def _glow_color(self) -> QColor:
        base = _lerp(_B_GLOW, _G_GLOW, self._ready_t)
        return QColor(*_lerp(base, mode_palette(self._mode)[3], self._color_t))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() / 2, self.height() / 2

        if self._state == BubbleState.IDLE:
            self._paint_idle(p, cx, cy)
        elif self._state == BubbleState.RECORDING:
            self._paint_recording(p, cx, cy)
        elif self._state == BubbleState.PROCESSING:
            self._paint_processing(p, cx, cy)
        elif self._state == BubbleState.READY:
            self._paint_ready(p, cx, cy)

        p.end()

    def _paint_idle(self, p: QPainter, cx: float, cy: float) -> None:
        breath = 0.97 + 0.03 * math.sin(self._phase * 0.5)
        r = 18 * breath

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._glow_color())
        p.drawEllipse(QPointF(cx, cy), r + 3, r + 3)

        p.setBrush(self._grad(cx, cy, r * 1.3))
        p.drawEllipse(QPointF(cx, cy), r, r)

        p.setBrush(QColor(255, 255, 255, 18))
        p.drawEllipse(QPointF(cx, cy - 4), 9, 6)

    def _paint_recording(self, p: QPainter, cx: float, cy: float) -> None:
        glow = self._blob_path(cx, cy, 48, 21, 7)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._glow_color())
        p.drawPath(glow)

        blob = self._blob_path(cx, cy, 48, 18, 6)
        p.setBrush(self._grad(cx, cy, 24))
        p.drawPath(blob)

        p.setBrush(QColor(255, 255, 255, 20))
        p.drawEllipse(QPointF(cx, cy - 4), 9, 6)

    def _paint_processing(self, p: QPainter, cx: float, cy: float) -> None:
        pulse = 0.96 + 0.04 * math.sin(self._phase * 1.5)
        r = 18 * pulse

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._grad(cx, cy, r * 1.3))
        p.drawEllipse(QPointF(cx, cy), r, r)

        orbit_r = 13.0
        for i in range(3):
            angle = self._phase * 2.5 + i * (math.tau / 3)
            dot_r = 2.8 - i * 0.4
            dx = cx + orbit_r * math.cos(angle)
            dy = cy + orbit_r * math.sin(angle)
            p.setBrush(QColor(255, 255, 255, 220 - i * 50))
            p.drawEllipse(QPointF(dx, dy), dot_r, dot_r)

    def _paint_ready(self, p: QPainter, cx: float, cy: float) -> None:
        pulse = 0.98 + 0.02 * math.sin(self._phase * 1.2)
        r = 18 * pulse

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._glow_color())
        p.drawEllipse(QPointF(cx, cy), r + 3, r + 3)

        p.setBrush(self._grad(cx, cy, r * 1.3))
        p.drawEllipse(QPointF(cx, cy), r, r)

        pen = QPen(QColor(255, 255, 255, 240), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(int(cx - 8), int(cy - 6), 16, 16, 4, 4)
        p.drawRoundedRect(int(cx - 4), int(cy - 10), 8, 5, 2, 2)
        p.drawLine(QPointF(cx, cy - 2), QPointF(cx, cy + 3))
        p.drawLine(QPointF(cx - 3, cy), QPointF(cx, cy + 3))
        p.drawLine(QPointF(cx + 3, cy), QPointF(cx, cy + 3))
        p.drawLine(QPointF(cx - 4, cy + 6.5), QPointF(cx + 4, cy + 6.5))

    def _blob_path(self, cx: float, cy: float, n: int, base_r: float, max_disp: float) -> QPainterPath:
        nl = self._N_LOBES
        path = QPainterPath()
        for i in range(n):
            angle = (i / n) * math.tau
            lobe_pos = (i / n) * nl
            lo = int(lobe_pos) % nl
            hi = (lo + 1) % nl
            frac = lobe_pos - int(lobe_pos)
            level = self._lobe_levels[lo] * (1 - frac) + self._lobe_levels[hi] * frac

            wobble = (
                0.6 * math.sin(angle * 3 + self._phase * 1.4)
                + 0.4 * math.sin(angle * 5 - self._phase * 0.9)
            )
            drive = 0.15 + 0.85 * level
            r = base_r + wobble * max_disp * drive

            x = cx + r * math.cos(angle)
            y = cy + r * math.sin(angle)
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        path.closeSubpath()
        return path

    def showEvent(self, event) -> None:
        super().showEvent(event)
        try:
            hwnd = int(self.winId())
            g_wl_exstyle = -20
            ws_ex_noactivate = 0x08000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, g_wl_exstyle)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, g_wl_exstyle, style | ws_ex_noactivate
            )
        except Exception:
            pass

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.globalPosition().toPoint()
            self._drag_offset = self._drag_start - self.pos()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            self.moved.emit()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_start:
            delta = event.globalPosition().toPoint() - self._drag_start
            if abs(delta.x()) + abs(delta.y()) < 5:
                self.clicked.emit()
            self._drag_start = None
            self._drag_offset = None

    def contextMenuEvent(self, event) -> None:
        self.context_menu_requested.emit()
