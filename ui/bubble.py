import ctypes
import math
from enum import Enum

from PyQt6.QtCore import Qt, QPointF, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QPainter, QPainterPath, QRadialGradient
from PyQt6.QtWidgets import QApplication, QMenu, QWidget


class BubbleState(Enum):
    IDLE = 0
    RECORDING = 1
    PROCESSING = 2


# Blue palette (idle / start)
_B_CENTER = (129, 140, 248)
_B_MID = (99, 102, 241)
_B_EDGE = (100, 80, 220)
_B_GLOW = (99, 102, 241, 25)

# Dark red-purple palette (recording heat)
_R_CENTER = (225, 75, 120)
_R_MID = (185, 40, 85)
_R_EDGE = (145, 30, 100)
_R_GLOW = (185, 40, 85, 25)


def _lerp(a, b, t):
    """Interpolate between two RGB/RGBA tuples."""
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


class Bubble(QWidget):
    """Floating overlay: round blue blob (idle), morphing color-shifting blob
    (recording), orbiting dots (processing)."""

    clicked = pyqtSignal()
    moved = pyqtSignal()
    menu_edit_vocabulary = pyqtSignal()

    SIZE = 56
    _N_LOBES = 8

    def __init__(self):
        super().__init__()
        self._state = BubbleState.IDLE
        self._audio_level = 0.0
        self._phase = 0.0
        self._color_t = 0.0  # 0 = blue, 1 = red — smooth transition
        self._lobe_levels = [0.0] * self._N_LOBES
        self._lobe_speeds = [0.12 + 0.06 * i for i in range(self._N_LOBES)]
        self._drag_start = None
        self._drag_offset = None
        self._hovered = False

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
        self._timer.start(33)  # ~30 fps

    # -- public API --

    def set_state(self, state: BubbleState) -> None:
        if self._state == state:
            return
        self._state = state
        if state == BubbleState.IDLE:
            self._audio_level = 0.0
            self._lobe_levels = [0.0] * self._N_LOBES

    def set_audio_level(self, level: float) -> None:
        self._audio_level = min(1.0, level * 12)

    # -- internals --

    def _position_default(self) -> None:
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.center().x() - self.width() // 2,
                  screen.bottom() - self.height() - 12)

    def _tick(self) -> None:
        self._phase += 0.08
        # Per-lobe smoothing
        for i in range(self._N_LOBES):
            self._lobe_levels[i] += (self._audio_level - self._lobe_levels[i]) * self._lobe_speeds[i]
        # Color transition: warm up while recording, cool down otherwise
        if self._state == BubbleState.RECORDING:
            self._color_t += (1.0 - self._color_t) * 0.04
        else:
            self._color_t += (0.0 - self._color_t) * 0.06
        self.update()

    # -- colors at current blend --

    def _grad(self, cx: float, cy: float, radius: float) -> QRadialGradient:
        t = self._color_t
        grad = QRadialGradient(cx, cy - 3, radius)
        grad.setColorAt(0, QColor(*_lerp(_B_CENTER, _R_CENTER, t)))
        grad.setColorAt(0.5, QColor(*_lerp(_B_MID, _R_MID, t)))
        grad.setColorAt(1, QColor(*_lerp(_B_EDGE, _R_EDGE, t)))
        return grad

    def _glow_color(self) -> QColor:
        return QColor(*_lerp(_B_GLOW, _R_GLOW, self._color_t))

    # -- painting --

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

        # Three-dots overlay when hovering in IDLE state
        if self._hovered and self._state == BubbleState.IDLE:
            self._paint_dots(p)

        p.end()

    def _paint_idle(self, p: QPainter, cx: float, cy: float) -> None:
        breath = 0.97 + 0.03 * math.sin(self._phase * 0.5)
        r = 18 * breath

        # Glow
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._glow_color())
        p.drawEllipse(QPointF(cx, cy), r + 3, r + 3)

        # Round blob body — same gradient as recording but perfectly round
        p.setBrush(self._grad(cx, cy, r * 1.3))
        p.drawEllipse(QPointF(cx, cy), r, r)

        # Specular highlight
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawEllipse(QPointF(cx, cy - 4), 9, 6)

    def _paint_dots(self, p: QPainter) -> None:
        """Paint three vertical dots (ellipsis menu indicator) in top-right."""
        dot_r = 1.8
        dx = self.width() - 10
        dy_start = 12
        spacing = 5.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 180))
        for i in range(3):
            p.drawEllipse(QPointF(dx, dy_start + i * spacing), dot_r, dot_r)

    def _paint_recording(self, p: QPainter, cx: float, cy: float) -> None:
        # Outer glow
        glow = self._blob_path(cx, cy, 48, 21, 7)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._glow_color())
        p.drawPath(glow)

        # Main blob
        blob = self._blob_path(cx, cy, 48, 18, 6)
        p.setBrush(self._grad(cx, cy, 24))
        p.drawPath(blob)

        # Specular highlight
        p.setBrush(QColor(255, 255, 255, 20))
        p.drawEllipse(QPointF(cx, cy - 4), 9, 6)

    def _blob_path(self, cx: float, cy: float, n: int,
                   base_r: float, max_disp: float) -> QPainterPath:
        """Build organic blob. Each of 8 lobes has its own energy level."""
        nl = self._N_LOBES
        path = QPainterPath()
        for i in range(n):
            angle = (i / n) * math.tau

            # Interpolate between the two nearest lobe levels
            lobe_pos = (i / n) * nl
            lo = int(lobe_pos) % nl
            hi = (lo + 1) % nl
            frac = lobe_pos - int(lobe_pos)
            level = self._lobe_levels[lo] * (1 - frac) + self._lobe_levels[hi] * frac

            # Two wobble frequencies — asymmetric, organic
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

    def _paint_processing(self, p: QPainter, cx: float, cy: float) -> None:
        pulse = 0.96 + 0.04 * math.sin(self._phase * 1.5)
        r = 18 * pulse

        # Base circle with blended color
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._grad(cx, cy, r * 1.3))
        p.drawEllipse(QPointF(cx, cy), r, r)

        # 3 orbiting dots
        orbit_r = 13.0
        for i in range(3):
            angle = self._phase * 2.5 + i * (math.tau / 3)
            dot_r = 2.8 - i * 0.4
            dx = cx + orbit_r * math.cos(angle)
            dy = cy + orbit_r * math.sin(angle)
            p.setBrush(QColor(255, 255, 255, 220 - i * 50))
            p.drawEllipse(QPointF(dx, dy), dot_r, dot_r)

    # -- focus prevention (Windows) --

    def showEvent(self, event) -> None:
        super().showEvent(event)
        try:
            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE
            )
        except Exception:
            pass

    # -- drag / click --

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
                # Check if click was on the three-dots area
                if self._hovered and self._state == BubbleState.IDLE and self._hit_dots(event.position()):
                    self._show_menu()
                else:
                    self.clicked.emit()
            self._drag_start = None
            self._drag_offset = None

    # -- hover / three-dots menu --

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()

    def _hit_dots(self, pos) -> bool:
        """Return True if pos is within the three-dots click area."""
        # Dots are drawn in the top-right quadrant
        return pos.x() > self.width() * 0.6 and pos.y() < self.height() * 0.5

    def _show_menu(self) -> None:
        menu = QMenu()
        menu.addAction("Show correction", self.clicked.emit)
        menu.addAction("Edit vocabulary\u2026", self.menu_edit_vocabulary.emit)
        menu.exec(self.mapToGlobal(self.rect().topRight()))
