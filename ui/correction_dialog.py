import difflib

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class CorrectionDialog(QWidget):
    """White speech-bubble popup for reviewing/correcting dictation output."""

    correction_accepted = pyqtSignal(str, str)  # original, corrected

    MIN_WIDTH = 60
    MAX_WIDTH = 420
    TAIL_H = 10
    RADIUS = 12
    PAD = 10

    def __init__(self, bubble: QWidget):
        super().__init__()
        self._bubble = bubble
        self._original_text = ""

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        mx = self.PAD
        layout = QVBoxLayout(self)
        layout.setContentsMargins(mx, 0, mx, self.TAIL_H)
        layout.setSpacing(2)

        self._text_edit = QTextEdit()
        self._text_edit.setFrameShape(QTextEdit.Shape.NoFrame)
        self._text_edit.document().setDocumentMargin(2)
        self._text_edit.setViewportMargins(0, 0, 0, 0)
        self._text_edit.setStyleSheet(
            "QTextEdit { background: transparent; color: rgba(30, 30, 35, 0.92); "
            "font-size: 13px; font-family: 'Segoe UI', sans-serif; "
            "selection-background-color: rgba(99, 102, 241, 0.25); "
            "padding: 0px; margin: 0px; }"
            "QScrollBar:vertical { background: transparent; width: 5px; margin: 0; }"
            "QScrollBar::handle:vertical { background: rgba(0,0,0,0.12); "
            "border-radius: 2px; min-height: 20px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
        )
        self._text_edit.setMinimumHeight(16)
        self._text_edit.setMaximumHeight(200)
        self._text_edit.document().contentsChanged.connect(self._fit_height)
        self._text_edit.document().contentsChanged.connect(self._toggle_accept_btn)
        layout.addWidget(self._text_edit)

        self._btn_container = QWidget()
        btn_row = QHBoxLayout(self._btn_container)
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.addStretch()
        self._accept_btn = QPushButton("Accept")
        self._accept_btn.setFixedWidth(68)
        self._accept_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._accept_btn.setStyleSheet(
            "QPushButton { background: #6366F1; color: white; border: none; "
            "border-radius: 6px; padding: 4px 10px; font-size: 12px; "
            "font-family: 'Segoe UI', sans-serif; font-weight: 600; }"
            "QPushButton:hover { background: #818CF8; }"
        )
        self._accept_btn.clicked.connect(self.accept_and_close)
        btn_row.addWidget(self._accept_btn)
        self._btn_container.hide()
        layout.addWidget(self._btn_container)

    # -- public API --

    def show_correction(self, text: str, uncertain_words: list[str]) -> None:
        self._original_text = text
        self._scale_width(text)
        self._text_edit.setPlainText(text)
        self._highlight_uncertain(uncertain_words)
        self._btn_container.hide()
        self._fit_height()
        self._position_above_bubble()
        self.show()
        self.raise_()

    def reposition(self) -> None:
        """Re-anchor above the bubble (call when bubble moves)."""
        if self.isVisible():
            self._position_above_bubble()

    def accept_and_close(self) -> None:
        corrected = self._text_edit.toPlainText()
        self.hide()
        if corrected != self._original_text:
            self.correction_accepted.emit(self._original_text, corrected)

    # -- internals --

    def _highlight_uncertain(self, words: list[str]) -> None:
        if not words:
            return
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(251, 191, 36, 90))
        text_lower = self._text_edit.toPlainText().lower()
        cursor = self._text_edit.textCursor()
        for word in words:
            start = 0
            wl = word.lower()
            while True:
                idx = text_lower.find(wl, start)
                if idx == -1:
                    break
                cursor.setPosition(idx)
                cursor.setPosition(idx + len(word), QTextCursor.MoveMode.KeepAnchor)
                cursor.mergeCharFormat(fmt)
                start = idx + len(word)

    def _scale_width(self, text: str) -> None:
        fm = self._text_edit.fontMetrics()
        text_w = fm.horizontalAdvance(text)
        margin = 2 * (self.PAD + 2) + 10  # layout margins + small buffer
        w = max(self.MIN_WIDTH, min(self.MAX_WIDTH, text_w + margin))
        self.setFixedWidth(w)

    def _toggle_accept_btn(self) -> None:
        changed = self._text_edit.toPlainText() != self._original_text
        self._btn_container.setVisible(changed)

    def _fit_height(self) -> None:
        # Force correct text width so line wrapping / doc height is accurate
        avail_w = self.width() - 2 * self.PAD
        self._text_edit.document().setTextWidth(max(40, avail_w))
        doc_h = self._text_edit.document().size().height()
        text_h = max(16, min(200, int(doc_h) + 4))
        self._text_edit.setFixedHeight(text_h)
        # Manually compute total height — don't trust adjustSize with QTextEdit
        btn_h = (self._btn_container.sizeHint().height() + 2) if self._btn_container.isVisible() else 0
        self.setFixedHeight(text_h + btn_h + self.TAIL_H)

    def _position_above_bubble(self) -> None:
        bg = self._bubble.geometry()
        w = self.width()
        x = bg.center().x() - w // 2
        y = bg.top() - self.height() - 4
        screen = QApplication.primaryScreen().availableGeometry()
        x = max(screen.left(), min(x, screen.right() - w))
        y = max(screen.top(), y)
        self.move(x, y)

    # -- painting --

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Shadow
        shadow = self._bubble_path(offset_y=2)
        p.fillPath(shadow, QColor(0, 0, 0, 30))

        # White body
        path = self._bubble_path()
        p.fillPath(path, QColor(255, 255, 255, 250))

        # Subtle border
        p.setPen(QPen(QColor(0, 0, 0, 20), 1.0))
        p.drawPath(path)
        p.end()

    def _bubble_path(self, offset_y: float = 0) -> QPainterPath:
        r = float(self.RADIUS)
        w = float(self.width())
        body_h = float(self.height() - self.TAIL_H)
        tail_w = 8.0
        cx = w / 2
        y0 = offset_y

        path = QPainterPath()
        path.moveTo(r, y0)
        path.lineTo(w - r, y0)
        path.arcTo(w - 2 * r, y0, 2 * r, 2 * r, 90, -90)
        path.lineTo(w, body_h - r + y0)
        path.arcTo(w - 2 * r, body_h - 2 * r + y0, 2 * r, 2 * r, 0, -90)
        path.lineTo(cx + tail_w, body_h + y0)
        path.lineTo(cx, body_h + self.TAIL_H + y0)
        path.lineTo(cx - tail_w, body_h + y0)
        path.lineTo(r, body_h + y0)
        path.arcTo(0, body_h - 2 * r + y0, 2 * r, 2 * r, 270, -90)
        path.lineTo(0, r + y0)
        path.arcTo(0, y0, 2 * r, 2 * r, 180, -90)
        path.closeSubpath()
        return path

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.accept_and_close()
        else:
            super().keyPressEvent(event)

    @staticmethod
    def extract_corrections(original: str, corrected: str) -> dict[str, str]:
        """Diff original vs corrected text, return {wrong: right} pairs."""
        orig = original.lower().split()
        corr_words = corrected.split()
        corr_lower = [w.lower() for w in corr_words]

        result: dict[str, str] = {}
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, orig, corr_lower
        ).get_opcodes():
            if op == "replace":
                key = " ".join(orig[i1:i2])
                val = " ".join(corr_words[j1:j2])
                result[key] = val
        return result
