import re

from PyQt6.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QPainter,
    QPainterPath,
    QPen,
    QTextCharFormat,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class CorrectionPanel(QWidget):
    """Integrated correction panel anchored above the bubble."""

    correction_accepted = pyqtSignal(str, str)  # original, corrected
    confirmation_accepted = pyqtSignal()
    dismissed = pyqtSignal()
    text_changed = pyqtSignal(str)

    MIN_WIDTH = 200
    MAX_WIDTH = 420
    TAIL_H = 10
    RADIUS = 12
    PAD = 10

    def __init__(self, bubble: QWidget):
        super().__init__()
        self._bubble = bubble
        self._original_text = ""
        self._fade_anim: QPropertyAnimation | None = None
        self._vocabulary_manager = None
        self._corrections_visible = False
        self._mode = "edit"
        self._suppress_text_signal = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        mx = self.PAD
        layout = QVBoxLayout(self)
        layout.setContentsMargins(mx, mx, mx, self.TAIL_H + 4)
        layout.setSpacing(4)

        self._note_label = QLabel()
        self._note_label.setWordWrap(True)
        self._note_label.setStyleSheet(
            "QLabel { color: rgba(30,30,35,0.62); font-size: 11px; "
            "font-family: 'Segoe UI', sans-serif; }"
        )
        self._note_label.hide()
        layout.addWidget(self._note_label)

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
        self._text_edit.document().contentsChanged.connect(self._toggle_buttons)
        self._text_edit.document().contentsChanged.connect(self._emit_text_changed)
        layout.addWidget(self._text_edit)

        self._btn_container = QWidget()
        btn_row = QHBoxLayout(self._btn_container)
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)

        _btn_small = (
            "QPushButton { background: rgba(0,0,0,0.06); color: rgba(30,30,35,0.6); "
            "border: none; border-radius: 6px; padding: 4px 10px; font-size: 13px; "
            "font-family: 'Segoe UI', sans-serif; }"
            "QPushButton:hover { background: rgba(0,0,0,0.10); }"
        )
        _btn_accent = (
            "QPushButton { background: #6366F1; color: white; border: none; "
            "border-radius: 6px; padding: 4px 10px; font-size: 13px; "
            "font-family: 'Segoe UI', sans-serif; font-weight: 600; }"
            "QPushButton:hover { background: #818CF8; }"
        )

        self._dots_btn = QPushButton("...")
        self._dots_btn.setFixedSize(36, 26)
        self._dots_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dots_btn.setStyleSheet(_btn_small)
        self._dots_btn.setToolTip("Show/hide corrections")
        self._dots_btn.clicked.connect(self._toggle_corrections_list)
        btn_row.addWidget(self._dots_btn)

        btn_row.addStretch()

        self._accept_btn = QPushButton("OK")
        self._accept_btn.setFixedHeight(26)
        self._accept_btn.setMinimumWidth(36)
        self._accept_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._accept_btn.setStyleSheet(_btn_accent)
        self._accept_btn.setToolTip("Accept (Ctrl+Enter)")
        self._accept_btn.clicked.connect(self.accept_and_close)

        self._dismiss_btn = QPushButton("X")
        self._dismiss_btn.setFixedSize(32, 26)
        self._dismiss_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dismiss_btn.setStyleSheet(_btn_small)
        self._dismiss_btn.setToolTip("Dismiss (Escape)")
        self._dismiss_btn.clicked.connect(self._dismiss)

        btn_row.addWidget(self._accept_btn)
        btn_row.addWidget(self._dismiss_btn)
        layout.addWidget(self._btn_container)

        self._corrections_container = QWidget()
        corr_layout = QVBoxLayout(self._corrections_container)
        corr_layout.setContentsMargins(0, 4, 0, 0)
        corr_layout.setSpacing(2)

        corr_header = QHBoxLayout()
        lbl = QLabel("Learned corrections")
        lbl.setStyleSheet(
            "QLabel { color: rgba(30,30,35,0.5); font-size: 11px; "
            "font-family: 'Segoe UI', sans-serif; font-weight: 600; }"
        )
        corr_header.addWidget(lbl)
        corr_header.addStretch()
        corr_layout.addLayout(corr_header)

        self._corrections_list = QListWidget()
        self._corrections_list.setMaximumHeight(150)
        self._corrections_list.setStyleSheet(
            "QListWidget { background: rgba(0,0,0,0.03); border: none; "
            "border-radius: 6px; font-size: 12px; font-family: 'Segoe UI', sans-serif; "
            "color: rgba(30,30,35,0.8); padding: 2px; }"
            "QListWidget::item { padding: 3px 6px; border-radius: 3px; }"
            "QListWidget::item:selected { background: rgba(99,102,241,0.12); }"
        )
        self._corrections_list.itemDoubleClicked.connect(self._on_correction_double_click)
        corr_layout.addWidget(self._corrections_list)

        self._corrections_container.hide()
        layout.addWidget(self._corrections_container)

    @property
    def mode(self) -> str:
        return self._mode

    def set_vocabulary_manager(self, vm) -> None:
        self._vocabulary_manager = vm

    def show_correction(self, text: str, uncertain_words: list[str], note: str = "") -> None:
        self._mode = "edit"
        self._original_text = text
        self._suppress_text_signal = True
        self._scale_width(text)
        self._set_note(note)
        self._text_edit.setReadOnly(False)
        self._text_edit.setPlainText(text)
        self._highlight_uncertain(uncertain_words)
        self._corrections_visible = False
        self._corrections_container.hide()
        self._apply_mode_chrome()
        self._suppress_text_signal = False
        self._toggle_buttons()
        self._fit_height()
        self._position_above_bubble()
        self._animate_in()

    def show_context_confirmation(self, text: str, note: str) -> None:
        self._mode = "confirm"
        self._original_text = text
        self._suppress_text_signal = True
        self._scale_width(text)
        self._set_note(note)
        self._text_edit.setReadOnly(True)
        self._text_edit.setPlainText(text)
        self._corrections_visible = False
        self._corrections_container.hide()
        self._apply_mode_chrome()
        self._suppress_text_signal = False
        self._toggle_buttons()
        self._fit_height()
        self._position_above_bubble()
        self._animate_in()

    def reposition(self) -> None:
        if self.isVisible():
            self._position_above_bubble()

    def accept_and_close(self) -> None:
        if self._mode == "confirm":
            self.hide()
            self.confirmation_accepted.emit()
            return

        corrected = self._text_edit.toPlainText()
        self.hide()
        if corrected != self._original_text:
            self.correction_accepted.emit(self._original_text, corrected)

    def _dismiss(self) -> None:
        self.hide()
        self.dismissed.emit()

    def _animate_in(self) -> None:
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity")
        self._fade_anim.setDuration(180)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_anim.start()

    def _highlight_uncertain(self, words: list[str]) -> None:
        if not words:
            return
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(251, 191, 36, 90))
        text = self._text_edit.toPlainText()
        cursor = self._text_edit.textCursor()
        for word in words:
            w = word.strip()
            if len(w) < 3:
                continue
            pattern = re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE)
            for match in pattern.finditer(text):
                cursor.setPosition(match.start())
                cursor.setPosition(match.end(), QTextCursor.MoveMode.KeepAnchor)
                cursor.mergeCharFormat(fmt)

    def _set_note(self, note: str) -> None:
        note = note.strip()
        self._note_label.setVisible(bool(note))
        self._note_label.setText(note)

    def _scale_width(self, text: str) -> None:
        fm = self._text_edit.fontMetrics()
        text_w = fm.horizontalAdvance(text[:400])
        margin = 2 * (self.PAD + 2) + 10
        w = max(self.MIN_WIDTH, min(self.MAX_WIDTH, text_w + margin))
        self.setFixedWidth(w)

    def _apply_mode_chrome(self) -> None:
        is_confirm = self._mode == "confirm"
        self._dots_btn.setVisible(not is_confirm)
        self._dismiss_btn.setVisible(True)
        self._accept_btn.setText("Use" if is_confirm else "OK")
        self._accept_btn.setMinimumWidth(52 if is_confirm else 36)

    def _emit_text_changed(self) -> None:
        if self._suppress_text_signal or self._mode != "edit":
            return
        self.text_changed.emit(self._text_edit.toPlainText())

    def _toggle_buttons(self) -> None:
        if self._mode == "confirm":
            self._accept_btn.setVisible(True)
            return
        changed = self._text_edit.toPlainText() != self._original_text
        self._accept_btn.setVisible(changed)

    def _toggle_corrections_list(self) -> None:
        if self._mode != "edit":
            return
        self._corrections_visible = not self._corrections_visible
        if self._corrections_visible:
            self._populate_corrections_list()
            self._corrections_container.show()
            self.setFixedWidth(max(self.width(), 320))
        else:
            self._corrections_container.hide()
        self._fit_height()
        self._position_above_bubble()

    def _populate_corrections_list(self) -> None:
        self._corrections_list.clear()
        if not self._vocabulary_manager:
            item = QListWidgetItem("No vocabulary manager connected")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self._corrections_list.addItem(item)
            return

        corrections = self._vocabulary_manager.get_corrections()
        if not corrections:
            item = QListWidgetItem("No corrections learned yet")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self._corrections_list.addItem(item)
            return

        for wrong, entry in sorted(corrections.items()):
            correct = entry.get("correct", "?")
            count = entry.get("count", 0)
            text = f'"{wrong}" -> "{correct}"  ({count}x)'
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, wrong)
            self._corrections_list.addItem(item)

    def _on_correction_double_click(self, item: QListWidgetItem) -> None:
        wrong = item.data(Qt.ItemDataRole.UserRole)
        if wrong and self._vocabulary_manager:
            self._vocabulary_manager.remove_correction(wrong)
            self._vocabulary_manager.save()
            self._populate_corrections_list()

    def _fit_height(self) -> None:
        avail_w = self.width() - 2 * self.PAD
        self._text_edit.document().setTextWidth(max(40, avail_w))
        doc_h = self._text_edit.document().size().height()
        text_h = max(16, min(200, int(doc_h) + 4))
        self._text_edit.setFixedHeight(text_h)
        note_h = self._note_label.sizeHint().height() + 4 if self._note_label.isVisible() else 0
        btn_h = self._btn_container.sizeHint().height() + 4
        corr_h = self._corrections_container.sizeHint().height() + 4 if self._corrections_visible else 0
        total_pad = self.PAD + self.TAIL_H + 4 + 4
        self.setFixedHeight(note_h + text_h + btn_h + corr_h + total_pad)

    def _position_above_bubble(self) -> None:
        bg = self._bubble.geometry()
        w = self.width()
        x = bg.center().x() - w // 2
        y = bg.top() - self.height() - 4
        screen = QApplication.primaryScreen().availableGeometry()
        x = max(screen.left(), min(x, screen.right() - w))
        y = max(screen.top(), y)
        self.move(x, y)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        shadow = self._bubble_path(offset_y=2)
        p.fillPath(shadow, QColor(0, 0, 0, 30))

        path = self._bubble_path()
        p.fillPath(path, QColor(255, 255, 255, 250))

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
            self._dismiss()
        elif (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            and self._mode == "edit"
        ):
            self.accept_and_close()
        else:
            super().keyPressEvent(event)


CorrectionDialog = CorrectionPanel

from core.vocabulary_manager import extract_corrections as _extract_corrections

CorrectionPanel.extract_corrections = staticmethod(_extract_corrections)
