"""Whisper Dictation - local speech-to-text for Windows."""

import os
import re
import sys
import time
from dataclasses import dataclass

# Ensure working directory is script dir (needed for autostart from registry)
os.chdir(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class SessionSnapshot:
    requested_mode: str = "normal"
    active_mode: str = "normal"
    selection_text: str = ""
    selection_present: bool = False
    selection_captured_at: float = 0.0
    selection_capture_stage: str = "none"
    late_capture_pending: bool = False
    trigger_monotonic: float = 0.0


@dataclass
class PendingResult:
    text: str
    updated_at: float
    clipboard_text: str = ""

    def __post_init__(self) -> None:
        if not self.clipboard_text:
            self.clipboard_text = self.text


@dataclass
class PendingProcessing:
    session: SessionSnapshot
    raw_text: str
    confidence_data: list[dict]


def prepare_session_snapshot(
    mode: str,
    trigger_monotonic: float,
    selection_text: str = "",
    *,
    selection_present: bool = False,
    captured_at: float = 0.0,
    capture_stage: str = "none",
) -> SessionSnapshot:
    immediate_selection = bool(selection_text.strip()) and capture_stage == "immediate"
    return SessionSnapshot(
        requested_mode=mode,
        active_mode=mode,
        selection_text=selection_text,
        selection_present=selection_present or bool(selection_text.strip()),
        selection_captured_at=captured_at,
        selection_capture_stage=capture_stage if immediate_selection else "none",
        late_capture_pending=not immediate_selection,
        trigger_monotonic=trigger_monotonic,
    )


def complete_late_selection_capture(
    session: SessionSnapshot,
    selection_text: str = "",
    *,
    selection_present: bool = False,
    captured_at: float = 0.0,
) -> SessionSnapshot:
    session.selection_text = selection_text
    session.selection_present = selection_present or bool(selection_text.strip())
    session.selection_captured_at = captured_at if selection_text else 0.0
    session.selection_capture_stage = "late" if selection_text else "none"
    session.late_capture_pending = False
    return session


def clone_session(session: SessionSnapshot) -> SessionSnapshot:
    return SessionSnapshot(
        requested_mode=session.requested_mode,
        active_mode=session.active_mode,
        selection_text=session.selection_text,
        selection_present=session.selection_present,
        selection_captured_at=session.selection_captured_at,
        selection_capture_stage=session.selection_capture_stage,
        late_capture_pending=session.late_capture_pending,
        trigger_monotonic=session.trigger_monotonic,
    )


def transcription_prompt_for_session(session: SessionSnapshot) -> str:
    if (
        session.active_mode == "normal"
        and session.selection_capture_stage == "immediate"
        and session.selection_text
    ):
        return session.selection_text
    return ""


def resolve_edit_target(
    session: SessionSnapshot,
    pending_result: PendingResult | None,
    last_text: str,
    *,
    prefer_selection: bool = False,
) -> tuple[str, str]:
    selection = session.selection_text.strip()
    if (session.active_mode == "correction" or prefer_selection) and selection:
        return selection, "selection"
    if selection and (
        pending_result is None or session.selection_captured_at > pending_result.updated_at
    ):
        return selection, "selection"
    if pending_result and pending_result.text:
        return pending_result.text, "pending"
    if last_text:
        return last_text, "last"
    if selection:
        return selection, "selection"
    return "", ""


def should_replace_previous_output(
    session: SessionSnapshot,
    pending_result: PendingResult | None,
    last_text: str,
) -> bool:
    if session.active_mode != "redictate":
        return False
    if session.selection_present or session.selection_text.strip():
        return False
    if pending_result and pending_result.text:
        return True
    return bool(last_text)


def retry_selection_capture_for_editing(
    session: SessionSnapshot,
    injector,
) -> SessionSnapshot:
    if session.active_mode not in ("correction", "redictate"):
        return session
    if session.selection_text.strip():
        session.selection_present = True
        return session

    retry_text = injector.retry_capture_selection() or ""
    if retry_text:
        session.selection_text = retry_text
        session.selection_present = True
        session.selection_captured_at = time.time()
        session.selection_capture_stage = "retry"
    elif not session.selection_present and injector.retry_has_selection():
        session.selection_present = True
    return session


def take_live_selection_for_correction(
    session: SessionSnapshot,
    injector,
) -> tuple[str | None, bool]:
    if session.active_mode != "correction" or session.selection_text.strip():
        return None, False

    live_text = injector.cut_selection_if_present()
    if live_text is None:
        return None, False

    stripped = live_text.strip()
    if stripped:
        session.selection_text = stripped
        session.selection_present = True
        session.selection_captured_at = time.time()
        session.selection_capture_stage = "live"
    return live_text, True


def apply_injected_text(
    injector,
    text: str,
    *,
    replace_previous: bool = False,
    allow_selection_fallback: bool = False,
) -> str:
    if replace_previous and allow_selection_fallback:
        if injector.replace_selection_if_present(text, keep_on_clipboard=True):
            return "selection"
    if replace_previous:
        injector.undo_and_replace(text, keep_on_clipboard=True)
        return "previous"
    injector.inject(text, keep_on_clipboard=True)
    return "inject"


_SENTENCE_END_RE = re.compile(r"[.!?](?:[\"')\]]+)?$")


def format_text_for_injection(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized or normalized.endswith((" ", "\t", "\n")):
        return normalized
    if _SENTENCE_END_RE.search(normalized):
        return normalized + " "
    return normalized


def load_whisper_model():
    from faster_whisper import WhisperModel

    attempts = [
        ("cuda", "int8"),
        ("cpu", "int8"),
        ("cpu", "float32"),
    ]
    errors: list[str] = []

    for device, compute_type in attempts:
        try:
            print(
                f"Loading Whisper model (large-v2 {compute_type}, {device})...",
                flush=True,
            )
            model = WhisperModel("large-v2", device=device, compute_type=compute_type)
            print(
                f"Model loaded on {device} with compute type {compute_type}.",
                flush=True,
            )
            return model
        except Exception as exc:
            errors.append(f"{device}/{compute_type}: {exc}")
            print(
                f"Whisper load failed on {device} ({compute_type}): {exc}",
                flush=True,
            )

    raise RuntimeError("Unable to load Whisper model: " + " | ".join(errors))


def main():
    model = load_whisper_model()

    import threading

    from PyQt6.QtCore import QObject, Qt, pyqtSignal
    from PyQt6.QtWidgets import QApplication, QMenu

    from core.audio_pipeline import AudioPipeline
    from core.hotkey_manager import HotkeyManager
    from core.text_injector import TextInjector
    from core.text_processor import TextProcessor, detect_edit_command
    from core.transcriber import Transcriber
    from core.vocabulary_manager import VocabularyManager, extract_corrections
    from ui.bubble import Bubble, BubbleState
    from ui.correction_dialog import CorrectionPanel
    from ui.tray import TrayIcon
    from utils.config import get_vocabulary_path, load_config, save_config

    class WhisperApp(QObject):
        """Orchestrates all components."""

        _set_state = pyqtSignal(object)
        _show_correction = pyqtSignal(str, object, str)
        _show_context_confirmation = pyqtSignal(str, str)

        LARGE_SELECTION_CONFIRM = 1000

        def __init__(self, transcriber: Transcriber):
            super().__init__()
            self._config = load_config()
            self._vocabulary = VocabularyManager(get_vocabulary_path())
            self._last_text = ""
            self._last_confidence: list[dict] = []
            self._session = SessionSnapshot()
            self._pending_result: PendingResult | None = None
            self._pending_processing: PendingProcessing | None = None

            self._audio = AudioPipeline(device=self._config.get("microphone"))
            self._audio.prime()
            self._transcriber = transcriber
            self._transcriber.set_vocabulary_prompt(self._vocabulary.get_whisper_prompt())
            self._processor = TextProcessor(
                api_key=self._config.get("gemini_api_key", ""),
            )
            self._processor.set_vocabulary_manager(self._vocabulary)
            self._injector = TextInjector()
            self._hotkey = HotkeyManager()

            self._bubble = Bubble()
            self._tray = TrayIcon(self._config)
            self._correction = CorrectionPanel(self._bubble)
            self._correction.set_vocabulary_manager(self._vocabulary)

            self._set_state.connect(self._bubble.set_state)
            self._show_correction.connect(self._show_correction_panel)
            self._show_context_confirmation.connect(
                self._correction.show_context_confirmation
            )

            self._hotkey.recording_preparing.connect(self._on_prepare)
            self._hotkey.recording_cancelled.connect(self._on_prepare_cancel)
            self._hotkey.recording_started.connect(self._on_start)
            self._hotkey.recording_stopped.connect(self._on_stop)

            self._audio.segment_ready.connect(
                self._transcriber.add_segment, Qt.ConnectionType.DirectConnection
            )
            self._audio.audio_level.connect(
                self._bubble.set_audio_level, Qt.ConnectionType.DirectConnection
            )

            self._bubble.clicked.connect(self._on_panel_request)
            self._bubble.moved.connect(self._correction.reposition)
            self._bubble.context_menu_requested.connect(self._show_bubble_menu)

            self._correction.correction_accepted.connect(self._on_correction)
            self._correction.confirmation_accepted.connect(
                self._on_context_confirmation_accepted
            )
            self._correction.dismissed.connect(self._on_panel_dismissed)
            self._correction.text_changed.connect(self._on_panel_text_changed)

            self._tray.mic_changed.connect(self._on_mic_changed)
            self._tray.quit_requested.connect(QApplication.quit)

            self._bubble.show()
            self._tray.show()
            self._hotkey.start()
            print(
                "Ready! Hold Ctrl+Shift to dictate. Hold Ctrl+Shift+1 to correct. Hold Ctrl+Shift+2 to re-dictate. Double-tap any combo to latch it.",
                flush=True,
            )

        def _base_state(self) -> BubbleState:
            return BubbleState.READY if self._pending_result else BubbleState.IDLE

        def _remember_pending_result(
            self, text: str, clipboard_text: str | None = None
        ) -> None:
            ready_text = clipboard_text if clipboard_text is not None else text
            self._pending_result = PendingResult(
                text=text,
                updated_at=time.time(),
                clipboard_text=ready_text,
            )
            self._injector.set_ready_text(ready_text)
            self._set_state.emit(BubbleState.READY)

        def _show_correction_panel(
            self, text: str, uncertain_words: list[str], note: str
        ) -> None:
            self._correction.show_correction(text, uncertain_words, note=note)

        def _on_prepare(self, mode: str) -> None:
            trigger_monotonic = time.monotonic()
            captured_at = time.time()
            selection_text = self._injector.try_capture_selection_immediate() or ""
            selection_present = bool(selection_text.strip()) or self._injector.has_selection()
            self._bubble.set_mode(mode)
            self._session = prepare_session_snapshot(
                mode,
                trigger_monotonic,
                selection_text,
                selection_present=selection_present,
                captured_at=captured_at,
                capture_stage="immediate",
            )
            self._transcriber.clear_queue()
            self._audio.start(trigger_time=self._session.trigger_monotonic)

        def _on_prepare_cancel(self, mode: str) -> None:
            self._audio.stop(flush=False)
            self._session = SessionSnapshot()
            self._bubble.set_mode("normal")
            self._set_state.emit(self._base_state())

        def _on_start(self, mode: str) -> None:
            self._session.active_mode = mode

            if self._correction.isVisible():
                if self._correction.mode == "confirm":
                    self._pending_processing = None
                    self._correction.hide()
                else:
                    self._correction.accept_and_close()

            self._bubble.set_mode(mode)
            self._bubble.set_state(BubbleState.RECORDING)

            self._transcriber.start_session(
                session_prompt=transcription_prompt_for_session(self._session)
            )

            self._audio.start()

        def _on_stop(self, mode: str) -> None:
            self._session.active_mode = mode
            self._bubble.set_state(BubbleState.PROCESSING)
            self._audio.stop()
            if self._session.late_capture_pending:
                late_selection = self._injector.capture_selection_after_release() or ""
                selection_present = bool(late_selection.strip()) or self._session.selection_present
                if not selection_present:
                    selection_present = self._injector.has_selection_after_release()
                complete_late_selection_capture(
                    self._session,
                    late_selection,
                    selection_present=selection_present,
                    captured_at=time.time(),
                )
            session = clone_session(self._session)
            threading.Thread(
                target=self._finalize_session,
                args=(session, None, None, False),
                daemon=True,
            ).start()

        def _queue_context_confirmation(
            self,
            session: SessionSnapshot,
            raw_text: str,
            confidence_data: list[dict],
        ) -> None:
            self._pending_processing = PendingProcessing(
                session=session,
                raw_text=raw_text,
                confidence_data=confidence_data,
            )
            note = (
                f"Selected text is {len(session.selection_text)} characters. "
                "Confirm to use all of it as context."
            )
            self._set_state.emit(self._base_state())
            self._show_context_confirmation.emit(session.selection_text, note)

        def _resolve_edit_target(
            self, session: SessionSnapshot, *, prefer_selection: bool = False
        ) -> tuple[str, str]:
            return resolve_edit_target(
                session,
                self._pending_result,
                self._last_text,
                prefer_selection=prefer_selection,
            )

        def _should_replace_previous_output(self, session: SessionSnapshot) -> bool:
            return should_replace_previous_output(
                session, self._pending_result, self._last_text
            )

        def _apply_output(
            self,
            text: str,
            confidence_data: list[dict],
            *,
            replace_previous: bool = False,
            allow_selection_fallback: bool = False,
        ) -> None:
            injected_text = format_text_for_injection(text)
            apply_injected_text(
                self._injector,
                injected_text,
                replace_previous=replace_previous,
                allow_selection_fallback=allow_selection_fallback,
            )
            self._last_text = text
            self._last_confidence = confidence_data
            self._remember_pending_result(text, clipboard_text=injected_text)

        def _finalize_session(
            self,
            session: SessionSnapshot,
            raw_text: str | None = None,
            confidence_data: list[dict] | None = None,
            selection_confirmed: bool = False,
        ) -> None:
            if raw_text is None or confidence_data is None:
                raw_text, confidence_data = self._transcriber.finalize()

            if not raw_text.strip():
                self._set_state.emit(self._base_state())
                return

            retry_selection_capture_for_editing(session, self._injector)

            effective_mode = session.active_mode
            edit_command = None
            if effective_mode != "redictate":
                edit_command = detect_edit_command(raw_text)
                if edit_command:
                    effective_mode = "correction"

            if effective_mode == "correction":
                command = edit_command or raw_text.strip()
                live_selection_text, selection_taken_live = (
                    take_live_selection_for_correction(session, self._injector)
                )
                target_text, target_source = self._resolve_edit_target(
                    session,
                    prefer_selection=True,
                )
                if not target_text:
                    if selection_taken_live and live_selection_text is not None:
                        self._injector.inject(live_selection_text)
                        self._set_state.emit(self._base_state())
                        return
                    effective_mode = "normal"
                else:
                    if (
                        target_source == "selection"
                        and len(session.selection_text) > self.LARGE_SELECTION_CONFIRM
                        and not selection_confirmed
                    ):
                        if selection_taken_live and live_selection_text is not None:
                            self._injector.inject(live_selection_text)
                        self._queue_context_confirmation(
                            session, raw_text, confidence_data
                        )
                        return

                    edited = self._processor.process_edit(target_text, command)
                    if edited:
                        self._apply_output(
                            edited,
                            confidence_data,
                            replace_previous=target_source != "selection",
                        )
                    else:
                        if selection_taken_live and live_selection_text is not None:
                            self._injector.inject(live_selection_text)
                        self._set_state.emit(self._base_state())
                    return

            selection_context = (
                session.selection_text if effective_mode == "normal" else ""
            )
            if (
                selection_context
                and len(selection_context) > self.LARGE_SELECTION_CONFIRM
                and not selection_confirmed
            ):
                self._queue_context_confirmation(session, raw_text, confidence_data)
                return

            cleaned, uncertain = self._processor.process(
                raw_text,
                selection_context=selection_context,
            )
            if not cleaned:
                self._set_state.emit(self._base_state())
                return

            self._apply_output(
                cleaned,
                confidence_data,
                replace_previous=self._should_replace_previous_output(session),
                allow_selection_fallback=effective_mode == "redictate",
            )

            all_uncertain = list(
                {
                    w["word"]
                    for w in confidence_data
                    if isinstance(w, dict) and w.get("word")
                }
                | set(uncertain)
            )
            if all_uncertain:
                self._show_correction.emit(
                    cleaned,
                    all_uncertain,
                    "Ready to paste from clipboard.",
                )

        def _on_panel_request(self) -> None:
            if self._pending_processing and self._correction.mode == "confirm":
                return

            if self._pending_result:
                self._correction.show_correction(
                    self._pending_result.text,
                    [],
                    note="Ready to paste from clipboard.",
                )
            elif self._last_text:
                self._correction.show_correction(self._last_text, [], note="")

        def _on_panel_text_changed(self, text: str) -> None:
            if self._correction.mode != "edit":
                return
            if not self._pending_result:
                return
            self._remember_pending_result(
                text,
                clipboard_text=format_text_for_injection(text),
            )

        def _on_panel_dismissed(self) -> None:
            if self._pending_processing and self._correction.mode == "confirm":
                self._pending_processing = None
                self._set_state.emit(self._base_state())

        def _on_context_confirmation_accepted(self) -> None:
            pending = self._pending_processing
            if not pending:
                return
            self._pending_processing = None
            self._set_state.emit(BubbleState.PROCESSING)
            threading.Thread(
                target=self._finalize_session,
                args=(
                    pending.session,
                    pending.raw_text,
                    pending.confidence_data,
                    True,
                ),
                daemon=True,
            ).start()

        def _on_correction(self, original: str, corrected: str) -> None:
            if corrected == original:
                return

            injected_text = format_text_for_injection(corrected)
            self._injector.undo_and_replace(injected_text, keep_on_clipboard=True)
            self._last_text = corrected
            self._remember_pending_result(corrected, clipboard_text=injected_text)

            new_corrections = extract_corrections(original, corrected)
            if new_corrections:
                for wrong, right in new_corrections.items():
                    self._vocabulary.add_correction(wrong, right)
                self._vocabulary.save()
                self._transcriber.set_vocabulary_prompt(
                    self._vocabulary.get_whisper_prompt()
                )

        def _show_bubble_menu(self) -> None:
            menu = QMenu()
            if self._pending_result or self._last_text:
                menu.addAction("Show panel", self._on_panel_request)
            menu.addAction("Edit vocabulary...", self._tray._open_vocabulary)
            menu.addSeparator()
            menu.addAction("Quit", QApplication.quit)
            menu.exec(self._bubble.mapToGlobal(self._bubble.rect().topRight()))

        def _on_mic_changed(self, device) -> None:
            self._audio.set_device(device)
            self._config["microphone"] = device
            save_config(self._config)

        def cleanup(self) -> None:
            self._hotkey.stop()
            self._audio.close()
            save_config(self._config)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    transcriber = Transcriber(model)

    try:
        whisper = WhisperApp(transcriber)
    except Exception as e:
        print(f"Startup failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    app.aboutToQuit.connect(whisper.cleanup)
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal: {e}")
        import traceback

        traceback.print_exc()
        input("Press Enter to exit...")
