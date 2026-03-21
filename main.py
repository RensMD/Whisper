"""Whisper Dictation — local speech-to-text for Windows."""

import os
import sys

# Ensure working directory is script dir (needed for autostart from registry)
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main():
    # Load Whisper model BEFORE importing PyQt6.
    # CTranslate2 CUDA init segfaults if PyQt6 is already loaded.
    print("Loading Whisper model (large-v2 int8, CUDA)...", flush=True)
    from faster_whisper import WhisperModel
    model = WhisperModel("large-v2", device="cuda", compute_type="int8")
    print("Model loaded.", flush=True)

    # Now safe to import PyQt6 and everything else
    import threading

    from PyQt6.QtCore import Qt, QObject, pyqtSignal
    from PyQt6.QtWidgets import QApplication, QMenu

    from core.audio_pipeline import AudioPipeline
    from core.transcriber import Transcriber
    from core.text_processor import TextProcessor, detect_edit_command
    from core.text_injector import TextInjector
    from core.hotkey_manager import HotkeyManager
    from ui.bubble import Bubble, BubbleState
    from ui.tray import TrayIcon
    from ui.correction_dialog import CorrectionPanel
    from core.vocabulary_manager import VocabularyManager, extract_corrections
    from utils.config import load_config, save_config

    class WhisperApp(QObject):
        """Orchestrates all components."""

        # Signals for cross-thread UI updates
        _set_state = pyqtSignal(object)
        _show_correction = pyqtSignal(str, list)

        def __init__(self, transcriber: Transcriber):
            super().__init__()
            self._config = load_config()
            self._vocabulary = VocabularyManager("vocabulary.json")
            self._last_text = ""
            self._last_confidence: list[dict] = []

            # -- core (transcriber passed in, loaded before QApplication) --
            self._audio = AudioPipeline(device=self._config.get("microphone"))
            self._transcriber = transcriber
            self._transcriber.set_vocabulary_prompt(self._vocabulary.get_whisper_prompt())
            self._processor = TextProcessor(
                api_key=self._config.get("gemini_api_key", ""),
            )
            self._processor.set_vocabulary_manager(self._vocabulary)
            self._injector = TextInjector()
            self._hotkey = HotkeyManager()

            # -- UI --
            self._bubble = Bubble()
            self._tray = TrayIcon(self._config)
            self._correction = CorrectionPanel(self._bubble)
            self._correction.set_vocabulary_manager(self._vocabulary)

            # -- wiring --
            # Cross-thread signals → UI
            self._set_state.connect(self._bubble.set_state)
            self._show_correction.connect(self._correction.show_correction)

            # Hotkey → app
            self._hotkey.recording_started.connect(self._on_start)
            self._hotkey.recording_stopped.connect(self._on_stop)
            self._hotkey.correction_requested.connect(self._on_correction_request)

            # Audio → transcriber (DirectConnection: add_segment is thread-safe)
            self._audio.segment_ready.connect(
                self._transcriber.add_segment, Qt.ConnectionType.DirectConnection
            )
            # Audio → bubble visualizer (DirectConnection: just sets a float)
            self._audio.audio_level.connect(
                self._bubble.set_audio_level, Qt.ConnectionType.DirectConnection
            )

            # Bubble click → show last correction; drag → reposition balloon
            self._bubble.clicked.connect(self._on_correction_request)
            self._bubble.moved.connect(self._correction.reposition)
            self._bubble.context_menu_requested.connect(self._show_bubble_menu)

            # Correction learning
            self._correction.correction_accepted.connect(self._on_correction)

            # Tray
            self._tray.mic_changed.connect(self._on_mic_changed)
            self._tray.quit_requested.connect(QApplication.quit)

            # -- go --
            self._bubble.show()
            self._tray.show()
            self._hotkey.start()
            print("Ready! Hold Win+Alt to dictate.", flush=True)

        # -- recording lifecycle --

        def _on_start(self) -> None:
            # Auto-accept pending correction
            if self._correction.isVisible():
                self._correction.accept_and_close()
            self._bubble.set_state(BubbleState.RECORDING)
            self._transcriber.start_session()
            self._audio.start()

        def _on_stop(self) -> None:
            self._bubble.set_state(BubbleState.PROCESSING)
            self._audio.stop()
            threading.Thread(target=self._finalize, daemon=True).start()

        def _finalize(self) -> None:
            raw_text, confidence_data = self._transcriber.finalize()
            if not raw_text.strip():
                self._set_state.emit(BubbleState.IDLE)
                return

            # Check for edit command
            edit_command = detect_edit_command(raw_text)
            if edit_command and self._last_text:
                edited = self._processor.process_edit(self._last_text, edit_command)
                if edited:
                    self._injector.undo_and_replace(edited)
                    self._last_text = edited
                self._set_state.emit(BubbleState.IDLE)
                return

            # Normal flow
            cleaned, uncertain = self._processor.process(raw_text)
            self._injector.inject(cleaned)
            self._last_text = cleaned
            self._last_confidence = confidence_data
            self._set_state.emit(BubbleState.IDLE)

            # Merge: low-confidence word strings + LLM uncertain word strings
            all_uncertain = list(set(
                [w["word"] for w in confidence_data] + uncertain
            ))
            if all_uncertain:
                self._show_correction.emit(cleaned, all_uncertain)

        # -- corrections --

        def _on_correction_request(self) -> None:
            if self._last_text:
                self._correction.show_correction(self._last_text, [])

        def _on_correction(self, original: str, corrected: str) -> None:
            # Undo previous paste, then inject corrected text
            self._injector.undo_and_replace(corrected)
            self._last_text = corrected

            new_corrections = extract_corrections(original, corrected)
            if new_corrections:
                for wrong, right in new_corrections.items():
                    self._vocabulary.add_correction(wrong, right)
                self._vocabulary.save()
                self._transcriber.set_vocabulary_prompt(self._vocabulary.get_whisper_prompt())

        # -- bubble context menu (right-click) --

        def _show_bubble_menu(self) -> None:
            menu = QMenu()
            if self._last_text:
                menu.addAction("Show correction", self._on_correction_request)
            menu.addAction("Edit vocabulary\u2026", self._tray._open_vocabulary)
            menu.addSeparator()
            menu.addAction("Quit", QApplication.quit)
            menu.exec(self._bubble.mapToGlobal(self._bubble.rect().topRight()))

        # -- settings --

        def _on_mic_changed(self, device) -> None:
            self._audio.set_device(device)
            self._config["microphone"] = device
            save_config(self._config)

        def cleanup(self) -> None:
            self._hotkey.stop()
            if self._audio._stream:
                self._audio.stop()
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
