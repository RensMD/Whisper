import logging
import queue
import threading

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

log = logging.getLogger(__name__)

# Audio shorter than this is almost certainly not real speech
MIN_SEGMENT_SECONDS = 0.3
# Real speech tops out around 15-20 chars/sec; hallucinations blast past this
MAX_CHARS_PER_SECOND = 28


class Transcriber(QObject):
    """Faster-whisper worker. Transcribes audio segments from a queue."""

    segment_transcribed = pyqtSignal(str)

    def __init__(self, model=None):
        super().__init__()
        self._model = model
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._results: list[str] = []
        self._worker: threading.Thread | None = None
        self._running = False

    def start_session(self) -> None:
        """Begin a new dictation session."""
        self._results = []
        self._running = True
        # Drain queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_segment(self, audio: np.ndarray) -> None:
        """Queue an audio segment for transcription."""
        self._queue.put(audio)

    def finalize(self) -> str:
        """End session, wait for pending segments, return concatenated text."""
        self._queue.put(None)  # sentinel
        if self._worker:
            self._worker.join(timeout=30)
            self._worker = None
        return " ".join(self._results)

    def _worker_loop(self) -> None:
        while self._running:
            audio = self._queue.get()
            if audio is None:
                self._running = False
                break

            duration = len(audio) / 16000
            if duration < MIN_SEGMENT_SECONDS:
                log.debug("Skipping tiny segment (%.2fs)", duration)
                continue

            segments, info = self._model.transcribe(
                audio,
                beam_size=5,
                language=None,
                vad_filter=False,  # we already did VAD
                condition_on_previous_text=False,  # prevent hallucination snowball
            )
            text = " ".join(s.text.strip() for s in segments if s.text.strip())
            if not text:
                continue

            # Hallucination guard: text way too long for audio duration
            if len(text) > duration * MAX_CHARS_PER_SECOND:
                log.warning(
                    "Hallucination rejected: %d chars from %.1fs audio (%.0f c/s)",
                    len(text), duration, len(text) / duration,
                )
                continue

            self._results.append(text)
            self.segment_transcribed.emit(text)
