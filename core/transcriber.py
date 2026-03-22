import logging
import queue
import threading

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

log = logging.getLogger(__name__)

# Audio shorter than this is almost certainly not real speech
MIN_SEGMENT_SECONDS = 0.3
# Real speech tops out around 15-20 chars/sec; keep some margin for punctuation/code.
MAX_CHARS_PER_SECOND = 22
# Spoken English/Dutch is usually well below this; hallucinations often exceed it.
MAX_WORDS_PER_SECOND = 5.0
# Max chars of previous transcription to include in initial_prompt
MAX_PREVIOUS_TEXT_CHARS = 200
# Words below this probability are considered uncertain
CONFIDENCE_THRESHOLD = 0.6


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
        self._vocabulary_prompt: str = ""
        self._session_prompt: str = ""
        self._previous_text: str = ""
        self._confidence_data: list[dict] = []

    def set_vocabulary_prompt(self, prompt: str) -> None:
        """Set vocabulary terms to bias Whisper recognition."""
        self._vocabulary_prompt = prompt

    def clear_queue(self) -> None:
        """Drain any stale segments from a previous session."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def start_session(self, session_prompt: str = "") -> None:
        """Begin a new dictation session.

        Does NOT drain the queue — early-captured segments from
        recording_preparing are valid and should be transcribed.
        """
        self._results = []
        self._session_prompt = session_prompt.strip()
        self._previous_text = ""
        self._confidence_data = []
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_segment(self, audio: np.ndarray) -> None:
        """Queue an audio segment for transcription."""
        self._queue.put(audio)

    def finalize(self) -> tuple[str, list[dict]]:
        """End session, wait for pending segments, return (text, confidence_data)."""
        self._queue.put(None)  # sentinel
        if self._worker:
            self._worker.join(timeout=30)
            self._worker = None
        return " ".join(self._results), list(self._confidence_data)

    def _transcribe_segment(self, audio: np.ndarray) -> tuple[str, list[dict]]:
        """Transcribe a single audio segment; return (text, confidence_data).

        Callable directly for testing without the worker thread.
        Updates internal previous-text context for initial_prompt chaining.
        """
        duration = len(audio) / 16000
        if duration < MIN_SEGMENT_SECONDS:
            log.debug("Skipping tiny segment (%.2fs)", duration)
            return "", []

        # Build initial_prompt: vocabulary terms + tail of previous transcription
        parts: list[str] = []
        if self._vocabulary_prompt:
            parts.append(self._vocabulary_prompt)
        if self._session_prompt:
            parts.append(self._session_prompt)
        if self._previous_text:
            tail = self._previous_text[-MAX_PREVIOUS_TEXT_CHARS:]
            parts.append(tail)
        initial_prompt = " ".join(parts) if parts else None

        transcribe_kwargs = dict(
            beam_size=5,
            language=None,
            vad_filter=False,          # we already did VAD
            condition_on_previous_text=False,  # prevent hallucination snowball
            word_timestamps=True,
        )
        if initial_prompt is not None:
            transcribe_kwargs["initial_prompt"] = initial_prompt

        segments_gen, _info = self._model.transcribe(audio, **transcribe_kwargs)
        segments = list(segments_gen)  # consume generator once; needed for two-pass iteration
        text = " ".join(s.text.strip() for s in segments if s.text.strip())
        if not text:
            return "", []

        # Hallucination guards: text density wildly above plausible speech rate.
        word_count = len(text.split())
        if (
            len(text) > duration * MAX_CHARS_PER_SECOND
            or word_count > duration * MAX_WORDS_PER_SECOND
        ):
            log.warning(
                "Hallucination rejected: %d chars, %d words from %.1fs audio",
                len(text),
                word_count,
                duration,
            )
            return "", []

        # Chain context for subsequent segments
        if self._previous_text:
            self._previous_text = (self._previous_text + " " + text)[-MAX_PREVIOUS_TEXT_CHARS:]
        else:
            self._previous_text = text

        # Extract low-confidence words
        low_confidence: list[dict] = []
        for seg in segments:
            if hasattr(seg, 'words') and seg.words:
                for w in seg.words:
                    if hasattr(w, 'probability') and w.probability < CONFIDENCE_THRESHOLD:
                        low_confidence.append({"word": w.word.strip(), "probability": w.probability})

        return text, low_confidence

    def _worker_loop(self) -> None:
        while self._running:
            audio = self._queue.get()
            if audio is None:
                self._running = False
                break

            text, confidence = self._transcribe_segment(audio)
            if not text:
                continue

            self._results.append(text)
            self._confidence_data.extend(confidence)
            self.segment_transcribed.emit(text)
