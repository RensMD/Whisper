import queue
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from PyQt6.QtCore import QObject, pyqtSignal


class AudioPipeline(QObject):
    """Mic capture with Silero VAD. Emits complete speech segments."""

    segment_ready = pyqtSignal(np.ndarray)
    audio_level = pyqtSignal(float)

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 512  # Silero VAD window at 16kHz
    SILENCE_DURATION = 0.6  # seconds of silence to split segments
    PRE_ROLL_CHUNKS = 15  # ~0.48s of audio kept before VAD triggers
    PASSIVE_BUFFER_SECONDS = 1.0
    TRIGGER_PREROLL_SECONDS = 0.15

    def __init__(self, device: int | None = None):
        super().__init__()
        self._device = device
        self._stream: sd.InputStream | None = None
        self._chunk_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._processing_thread: threading.Thread | None = None
        self._is_active = False
        self._flush_on_stop = True
        self._vad_model = None
        self._buffer_lock = threading.Lock()
        self._recent_chunks: deque[tuple[float, np.ndarray]] = deque()

    def _ensure_vad(self) -> None:
        if self._vad_model is None:
            import torch

            self._vad_model, _ = torch.hub.load(
                "snakers4/silero-vad", "silero_vad", trust_repo=True
            )
            self._vad_model.eval()

    def prime(self) -> None:
        """Warm the mic stream and keep a short rolling buffer alive."""
        self._ensure_vad()
        if self._stream is not None:
            return
        if self._device is None:
            self._device = self._find_input_device()
        self._open_stream()

    def start(self, trigger_time: float | None = None) -> None:
        """Begin a recording session from the trigger timestamp."""
        if self._is_active:
            return

        self.prime()
        self._vad_model.reset_states()
        self._flush_on_stop = True
        self._is_active = True

        while not self._chunk_queue.empty():
            try:
                self._chunk_queue.get_nowait()
            except queue.Empty:
                break

        seed_chunks = self._capture_trigger_window(trigger_time or time.monotonic())

        self._processing_thread = threading.Thread(
            target=self._process_loop, daemon=True
        )
        self._processing_thread.start()

        for chunk in seed_chunks:
            self._chunk_queue.put(chunk)

    def stop(self, flush: bool = True) -> None:
        """End the active recording session."""
        if not self._is_active and self._processing_thread is None:
            return

        self._flush_on_stop = flush
        self._is_active = False
        self._chunk_queue.put(None)
        if self._processing_thread:
            self._processing_thread.join(timeout=3)
            self._processing_thread = None

    def close(self) -> None:
        """Release the passive stream and any active session resources."""
        self.stop(flush=False)
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def set_device(self, device: int | None) -> None:
        was_active = self._is_active
        self.stop(flush=False)
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._device = device
        with self._buffer_lock:
            self._recent_chunks.clear()
        self.prime()
        if was_active:
            self.start()

    def _find_input_device(self) -> int | None:
        """Find the first usable input device if no default is set."""
        if sd.default.device[0] >= 0:
            return None  # system default works
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                try:
                    s = sd.InputStream(
                        samplerate=self.SAMPLE_RATE,
                        channels=1,
                        dtype="float32",
                        blocksize=self.CHUNK_SAMPLES,
                        device=idx,
                    )
                    s.close()
                    return idx
                except Exception:
                    continue
        return None

    def _open_stream(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.CHUNK_SAMPLES,
            device=self._device,
            callback=self._audio_callback,
        )
        self._stream.start()

    # -- private --

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        chunk = indata[:, 0].copy()
        timestamp = time.monotonic()

        with self._buffer_lock:
            self._recent_chunks.append((timestamp, chunk))
            cutoff = timestamp - self.PASSIVE_BUFFER_SECONDS
            while self._recent_chunks and self._recent_chunks[0][0] < cutoff:
                self._recent_chunks.popleft()
            is_active = self._is_active

        if is_active:
            self._chunk_queue.put(chunk)

    def _capture_trigger_window(self, trigger_time: float) -> list[np.ndarray]:
        """Return the pre-trigger slice for the upcoming dictation session."""
        window_start = max(
            trigger_time - self.PASSIVE_BUFFER_SECONDS,
            trigger_time - self.TRIGGER_PREROLL_SECONDS,
        )
        with self._buffer_lock:
            return [
                chunk.copy()
                for timestamp, chunk in self._recent_chunks
                if timestamp >= window_start
            ]

    def _process_loop(self) -> None:
        current_segment: list[np.ndarray] = []
        silence_chunks = 0
        chunks_per_silence = int(
            self.SILENCE_DURATION / (self.CHUNK_SAMPLES / self.SAMPLE_RATE)
        )
        pre_roll: deque[np.ndarray] = deque(maxlen=self.PRE_ROLL_CHUNKS)

        while True:
            try:
                chunk = self._chunk_queue.get(timeout=0.1)
            except queue.Empty:
                if not self._is_active:
                    break
                continue

            if chunk is None:
                if self._flush_on_stop and current_segment:
                    self.segment_ready.emit(np.concatenate(current_segment))
                break

            rms = float(np.sqrt(np.mean(chunk**2)))
            self.audio_level.emit(rms)

            import torch

            tensor = torch.from_numpy(chunk)
            speech_prob = self._vad_model(tensor, self.SAMPLE_RATE).item()

            if speech_prob > 0.5:
                if not current_segment and pre_roll:
                    current_segment.extend(pre_roll)
                    pre_roll.clear()
                current_segment.append(chunk)
                silence_chunks = 0
            elif current_segment:
                silence_chunks += 1
                current_segment.append(chunk)
                if silence_chunks >= chunks_per_silence:
                    self.segment_ready.emit(np.concatenate(current_segment))
                    current_segment = []
                    silence_chunks = 0
            else:
                pre_roll.append(chunk)


class SegmentMergeBuffer:
    """Accumulates audio segments and merges those with short gaps between them.

    Instead of treating every 0.6s silence as a hard boundary, this buffer
    keeps segments together when the user is just pausing to think.
    Segments with gaps exceeding merge_threshold_sec are kept separate.
    """

    def __init__(self, merge_threshold_sec: float = 2.0, sample_rate: int = 16000):
        self._threshold = merge_threshold_sec
        self._sr = sample_rate
        self._groups: list[list[np.ndarray]] = []
        self._current_group: list[np.ndarray] = []
        self._pending_gap: float = 0.0

    def add_segment(self, audio: np.ndarray):
        if self._current_group and self._pending_gap > self._threshold:
            self._groups.append(self._current_group)
            self._current_group = []
            self._pending_gap = 0.0
        elif self._current_group and self._pending_gap > 0:
            silence = np.zeros(int(self._pending_gap * self._sr), dtype=np.float32)
            self._current_group.append(silence)
            self._pending_gap = 0.0

        self._current_group.append(audio)

    def add_gap(self, duration_sec: float):
        self._pending_gap += duration_sec

    def flush(self) -> list[np.ndarray]:
        if self._current_group:
            self._groups.append(self._current_group)
            self._current_group = []
        result = []
        for group in self._groups:
            if group:
                result.append(np.concatenate(group))
        self._groups = []
        self._pending_gap = 0.0
        return result

    def reset(self):
        self._groups = []
        self._current_group = []
        self._pending_gap = 0.0
