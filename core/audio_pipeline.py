import queue
import threading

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

    def __init__(self, device: int | None = None):
        super().__init__()
        self._device = device
        self._stream: sd.InputStream | None = None
        self._chunk_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._processing_thread: threading.Thread | None = None
        self._is_active = False
        self._vad_model = None

    def _ensure_vad(self) -> None:
        if self._vad_model is None:
            import torch
            self._vad_model, _ = torch.hub.load(
                "snakers4/silero-vad", "silero_vad", trust_repo=True
            )
            self._vad_model.eval()

    def start(self) -> None:
        if self._device is None:
            self._device = self._find_input_device()
        self._ensure_vad()
        self._is_active = True
        self._vad_model.reset_states()
        # Drain any stale chunks
        while not self._chunk_queue.empty():
            try:
                self._chunk_queue.get_nowait()
            except queue.Empty:
                break

        self._processing_thread = threading.Thread(
            target=self._process_loop, daemon=True
        )
        self._processing_thread.start()

        self._stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.CHUNK_SAMPLES,
            device=self._device,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop recording. Flushes remaining audio as a final segment."""
        self._is_active = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._chunk_queue.put(None)  # sentinel
        if self._processing_thread:
            self._processing_thread.join(timeout=3)
            self._processing_thread = None

    def set_device(self, device: int | None) -> None:
        self._device = device

    def _find_input_device(self) -> int | None:
        """Find the first usable input device if no default is set."""
        if sd.default.device[0] >= 0:
            return None  # system default works
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                try:
                    s = sd.InputStream(
                        samplerate=self.SAMPLE_RATE, channels=1,
                        dtype="float32", blocksize=self.CHUNK_SAMPLES, device=idx,
                    )
                    s.close()
                    return idx
                except Exception:
                    continue
        return None

    # -- private --

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if self._is_active:
            self._chunk_queue.put(indata[:, 0].copy())

    def _process_loop(self) -> None:
        current_segment: list[np.ndarray] = []
        silence_chunks = 0
        chunks_per_silence = int(
            self.SILENCE_DURATION / (self.CHUNK_SAMPLES / self.SAMPLE_RATE)
        )

        while True:
            try:
                chunk = self._chunk_queue.get(timeout=0.1)
            except queue.Empty:
                if not self._is_active:
                    break
                continue

            if chunk is None:  # sentinel from stop()
                if current_segment:
                    self.segment_ready.emit(np.concatenate(current_segment))
                break

            # Emit RMS for visualizer
            rms = float(np.sqrt(np.mean(chunk**2)))
            self.audio_level.emit(rms)

            # VAD inference
            import torch
            tensor = torch.from_numpy(chunk)
            speech_prob = self._vad_model(tensor, self.SAMPLE_RATE).item()

            if speech_prob > 0.5:
                current_segment.append(chunk)
                silence_chunks = 0
            elif current_segment:
                silence_chunks += 1
                current_segment.append(chunk)  # keep trailing silence
                if silence_chunks >= chunks_per_silence:
                    self.segment_ready.emit(np.concatenate(current_segment))
                    current_segment = []
                    silence_chunks = 0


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
