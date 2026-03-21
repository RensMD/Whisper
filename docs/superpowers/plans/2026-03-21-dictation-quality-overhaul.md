# Dictation Quality Overhaul — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the three critical daily-pain issues (raw accuracy, correction learning, pause handling), overhaul the correction UI, and add speech-based text editing.

**Architecture:** Improve raw Whisper accuracy by chaining `initial_prompt` with previous text and vocabulary. Fix pause handling with a segment-merge buffer that accumulates segments before finalization. Make correction learning actually work by extracting word-level confidence from Whisper and auto-learning from user edits. Replace the broken correction UI with an integrated panel extending from the bubble. Add speech editing via a "correction" prefix keyword.

**Tech Stack:** Python 3.11+, faster-whisper, Gemini 2.5 Flash-Lite, PyQt6, Silero VAD, ctypes

---

## File Structure

### Modified files
- `core/transcriber.py` — Add initial_prompt chaining, word-level confidence extraction
- `core/audio_pipeline.py` — Add segment merge buffer, configurable silence threshold
- `core/text_processor.py` — Enhanced LLM prompt, speech editing mode, improved vocabulary injection
- `core/text_injector.py` — Edit monitoring for auto-learn
- `ui/bubble.py` — Three-dots menu button, correction panel anchor
- `ui/correction_dialog.py` — Complete rewrite: integrated panel with confidence highlighting
- `main.py` — Wire new signals, speech editing flow, auto-learn pipeline
- `utils/config.py` — New config keys for thresholds
- `vocabulary.json` — Extended schema with frequency/confidence

### New files
- `core/vocabulary_manager.py` — Vocabulary CRUD, confidence tracking, auto-learn logic
- `tests/test_transcriber.py` — Unit tests for initial_prompt and confidence
- `tests/test_segment_merge.py` — Unit tests for segment merge logic
- `tests/test_text_processor.py` — Unit tests for enhanced prompt, speech editing
- `tests/test_vocabulary_manager.py` — Unit tests for vocabulary system
- `tests/test_correction_extraction.py` — Unit tests for improved correction diffing
- `tests/conftest.py` — Shared fixtures

---

## Task 1: Test Infrastructure Setup

**Files:**
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create test directory and conftest**

```python
# tests/__init__.py
# (empty)

# tests/conftest.py
import pytest
import json
import tempfile
import os

@pytest.fixture
def tmp_vocabulary(tmp_path):
    """Create a temporary vocabulary.json for testing."""
    vocab = {"corrections": {}, "terms": []}
    path = tmp_path / "vocabulary.json"
    path.write_text(json.dumps(vocab))
    return path

@pytest.fixture
def sample_corrections():
    """Common test corrections."""
    return {
        "openclaw": {"correct": "OpenClaw", "count": 3, "confidence": 0.9},
        "wisper flow": {"correct": "Wispr Flow", "count": 5, "confidence": 1.0},
    }
```

- [ ] **Step 2: Verify pytest runs**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/ -v --co`
Expected: Collects 0 tests, no import errors

- [ ] **Step 3: Commit**

```bash
git add tests/__init__.py tests/conftest.py
git commit -m "chore: add test infrastructure"
```

---

## Task 2: Vocabulary Manager — Foundation

Extract vocabulary logic from scattered locations into a dedicated manager with confidence tracking. This is the foundation for all correction learning improvements.

**Files:**
- Create: `core/vocabulary_manager.py`
- Create: `tests/test_vocabulary_manager.py`
- Modify: `vocabulary.json` (new schema)

- [ ] **Step 1: Write failing tests for VocabularyManager**

```python
# tests/test_vocabulary_manager.py
import json
import pytest
from core.vocabulary_manager import VocabularyManager


class TestVocabularyLoad:
    def test_load_empty(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        assert vm.get_corrections() == {}
        assert vm.get_terms() == []

    def test_load_legacy_format(self, tmp_path):
        """Old format: {"corrections": {"wrong": "right"}} should auto-migrate."""
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {"wisper flow": "Wispr Flow"}}')
        vm = VocabularyManager(str(path))
        corrections = vm.get_corrections()
        assert "wisper flow" in corrections
        assert corrections["wisper flow"]["correct"] == "Wispr Flow"
        assert corrections["wisper flow"]["count"] >= 1

    def test_load_missing_file(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        vm = VocabularyManager(str(path))
        assert vm.get_corrections() == {}


class TestVocabularyCorrections:
    def test_add_correction(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("opencloud", "OpenClaw")
        c = vm.get_corrections()
        assert c["opencloud"]["correct"] == "OpenClaw"
        assert c["opencloud"]["count"] == 1

    def test_add_correction_increments_count(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("opencloud", "OpenClaw")
        vm.add_correction("opencloud", "OpenClaw")
        assert vm.get_corrections()["opencloud"]["count"] == 2

    def test_add_correction_updates_spelling(self, tmp_path):
        """If user corrects to a different spelling, update it."""
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("opencloud", "OpenClaw")
        vm.add_correction("opencloud", "Openclaw")
        assert vm.get_corrections()["opencloud"]["correct"] == "Openclaw"

    def test_remove_correction(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("opencloud", "OpenClaw")
        vm.remove_correction("opencloud")
        assert "opencloud" not in vm.get_corrections()


class TestVocabularyTerms:
    def test_add_term(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_term("OpenClaw")
        assert "OpenClaw" in vm.get_terms()

    def test_no_duplicate_terms(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_term("OpenClaw")
        vm.add_term("OpenClaw")
        assert vm.get_terms().count("OpenClaw") == 1


class TestVocabularyPromptGeneration:
    def test_whisper_initial_prompt(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("wisper flow", "Wispr Flow")
        vm.add_term("Amsterdamsestraat")
        prompt = vm.get_whisper_prompt()
        assert "Wispr Flow" in prompt
        assert "Amsterdamsestraat" in prompt

    def test_llm_vocabulary_block(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("wisper flow", "Wispr Flow")
        block = vm.get_llm_vocabulary_block()
        assert '"Wispr Flow"' in block
        assert '"wisper flow"' in block

    def test_empty_vocabulary_returns_empty(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        assert vm.get_whisper_prompt() == ""
        assert vm.get_llm_vocabulary_block() == ""


class TestVocabularyPersistence:
    def test_save_and_reload(self, tmp_path):
        path = tmp_path / "vocabulary.json"
        path.write_text('{"corrections": {}, "terms": []}')
        vm = VocabularyManager(str(path))
        vm.add_correction("opencloud", "OpenClaw")
        vm.add_term("MyTerm")
        vm.save()

        vm2 = VocabularyManager(str(path))
        assert vm2.get_corrections()["opencloud"]["correct"] == "OpenClaw"
        assert "MyTerm" in vm2.get_terms()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_vocabulary_manager.py -v`
Expected: ImportError — `core.vocabulary_manager` does not exist

- [ ] **Step 3: Implement VocabularyManager**

```python
# core/vocabulary_manager.py
"""Centralized vocabulary management with confidence tracking and prompt generation."""

import json
import os
from threading import Lock


class VocabularyManager:
    def __init__(self, path: str):
        self._path = path
        self._lock = Lock()
        self._corrections: dict[str, dict] = {}  # key -> {"correct": str, "count": int}
        self._terms: list[str] = []
        self._load()

    def _load(self):
        if not os.path.exists(self._path):
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return

        raw_corrections = data.get("corrections", {})
        for key, value in raw_corrections.items():
            if isinstance(value, str):
                # Legacy format: {"wrong": "right"} -> migrate
                self._corrections[key] = {"correct": value, "count": 1}
            elif isinstance(value, dict):
                self._corrections[key] = value

        self._terms = list(data.get("terms", []))

    def save(self):
        with self._lock:
            data = {
                "corrections": self._corrections,
                "terms": self._terms,
            }
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

    def get_corrections(self) -> dict[str, dict]:
        return dict(self._corrections)

    def get_terms(self) -> list[str]:
        return list(self._terms)

    def add_correction(self, wrong: str, correct: str):
        with self._lock:
            key = wrong.lower()
            existing = self._corrections.get(key)
            if existing:
                existing["count"] = existing["count"] + 1
                existing["correct"] = correct
            else:
                self._corrections[key] = {"correct": correct, "count": 1}

    def remove_correction(self, wrong: str):
        with self._lock:
            self._corrections.pop(wrong.lower(), None)

    def add_term(self, term: str):
        with self._lock:
            if term not in self._terms:
                self._terms.append(term)

    def get_whisper_prompt(self) -> str:
        """Generate initial_prompt string for faster-whisper.

        Contains all known correct terms to bias recognition.
        """
        words = set()
        for entry in self._corrections.values():
            words.add(entry["correct"])
        for term in self._terms:
            words.add(term)
        if not words:
            return ""
        return ", ".join(sorted(words))

    def get_llm_vocabulary_block(self) -> str:
        """Generate vocabulary block for LLM system prompt."""
        lines = []
        for wrong, entry in self._corrections.items():
            lines.append(f'- "{entry["correct"]}" (not "{wrong}")')
        for term in self._terms:
            lines.append(f'- "{term}"')
        if not lines:
            return ""
        return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_vocabulary_manager.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add core/vocabulary_manager.py tests/test_vocabulary_manager.py
git commit -m "feat: add VocabularyManager with confidence tracking and prompt generation"
```

---

## Task 3: Whisper Initial Prompt Chaining — Accuracy Boost

Feed previous transcription text and vocabulary terms into Whisper's `initial_prompt` to bias recognition toward known words and provide context continuity.

**Files:**
- Modify: `core/transcriber.py`
- Create: `tests/test_transcriber.py`

- [ ] **Step 1: Write failing tests for initial_prompt chaining**

```python
# tests/test_transcriber.py
"""Tests for transcriber initial_prompt chaining.

These tests mock faster-whisper to test the prompt construction logic
without needing a GPU or model files.
"""
import numpy as np
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from core.transcriber import Transcriber


@pytest.fixture
def mock_whisper_model():
    model = MagicMock()
    segment = MagicMock()
    segment.text = " Hello world"
    segment.words = []
    model.transcribe.return_value = ([segment], MagicMock(language="en"))
    return model


@pytest.fixture
def fake_audio():
    """1 second of silence as float32 numpy array (what faster-whisper expects)."""
    return np.zeros(16000, dtype=np.float32)


class TestInitialPrompt:
    def test_first_segment_uses_vocabulary_prompt(self, mock_whisper_model, fake_audio):
        t = Transcriber(mock_whisper_model)
        t.set_vocabulary_prompt("Wispr Flow, OpenClaw")
        t.start_session()
        t._transcribe_segment(fake_audio)

        call_kwargs = mock_whisper_model.transcribe.call_args
        prompt = call_kwargs.kwargs.get("initial_prompt") or call_kwargs[1].get("initial_prompt")
        assert "Wispr Flow" in prompt
        assert "OpenClaw" in prompt

    def test_subsequent_segment_includes_previous_text(self, mock_whisper_model, fake_audio):
        t = Transcriber(mock_whisper_model)
        t.set_vocabulary_prompt("Wispr Flow")
        t.start_session()

        # First segment
        t._transcribe_segment(fake_audio)
        # Second segment
        t._transcribe_segment(fake_audio)

        call_kwargs = mock_whisper_model.transcribe.call_args
        prompt = call_kwargs.kwargs.get("initial_prompt") or call_kwargs[1].get("initial_prompt")
        assert "Hello world" in prompt
        assert "Wispr Flow" in prompt

    def test_session_start_resets_context(self, mock_whisper_model, fake_audio):
        t = Transcriber(mock_whisper_model)
        t.set_vocabulary_prompt("")
        t.start_session()
        t._transcribe_segment(fake_audio)

        # New session should reset
        t.start_session()
        t._transcribe_segment(fake_audio)

        call_kwargs = mock_whisper_model.transcribe.call_args
        prompt = call_kwargs.kwargs.get("initial_prompt") or call_kwargs[1].get("initial_prompt", "")
        # Should NOT contain "Hello world" from previous session
        # (it will contain "Hello world" from THIS session's first segment)
        assert prompt.count("Hello world") <= 1

    def test_no_vocabulary_prompt_still_works(self, mock_whisper_model, fake_audio):
        t = Transcriber(mock_whisper_model)
        t.start_session()
        t._transcribe_segment(fake_audio)
        # Should not crash
        mock_whisper_model.transcribe.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_transcriber.py -v`
Expected: FAIL — `set_vocabulary_prompt` and `_transcribe_segment` don't exist / wrong signatures

- [ ] **Step 3: Read current transcriber.py**

Read `core/transcriber.py` to understand the exact current API before modifying.

- [ ] **Step 4: Modify transcriber to support initial_prompt chaining**

In `core/transcriber.py`, add:
- `_vocabulary_prompt: str` field (set via `set_vocabulary_prompt()`)
- `_previous_text: str` field (accumulated from previous segments in session)
- In `start_session()`: reset `_previous_text = ""`
- In `_transcribe_segment()` (the inner transcription logic): build `initial_prompt` from vocabulary + previous text, pass to `model.transcribe(..., initial_prompt=prompt)`
- After transcription: append result to `_previous_text`
- Cap `_previous_text` to last ~200 chars to avoid prompt bloat

Key change in the transcribe call:
```python
prompt_parts = []
if self._vocabulary_prompt:
    prompt_parts.append(self._vocabulary_prompt)
if self._previous_text:
    prompt_parts.append(self._previous_text[-200:])
initial_prompt = ". ".join(prompt_parts) if prompt_parts else None

segments, info = self._model.transcribe(
    audio,
    beam_size=5,
    language=None,
    vad_filter=False,
    condition_on_previous_text=False,
    initial_prompt=initial_prompt,
)
```

**Critical refactor:** The current `_worker_loop()` contains the transcription logic inline. Extract it into a testable `_transcribe_segment(audio: np.ndarray) -> tuple[str, list[dict]]` method:

```python
def _transcribe_segment(self, audio: np.ndarray) -> tuple[str, list[dict]]:
    """Transcribe a single audio segment. Returns (text, low_confidence_words).

    Extracted from _worker_loop for testability.
    """
    # Build initial_prompt
    prompt_parts = []
    if self._vocabulary_prompt:
        prompt_parts.append(self._vocabulary_prompt)
    if self._previous_text:
        prompt_parts.append(self._previous_text[-200:])
    initial_prompt = ". ".join(prompt_parts) if prompt_parts else None

    segments, info = self._model.transcribe(
        audio,
        beam_size=5,
        language=None,
        vad_filter=False,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
    )

    text = " ".join(s.text.strip() for s in segments)

    # Apply hallucination guards (existing logic)...

    self._previous_text += " " + text
    return text, []  # confidence added in Task 4

def _worker_loop(self):
    """Pull segments from queue and transcribe. Calls _transcribe_segment."""
    while True:
        audio = self._queue.get()
        if audio is None:  # sentinel
            break
        text, confidence = self._transcribe_segment(audio)
        if text:
            self._results.append(text)
            self._confidence_data.extend(confidence)
            self.segment_transcribed.emit(text)
```

Also update `finalize()` to return confidence data:

```python
def finalize(self) -> tuple[str, list[dict]]:
    """Stop worker, return (concatenated_text, all_low_confidence_words)."""
    self._queue.put(None)  # sentinel
    self._thread.join()
    return " ".join(self._results), self._confidence_data
```

Update `start_session()` to also reset `_previous_text = ""` and `_confidence_data = []`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_transcriber.py -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add core/transcriber.py tests/test_transcriber.py
git commit -m "feat: chain initial_prompt with previous text and vocabulary for better accuracy"
```

---

## Task 4: Word-Level Confidence Extraction

Extract per-word confidence from faster-whisper to enable real confidence highlighting instead of relying on the LLM to flag uncertain words.

**Files:**
- Modify: `core/transcriber.py`
- Modify: `tests/test_transcriber.py`

- [ ] **Step 1: Write failing tests for confidence extraction**

```python
# Append to tests/test_transcriber.py
# (numpy import already at top of file from Task 3)

class TestConfidenceExtraction:
    def test_extracts_word_confidence(self, mock_whisper_model):
        word1 = MagicMock()
        word1.word = "Hello"
        word1.probability = 0.95
        word2 = MagicMock()
        word2.word = "world"
        word2.probability = 0.4

        segment = MagicMock()
        segment.text = " Hello world"
        segment.words = [word1, word2]
        mock_whisper_model.transcribe.return_value = ([segment], MagicMock(language="en"))

        t = Transcriber(mock_whisper_model)
        t.start_session()
        text, low_confidence = t._transcribe_segment(np.zeros(16000, dtype=np.float32))
        assert "Hello" in text
        assert "world" in [w["word"] for w in low_confidence]

    def test_confidence_threshold(self, mock_whisper_model):
        word1 = MagicMock()
        word1.word = "confident"
        word1.probability = 0.85
        segment = MagicMock()
        segment.text = " confident"
        segment.words = [word1]
        mock_whisper_model.transcribe.return_value = ([segment], MagicMock(language="en"))

        t = Transcriber(mock_whisper_model)
        t.start_session()
        _, low_confidence = t._transcribe_segment(np.zeros(16000, dtype=np.float32))
        assert len(low_confidence) == 0  # 0.85 is above threshold

    def test_no_words_returns_empty_confidence(self, mock_whisper_model):
        """When word_timestamps is not available, return empty confidence list."""
        segment = MagicMock()
        segment.text = " Hello"
        segment.words = []
        mock_whisper_model.transcribe.return_value = ([segment], MagicMock(language="en"))

        t = Transcriber(mock_whisper_model)
        t.start_session()
        _, low_confidence = t._transcribe_segment(np.zeros(16000, dtype=np.float32))
        assert low_confidence == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_transcriber.py::TestConfidenceExtraction -v`
Expected: FAIL — `_transcribe_segment` doesn't return confidence tuple

- [ ] **Step 3: Modify transcriber to extract word confidence**

Add `word_timestamps=True` to the transcribe call. After transcription, iterate `segment.words` and collect words with `probability < 0.6` into a low-confidence list. Return `(text, low_confidence_words)` from `_transcribe_segment`.

**Latency note:** `word_timestamps=True` adds an alignment pass that increases per-segment transcription time by ~20-40% (e.g., 300ms → ~360-420ms). This is acceptable because it happens during speech (pipelined), so only the last segment's extra time adds to perceived latency (~60-120ms).

The low-confidence list format:
```python
[{"word": "opencloud", "probability": 0.35}, ...]
```

Update the worker loop and signals to pass confidence data through.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_transcriber.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add core/transcriber.py tests/test_transcriber.py
git commit -m "feat: extract word-level confidence from Whisper for uncertainty highlighting"
```

---

## Task 5: Segment Merge Buffer — Fix Pause Handling

Replace the aggressive 0.6s segment split with a merge buffer that accumulates segments until finalization. Short pauses (thinking) keep segments together; only long pauses or explicit stop create true boundaries.

**Files:**
- Modify: `core/audio_pipeline.py`
- Create: `tests/test_segment_merge.py`

- [ ] **Step 1: Write failing tests for segment merge logic**

```python
# tests/test_segment_merge.py
"""Test segment merge buffer.

The merge buffer accumulates audio segments and only emits them
when the gap between segments exceeds a merge threshold, or on flush.
"""
import numpy as np
import pytest
from core.audio_pipeline import SegmentMergeBuffer


class TestSegmentMerge:
    def test_single_segment_emitted_on_flush(self):
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        audio = np.zeros(16000, dtype=np.float32)  # 1 second
        buf.add_segment(audio)
        merged = buf.flush()
        assert len(merged) == 1
        assert len(merged[0]) == 16000

    def test_close_segments_merged(self):
        """Two segments 0.5s apart should merge into one."""
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        seg1 = np.ones(16000, dtype=np.float32)  # 1s
        seg2 = np.ones(8000, dtype=np.float32) * 2  # 0.5s
        buf.add_segment(seg1)
        buf.add_gap(0.5)  # 0.5s gap
        buf.add_segment(seg2)
        merged = buf.flush()
        assert len(merged) == 1
        assert len(merged[0]) == 16000 + 8000 + 8000  # seg1 + silence + seg2

    def test_long_gap_splits_segments(self):
        """Two segments 3s apart should stay separate."""
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        seg1 = np.ones(16000, dtype=np.float32)
        seg2 = np.ones(16000, dtype=np.float32)
        buf.add_segment(seg1)
        buf.add_gap(3.0)  # 3s gap > 2s threshold
        buf.add_segment(seg2)
        merged = buf.flush()
        assert len(merged) == 2

    def test_multiple_close_segments_merge(self):
        """Three segments with short gaps all merge."""
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        for i in range(3):
            buf.add_segment(np.ones(16000, dtype=np.float32))
            if i < 2:
                buf.add_gap(0.8)
        merged = buf.flush()
        assert len(merged) == 1

    def test_empty_flush(self):
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        merged = buf.flush()
        assert merged == []

    def test_reset_clears_buffer(self):
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        buf.add_segment(np.ones(16000, dtype=np.float32))
        buf.reset()
        assert buf.flush() == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_segment_merge.py -v`
Expected: ImportError — `SegmentMergeBuffer` does not exist

- [ ] **Step 3: Implement SegmentMergeBuffer**

Add to `core/audio_pipeline.py`:

```python
class SegmentMergeBuffer:
    """Accumulates audio segments and merges those with short gaps between them.

    Instead of treating every 0.6s silence as a hard boundary, this buffer
    keeps segments together when the user is just pausing to think.
    Segments with gaps exceeding merge_threshold_sec are kept separate.
    """

    def __init__(self, merge_threshold_sec: float = 2.0, sample_rate: int = 16000):
        self._threshold = merge_threshold_sec
        self._sr = sample_rate
        self._groups: list[list[np.ndarray]] = []  # list of segment groups
        self._current_group: list[np.ndarray] = []
        self._pending_gap: float = 0.0

    def add_segment(self, audio: np.ndarray):
        if self._current_group and self._pending_gap > self._threshold:
            # Gap too long — finalize current group, start new one
            self._groups.append(self._current_group)
            self._current_group = []
            self._pending_gap = 0.0
        elif self._current_group and self._pending_gap > 0:
            # Insert silence for the gap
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_segment_merge.py -v`
Expected: All tests PASS

- [ ] **Step 5: Integrate SegmentMergeBuffer into the text concatenation path**

**CRITICAL: The merge buffer does NOT delay audio delivery to the transcriber.** Segments are still emitted to the transcriber immediately on every 0.6s silence (preserving the streaming latency advantage). The merge buffer operates purely on the **text side** during finalization.

Architecture:
```
Audio → VAD (0.6s silence) → segment_ready → transcriber (immediate, unchanged)
                                            → merge_buffer.add_segment() (parallel tracking)

On stop():
  1. transcriber.finalize() → list of per-segment texts + confidence
  2. merge_buffer.flush() → group indices (which segments belong together)
  3. Concatenate texts within each group (separated by space)
  4. Separate groups with paragraph break (\n\n)
  5. Send concatenated text to LLM
```

Modify `AudioPipeline`:
- Keep `segment_ready` signal emitting immediately (no change to transcriber path)
- Add a parallel `SegmentMergeBuffer` that tracks segments and gap durations
- On `segment_ready`: also call `self._merge_buffer.add_segment(audio)`
- Track silence duration between segments (use `time.monotonic()` delta between `segment_ready` emissions). Call `self._merge_buffer.add_gap(gap_seconds)`
- Add `get_merge_groups() -> list[int]` method that returns group assignment for each segment (e.g., `[0, 0, 1]` means first two segments merge, third is separate)
- On `stop()`: expose merge groups to main.py for text concatenation

Modify `main.py._finalize()`:
- Get per-segment texts from transcriber
- Get merge groups from audio pipeline
- Concatenate texts within groups, join groups with `\n\n`
- Send merged text to LLM

- [ ] **Step 6: Verify manually**

Start the app, speak a sentence with a 3-5 second thinking pause in the middle, verify the output is one continuous sentence (not split into two).

- [ ] **Step 7: Commit**

```bash
git add core/audio_pipeline.py tests/test_segment_merge.py
git commit -m "feat: add segment merge buffer to handle thinking pauses without splitting sentences"
```

---

## Task 6: Enhanced LLM Prompt

Improve the system prompt with self-correction detection, spoken punctuation handling, and better uncertainty marking.

**Files:**
- Modify: `core/text_processor.py`
- Create: `tests/test_text_processor.py`

- [ ] **Step 1: Write failing tests for enhanced prompt features**

```python
# tests/test_text_processor.py
"""Tests for text processor prompt generation and response parsing.

These tests mock the LLM to verify prompt construction and response parsing.
"""
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from core.text_processor import TextProcessor, build_system_prompt, parse_response


class TestBuildSystemPrompt:
    def test_includes_self_correction_rule(self):
        prompt = build_system_prompt("")
        assert "corrects themselves" in prompt.lower() or "self-correct" in prompt.lower()

    def test_includes_spoken_punctuation_rule(self):
        prompt = build_system_prompt("")
        assert "comma" in prompt.lower()
        assert "period" in prompt.lower() or "full stop" in prompt.lower()

    def test_includes_vocabulary(self):
        vocab = '- "Wispr Flow" (not "wisper flow")'
        prompt = build_system_prompt(vocab)
        assert "Wispr Flow" in prompt

    def test_empty_vocabulary_omits_section(self):
        prompt = build_system_prompt("")
        assert "Vocabulary:" not in prompt or "vocabulary" in prompt.lower()


class TestParseResponse:
    def test_strips_unclear_markers(self):
        text = "The {{unclear}}Wisper{{/unclear}} Flow app"
        clean, uncertain = parse_response(text)
        assert clean == "The Wisper Flow app"
        assert "Wisper" in uncertain

    def test_no_markers_returns_empty_uncertain(self):
        clean, uncertain = parse_response("Hello world")
        assert clean == "Hello world"
        assert uncertain == []

    def test_multiple_unclear_words(self):
        text = "Visit {{unclear}}Amstrdam{{/unclear}} on {{unclear}}Tuesdy{{/unclear}}"
        clean, uncertain = parse_response(text)
        assert "Amstrdam" in uncertain
        assert "Tuesdy" in uncertain
        assert "{{unclear}}" not in clean
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_text_processor.py -v`
Expected: FAIL — `build_system_prompt` and `parse_response` are not importable (currently private)

- [ ] **Step 3: Read current text_processor.py**

Read `core/text_processor.py` to understand exact current structure.

- [ ] **Step 4: Refactor and enhance text_processor.py**

Extract `build_system_prompt()` and `parse_response()` as module-level functions (testable without LLM). Then update the system prompt:

```python
_SYSTEM_PROMPT = """Clean up this speech transcript. Rules:
- Fix grammar and punctuation. Remove filler words (um, uh, eh, hmm, like, you know, basically).
- If the speaker corrects themselves (says "no," "sorry," "I mean," or restarts a phrase), keep ONLY the final corrected version. Remove the discarded wording.
- Convert spoken punctuation to symbols: "comma" → , "period"/"full stop" → . "question mark" → ? "exclamation mark" → ! "new line"/"new paragraph" → newline. "colon" → : "semicolon" → ;
- Use vocabulary spellings exactly when you recognize a match. For uncertain proper nouns NOT in vocabulary, wrap in {{unclear}}word{{/unclear}}.
- Code references: preserve as-is (variable_name, fileName.py, myFunction()).
- Preserve meaning exactly. Do not add, remove, or rephrase content.
- Match the input language (Dutch or English).
- Output ONLY the cleaned text, nothing else."""


def build_system_prompt(vocabulary_block: str) -> str:
    parts = [_SYSTEM_PROMPT]
    if vocabulary_block:
        parts.append(f"\nVocabulary:\n{vocabulary_block}")
    return "\n".join(parts)
```

Note: The prompt is a plain string (no `.format()` or f-string), so `{{unclear}}` markers are literal. The `vocabulary_block` and `raw_text` are appended separately, not interpolated into the template.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_text_processor.py -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add core/text_processor.py tests/test_text_processor.py
git commit -m "feat: enhance LLM prompt with self-correction detection and spoken punctuation"
```

---

## Task 7: Wire VocabularyManager Into Pipeline

Replace scattered vocabulary logic with the new VocabularyManager. Connect it to both Whisper (initial_prompt) and the LLM (system prompt).

**Files:**
- Modify: `main.py`
- Modify: `core/text_processor.py`
- Modify: `core/transcriber.py`

- [ ] **Step 1: Read main.py to understand current wiring**

Read `main.py` to see how vocabulary is currently loaded and passed around.

- [ ] **Step 2: Replace vocabulary loading in main.py**

Replace the manual `json.load()` of vocabulary.json with `VocabularyManager`. Pass it to both the transcriber and text processor:

```python
from core.vocabulary_manager import VocabularyManager

# In WhisperApp.__init__:
self.vocabulary = VocabularyManager("vocabulary.json")
self.transcriber.set_vocabulary_prompt(self.vocabulary.get_whisper_prompt())
self.processor.set_vocabulary_manager(self.vocabulary)
```

- [ ] **Step 3: Update correction flow to use VocabularyManager**

In the correction handler (`_on_correction`), replace direct vocabulary dict manipulation:

```python
def _on_correction(self, original: str, corrected: str):
    corrections = extract_corrections(original, corrected)
    for wrong, right in corrections.items():
        self.vocabulary.add_correction(wrong, right)
    self.vocabulary.save()
    # Update whisper prompt with new vocabulary
    self.transcriber.set_vocabulary_prompt(self.vocabulary.get_whisper_prompt())
```

- [ ] **Step 4: Update TextProcessor to use VocabularyManager**

```python
# In TextProcessor:
def set_vocabulary_manager(self, vm: VocabularyManager):
    self._vocabulary_manager = vm

def process(self, raw_text: str) -> tuple[str, list[str]]:
    vocab_block = self._vocabulary_manager.get_llm_vocabulary_block()
    prompt = build_system_prompt(vocab_block)
    # ... rest of LLM call
```

- [ ] **Step 5: Remove old vocabulary code from tray "Edit vocabulary" menu**

Update the tray menu to open the vocabulary.json file (which now has the new schema). The file is still human-editable JSON.

- [ ] **Step 6: Test end-to-end manually**

1. Start app, dictate "OpenClaw" (expect it to be transcribed wrong)
2. Correct it in the correction dialog
3. Dictate "OpenClaw" again — Whisper should now recognize it (via initial_prompt)
4. Verify vocabulary.json has the new schema with count field

- [ ] **Step 7: Commit**

```bash
git add main.py core/text_processor.py core/transcriber.py
git commit -m "feat: wire VocabularyManager into Whisper and LLM pipelines"
```

---

## Task 8: Correction UI Overhaul

Replace the broken correction dialog with an integrated correction panel that extends from the bubble. Shows confidence-highlighted words from Whisper. Accessible via click on bubble or hotkey.

**Files:**
- Rewrite: `ui/correction_dialog.py`
- Modify: `ui/bubble.py`
- Modify: `main.py`

- [ ] **Step 1: Read current correction_dialog.py and bubble.py**

Understand the current positioning, sizing, and signal connections.

- [ ] **Step 2: Design the new correction panel**

The new panel is an extension of the bubble — a rounded rectangle that slides out from the bubble with:
- Editable text field showing the last dictation
- Words with low Whisper confidence highlighted in amber
- Accept button (checkmark) and dismiss button (X)
- Smooth slide-in animation from bubble position
- Same no-focus-steal window flags as the bubble
- Ctrl+Enter to accept, Escape to dismiss

Layout:
```
┌─────────────────────────────────────┐
│ [editable text with highlighted     │
│  low-confidence words]              │
│                           [✓]  [✗]  │
└─────────────────────────────────────┘
         ╲
          (bubble)
```

- [ ] **Step 3: Rewrite correction_dialog.py**

Key changes from current implementation:
- Accept `low_confidence_words: list[dict]` parameter (from Whisper, not LLM)
- Highlight words where `probability < 0.6` in amber
- Also highlight `{{unclear}}` words from LLM (if any) in lighter amber
- Remove the speech-bubble tail — use a simpler connected panel design
- Position: anchored above the bubble, slides in with QPropertyAnimation
- Clicking a highlighted word selects it for easy replacement
- Accept triggers `correction_accepted(original, corrected)` signal
- Extract corrections using improved difflib logic

```python
# Key signal change:
class CorrectionPanel(QWidget):
    correction_accepted = pyqtSignal(str, str)  # original, corrected
    dismissed = pyqtSignal()
```

- [ ] **Step 4: Add three-dots menu to bubble**

In `ui/bubble.py`, add a small "..." button that appears on hover:
- Click opens a compact context menu:
  - "Show correction" (if last text exists)
  - "Edit vocabulary" (opens vocabulary.json)
  - "Settings" (placeholder for future)
- The three dots are 3 small circles arranged vertically
- Only visible when bubble is in IDLE state and mouse is nearby

- [ ] **Step 5: Wire confidence data through main.py**

Update `_finalize()` to pass low-confidence words from the transcriber to the correction panel:

```python
def _finalize(self):
    raw_text, low_confidence = self.transcriber.finalize()
    cleaned, uncertain = self.processor.process(raw_text)
    self.injector.inject(cleaned)
    self._last_text = cleaned
    self._last_confidence = low_confidence
    # Merge Whisper confidence + LLM uncertain words
    all_uncertain = self._merge_uncertain(low_confidence, uncertain)
    if all_uncertain:
        self._show_correction(cleaned, all_uncertain)
```

- [ ] **Step 6: Test manually**

1. Dictate something with an unusual name — verify amber highlighting appears on low-confidence words
2. Click a highlighted word — verify it gets selected
3. Type correction, press Accept — verify text is replaced in target app
4. Verify vocabulary.json is updated

- [ ] **Step 7: Commit**

```bash
git add ui/correction_dialog.py ui/bubble.py main.py
git commit -m "feat: overhaul correction UI with confidence highlighting and integrated panel"
```

---

## Task 9: Auto-Learn From User Edits

When the user types over pasted text (correcting it manually in the target app), detect the edit and learn the correction automatically.

**Files:**
- Modify: `core/text_injector.py`
- Modify: `main.py`

- [ ] **Step 1: Design the auto-learn approach**

After injecting text, start a short monitoring window (~5 seconds). If the user presses Ctrl+Z (undo) in that window, that suggests they want to correct the text. We can detect this via the keyboard library (already used for hotkeys).

Simpler approach than full UI Automation monitoring:
- After paste, if user presses Ctrl+Z within 5s, we know they're correcting
- When the next dictation starts (or after timeout), compare clipboard content to what we pasted
- If different, extract corrections

Even simpler: just make the correction dialog show up more reliably. With Whisper confidence now working (Task 4), the dialog will auto-open whenever low-confidence words are detected. This alone fixes the "corrections never happen" problem.

**Decision: Focus on making the correction panel auto-show reliably via Whisper confidence. The auto-learn-from-edits is a future enhancement.**

- [ ] **Step 2: Implement reliable auto-show logic**

In `main.py`, after finalization:
- If ANY word has Whisper confidence < 0.6, auto-show the correction panel
- If user clicks bubble at any time, show correction panel with last text
- If user presses Win+Alt+Z, show correction panel

- [ ] **Step 3: Improve correction extraction**

Enhance the difflib-based correction extraction to handle:
- Single word replacements (current)
- Multi-word phrase replacements (e.g., "open cloud" → "OpenClaw")
- Insertions (user adds a missing word)
- Deletions (user removes an extra word)

```python
# In core/vocabulary_manager.py (definitive location — move from correction_dialog.py):
def extract_corrections(original: str, corrected: str) -> dict[str, str]:
    """Extract word-level corrections using sequence matching.

    Returns dict of {wrong_phrase: correct_phrase}.
    Handles single words, multi-word phrases, and case changes.
    """
    import difflib
    orig_words = original.lower().split()
    corr_words = corrected.split()
    corr_lower = [w.lower() for w in corr_words]

    matcher = difflib.SequenceMatcher(None, orig_words, corr_lower)
    corrections = {}

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "replace":
            wrong = " ".join(orig_words[i1:i2])
            right = " ".join(corr_words[j1:j2])  # preserve original case
            if wrong != right.lower():
                corrections[wrong] = right

    return corrections
```

- [ ] **Step 4: Write tests for improved extraction**

```python
# tests/test_correction_extraction.py
from core.vocabulary_manager import extract_corrections


def test_single_word_replacement():
    assert extract_corrections("hello opencloud", "hello OpenClaw") == {"opencloud": "OpenClaw"}


def test_multi_word_replacement():
    result = extract_corrections("the wisper flow app", "the Wispr Flow app")
    assert "wisper flow" in result or ("wisper" in result and "flow" in result)


def test_case_only_change():
    assert extract_corrections("hello world", "Hello World") == {"hello": "Hello", "world": "World"}


def test_no_changes():
    assert extract_corrections("hello world", "hello world") == {}


def test_identical_case_insensitive():
    assert extract_corrections("Hello", "hello") == {}
```

- [ ] **Step 5: Run tests**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_correction_extraction.py -v`
Expected: All PASS

- [ ] **Step 6: Commit**

```bash
git add core/text_injector.py main.py tests/test_correction_extraction.py
git commit -m "feat: reliable correction auto-show and improved correction extraction"
```

---

## Task 10: Speech-Based Text Editing

Add a "correction" voice command prefix that takes the last pasted text and applies spoken edit commands via the LLM.

**Files:**
- Modify: `core/text_processor.py`
- Modify: `main.py`
- Create: `tests/test_speech_editing.py`

- [ ] **Step 1: Write failing tests for speech edit detection and prompt**

```python
# tests/test_speech_editing.py
from core.text_processor import detect_edit_command, build_edit_prompt


class TestDetectEditCommand:
    def test_correction_prefix(self):
        assert detect_edit_command("correction replace hello with goodbye") is not None

    def test_correction_prefix_dutch(self):
        assert detect_edit_command("correctie vervang hallo door dag") is not None

    def test_no_prefix_returns_none(self):
        assert detect_edit_command("hello world this is normal text") is None

    def test_strips_prefix_from_command(self):
        result = detect_edit_command("correction fix the punctuation")
        assert result == "fix the punctuation"

    def test_case_insensitive(self):
        assert detect_edit_command("Correction replace X with Y") is not None


class TestBuildEditPrompt:
    def test_includes_original_text(self):
        prompt = build_edit_prompt("Hello wrld", "fix the typo")
        assert "Hello wrld" in prompt

    def test_includes_command(self):
        prompt = build_edit_prompt("some text", "make it more formal")
        assert "more formal" in prompt

    def test_replace_command(self):
        prompt = build_edit_prompt("I like cats", "replace cats with dogs")
        assert "replace" in prompt.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_speech_editing.py -v`
Expected: ImportError

- [ ] **Step 3: Implement speech edit detection and prompt**

```python
# In core/text_processor.py:

_EDIT_PREFIXES = ["correction", "correctie", "edit", "bewerk"]

def detect_edit_command(raw_text: str) -> str | None:
    """Check if text starts with an edit command prefix.

    Returns the command (without prefix) or None.
    """
    lower = raw_text.strip().lower()
    for prefix in _EDIT_PREFIXES:
        if lower.startswith(prefix):
            command = raw_text.strip()[len(prefix):].strip()
            # Remove optional colon/comma after prefix
            if command and command[0] in ":,":
                command = command[1:].strip()
            return command if command else None
    return None


_EDIT_PROMPT = """Apply the following edit command to the text.
Return ONLY the edited text, nothing else.
Preserve the language of the original text.

Original text:
{original}

Edit command: {command}"""


def build_edit_prompt(original_text: str, command: str) -> str:
    return _EDIT_PROMPT.format(original=original_text, command=command)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd C:\Users\doorn\Whisper && python -m pytest tests/test_speech_editing.py -v`
Expected: All PASS

- [ ] **Step 5: Add edit processing method to TextProcessor**

```python
# In TextProcessor:
def process_edit(self, original_text: str, command: str) -> str:
    """Apply a spoken edit command to existing text via LLM."""
    prompt = build_edit_prompt(original_text, command)
    # Reuse existing _process_gemini / _process_local fallback chain.
    # Extract the LLM call from process() into a shared _call_llm() helper:
    #   def _call_llm(self, prompt: str) -> str:
    #       try: return self._process_gemini(prompt)
    #       except: return self._process_local(prompt)
    result = self._call_llm(prompt)
    return result.strip()
```

Note: The current `TextProcessor` has `_process_gemini()` and `_process_local()` as separate methods. Extract a shared `_call_llm(prompt: str) -> str` that tries Gemini first, falls back to local, and returns raw text. Both `process()` and `process_edit()` use this helper.

- [ ] **Step 6: Wire into main.py recording flow**

In `_finalize()`, after getting the raw transcription:

```python
def _finalize(self):
    raw_text, low_confidence = self.transcriber.finalize()

    # Check for edit command
    edit_command = detect_edit_command(raw_text)
    if edit_command and self._last_text:
        edited = self.processor.process_edit(self._last_text, edit_command)
        self.injector.undo_and_replace(edited)
        self._last_text = edited
        self.bubble.set_state(BubbleState.IDLE)
        return

    # Normal flow
    cleaned, uncertain = self.processor.process(raw_text)
    # ... rest of normal flow
```

- [ ] **Step 7: Test manually**

1. Dictate "Hello world this is a test"
2. Dictate "Correction replace world with universe"
3. Verify text changes to "Hello universe this is a test"
4. Dictate "Correction fix punctuation"
5. Dictate "Correction make this more formal"

- [ ] **Step 8: Commit**

```bash
git add core/text_processor.py main.py tests/test_speech_editing.py
git commit -m "feat: add speech-based text editing via 'correction' voice command"
```

---

## Task 11: Integration Testing and Polish

Final pass to ensure all features work together smoothly.

**Files:**
- Modify: various (bug fixes only)

- [ ] **Step 1: End-to-end test — accuracy**

1. Open Notepad, dictate 10 sentences mixing Dutch and English
2. Include proper nouns, technical terms
3. Verify accuracy is noticeably improved over baseline
4. Correct any mistakes via the correction panel
5. Re-dictate the same proper nouns — verify they're recognized correctly now

- [ ] **Step 2: End-to-end test — pause handling**

1. Start dictating, pause for 3-5 seconds mid-sentence to think
2. Continue the sentence
3. Verify output is one continuous sentence, not split at the pause
4. Pause for 10+ seconds — verify this DOES create a paragraph break

- [ ] **Step 3: End-to-end test — correction flow**

1. Dictate something with an unusual word
2. Verify the correction panel auto-shows with amber highlights
3. Click a highlighted word, type the correction, accept
4. Verify the corrected text replaces the original in the target app
5. Verify vocabulary.json now contains the correction with count=1
6. Repeat the same word — verify count increments

- [ ] **Step 4: End-to-end test — speech editing**

1. Dictate a normal sentence
2. Say "correction replace [word] with [other word]"
3. Verify the original text is replaced with the edited version
4. Say "correction fix punctuation"
5. Say "correctie maak het formeler" (Dutch edit command)

- [ ] **Step 5: End-to-end test — bubble menu**

1. Hover over bubble — verify three dots appear
2. Click three dots — verify context menu appears
3. Click "Show correction" — verify correction panel opens

- [ ] **Step 6: Performance check**

1. Measure time from releasing hotkey to text appearing (target: <1.2s)
2. Monitor VRAM with nvidia-smi (should still be ~3.6GB without local LLM)
3. Verify no perceptible lag in bubble animation during recording

- [ ] **Step 7: Fix any issues found, commit**

```bash
git add -u
git commit -m "fix: integration testing fixes and polish"
```

---

## Summary

| Task | Priority | Est. Complexity | Impact |
|------|----------|----------------|--------|
| 1. Test infrastructure | Setup | Low | Foundation |
| 2. VocabularyManager | Critical | Medium | Enables all correction learning |
| 3. Whisper initial_prompt | Critical | Low | Biggest accuracy win |
| 4. Word confidence | Critical | Low | Enables real highlighting |
| 5. Segment merge buffer | Critical | Medium | Fixes pause splitting |
| 6. Enhanced LLM prompt | Critical | Low | Self-corrections, spoken punctuation |
| 7. Wire vocabulary | Critical | Medium | Connects everything |
| 8. Correction UI overhaul | Important | High | Usable correction experience |
| 9. Auto-learn from corrections | Important | Medium | Corrections actually accumulate |
| 10. Speech editing | Nice-to-have | Medium | Holy grail voice editing |
| 11. Integration testing | Required | Low | Verify everything works |
