"""Tests for transcriber initial_prompt chaining."""
import numpy as np
import pytest
from unittest.mock import MagicMock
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
    """1 second of silence as float32 numpy array."""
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
        t._transcribe_segment(fake_audio)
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
        t.start_session()
        t._transcribe_segment(fake_audio)

        call_kwargs = mock_whisper_model.transcribe.call_args
        prompt = call_kwargs.kwargs.get("initial_prompt") or call_kwargs[1].get("initial_prompt", "")
        assert prompt.count("Hello world") <= 1

    def test_no_vocabulary_prompt_still_works(self, mock_whisper_model, fake_audio):
        t = Transcriber(mock_whisper_model)
        t.start_session()
        t._transcribe_segment(fake_audio)
        mock_whisper_model.transcribe.assert_called_once()

    def test_session_prompt_is_included(self, mock_whisper_model, fake_audio):
        t = Transcriber(mock_whisper_model)
        t.start_session(session_prompt="Selected context words")
        t._transcribe_segment(fake_audio)

        call_kwargs = mock_whisper_model.transcribe.call_args
        prompt = call_kwargs.kwargs.get("initial_prompt") or call_kwargs[1].get("initial_prompt")
        assert "Selected context words" in prompt

    def test_finalize_returns_tuple(self, mock_whisper_model, fake_audio):
        """finalize() should return (text, confidence_data)."""
        t = Transcriber(mock_whisper_model)
        t.start_session()
        t._transcribe_segment(fake_audio)
        # Stop the worker
        t._running = False
        if t._worker:
            t._queue.put(None)
            t._worker.join(timeout=5)
        result = t.finalize()
        assert isinstance(result, tuple)
        assert len(result) == 2
        text, confidence = result
        assert isinstance(text, str)
        assert isinstance(confidence, list)


# Append to existing tests/test_transcriber.py

CONFIDENCE_THRESHOLD = 0.6  # match the constant in transcriber.py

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
        assert len(low_confidence) == 0

    def test_no_words_returns_empty_confidence(self, mock_whisper_model):
        segment = MagicMock()
        segment.text = " Hello"
        segment.words = []
        mock_whisper_model.transcribe.return_value = ([segment], MagicMock(language="en"))

        t = Transcriber(mock_whisper_model)
        t.start_session()
        _, low_confidence = t._transcribe_segment(np.zeros(16000, dtype=np.float32))
        assert low_confidence == []


class TestHallucinationGuard:
    def test_rejects_text_with_implausible_word_density(self, mock_whisper_model):
        segment = MagicMock()
        segment.text = " one two three four five six seven"
        segment.words = []
        mock_whisper_model.transcribe.return_value = ([segment], MagicMock(language="en"))

        t = Transcriber(mock_whisper_model)
        t.start_session()
        text, low_confidence = t._transcribe_segment(np.zeros(16000, dtype=np.float32))

        assert text == ""
        assert low_confidence == []
