"""Tests for text processor prompt generation and response parsing."""
import pytest
from core.text_processor import build_system_prompt, parse_response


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
        assert "Vocabulary:" not in prompt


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
