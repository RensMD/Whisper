"""Tests for speech-based text editing (edit command detection and prompt building)."""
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

    def test_edit_prefix(self):
        result = detect_edit_command("edit make it shorter")
        assert result == "make it shorter"

    def test_bewerk_prefix(self):
        result = detect_edit_command("bewerk maak het korter")
        assert result == "maak het korter"

    def test_colon_separator(self):
        result = detect_edit_command("correction: fix the typo")
        assert result == "fix the typo"

    def test_comma_separator(self):
        result = detect_edit_command("correction, fix the typo")
        assert result == "fix the typo"

    def test_prefix_only_returns_none(self):
        assert detect_edit_command("correction") is None

    def test_empty_string_returns_none(self):
        assert detect_edit_command("") is None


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
