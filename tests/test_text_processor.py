"""Tests for text processor prompt generation and response parsing."""
from core.text_processor import TextProcessor, build_system_prompt, parse_response


class _StubProcessor(TextProcessor):
    def __init__(self, result: str):
        super().__init__(api_key="")
        self._result = result

    def _call_llm(self, prompt: str) -> str:
        return self._result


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

    def test_includes_selection_context(self):
        prompt = build_system_prompt("", selection_context="Acme Roadrunner 2000")
        assert "Selected text in the target app" in prompt
        assert "Acme Roadrunner 2000" in prompt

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

    def test_preserves_single_leading_space_for_sentence_continuation(self):
        clean, uncertain = parse_response(" Hello world.")
        assert clean == " Hello world."
        assert uncertain == []

    def test_keeps_isolated_newline_output(self):
        clean, uncertain = parse_response("\n")
        assert clean == "\n"
        assert uncertain == []

    def test_collapses_padded_newline_to_single_newline(self):
        clean, uncertain = parse_response(" \n ")
        assert clean == "\n"
        assert uncertain == []


class TestTextProcessorBehavior:
    def test_process_handles_literal_new_line_without_llm(self):
        processor = TextProcessor(api_key="")

        clean, uncertain = processor.process("new line")

        assert clean == "\n"
        assert uncertain == []

    def test_process_preserves_boundary_space_from_model_output(self):
        processor = _StubProcessor(" Hello world.")

        clean, uncertain = processor.process("hello world")

        assert clean == " Hello world."
        assert uncertain == []
