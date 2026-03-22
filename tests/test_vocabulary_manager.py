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
        assert vm.get_terms() == []
        assert path.exists()
        data = json.loads(path.read_text())
        assert data == {"corrections": {}, "terms": []}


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
