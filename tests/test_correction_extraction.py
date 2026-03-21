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
