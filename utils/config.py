import json
import os

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_PATH = os.path.join(_BASE_DIR, "config.json")
_VOCAB_PATH = os.path.join(_BASE_DIR, "vocabulary.json")

_DEFAULTS = {
    "gemini_api_key": "",
    "microphone": None,
    "launch_at_login": False,
}


def load_config() -> dict:
    if os.path.exists(_CONFIG_PATH):
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {**_DEFAULTS, **data}
    return dict(_DEFAULTS)


def save_config(config: dict) -> None:
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def load_vocabulary() -> dict:
    if os.path.exists(_VOCAB_PATH):
        with open(_VOCAB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"corrections": {}}


def save_vocabulary(vocab: dict) -> None:
    with open(_VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=4, ensure_ascii=False)
