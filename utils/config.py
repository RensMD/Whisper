import json
import os
import sys

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_APP_NAME = "WhisperDictation"

_DEFAULTS = {
    "gemini_api_key": "",
    "microphone": None,
    "launch_at_login": False,
}


def get_app_storage_dir() -> str:
    override = os.environ.get("WHISPER_USER_DIR")
    if override:
        path = override
    elif getattr(sys, "frozen", False):
        base = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA") or _BASE_DIR
        path = os.path.join(base, _APP_NAME)
    else:
        path = _BASE_DIR

    os.makedirs(path, exist_ok=True)
    return path


def get_config_path() -> str:
    return os.path.join(get_app_storage_dir(), "config.json")


def get_vocabulary_path() -> str:
    return os.path.join(get_app_storage_dir(), "vocabulary.json")


def load_config() -> dict:
    config_path = get_config_path()
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {**_DEFAULTS, **data}
    return dict(_DEFAULTS)


def save_config(config: dict) -> None:
    with open(get_config_path(), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def load_vocabulary() -> dict:
    vocab_path = get_vocabulary_path()
    if os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"corrections": {}}


def save_vocabulary(vocab: dict) -> None:
    with open(get_vocabulary_path(), "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=4, ensure_ascii=False)
