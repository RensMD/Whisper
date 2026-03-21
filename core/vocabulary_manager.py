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
