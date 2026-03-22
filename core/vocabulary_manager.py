"""Centralized vocabulary management with confidence tracking and prompt generation."""

import difflib
import json
import os
from threading import Lock

_DEFAULT_VOCABULARY = {
    "corrections": {},
    "terms": [],
}


def extract_corrections(original: str, corrected: str) -> dict[str, str]:
    """Extract word-level corrections using sequence matching.

    Returns dict of {wrong_phrase: correct_phrase}.
    Handles single words, multi-word phrases, and case changes.
    """
    orig_words = original.split()
    orig_lower = [w.lower() for w in orig_words]
    corr_words = corrected.split()
    corr_lower = [w.lower() for w in corr_words]

    matcher = difflib.SequenceMatcher(None, orig_lower, corr_lower)
    corrections = {}

    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "replace":
            wrong = " ".join(orig_lower[i1:i2])
            right = " ".join(corr_words[j1:j2])  # preserve corrected case
            if wrong != right.lower():
                corrections[wrong] = right
        elif op == "equal":
            # Detect case-only changes (lowered forms match, but original case differs)
            for k, m in zip(range(i1, i2), range(j1, j2)):
                if orig_words[k] != corr_words[m] and corr_words[m] != corr_lower[m]:
                    # Only learn if corrected form is intentionally cased (not just lowercase)
                    corrections[orig_lower[k]] = corr_words[m]

    return corrections


class VocabularyManager:
    def __init__(self, path: str):
        self._path = path
        self._lock = Lock()
        self._corrections: dict[str, dict] = {}  # key -> {"correct": str, "count": int}
        self._terms: list[str] = []
        self._ensure_exists()
        self._load()

    def _ensure_exists(self):
        directory = os.path.dirname(self._path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        if os.path.exists(self._path):
            return
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(_DEFAULT_VOCABULARY, f, indent=2, ensure_ascii=False)
        except OSError:
            pass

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
        Formatted as natural context to avoid confusing the model.
        """
        with self._lock:
            words = set()
            for entry in self._corrections.values():
                words.add(entry["correct"])
            for term in self._terms:
                words.add(term)
        if not words:
            return ""
        terms = ", ".join(sorted(words))
        return f"Terms that may appear: {terms}."

    def get_llm_vocabulary_block(self) -> str:
        """Generate vocabulary block for LLM system prompt."""
        with self._lock:
            lines = []
            for wrong, entry in self._corrections.items():
                lines.append(f'- "{entry["correct"]}" (not "{wrong}")')
            for term in self._terms:
                lines.append(f'- "{term}"')
        if not lines:
            return ""
        return "\n".join(lines)
