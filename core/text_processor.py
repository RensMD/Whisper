import logging
import re

from google import genai

log = logging.getLogger(__name__)


_UNCLEAR_RE = re.compile(r"\{\{unclear\}\}(.+?)\{\{/unclear\}\}")

_SYSTEM_PROMPT = """Clean up this speech transcript. Rules:
- Fix grammar and punctuation. Remove filler words (um, uh, eh, hmm, like, you know, basically).
- If the speaker corrects themselves (says "no," "sorry," "I mean," or restarts a phrase), keep ONLY the final corrected version. Remove the discarded wording.
- Convert spoken punctuation to symbols: "comma" → , "period"/"full stop" → . "question mark" → ? "exclamation mark" → ! "new line"/"new paragraph" → newline. "colon" → : "semicolon" → ;
- Use vocabulary spellings exactly when you recognize a match. For uncertain proper nouns NOT in vocabulary, wrap in {{unclear}}word{{/unclear}}.
- Code references: preserve as-is (variable_name, fileName.py, myFunction()).
- Preserve meaning exactly. Do not add, remove, or rephrase content.
- Match the input language (Dutch or English).
- Output ONLY the cleaned text, nothing else."""


def build_system_prompt(vocabulary_block: str) -> str:
    """Build the full system prompt, optionally appending a vocabulary block."""
    parts = [_SYSTEM_PROMPT]
    if vocabulary_block:
        parts.append(f"\nVocabulary:\n{vocabulary_block}")
    return "\n".join(parts)


def parse_response(text: str) -> tuple[str, list[str]]:
    """Parse LLM response, extracting unclear markers.

    Returns (cleaned_text, list_of_uncertain_words).
    """
    uncertain = _UNCLEAR_RE.findall(text)
    clean = _UNCLEAR_RE.sub(r"\1", text)
    return clean.strip(), uncertain


class TextProcessor:
    """LLM post-processing: Gemini primary, local Qwen3-4B fallback."""

    def __init__(self, api_key: str, vocabulary: dict | None = None):
        self._vocabulary = vocabulary or {}
        self._vocabulary_manager = None
        self._gemini_client = None
        self._local_llm = None
        if api_key:
            self._gemini_client = genai.Client(api_key=api_key)

    def set_vocabulary_manager(self, vm) -> None:
        """Use a VocabularyManager for prompt generation."""
        self._vocabulary_manager = vm

    def process(self, raw_text: str) -> tuple[str, list[str]]:
        """Clean raw transcript. Returns (cleaned_text, uncertain_words)."""
        if not raw_text.strip():
            return "", []
        try:
            if self._gemini_client:
                return self._process_gemini(raw_text)
        except Exception as e:
            log.warning("Gemini failed: %s", e)
        try:
            return self._process_local(raw_text)
        except Exception as e:
            log.warning("Local LLM failed: %s", e)
        return raw_text.strip(), []

    def update_vocabulary(self, vocabulary: dict) -> None:
        self._vocabulary = vocabulary

    # -- private --

    def _build_prompt(self, raw_text: str) -> str:
        if self._vocabulary_manager:
            vocab_block = self._vocabulary_manager.get_llm_vocabulary_block()
        else:
            # Fallback: old dict-based approach
            corrections = self._vocabulary.get("corrections", {})
            if corrections:
                lines = [f'- "{v}" (not "{k}")' for k, v in corrections.items()]
                vocab_block = "\n".join(lines)
            else:
                vocab_block = ""
        system = build_system_prompt(vocab_block)
        return f"{system}\n\nTranscript: {raw_text}"

    def _process_gemini(self, raw_text: str) -> tuple[str, list[str]]:
        prompt = self._build_prompt(raw_text)
        response = self._gemini_client.models.generate_content(
            model="gemini-2.5-flash-lite", contents=prompt
        )
        return parse_response(response.text)

    def _process_local(self, raw_text: str) -> tuple[str, list[str]]:
        if self._local_llm is None:
            self._local_llm = _load_local_llm()
        prompt = self._build_prompt(raw_text)
        response = self._local_llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        text = response["choices"][0]["message"]["content"]
        return parse_response(text)


def _load_local_llm():
    from llama_cpp import Llama

    return Llama(
        model_path="models/qwen3-4b-q4_k_m.gguf",
        n_ctx=2048,
        n_gpu_layers=-1,
    )
