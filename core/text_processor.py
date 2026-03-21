import logging
import re

from google import genai

log = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
Clean up this speech transcript. Rules:
- Fix grammar/punctuation, remove fillers (um, uh, eh, hmm)
- Use vocabulary spellings exactly. For uncertain proper nouns NOT in vocabulary, wrap in {{unclear}}word{{/unclear}}
- Code references: format as-is (variable_name, fileName.py, myFunction())
- Preserve meaning exactly. Do not add or remove content.
- Match the input language (Dutch or English)
- Output ONLY the cleaned text, nothing else"""

_UNCLEAR_RE = re.compile(r"\{\{unclear\}\}(.+?)\{\{/unclear\}\}")


class TextProcessor:
    """LLM post-processing: Gemini primary, local Qwen3-4B fallback."""

    def __init__(self, api_key: str, vocabulary: dict):
        self._vocabulary = vocabulary
        self._gemini_client = None
        self._local_llm = None
        if api_key:
            self._gemini_client = genai.Client(api_key=api_key)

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
        corrections = self._vocabulary.get("corrections", {})
        if corrections:
            lines = [f'- "{v}" (not "{k}")' for k, v in corrections.items()]
            vocab_str = "\n".join(lines)
        else:
            vocab_str = "None yet."
        return f"{_SYSTEM_PROMPT}\n\nVocabulary:\n{vocab_str}\n\nTranscript: {raw_text}"

    def _process_gemini(self, raw_text: str) -> tuple[str, list[str]]:
        prompt = self._build_prompt(raw_text)
        response = self._gemini_client.models.generate_content(
            model="gemini-2.5-flash-lite", contents=prompt
        )
        return _parse_response(response.text)

    def _process_local(self, raw_text: str) -> tuple[str, list[str]]:
        if self._local_llm is None:
            self._local_llm = _load_local_llm()
        prompt = self._build_prompt(raw_text)
        response = self._local_llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        text = response["choices"][0]["message"]["content"]
        return _parse_response(text)


def _load_local_llm():
    from llama_cpp import Llama

    return Llama(
        model_path="models/qwen3-4b-q4_k_m.gguf",
        n_ctx=2048,
        n_gpu_layers=-1,
    )


def _parse_response(text: str) -> tuple[str, list[str]]:
    uncertain = _UNCLEAR_RE.findall(text)
    clean = _UNCLEAR_RE.sub(r"\1", text)
    return clean.strip(), uncertain
