import logging
import re

from google import genai

log = logging.getLogger(__name__)

_EDIT_PREFIXES = ["correction", "correctie", "edit", "bewerk"]

_EDIT_PROMPT = """Apply the following edit command to the text.
Return ONLY the edited text, nothing else.
Preserve the language of the original text.
Preserve all content outside the requested edit.
Do not remove neighboring sentence fragments or unrelated text.
Keep spacing clean at the edit boundary. Never introduce double spaces.

Original text:
{original}

Edit command: {command}"""


def detect_edit_command(raw_text: str) -> str | None:
    """Check if text starts with an edit command prefix.

    Returns the command (without prefix) or None.
    """
    lower = raw_text.strip().lower()
    for prefix in _EDIT_PREFIXES:
        if lower.startswith(prefix):
            command = raw_text.strip()[len(prefix):].strip()
            if command and command[0] in ":,":
                command = command[1:].strip()
            return command if command else None
    return None


def build_edit_prompt(original_text: str, command: str) -> str:
    """Build the LLM prompt for applying an edit command to existing text."""
    return _EDIT_PROMPT.format(original=original_text, command=command)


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


_LITERAL_INSERTS = {
    "new line": "\n",
    "newline": "\n",
    "line break": "\n",
    "new paragraph": "\n\n",
    "paragraph break": "\n\n",
    "nieuwe regel": "\n",
    "nieuwe lijn": "\n",
    "nieuwe paragraaf": "\n\n",
}

_SYSTEM_PROMPT = """Clean up this speech transcript. Rules:
- Fix grammar and punctuation. Remove filler words (um, uh, eh, hmm, like, you know, basically).
- If the speaker corrects themselves (says "no," "sorry," "I mean," or restarts a phrase), keep ONLY the final corrected version. Remove the discarded wording.
- Convert spoken punctuation to symbols: "comma" -> , "period"/"full stop" -> . "question mark" -> ? "exclamation mark" -> ! "new line"/"new paragraph" -> newline. "colon" -> : "semicolon" -> ;
- If the entire utterance is only "new line"/"newline"/"new paragraph", output only the matching newline characters.
- This text may be inserted into existing text. Preserve any needed single leading/trailing space or newline at the boundary, but never output double spaces.
- Use vocabulary spellings exactly when you recognize a match. For uncertain proper nouns NOT in vocabulary, wrap in {{unclear}}word{{/unclear}}.
- Code references: preserve as-is (variable_name, fileName.py, myFunction()).
- Preserve meaning exactly. Do not add, remove, or rephrase content.
- Match the input language (Dutch or English).
- Output ONLY the cleaned text, nothing else."""

def build_system_prompt(vocabulary_block: str, selection_context: str = "") -> str:
    """Build the full system prompt, optionally appending a vocabulary block."""
    parts = [_SYSTEM_PROMPT]
    if vocabulary_block:
        parts.append(f"\nVocabulary:\n{vocabulary_block}")
    if selection_context.strip():
        parts.append(
            "\nSelected text in the target app. Use this only as context for "
            "likely intended words or domain terms. Do NOT rewrite, summarize, "
            "or quote it unless the transcript clearly indicates that:\n"
            f"{selection_context.strip()}"
        )
    return "\n".join(parts)


def detect_literal_insert(raw_text: str) -> str | None:
    normalized = " ".join(raw_text.replace("-", " ").strip().lower().split())
    return _LITERAL_INSERTS.get(normalized)


def _collapse_edge_whitespace(value: str) -> str:
    if not value:
        return ""
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    newline_count = normalized.count("\n")
    if newline_count:
        return "\n" * min(newline_count, 2)
    return " "


def normalize_output_text(text: str) -> str:
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    body = normalized
    leading_ws = ""
    trailing_ws = ""

    leading_match = re.match(r"^[ \t\n]+", body)
    if leading_match:
        leading_ws = leading_match.group(0)
        body = body[len(leading_ws):]

    trailing_match = re.search(r"[ \t\n]+$", body)
    if trailing_match:
        trailing_ws = trailing_match.group(0)
        body = body[: trailing_match.start()]

    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n[ \t]+", "\n", body)

    if body:
        return (
            f"{_collapse_edge_whitespace(leading_ws)}"
            f"{body}"
            f"{_collapse_edge_whitespace(trailing_ws)}"
        )
    return _collapse_edge_whitespace(leading_ws + trailing_ws)


def parse_response(text: str) -> tuple[str, list[str]]:
    """Parse LLM response, extracting unclear markers.

    Returns (cleaned_text, list_of_uncertain_words).
    """
    uncertain = _UNCLEAR_RE.findall(text)
    clean = _UNCLEAR_RE.sub(r"\1", text)
    return normalize_output_text(clean), uncertain


class TextProcessor:
    """LLM post-processing: Gemini primary, local Qwen3-4B fallback."""

    def __init__(self, api_key: str, vocabulary: dict | None = None):
        self._vocabulary = vocabulary or {}
        self._vocabulary_manager = None
        self._gemini_client = None
        self._local_llm = None
        if api_key:
            self._gemini_client = genai.Client(api_key=api_key)

    def set_vocabulary_manager(self, vm: "VocabularyManager") -> None:
        """Use a VocabularyManager for prompt generation."""
        self._vocabulary_manager = vm

    def process(self, raw_text: str, selection_context: str = "") -> tuple[str, list[str]]:
        """Clean raw transcript. Returns (cleaned_text, uncertain_words)."""
        if not raw_text.strip():
            return "", []
        literal_insert = detect_literal_insert(raw_text)
        if literal_insert is not None:
            return literal_insert, []
        prompt = self._build_prompt(raw_text, selection_context=selection_context)
        result = self._call_llm(prompt)
        if result:
            return parse_response(result)
        return normalize_output_text(raw_text), []

    def process_edit(self, original_text: str, command: str) -> str:
        """Apply a spoken edit command to existing text via LLM."""
        prompt = build_edit_prompt(original_text, command)
        result = self._call_llm(prompt)
        return normalize_output_text(result)

    # -- private --

    def _call_llm(self, prompt: str) -> str:
        """Send prompt to LLM (Gemini first, local fallback). Returns raw text."""
        try:
            if self._gemini_client:
                response = self._gemini_client.models.generate_content(
                    model="gemini-2.5-flash-lite", contents=prompt
                )
                return response.text
        except Exception as e:
            log.warning("Gemini failed: %s", e)
        try:
            if self._local_llm is None:
                self._local_llm = _load_local_llm()
            response = self._local_llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
            )
            return response["choices"][0]["message"]["content"]
        except Exception as e:
            log.warning("Local LLM failed: %s", e)
        return ""

    def _build_prompt(self, raw_text: str, selection_context: str = "") -> str:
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
        system = build_system_prompt(vocab_block, selection_context=selection_context)
        return f"{system}\n\nTranscript: {raw_text}"


def _load_local_llm():
    from llama_cpp import Llama

    return Llama(
        model_path="models/qwen3-4b-q4_k_m.gguf",
        n_ctx=2048,
        n_gpu_layers=-1,
    )
