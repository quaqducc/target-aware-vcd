"""Post-decode cleanup for Qwen-VL captions."""

from __future__ import annotations

import re
from typing import Tuple


def sanitize_caption(text: str, *, max_repeat_char: int = 3) -> str:
    """Trim and damp runaway repeated characters / punctuation."""
    text = text.strip()
    if not text:
        return text

    # Qwen tokenizer (transformers==4.31.0) leaks <|im_end|> as "!" because it
    # isn't registered as a special token. Strip standalone "!" artifacts:
    #   trailing:  "road!"  -> "road"
    #   mid-word:  "both! sides" -> "both sides"
    text = re.sub(r"!\s*(?=\w)", " ", text)   # "! word" -> " word"
    text = re.sub(r"(\w)!", r"\1", text)       # "word!" at boundary -> "word"
    text = text.strip().rstrip("!")

    # Collapse long runs of the same non-whitespace character (e.g. "!!!!!!" -> "!!!")
    if max_repeat_char > 1:
        text = re.sub(
            rf"(.)\1{{{max_repeat_char},}}",
            lambda m: m.group(1) * max_repeat_char,
            text,
        )

    # Collapse 4+ repeated words: "yes yes yes yes" -> "yes yes yes"
    text = re.sub(r"\b(\w+)(?:\s+\1){3,}\b", r"\1 \1 \1", text, flags=re.IGNORECASE)

    return text.strip()


# Prefixes models often echo from MSCOCO/CHAIR-style questions (not real caption content).
_INSTRUCTION_ECHO_PATTERNS = (
    r"^Description of the image\.?\s*",
    r"^Description of the (?:scene|picture|photo)\.?\s*",
    r"^This (?:image|picture|photo) (?:shows|depicts|contains)[^.]*\.?\s*",
    r"^The image (?:shows|depicts|contains)[^.]*\.?\s*",
    r"^In this (?:image|picture|photo)[^.]*\.?\s*",
    r"^Describe this image[^.]*\.?\s*",
)


def strip_instruction_echo(text: str, question: str = "") -> str:
    """
    Remove question text or instruction boilerplate echoed at the start of the answer.

    Decoding already skips prompt tokens (prompt_len); this cleans paraphrases the
  model may still generate, e.g. 'Description of the image.' before the real caption.
    """
    text = text.strip()
    if not text:
        return text

    q = question.strip()
    if q:
        # Full question prefix (case-insensitive)
        if text.lower().startswith(q.lower()):
            text = text[len(q) :].lstrip(" \t\n:.-")
        else:
            # First sentence of the question only
            first = q.split(".")[0].strip()
            if len(first) > 12 and text.lower().startswith(first.lower()):
                text = text[len(first) :].lstrip(" \t\n:.-")

    for pat in _INSTRUCTION_ECHO_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

    return text.strip()


def is_degenerate_caption(text: str) -> Tuple[bool, str]:
    """
    Heuristic flags for empty or broken captions.

    Returns (is_bad, reason).
    """
    t = text.strip()
    if not t:
        return True, "empty"

    letters = sum(c.isalnum() for c in t)
    if letters == 0:
        return True, "no_alnum"

    if len(t) >= 12:
        # Mostly one repeated symbol
        chars_no_space = [c for c in t if not c.isspace()]
        if chars_no_space:
            from collections import Counter

            top_count = Counter(chars_no_space).most_common(1)[0][1]
            if top_count / len(chars_no_space) > 0.85:
                return True, "char_repeat"

        # Same short word repeated many times
        words = re.findall(r"\w+", t.lower())
        if len(words) >= 6:
            from collections import Counter

            w, cnt = Counter(words).most_common(1)[0]
            if cnt >= 6 and cnt / len(words) > 0.7:
                return True, "word_repeat"

    return False, ""
