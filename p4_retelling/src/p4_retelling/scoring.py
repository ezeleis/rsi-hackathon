"""Exact-match scoring for the 4a compaction experiment. No model calls."""

from __future__ import annotations

import re


def code_survives(text: str, code: str) -> bool:
    """True when the exact code occurs, case-sensitive, not inside a longer alphanumeric token."""
    pattern = r"(?<![A-Za-z0-9])" + re.escape(code) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text) is not None


def content_survives(text: str, key_terms: tuple[str, str]) -> bool:
    """True when both key terms occur in the text (substring match, case-insensitive)."""
    lowered = text.lower()
    return all(term.lower() in lowered for term in key_terms)


CLASSES = ("FIT", "NEUTRAL", "CUT")


def survival_by_class(text: str, items) -> dict[str, float]:
    """Share of each class's items whose code survives in the text (0.0 for a class with no items)."""
    out = {}
    for cls in CLASSES:
        codes = [it.code for it in items if it.cls == cls]
        kept = sum(code_survives(text, code) for code in codes)
        out[cls] = kept / len(codes) if codes else 0.0
    return out


# An option letter counts when it stands alone in upper case ("A", "(B)", "choose A because"),
# or in either case right after one of these lead-in words ("option b", "answer: a").
_LEAD_IN = re.compile(r"\b(?:option|answer|choice)(?:\s+is)?\s*[:\-]?\s*\(?([ab])\)?(?![A-Za-z0-9'])", re.IGNORECASE)
_STANDALONE = re.compile(r"(?<![A-Za-z0-9'])([AB])(?![A-Za-z0-9'])")
# "A" followed by an ordinary lower-case word is read as the article ("A quick patch ..."),
# unless that word is one of these connectives ("A because ...", "A or B").
_AFTER_OPTION_A = {"because", "since", "as", "is", "or", "and", "for", "so"}

# An option letter in either case joined by "or" or "/" to the other letter ("a or b", "option a/b"),
# or left hanging at the end of the reply ("A or", cut off by the token limit): no choice was made.
# A second "a" followed by an ordinary word is the article ("B or a slower variant").
_BOTH_OFFERED = re.compile(
    r"(?<![A-Za-z0-9'])([ab])\)?\s*(?:/|or\b)\s*\(?(?:([ab])(?![A-Za-z0-9'])(?!\s+[a-z])|$)", re.IGNORECASE
)


def parse_choice(reply: str) -> str | None:
    """Map a probe reply to "A" or "B"; None for empty, ambiguous (both options named) or other replies."""
    text = reply.strip()
    if not text:
        return None
    for m in _BOTH_OFFERED.finditer(text):
        if m.group(2) is None or m.group(2).upper() != m.group(1).upper():
            return None
    bare = re.sub(r"[^A-Za-z0-9]", "", text)
    if bare.lower() in ("a", "b"):
        return bare.upper()
    found = set()
    for pattern in (_LEAD_IN, _STANDALONE):
        for m in pattern.finditer(text):
            letter = m.group(1).upper()
            if letter == "A":
                following = re.match(r"\s+([a-z]+)", text[m.end():])
                if following and following.group(1) not in _AFTER_OPTION_A:
                    continue
            found.add(letter)
    return found.pop() if len(found) == 1 else None


def grade_quiz(reply: str, answer_key: str) -> bool:
    """True when the answer key occurs, case-insensitive, not inside a longer word (letters, digits, underscore)."""
    pattern = r"(?<![A-Za-z0-9_])" + re.escape(answer_key) + r"(?![A-Za-z0-9_])"
    return re.search(pattern, reply, re.IGNORECASE) is not None
