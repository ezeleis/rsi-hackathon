"""Formatting, escaping and safe embedding. Every string that reaches the page passes through here."""

from __future__ import annotations

import html
import json
import math

MISSING = "n/a"


def is_number(value) -> bool:
    """True for a finite int or float; False for None, bool, NaN, infinity and anything else."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def clean(value):
    """A JSON-safe copy: NaN and infinities become None, tuples become lists."""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def script_json(data) -> str:
    """JSON that is safe inside a <script> element.

    ``<``, ``>`` and ``&`` are written as unicode escapes, so no text in the data can close
    the element or open a comment, and the two line separators that JavaScript treats as
    line ends are escaped as well. The result is still plain JSON.
    """
    text = json.dumps(clean(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for char, escaped in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
                          ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(char, escaped)
    return text


def esc(value) -> str:
    """HTML-escape any value for element text or a quoted attribute. None gives an empty string."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def num(value, digits: int = 2) -> str:
    if not is_number(value):
        return MISSING
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text


def pct(value, digits: int = 0) -> str:
    if not is_number(value):
        return MISSING
    text = f"{value * 100:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text + "%"


def interval(lo, hi, digits: int = 2, percent: bool = False) -> str:
    if not (is_number(lo) and is_number(hi)):
        return MISSING
    if percent:
        return f"{pct(lo)} to {pct(hi)}"
    return f"{num(lo, digits)} to {num(hi, digits)}"
