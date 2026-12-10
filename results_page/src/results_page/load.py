"""Read the inputs of the page: aggregation files, the cost ledger, hand-written findings.

Nothing here raises on a missing or damaged input. A project whose file cannot be used is
returned with status ``none`` and a note that says why, and the page shows that note.

Fake or real is decided here, once. The data counts as fake when any of these holds:
the top-level ``fake`` is true, any ``models.<id>.fake`` is true (Project 1 marks it per
model), or the file carries a non-empty ``banner``. Every aggregation writes its banner only
for fake-model runs, so a banner with no flag is still treated as fake: the page would
rather hide a real result than present a pipeline check as one.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass

DEFAULT_FILES = {
    "p1": "summary.json",
    "p2": "aggregate.json",
    "p4": "aggregate.json",
    "p5c": "summary.json",
}
FALLBACK_BANNER = "FAKE MODEL DRY RUN — NOT A RESULT"


@dataclass(frozen=True)
class Loaded:
    key: str
    status: str  # "real", "fake" or "none"
    data: dict | None = None
    banner: str | None = None
    note: str | None = None
    path: str | None = None


def _is_fake(data: dict) -> bool:
    if data.get("fake") is True:
        return True
    models = data.get("models")
    if isinstance(models, dict) and any(isinstance(m, dict) and m.get("fake") is True for m in models.values()):
        return True
    banner = data.get("banner")
    return isinstance(banner, str) and bool(banner.strip())


def load_project(key: str, path) -> Loaded:
    """Load one project's aggregation file. ``path`` is the file or the folder that holds it."""
    if path is None:
        return Loaded(key, "none", note="No input path was given.")
    path = pathlib.Path(path)
    if path.is_dir():
        path = path / DEFAULT_FILES[key]
    shown = path.as_posix()
    if not path.is_file():
        return Loaded(key, "none", note=f"No file at {shown}.", path=shown)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return Loaded(key, "none", note=f"The file at {shown} could not be read as JSON ({error}).", path=shown)
    if not isinstance(data, dict):
        return Loaded(key, "none", note=f"The file at {shown} could not be read: it does not hold a JSON object.",
                      path=shown)
    if _is_fake(data):
        banner = data.get("banner")
        if not (isinstance(banner, str) and banner.strip()):
            banner = FALLBACK_BANNER
        return Loaded(key, "fake", data=data, banner=banner, path=shown)
    return Loaded(key, "real", data=data, path=shown)


def spend_to_date(ledger_path) -> dict:
    """Sum ``cost_usd`` over the cost ledger (the record format of ``rsi_kit.ledger``).

    A line that is torn, is not an object, or has no usable cost is left out and counted.
    """
    result = {"total": 0.0, "exists": False, "lines": 0, "bad_lines": 0}
    if ledger_path is None:
        return result
    path = pathlib.Path(ledger_path)
    if not path.is_file():
        return result
    result["exists"] = True
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        result["bad_lines"] = 1
        return result
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        cost = row.get("cost_usd") if isinstance(row, dict) else None
        usable = (isinstance(cost, (int, float)) and not isinstance(cost, bool)
                  and math.isfinite(cost) and cost >= 0)
        if usable:
            result["total"] += float(cost)
            result["lines"] += 1
        else:
            result["bad_lines"] += 1
    return result


def read_findings(findings_dir, key: str) -> str | None:
    """Text of ``<findings_dir>/<key>.md``, or None when there is no such file."""
    if findings_dir is None:
        return None
    path = pathlib.Path(findings_dir) / f"{key}.md"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    return text or None
