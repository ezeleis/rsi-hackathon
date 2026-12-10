"""Read the inputs of the page: aggregation files, the cost ledger, hand-written findings and,
when asked for, the OpenRouter credit.

Nothing here raises on a missing or damaged input. A project whose file cannot be used is
returned with status ``none`` and a note that says why, and the page shows that note.

Fake or real is decided here, once. The data counts as fake when any of these holds:
the top-level ``fake`` is true, any ``models.<id>.fake`` is true (Project 1 marks it per
model), or the file carries a non-empty ``banner``. Every aggregation writes its banner only
for fake-model runs, so a banner with no flag is still treated as fake: the page would
rather hide a real result than present a pipeline check as one.
"""

from __future__ import annotations

import datetime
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


def openrouter_credit(fetch=None) -> dict:
    """The OpenRouter balance as it is right now, for the credit line of the page. Never raises.

    The balance is read through ``rsi_kit.credits``, which is imported only here: a build that
    does not ask for the credit needs neither that package, the network nor the API key.
    ``fetch`` takes no arguments and returns a ``rsi_kit.credits.Credit``; tests inject it.

        read:     {"ok": True, "source", "bought", "used", "remaining", "read_at"}
        not read: {"ok": False, "note", "read_at"}

    ``read_at`` is local time, in the format of the page's "Built" stamp. The note holds no key
    and no web address: a ``CreditError`` message is written to be shown, and any other error
    is reduced to the name of its type.
    """
    read_at = datetime.datetime.now().strftime("%d %B %Y, %H:%M").lstrip("0")
    try:
        from rsi_kit.credits import CreditError, fetch_credit
    except ImportError:
        return {"ok": False, "note": "the rsi_kit package is not installed for this build", "read_at": read_at}
    try:
        credit = (fetch or fetch_credit)()
        return {"ok": True, "source": credit.source, "bought": credit.bought_usd, "used": credit.used_usd,
                "remaining": credit.remaining_usd, "read_at": read_at}
    except CreditError as error:
        return {"ok": False, "note": str(error), "read_at": read_at}
    except Exception as error:  # noqa: BLE001  (a failed balance check must become a note, not a failed build)
        return {"ok": False, "note": f"unexpected error ({type(error).__name__})", "read_at": read_at}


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
