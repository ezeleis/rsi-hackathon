"""Workspace root lookup, .env parsing and the spend policy.

The API key lives in a ``.env`` file that git ignores: ``<root>/.env`` or
``<root>/AI-Alignment/.env``. ``load_env`` returns its values to the caller and never
prints, logs or stores them anywhere else.
"""

from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass

POLICY_FILENAME = "spend-policy.json"
# Where load_env looks, relative to the root. The first file that gives a variable a value wins.
ENV_LOCATIONS = (".env", "AI-Alignment/.env")


def rsi_root() -> pathlib.Path:
    """Env ``RSI_ROOT`` if set, else the nearest parent of the package dir holding spend-policy.json."""
    env_root = os.environ.get("RSI_ROOT")
    if env_root:
        return pathlib.Path(env_root)
    package_dir = pathlib.Path(__file__).resolve().parent
    for parent in package_dir.parents:
        if (parent / POLICY_FILENAME).is_file():
            return parent
    raise FileNotFoundError(
        f"RSI root not found: set RSI_ROOT or place {POLICY_FILENAME} in a parent of {package_dir}"
    )


def _parse_env(path: pathlib.Path) -> dict[str, str]:
    """KEY=VALUE lines of one file ('#' comments, optional quotes). A missing file gives {}."""
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    env: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            env[key] = value
    return env


def load_env(path: pathlib.Path | None = None) -> dict[str, str]:
    """Parse KEY=VALUE lines ('#' comments, optional quotes). A missing file gives {}.

    With a ``path``, only that file is read. Without one, ``<root>/.env`` and then
    ``<root>/AI-Alignment/.env`` are read: a variable takes the first non-empty value found,
    so the root file wins and the other fills in what it leaves out or leaves empty.
    """
    if path is not None:
        return _parse_env(path)
    root = rsi_root()
    env: dict[str, str] = {}
    for location in ENV_LOCATIONS:
        for key, value in _parse_env(root / location).items():
            if not env.get(key):
                env[key] = value
    return env


@dataclass(frozen=True)
class SpendPolicy:
    confirmed: bool
    phase: int
    cap_total: float
    cap_phase1_total: float
    cap_phase1_per_project: float
    project_caps: dict[str, float]
    ceiling_in: float  # USD per million input tokens
    ceiling_out: float  # USD per million output tokens
    named_models: tuple[str, ...]


def load_policy(path: pathlib.Path | None = None) -> SpendPolicy:
    """Read spend-policy.json. Missing keys raise: a broken policy must not look permissive.

    ``phase`` must be a non-negative JSON integer: ``true``, ``"1"``, ``1.0`` and ``-1`` are
    rejected with ``ValueError``.
    """
    if path is None:
        path = rsi_root() / POLICY_FILENAME
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    phase = raw["phase"]
    if isinstance(phase, bool) or not isinstance(phase, int) or phase < 0:
        raise ValueError(f"spend policy phase must be a non-negative integer, got {phase!r}")
    caps = raw["caps_usd"]
    ceiling = raw["price_ceiling_per_mtok"]
    return SpendPolicy(
        confirmed=raw["confirmed"] is True,
        phase=phase,
        cap_total=float(caps["total"]),
        cap_phase1_total=float(caps["phase1_total"]),
        cap_phase1_per_project=float(caps["phase1_per_project"]),
        project_caps={str(k): float(v) for k, v in caps.get("projects", {}).items()},
        ceiling_in=float(ceiling["input"]),
        ceiling_out=float(ceiling["output"]),
        named_models=tuple(raw.get("named_models", [])),
    )
