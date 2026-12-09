"""The money guard: spend caps, price ceiling, and the append-only cost ledger.

``Ledger.check`` is asked before every live call and raises ``SpendRefused`` when the call
is not allowed. ``Ledger.record`` appends what a call actually cost. Totals are always read
back from the file, so several processes sharing one ledger see each other's spend.
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import sys
from typing import Iterator

from rsi_kit.config import SpendPolicy, load_policy, rsi_root
from rsi_kit.prices import Price, load_prices

LEDGER_FILENAME = "cost-ledger.jsonl"
KINDS = ("chat", "embed")


class SpendRefused(Exception):
    """A live call was refused before the network. ``str()`` starts with the reason prefix."""


def _is_cost(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


class Ledger:
    def __init__(
        self,
        path: pathlib.Path | None = None,
        policy: SpendPolicy | None = None,
        prices: dict[str, Price] | None = None,
    ):
        self.path = pathlib.Path(path) if path is not None else rsi_root() / LEDGER_FILENAME
        self.policy = policy if policy is not None else load_policy()
        self.prices = prices if prices is not None else load_prices()
        # Unreadable lines seen by the most recent read of the file (not cumulative).
        self.bad_lines = 0

    # -- reading -------------------------------------------------------------------------

    def _rows(self) -> Iterator[dict]:
        """Yield every usable line; count the rest (torn, non-object, no usable cost) in bad_lines."""
        self.bad_lines = 0
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                self.bad_lines += 1
                continue
            if not isinstance(row, dict) or not _is_cost(row.get("cost_usd")):
                self.bad_lines += 1
                continue
            yield row

    def total(self, project: str | None = None, phase: int | None = None) -> float:
        """USD spent, optionally for one project and/or one phase. Cached lines never count."""
        costs = []
        for row in self._rows():
            if row.get("cached") is True:
                continue
            if project is not None and row.get("project") != project:
                continue
            if phase is not None and row.get("phase") != phase:
                continue
            costs.append(row["cost_usd"])
        return math.fsum(costs)

    # -- deciding ------------------------------------------------------------------------

    def estimate(self, model: str, prompt_tokens: int, max_tokens: int) -> float:
        """Worst-case USD for a call: all of max_tokens used.

        A model with no price in the snapshot estimates as infinity, never as free. This does
        not raise, so ``check`` can still give its own reason first.
        """
        price = self.prices.get(model)
        if price is None:
            return math.inf
        return (prompt_tokens * price.input_per_mtok + max_tokens * price.output_per_mtok) / 1e6

    def check(self, project: str, model: str, est_cost_usd: float) -> None:
        """Raise ``SpendRefused(reason)`` unless this call is allowed. Order of reasons is fixed."""
        policy = self.policy
        if not policy.confirmed:
            raise SpendRefused("policy not confirmed: no live calls until spend-policy.json is confirmed")
        if policy.phase == 0:
            raise SpendRefused("phase 0: zero spend, no live calls (free models included)")
        named = model in policy.named_models
        price = self.prices.get(model)
        if price is None and not named:
            raise SpendRefused(f"unknown price: {model} is not in the price snapshot or named_models")
        if price is not None and not named:
            if price.input_per_mtok > policy.ceiling_in or price.output_per_mtok > policy.ceiling_out:
                raise SpendRefused(
                    f"price ceiling: {model} costs ${price.input_per_mtok:g} in / "
                    f"${price.output_per_mtok:g} out per Mtok, ceiling is "
                    f"${policy.ceiling_in:g} / ${policy.ceiling_out:g}"
                )
        est = est_cost_usd
        if isinstance(est, bool) or not isinstance(est, (int, float)) or math.isnan(est) or est < 0:
            raise SpendRefused(f"invalid estimate: {est!r} is not a non-negative number")

        def over(spent: float, cap: float) -> bool:
            return not (spent + est <= cap)

        def detail(spent: float, cap: float) -> str:
            return f"spent ${spent:.4f} + estimate ${est:.4f} > cap ${cap:.2f}"

        if project in policy.project_caps:
            spent, cap = self.total(project), policy.project_caps[project]
            if over(spent, cap):
                raise SpendRefused(f"project cap: {project} {detail(spent, cap)}")
        if policy.phase == 1:
            spent, cap = self.total(project, phase=1), policy.cap_phase1_per_project
            if over(spent, cap):
                raise SpendRefused(f"phase 1 project cap: {project} {detail(spent, cap)}")
            spent, cap = self.total(phase=1), policy.cap_phase1_total
            if over(spent, cap):
                raise SpendRefused(f"phase 1 total cap: {detail(spent, cap)}")
        spent, cap = self.total(), policy.cap_total
        if over(spent, cap):
            raise SpendRefused(f"total cap: {detail(spent, cap)}")

    # -- writing -------------------------------------------------------------------------

    def record(
        self,
        *,
        project: str,
        model: str,
        kind: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        cached: bool,
        run_id: str | None = None,
        estimated: bool = False,
    ) -> dict:
        """Append one line and return it. Allowed in any phase: cache hits are recorded at $0."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if not _is_cost(cost_usd):
            raise ValueError(f"cost_usd must be a finite non-negative number, got {cost_usd!r}")
        if cached and cost_usd != 0:
            raise ValueError("a cached line must have cost_usd 0")
        row = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "project": project,
            "phase": self.policy.phase,
            "run_id": run_id,
            "kind": kind,
            "model": model,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "cost_usd": float(cost_usd),
            "cached": bool(cached),
            "estimated": bool(estimated),
        }
        data = (json.dumps(row) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab+") as fh:
            # If another writer left a torn last line, start a fresh one so this spend still counts.
            if fh.seek(0, 2) > 0:
                fh.seek(-1, 2)
                if fh.read(1) != b"\n":
                    data = b"\n" + data
            fh.write(data)  # one write per line, append mode
        return row


def report(ledger: Ledger) -> str:
    """Per-project and per-phase totals as plain text."""
    by_project: dict[str, list[float]] = {}
    by_phase: dict[str, list[float]] = {}
    costs: list[float] = []
    cached = 0
    for row in ledger._rows():
        if row.get("cached") is True:
            cached += 1
            continue
        cost = row["cost_usd"]
        costs.append(cost)
        by_project.setdefault(str(row.get("project")), []).append(cost)
        by_phase.setdefault(str(row.get("phase")), []).append(cost)
    lines = [
        f"Ledger: {ledger.path}",
        f"Policy: confirmed={ledger.policy.confirmed} phase={ledger.policy.phase} "
        f"cap_total=${ledger.policy.cap_total:.2f}",
        f"Total: ${math.fsum(costs):.4f}",
        "By project:",
    ]
    lines += [f"  {name}: ${math.fsum(v):.4f}" for name, v in sorted(by_project.items())] or ["  (none)"]
    lines.append("By phase:")
    lines += [f"  phase {name}: ${math.fsum(v):.4f}" for name, v in sorted(by_phase.items())] or ["  (none)"]
    lines.append(f"Paid calls: {len(costs)}")
    lines.append(f"Cached calls: {cached}")
    lines.append(f"Bad lines skipped: {ledger.bad_lines}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["report"]:
        print("usage: python -m rsi_kit.ledger report", file=sys.stderr)
        return 2
    print(report(Ledger()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
