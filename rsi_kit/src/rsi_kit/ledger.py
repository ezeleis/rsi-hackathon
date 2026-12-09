"""The money guard: spend caps, price ceiling, and the append-only cost ledger.

``Ledger.reserve`` (or ``Ledger.check``) is asked before every live call and raises
``SpendRefused`` when the call is not allowed. ``Ledger.record`` appends what a call actually
cost. Totals are always read back from the file, so several processes sharing one ledger see
each other's spend. The policy file is re-read on every check and record, so setting
``confirmed`` to false in spend-policy.json stops a running process at its next call.

Lock protocol
-------------
The ledger file is shared by several processes and by a TypeScript writer. Appending is not
atomic across handles on Windows, so every reader and writer takes the same lock around its
whole access (for a writer: the look at the last byte AND the append; for a reader: the read).

* Lock file: the ledger path with ``.lock`` appended (``cost-ledger.jsonl.lock``), in the
  same directory.
* Acquire: create the lock file exclusively. Python: ``os.open(path, O_CREAT | O_EXCL |
  O_WRONLY)``. TypeScript: ``fs.openSync(path, 'wx')``. Success means the lock is held.
  Write ``"<pid> <UTC timestamp in ISO 8601>\\n"`` into it and close it (the content is for
  humans; nothing parses it).
* Busy: when creation fails because the file exists (on Windows also "permission denied"
  while a just-deleted lock file is still going away), sleep a random 10-25 ms (jitter) and
  try again.
* Stale: a lock file whose mtime is more than 10 seconds old belongs to a holder that died.
  Any waiter may delete it and try to acquire again. A holder must therefore finish well
  within 10 seconds; holding the lock across a network call is forbidden.
* Timeout: a waiter that has not acquired the lock after 30 seconds gives up
  (``LedgerLockTimeout`` here). ``check`` turns that into a refusal: no lock, no spend.
* Release: delete the lock file.

The numbers are ``LOCK_RETRY_MIN_S``, ``LOCK_RETRY_MAX_S``, ``LOCK_STALE_S`` and
``LOCK_TIMEOUT_S`` below. Known limit: if a holder dies and two waiters see the stale lock at
the same instant, the slower one can delete the lock the faster one has just re-created. That
needs a crash plus a collision inside a few milliseconds; the cost is at worst one torn line,
which the next reader reports as a damaged ledger (it fails closed).

Reservations and overshoot
--------------------------
``reserve`` runs the check and registers the estimate in one step under an in-process lock,
and every check counts the outstanding reservations of this process, so threads in one
process cannot jointly pass a cap. Reservations live in memory only: another process does not
see them. Across processes each one can pass its check before any of them records, so a cap
can be overshot by at most (number of concurrent processes x per-call estimate), on top of
the usual difference between an estimate and the real cost. Experiments must therefore run
live calls from one process at a time, unless the user has accepted that bound.

Failing closed
--------------
A line that cannot be read (torn, not an object, no usable ``cost_usd``) is skipped by
``total`` and counted in ``bad_lines``; while any such line exists ``check`` refuses with
"ledger damaged", because the real total is then unknown. ``record`` never loses a paid call
on bad arguments: it writes what it has (see ``Ledger.record``). If the file cannot be
written at all, the process refuses every later check with "ledger unwritable".
"""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import pathlib
import random
import sys
import threading
import time
import uuid
from typing import Iterator

from rsi_kit.config import SpendPolicy, load_policy, rsi_root
from rsi_kit.prices import Price, load_prices

LEDGER_FILENAME = "cost-ledger.jsonl"
KINDS = ("chat", "embed")

# The lock protocol (see the module docstring). The TypeScript writer uses the same numbers.
LOCK_SUFFIX = ".lock"
LOCK_RETRY_MIN_S = 0.010
LOCK_RETRY_MAX_S = 0.025
LOCK_STALE_S = 10.0
LOCK_TIMEOUT_S = 30.0

# A failed append is retried this often, this far apart, before the ledger counts as unwritable.
WRITE_RETRIES = 3
WRITE_RETRY_SLEEP_S = 0.1

# Per-process state, keyed by the ledger file, shared by every Ledger object in the process.
_STATE_LOCK = threading.RLock()  # guards the two dicts below; held across check + register
_RESERVATIONS: dict[str, dict[str, tuple[str, float]]] = {}  # file -> token -> (project, usd)
_UNWRITABLE: dict[str, str] = {}  # file -> why the last write failed
_IO_LOCK = threading.Lock()  # threads queue here, so only one per process contends for the file lock


class SpendRefused(Exception):
    """A live call was refused before the network. ``str()`` starts with the reason prefix."""


class LedgerLockTimeout(Exception):
    """The ledger lock file could not be acquired within ``LOCK_TIMEOUT_S`` seconds."""


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _is_cost(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _coerce_number(value: object) -> float | None:
    """A finite non-negative float from an int, float, numpy scalar or numeric string; else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value.strip()) if isinstance(value, str) else float(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _coerce_tokens(value: object) -> int | None:
    number = _coerce_number(value)
    return None if number is None else int(number)


def _jsonable(value: object) -> object:
    """Text fields are written as given when JSON can hold them, else as their ``str()``."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def lock_path(ledger_path: pathlib.Path) -> pathlib.Path:
    return ledger_path.with_name(ledger_path.name + LOCK_SUFFIX)


def _remove_if_stale(lock: pathlib.Path) -> bool:
    """Delete a lock file older than ``LOCK_STALE_S``. True when the way is (probably) free."""
    try:
        age = time.time() - os.stat(lock).st_mtime
    except FileNotFoundError:
        return True  # released between our attempt and this look
    except OSError:
        return False
    if age <= LOCK_STALE_S:
        return False
    try:
        os.unlink(lock)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _release(lock: pathlib.Path) -> None:
    for _ in range(50):
        try:
            os.unlink(lock)
            return
        except FileNotFoundError:
            return
        except OSError:
            _sleep(0.005)  # Windows: someone is looking at the file; it goes stale if this never works


@contextlib.contextmanager
def _file_lock(ledger_path: pathlib.Path) -> Iterator[None]:
    """Hold ``<ledger>.lock`` for the duration of the block (see 'Lock protocol')."""
    lock = lock_path(ledger_path)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    deadline = time.monotonic() + LOCK_TIMEOUT_S
    while True:
        freed = False
        try:
            fd = os.open(lock, flags)
            break
        except FileExistsError:
            freed = _remove_if_stale(lock)
        except PermissionError:
            pass  # Windows: the previous lock file is still being deleted
        if time.monotonic() >= deadline:
            raise LedgerLockTimeout(f"could not lock {lock} within {LOCK_TIMEOUT_S:g} s")
        if not freed:
            _sleep(random.uniform(LOCK_RETRY_MIN_S, LOCK_RETRY_MAX_S))
    try:
        try:
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            os.write(fd, f"{os.getpid()} {stamp}\n".encode("ascii"))
        finally:
            os.close(fd)
        yield
    finally:
        _release(lock)


class Ledger:
    def __init__(
        self,
        path: pathlib.Path | None = None,
        policy: SpendPolicy | None = None,
        prices: dict[str, Price] | None = None,
    ):
        self.path = pathlib.Path(path) if path is not None else rsi_root() / LEDGER_FILENAME
        # An injected policy is kept for the life of the object; otherwise the policy file is
        # re-read on every check and record and ``self.policy`` holds the latest good read.
        self._policy_injected = policy is not None
        self.policy = policy if policy is not None else load_policy()
        self.prices = prices if prices is not None else load_prices()
        # Unreadable lines seen by the most recent read of the file (not cumulative).
        self.bad_lines = 0
        self._key = os.path.normcase(os.path.abspath(self.path))

    # -- policy --------------------------------------------------------------------------

    def current_policy(self) -> SpendPolicy:
        """The policy in force now: the injected one, else spend-policy.json as it is on disk.

        Raises ``SpendRefused("policy unreadable: ...")`` when the file cannot be loaded.
        """
        if not self._policy_injected:
            try:
                self.policy = load_policy()
            except Exception as exc:
                raise SpendRefused(
                    f"policy unreadable: spend-policy.json could not be loaded ({type(exc).__name__})"
                ) from None
        return self.policy

    # -- reading -------------------------------------------------------------------------

    def _read(self) -> tuple[list[dict], int]:
        """(usable rows, number of unreadable lines), read under the lock file."""
        if not self.path.exists():
            return [], 0
        with _IO_LOCK, _file_lock(self.path):
            try:
                data = self.path.read_bytes()
            except FileNotFoundError:
                return [], 0
        rows: list[dict] = []
        bad = 0
        # Only "\n" ends a line: U+2028, U+0085 and friends are legal inside a JSON string.
        for line in data.decode("utf-8", errors="replace").split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not isinstance(row, dict) or not _is_cost(row.get("cost_usd")):
                bad += 1
                continue
            rows.append(row)
        return rows, bad

    def _rows(self) -> Iterator[dict]:
        """Yield every usable line; count the rest (torn, non-object, no usable cost) in bad_lines."""
        rows, self.bad_lines = self._read()
        yield from rows

    @staticmethod
    def _costs(rows: list[dict], project: str | None = None, phase: int | None = None) -> list[float]:
        costs = []
        for row in rows:
            if project is not None and row.get("project") != project:
                continue
            if phase is not None:
                row_phase = row.get("phase")
                if isinstance(row_phase, int) and not isinstance(row_phase, bool):
                    if row_phase != phase:
                        continue
                elif phase != 1:
                    continue  # a row without an integer phase counts as phase 1: the tightest caps
            costs.append(row["cost_usd"])
        return costs

    def total(self, project: str | None = None, phase: int | None = None) -> float:
        """USD spent, optionally for one project and/or one phase.

        Unreadable lines are skipped and counted in ``bad_lines``. A cache-hit line costs 0 and
        adds nothing; a line marked cached that still carries a cost counts that cost. A row
        whose ``phase`` is not an integer counts under ``phase=1`` (and in the overall total).
        May raise ``LedgerLockTimeout``.
        """
        return math.fsum(self._costs(list(self._rows()), project, phase))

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
        """Raise ``SpendRefused(reason)`` unless this call is allowed.

        The message starts with the reason. The order is fixed:

        1. ``policy unreadable``: spend-policy.json could not be loaded just now.
        2. ``policy not confirmed``.
        3. ``phase 0``: zero spend.
        4. ``ledger unwritable``: an earlier record in this process could not be written.
        5. ``ledger locked`` / ``ledger unreadable``: the file could not be read.
        6. ``ledger damaged``: the file has unreadable lines, so the total is unknown.
        7. ``unknown price``: the model is in neither the price snapshot nor named_models.
        8. ``price ceiling``: a price is above the ceiling, negative or NaN (named models pass).
        9. ``invalid estimate``.
        10. ``project cap``, then (in phase 1) ``phase 1 project cap`` and ``phase 1 total cap``,
            then ``total cap``.

        The caps compare recorded spend + this process's outstanding reservations (see
        ``reserve``) + the estimate. Reservations count whatever phase they were made in.
        Use ``reserve`` rather than ``check`` before a call that will really be made.
        """
        with _STATE_LOCK:
            self._check(project, model, est_cost_usd)

    def _check(self, project: str, model: str, est_cost_usd: float) -> None:
        policy = self.current_policy()
        if not policy.confirmed:
            raise SpendRefused("policy not confirmed: no live calls until spend-policy.json is confirmed")
        if policy.phase == 0:
            raise SpendRefused("phase 0: zero spend, no live calls (free models included)")
        unwritable = _UNWRITABLE.get(self._key)
        if unwritable is not None:
            raise SpendRefused(
                f"ledger unwritable: a record could not be written earlier in this process ({unwritable})"
            )
        try:
            rows, self.bad_lines = self._read()
        except LedgerLockTimeout as exc:
            raise SpendRefused(f"ledger locked: {exc}") from None
        except OSError as exc:
            raise SpendRefused(f"ledger unreadable: {type(exc).__name__}") from None
        if self.bad_lines:
            plural = "" if self.bad_lines == 1 else "s"
            raise SpendRefused(f"ledger damaged: {self.bad_lines} unreadable line{plural}")
        named = model in policy.named_models
        price = self.prices.get(model)
        if price is None and not named:
            raise SpendRefused(f"unknown price: {model} is not in the price snapshot or named_models")
        if price is not None and not named:
            # Written so that a NaN or negative price is refused, not waved through.
            if not (0 <= price.input_per_mtok <= policy.ceiling_in) or not (
                0 <= price.output_per_mtok <= policy.ceiling_out
            ):
                raise SpendRefused(
                    f"price ceiling: {model} costs ${price.input_per_mtok:g} in / "
                    f"${price.output_per_mtok:g} out per Mtok, ceiling is "
                    f"${policy.ceiling_in:g} / ${policy.ceiling_out:g}"
                )
        est = est_cost_usd
        if isinstance(est, bool) or not isinstance(est, (int, float)) or math.isnan(est) or est < 0:
            raise SpendRefused(f"invalid estimate: {est!r} is not a non-negative number")

        pending = list(_RESERVATIONS.get(self._key, {}).values())

        def refuse_if_over(name: str, cap: float, of_project: str | None, phase: int | None) -> None:
            spent = math.fsum(self._costs(rows, of_project, phase))
            reserved = [usd for owner, usd in pending if of_project is None or owner == of_project]
            if math.fsum([spent, *reserved, est]) <= cap:
                return
            held = f" + reserved ${math.fsum(reserved):.4f}" if reserved else ""
            raise SpendRefused(f"{name}spent ${spent:.4f}{held} + estimate ${est:.4f} > cap ${cap:.2f}")

        if project in policy.project_caps:
            refuse_if_over(f"project cap: {project} ", policy.project_caps[project], project, None)
        if policy.phase == 1:
            refuse_if_over(f"phase 1 project cap: {project} ", policy.cap_phase1_per_project, project, 1)
            refuse_if_over("phase 1 total cap: ", policy.cap_phase1_total, None, 1)
        refuse_if_over("total cap: ", policy.cap_total, None, None)

    def reserve(self, project: str, model: str, est_cost_usd: float) -> str:
        """``check`` and, if allowed, hold ``est_cost_usd`` against the caps. Returns a token.

        Check and registration happen in one step, so threads of one process cannot jointly
        pass a cap. Call ``release(token)`` in a ``finally`` once the call's cost is recorded
        (or the call failed). Between ``record`` and ``release`` the call is counted twice,
        which errs on the safe side. Other processes do not see reservations: see
        'Reservations and overshoot' in the module docstring.
        """
        with _STATE_LOCK:
            self._check(project, model, est_cost_usd)
            token = uuid.uuid4().hex
            _RESERVATIONS.setdefault(self._key, {})[token] = (project, float(est_cost_usd))
            return token

    def release(self, token: str) -> None:
        """Drop a reservation. Unknown or already released tokens are ignored."""
        with _STATE_LOCK:
            held = _RESERVATIONS.get(self._key)
            if held is not None:
                held.pop(token, None)
                if not held:
                    del _RESERVATIONS[self._key]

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
        fallback_cost_usd: float | None = None,
    ) -> dict:
        """Append one line and return it. Allowed in any phase: cache hits are recorded at $0.

        A paid call (``cached`` false) is never rejected for its arguments, because the money
        is already spent and a missing line would hide it:

        * numbers are coerced where possible (numpy scalars, numeric strings); a token count
          that cannot be coerced is written as null;
        * an unknown ``kind`` is written as given, with ``"note": "invalid kind"``;
        * an unusable cost (NaN, infinite, negative, not a number) is replaced by
          ``fallback_cost_usd`` when that is usable (``estimated`` true, ``"note": "cost
          unusable, fallback used"``); otherwise ``cost_usd`` is written as null with
          ``"note": "cost unknown"``. ``total`` counts such a line as unreadable, so every
          later ``check`` refuses with "ledger damaged" until a person has settled the line.

        A cache hit spent nothing, so it keeps the strict rules: ``ValueError`` for a cost
        other than 0 or an unknown kind, and nothing is written.

        The phase stamped on the line is the policy phase at record time. If the file cannot
        be written (``OSError``), the write is retried 3 times 100 ms apart; after that, or
        when the lock cannot be had (``LedgerLockTimeout``), every later ``check`` in this
        process refuses with "ledger unwritable" and the error is raised.
        """
        notes: list[str] = []
        cost = _coerce_number(cost_usd)
        if cached:
            if kind not in KINDS:
                raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
            if cost is None or cost != 0:
                raise ValueError(f"a cached line must have cost_usd 0, got {cost_usd!r}")
        else:
            if not isinstance(kind, str) or kind not in KINDS:
                notes.append("invalid kind")
            if cost is None:
                cost = _coerce_number(fallback_cost_usd)
                if cost is None:
                    notes.append("cost unknown")
                else:
                    notes.append("cost unusable, fallback used")
                    estimated = True
        try:
            phase = self.current_policy().phase
        except SpendRefused:
            phase = self.policy.phase  # the file is unreadable right now: last phase known here
        row = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "project": _jsonable(project),
            "phase": phase,
            "run_id": _jsonable(run_id),
            "kind": _jsonable(kind),
            "model": _jsonable(model),
            "prompt_tokens": _coerce_tokens(prompt_tokens),
            "completion_tokens": _coerce_tokens(completion_tokens),
            "cost_usd": cost,
            "cached": bool(cached),
            "estimated": bool(estimated),
        }
        if notes:
            row["note"] = "; ".join(notes)
        data = (json.dumps(row) + "\n").encode("utf-8")
        for attempt in range(WRITE_RETRIES + 1):
            try:
                self._append(data)
                return row
            except LedgerLockTimeout as exc:
                self._mark_unwritable(str(exc))
                raise
            except OSError as exc:
                if attempt == WRITE_RETRIES:
                    self._mark_unwritable(f"{type(exc).__name__} after {WRITE_RETRIES + 1} attempts")
                    raise
            _sleep(WRITE_RETRY_SLEEP_S)
        raise AssertionError("unreachable")  # pragma: no cover

    def _append(self, data: bytes) -> None:
        if not self.path.parent.is_dir():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with _IO_LOCK, _file_lock(self.path):
            with self.path.open("ab+") as fh:
                # If a writer left a torn last line, start a fresh one so this spend still counts.
                if fh.seek(0, 2) > 0:
                    fh.seek(-1, 2)
                    if fh.read(1) != b"\n":
                        data = b"\n" + data
                    fh.seek(0, 2)
                fh.write(data)  # one write per line, under the lock

    def _mark_unwritable(self, why: str) -> None:
        with _STATE_LOCK:
            _UNWRITABLE[self._key] = why


def report(ledger: Ledger) -> str:
    """Per-project and per-phase totals as plain text."""
    by_project: dict[str, list[float]] = {}
    by_phase: dict[str, list[float]] = {}
    costs: list[float] = []
    cached = 0
    for row in ledger._rows():
        cost = row["cost_usd"]
        if row.get("cached") is True and cost == 0:
            cached += 1
            continue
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
