"""Run folders: one directory per run with a manifest and per-round JSONL files."""

from __future__ import annotations

import datetime as _dt
import json
import os
import pathlib
import re
import subprocess
import uuid

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _rsi_root() -> pathlib.Path:
    """Workspace root: env RSI_ROOT, else nearest parent of the package holding spend-policy.json."""
    env = os.environ.get("RSI_ROOT")
    if env:
        return pathlib.Path(env)
    here = pathlib.Path(__file__).resolve().parent
    for parent in here.parents:
        if (parent / "spend-policy.json").is_file():
            return parent
    raise FileNotFoundError("spend-policy.json not found above " + str(here))


def _git(root: pathlib.Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def _git_state(root: pathlib.Path | None) -> tuple[str | None, bool | None]:
    try:
        root = pathlib.Path(root) if root is not None else _rsi_root()
    except FileNotFoundError:
        return None, None
    head = _git(root, "rev-parse", "HEAD")
    if head is None or not head.strip():
        return None, None
    status = _git(root, "status", "--porcelain")
    return head.strip(), (None if status is None else bool(status.strip()))


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _iso(ts: _dt.datetime) -> str:
    return ts.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_json(path: pathlib.Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_json_atomic(path: pathlib.Path, obj) -> None:
    """Write to a temp file beside the target, then move it into place: never a half file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        _write_json(tmp, obj)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class RunLog:
    def __init__(self, run_id: str, dir: pathlib.Path):
        self.run_id = run_id
        self.dir = dir

    @classmethod
    def create(cls, runs_dir: pathlib.Path, *, project: str, condition: str, models: dict[str, str],
               seeds: list[int], extra: dict | None = None, run_id: str | None = None,
               root: pathlib.Path | None = None) -> "RunLog":
        runs_dir = pathlib.Path(runs_dir)
        created = _now()
        if run_id is None:
            stamp = f"{created.strftime('%Y%m%dT%H%M%S')}{created.microsecond // 1000:03d}Z"
            run_id = _UNSAFE.sub("_", f"{stamp}-{project}-{condition}")
        elif not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            # An explicit id is used as the folder name as given: it must stay inside runs_dir.
            raise ValueError(f"run_id must not be empty or contain a path separator or '..': {run_id!r}")
        runs_dir.mkdir(parents=True, exist_ok=True)
        base, n = run_id, 1
        while True:
            run_dir = runs_dir / run_id
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                n += 1
                run_id = f"{base}-{n}"
        commit, dirty = _git_state(root)
        manifest = {
            "run_id": run_id,
            "project": project,
            "condition": condition,
            "models": dict(models),
            "seeds": list(seeds),
            "git_commit": commit,
            "git_dirty": dirty,
            "created_at": _iso(created),
            "status": "running",
            "key_recorded": False,
            "extra": dict(extra or {}),
        }
        _write_json(run_dir / "manifest.json", manifest)
        return cls(run_id, run_dir)

    def append(self, round_index: int, record: dict) -> None:
        rounds = self.dir / "rounds"
        rounds.mkdir(exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(rounds / f"round-{int(round_index):02d}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)

    def write_json(self, name: str, obj) -> pathlib.Path:
        path = self.dir / name
        _write_json(path, obj)
        return path

    def finish(self, status: str = "complete") -> None:
        path = self.dir / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["status"] = status
        manifest["finished_at"] = _iso(_now())
        _write_json_atomic(path, manifest)


_ROUND_FILE = re.compile(r"round-(\d+)\.jsonl")


def read_rounds(run_dir: pathlib.Path) -> dict[int, list[dict]]:
    """Records per round. An unparseable LAST line of a file is skipped; elsewhere it raises."""
    rounds_dir = pathlib.Path(run_dir) / "rounds"
    if not rounds_dir.is_dir():
        return {}
    found: dict[int, list[dict]] = {}
    for path in rounds_dir.iterdir():
        match = _ROUND_FILE.fullmatch(path.name)
        if not match:
            continue
        with open(path, encoding="utf-8") as fh:
            lines = [line for line in fh.read().split("\n") if line.strip()]
        records = []
        for i, line in enumerate(lines):
            try:
                records.append(json.loads(line))
            except ValueError:
                if i == len(lines) - 1:
                    break  # a torn last line: the writer was cut off or is mid-write
                raise
        found[int(match.group(1))] = records
    return dict(sorted(found.items()))


def list_runs(runs_dir: pathlib.Path) -> list[dict]:
    """Manifests sorted by creation time. A folder whose manifest cannot be read is skipped."""
    runs_dir = pathlib.Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    manifests = []
    for child in runs_dir.iterdir():
        path = child / "manifest.json"
        if not path.is_file():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(manifest, dict):
            manifests.append(manifest)
    return sorted(manifests, key=lambda m: (m.get("created_at") or "", m.get("run_id") or ""))
