"""An append-only response cache, so an interrupted Kaggle session resumes where it stopped.

One JSON line per call. The key covers everything that changes the reply: messages, model,
sampling settings and the steering applied.
"""

from __future__ import annotations

import hashlib
import json
import pathlib


def cache_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: pathlib.Path | str | None):
        self.path = pathlib.Path(path) if path is not None else None
        self._entries: dict[str, dict] = {}
        if self.path is not None and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut short by a killed session
                if isinstance(row, dict) and "key" in row and "value" in row:
                    self._entries[row["key"]] = row["value"]

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> dict | None:
        return self._entries.get(key)

    def put(self, key: str, value: dict) -> None:
        self._entries[key] = value
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
