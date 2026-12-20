"""Append-only JSONL journal: one line per model call, successful or not.

The journal is the observability layer: it answers "how many calls, how long,
how many tokens, how much cache, which task failed and why" without any
external service.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path


class Journal:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, **entry) -> dict:
        entry.setdefault("ts", round(time.time(), 3))
        self.entries.append(entry)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        return entry

    @classmethod
    def load(cls, path: str | Path) -> "Journal":
        j = cls()
        j.entries = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return j

    def summary(self) -> dict:
        ok = [e for e in self.entries if e.get("outcome") == "ok"]
        durations = [e["seconds"] for e in ok if "seconds" in e]
        attempt_durations = sorted(e["seconds"] for e in self.entries if "seconds" in e)
        tin = sum(e.get("input_tokens", 0) for e in ok)
        cache = sum(e.get("cache_read_tokens", 0) for e in ok)
        return {
            "calls": len(self.entries),
            "succeeded": len(ok),
            "failed": len(self.entries) - len(ok),
            "tasks": len({e.get("task") for e in self.entries}),
            "median_seconds": round(statistics.median(durations), 2) if durations else None,
            "attempts_with_timing": len(attempt_durations),
            "attempt_p95_seconds": (
                attempt_durations[math.ceil(0.95 * len(attempt_durations)) - 1]
                if attempt_durations else None
            ),
            "input_tokens": tin,
            "output_tokens": sum(e.get("output_tokens", 0) for e in ok),
            "cache_read_share": round(cache / (tin + cache), 3) if (tin + cache) else 0.0,
            "by_model": {m: sum(1 for e in ok if e.get("model") == m) for m in sorted({e.get("model") for e in ok})},
        }
