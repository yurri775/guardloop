"""Resumable batch runs.

Each item's result is written to its own JSON file as soon as it succeeds
(atomically: temp file, then rename). Re-running the batch skips everything
already on disk, so a crash, a quota wall or a Ctrl-C only costs the item in
flight. Per-item failures are recorded and do not stop the batch; running out
of models does, because every following call would fail the same way.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .errors import AllModelsExhausted, HarnessError


@dataclass
class RunReport:
    done: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    stopped_early: bool = False


class ResumableRun:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, item_id: str) -> Path:
        return self.dir / f"{item_id}.json"

    def has(self, item_id: str) -> bool:
        return self.path(item_id).exists()

    def load(self, item_id: str) -> Any:
        return json.loads(self.path(item_id).read_text(encoding="utf-8"))

    def save(self, item_id: str, data: Any) -> None:
        tmp = self.path(item_id).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path(item_id))

    def run(self, items: dict[str, Any], work: Callable[[str, Any], Any], force: bool = False) -> RunReport:
        report = RunReport()
        for item_id, item in items.items():
            if self.has(item_id) and not force:
                report.skipped.append(item_id)
                continue
            try:
                self.save(item_id, work(item_id, item))
                report.done.append(item_id)
            except AllModelsExhausted as e:
                report.failed[item_id] = str(e)
                report.stopped_early = True
                break
            except HarnessError as e:
                report.failed[item_id] = str(e).splitlines()[0]
        return report
