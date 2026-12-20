"""The harness: every model call goes through here.

Policy, in order:

1. Transient failure (rate limit, overload, network): retry the same model
   with exponential backoff, up to ``max_attempts``.
2. Quota exhausted, or transient failures that outlast the retries: fall back
   to the next model in the chain.
3. No model left: raise :class:`AllModelsExhausted` and stop the run, instead
   of burning through the rest of the queue with calls that cannot succeed.
4. Fatal failure (bad request, refusal): raise immediately. Replaying it on
   another model would only hide a bug.

Every attempt is written to the journal.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable

from .errors import AllModelsExhausted, FatalError, QuotaExhausted, TransientError
from .journal import Journal
from .providers import Completion, Provider


@dataclass
class Harness:
    provider: Provider
    models: list[str]
    journal: Journal = field(default_factory=Journal)
    max_attempts: int = 4
    base_delay: float = 2.0
    max_delay: float = 60.0
    max_tokens: int = 16000
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self):
        if not self.models:
            raise ValueError("the fallback chain needs at least one model")
        self._exhausted: set[str] = set()

    def _delay(self, attempt: int) -> float:
        # full jitter keeps parallel workers from retrying in lockstep
        return random.uniform(0, min(self.max_delay, self.base_delay * 2 ** attempt))

    def call(self, system: str, prompt: str, task: str = "-") -> Completion:
        for model in self.models:
            if model in self._exhausted:
                continue
            for attempt in range(self.max_attempts):
                t0 = time.monotonic()
                try:
                    out = self.provider.complete(model, system, prompt, self.max_tokens)
                except TransientError:
                    self.journal.record(
                        task=task, model=model, attempt=attempt, outcome="transient",
                        seconds=round(time.monotonic() - t0, 3),
                    )
                    if attempt + 1 < self.max_attempts:
                        self.sleep(self._delay(attempt))
                    continue
                except QuotaExhausted:
                    self.journal.record(
                        task=task, model=model, attempt=attempt, outcome="quota",
                        seconds=round(time.monotonic() - t0, 3),
                    )
                    self._exhausted.add(model)  # remembered for the rest of the run
                    break
                except FatalError:
                    self.journal.record(
                        task=task, model=model, attempt=attempt, outcome="fatal",
                        seconds=round(time.monotonic() - t0, 3),
                    )
                    raise
                self.journal.record(
                    task=task, model=model, attempt=attempt, outcome="ok",
                    seconds=round(time.monotonic() - t0, 3),
                    input_tokens=out.input_tokens, output_tokens=out.output_tokens,
                    cache_read_tokens=out.cache_read_tokens, cache_write_tokens=out.cache_write_tokens,
                )
                return out
        raise AllModelsExhausted(f"no model left in {self.models} for task {task!r}")
