"""Model providers.

A provider is anything with a ``complete(model, system, prompt, max_tokens)``
method returning a :class:`Completion`, and raising guardloop errors on failure.
Two are shipped: :class:`AnthropicProvider` for the Claude API, and
:class:`FakeProvider` for tests and offline demos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from .errors import FatalError, QuotaExhausted, TransientError


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class Provider(Protocol):
    def complete(self, model: str, system: str, prompt: str, max_tokens: int) -> Completion: ...


class AnthropicProvider:
    """Claude API through the official SDK.

    The SDK's own retries are disabled (``max_retries=0``): the harness owns the
    retry and fallback policy, and double retries would hide failures from the
    journal. The system prompt is marked cacheable, so a stable system prompt is
    read from cache on every call after the first.
    """

    def __init__(self, client=None, timeout: float = 600.0):
        if client is None:
            import anthropic  # imported lazily: tests and offline demos don't need it
            client = anthropic.Anthropic(max_retries=0, timeout=timeout)
        self.client = client

    def complete(self, model: str, system: str, prompt: str, max_tokens: int) -> Completion:
        import anthropic

        try:
            msg = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": prompt}],
            )
        except (anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
            raise TransientError(str(e)) from e
        except anthropic.APIStatusError as e:
            if getattr(e, "type", None) == "billing_error":
                raise QuotaExhausted(str(e)) from e
            if e.status_code >= 500:
                raise TransientError(str(e)) from e
            raise FatalError(str(e)) from e

        if msg.stop_reason == "refusal":
            raise FatalError(f"{model} declined the request")
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        return Completion(
            text=text, model=model,
            input_tokens=u.input_tokens, output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
        )


@dataclass
class FakeProvider:
    """Scripted provider for tests and demos.

    ``script`` maps a model name to a list of steps, consumed in order. A step is
    either a string (returned as the completion text), an exception instance
    (raised), or a callable ``(system, prompt) -> str``. When a model's steps run
    out, its last step is reused.
    """

    script: dict[str, list]
    calls: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, model: str, system: str, prompt: str, max_tokens: int) -> Completion:
        self.calls.append((model, prompt))
        steps = self.script.get(model)
        if not steps:
            raise FatalError(f"unknown model {model!r}")
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Exception):
            raise step
        text = step(system, prompt) if isinstance(step, Callable) else step
        return Completion(text=text, model=model, input_tokens=len(prompt) // 4,
                          output_tokens=len(text) // 4)
