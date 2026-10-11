"""Rule-based validation of structured model output.

A rule inspects the parsed output and returns violations. Each violation says
*where* the problem is and *what* to change, in words a model can act on:
``slides[2].bullets[0]: 14 words, max 10``. Those messages are fed back to the
model by :func:`guardloop.repair.generate_validated`.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterator


@dataclass(frozen=True)
class Violation:
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


Rule = Callable[[Any], list[Violation]]


class OutputNotJSON(ValueError):
    pass


def parse_json(text: str) -> Any:
    """Parse a JSON object from model output, tolerating a ```json fence or surrounding prose."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    start = min((i for i in (candidate.find("{"), candidate.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise OutputNotJSON("no JSON object or array found in the output")
    try:
        return json.JSONDecoder().raw_decode(candidate[start:])[0]
    except json.JSONDecodeError as e:
        raise OutputNotJSON(f"invalid JSON: {e.msg} at position {e.pos}") from e


def select(data: Any, path: str) -> Iterator[tuple[str, Any]]:
    """Yield ``(concrete_path, value)`` for a path like ``slides[*].bullets[*]``."""
    def walk(node, parts, here):
        if not parts:
            yield here, node
            return
        head, rest = parts[0], parts[1:]
        m = re.fullmatch(r"(\w*)(\[\*\])?", head)
        key, star = m.group(1), m.group(2)
        if key:
            if not isinstance(node, dict) or key not in node:
                return
            node = node[key]
            here = f"{here}.{key}" if here else key
        if star:
            if not isinstance(node, list):
                return
            for i, item in enumerate(node):
                yield from walk(item, rest, f"{here}[{i}]")
        else:
            yield from walk(node, rest, here)
    yield from walk(data, path.split("."), "")


# ---- rule factories -------------------------------------------------------

def required(*paths: str) -> Rule:
    def rule(data):
        return [Violation(p, "missing") for p in paths if not any(True for _ in select(data, p))]
    return rule


def max_items(path: str, n: int) -> Rule:
    def rule(data):
        return [Violation(w, f"{len(v)} items, max {n}") for w, v in select(data, path)
                if isinstance(v, list) and len(v) > n]
    return rule


def word_range(path: str, low: int = 0, high: int | None = None) -> Rule:
    def rule(data):
        out = []
        for w, v in select(data, path):
            if not isinstance(v, str):
                continue
            k = len(v.split())
            if k < low:
                out.append(Violation(w, f"{k} words, min {low}"))
            elif high is not None and k > high:
                out.append(Violation(w, f"{k} words, max {high}"))
        return out
    return rule


def forbidden(path: str, terms: list[str]) -> Rule:
    """Terms that must never appear (fictional companies, third-party brands, ...)."""
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b", re.I)
    def rule(data):
        out = []
        for w, v in select(data, path):
            text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            for hit in sorted({m.group(0) for m in pattern.finditer(text)}):
                out.append(Violation(w, f"forbidden term {hit!r}, remove it"))
        return out
    return rule


def grounded(path: str, source: str, min_share: float = 1.0) -> Rule:
    """Code-like lines must appear verbatim in the source: catches invented commands."""
    src = {line.strip() for line in source.splitlines() if line.strip()}
    def rule(data):
        out = []
        for w, v in select(data, path):
            lines = [l.strip() for l in (v if isinstance(v, list) else str(v).splitlines()) if str(l).strip()]
            if lines:
                share = sum(l in src for l in lines) / len(lines)
                if share < min_share:
                    out.append(Violation(w, f"{share:.0%} of the lines come from the source, need {min_share:.0%}: "
                                            "use only commands that appear in the source"))
        return out
    return rule


class Validator:
    def __init__(self, *rules: Rule):
        self.rules = list(rules)

    def check(self, data: Any) -> list[Violation]:
        return [v for rule in self.rules for v in rule(data)]
