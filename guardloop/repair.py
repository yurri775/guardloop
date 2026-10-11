"""Generate, validate, repair: the bounded loop around a model call.

The first answer is checked against the validator. If it breaks rules, the
model gets its own previous answer back with the exact list of violations and
is asked to fix *only those*, keeping everything else. The loop has a hard
budget of passes; past it, the item is reported as failed instead of looping.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .errors import ValidationFailed
from .harness import Harness
from .validate import OutputNotJSON, Validator, Violation, parse_json

REPAIR_TEMPLATE = """{prompt}

Your previous answer was:
{previous}

It breaks these rules:
{violations}

Return the complete corrected JSON. Change only what is needed to fix the listed
problems and keep everything else identical."""


@dataclass
class Result:
    data: Any
    passes: int
    repaired: list[Violation]


def generate_validated(harness: Harness, system: str, prompt: str, validator: Validator,
                       max_passes: int = 3, task: str = "-") -> Result:
    if max_passes < 1:
        raise ValueError("max_passes must be at least 1")
    current_prompt, history = prompt, []
    for n in range(1, max_passes + 1):
        out = harness.call(system, current_prompt, task=f"{task}#pass{n}")
        try:
            data = parse_json(out.text)
            violations = validator.check(data)
        except OutputNotJSON as e:
            data, violations = None, [Violation("output", str(e))]
        if not violations:
            return Result(data=data, passes=n, repaired=history)
        history.extend(violations)
        previous = json.dumps(data, ensure_ascii=False, indent=1) if data is not None else out.text
        current_prompt = REPAIR_TEMPLATE.format(
            prompt=prompt, previous=previous,
            violations="\n".join(f"- {v}" for v in violations))
    raise ValidationFailed(violations, max_passes)
