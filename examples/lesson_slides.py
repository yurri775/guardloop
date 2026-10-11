"""Turn short technical notes into validated lesson slides, as a resumable batch.

Offline by default: a scripted provider simulates what happens in production
(a rate limit, an answer that breaks the rules, a model running out of quota),
so you can watch the harness handle it without an API key.

    python examples/lesson_slides.py            # offline simulation
    python examples/lesson_slides.py --live     # Claude API, needs ANTHROPIC_API_KEY

Results land in out/slides/, the call journal in out/journal.jsonl. Run it
twice: the second run skips everything already produced.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardloop import (AnthropicProvider, FakeProvider, Harness, Journal, QuotaExhausted,
                       ResumableRun, TransientError, Validator, forbidden, generate_validated,
                       grounded, max_items, required, word_range)

NOTES = {
    "pods": "A pod is the smallest deployable unit. It groups containers that share network "
            "and storage.\nkubectl get pods\nkubectl describe pod web",
    "services": "A service gives a stable address to a changing set of pods, selected by labels."
                "\nkubectl get services\nkubectl expose deployment web --port=80",
    "configmaps": "A ConfigMap stores non-secret configuration that pods read as files or "
                  "environment variables.\nkubectl create configmap app --from-literal=mode=prod",
}

SYSTEM = """You write concise lesson slides for engineers, strictly from the provided notes.
Answer with JSON only: {"title": str, "slides": [{"heading": str, "bullets": [str], "code": [str]}]}.
At most 4 bullets per slide, at most 10 words per bullet. Code lines must be copied
verbatim from the notes. Never invent company names."""


def validator_for(note: str) -> Validator:
    return Validator(
        required("title", "slides"),
        max_items("slides[*].bullets", 4),
        word_range("slides[*].bullets[*]", low=2, high=10),
        forbidden("slides", ["Contoso", "Fabrikam"]),   # fictional companies models love to add
        grounded("slides[*].code", note),
    )


def offline_provider() -> FakeProvider:
    good = lambda topic: lambda system, prompt: json.dumps({
        "title": topic.capitalize(),
        "slides": [{"heading": "Key idea", "bullets": [f"{topic.capitalize()} explained in plain words"],
                    "code": [NOTES[topic].splitlines()[1]]}]})
    invented = json.dumps({"title": "Services", "slides": [{
        "heading": "At Contoso", "bullets": ["Contoso exposes every service with one magic command"],
        "code": ["kubectl make-it-work"]}]})
    return FakeProvider(script={
        "primary-model": [TransientError("429 rate limited"), good("pods"), invented, good("services"),
                          QuotaExhausted("monthly quota reached")],
        "fallback-model": [good("configmaps")],
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="call the Claude API instead of the simulation")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    out = Path(args.out)
    if args.live:
        models = os.environ.get("GUARDLOOP_MODELS", "claude-opus-5-5,claude-sonnet-5-5").split(",")
        harness = Harness(AnthropicProvider(), models, journal=Journal(out / "journal.jsonl"))
    else:
        harness = Harness(offline_provider(), ["primary-model", "fallback-model"],
                          journal=Journal(out / "journal.jsonl"), sleep=lambda s: None)

    def work(topic: str, note: str):
        prompt = f"Notes on {topic}:\n\n{note}\n\nWrite one or two slides."
        result = generate_validated(harness, SYSTEM, prompt, validator_for(note), max_passes=3, task=topic)
        for v in result.repaired:
            print(f"  [{topic}] repaired: {v}")
        return result.data

    report = ResumableRun(out / "slides").run(NOTES, work)
    print(f"done {report.done}  skipped {report.skipped}  failed {report.failed}"
          + ("  (stopped: no model left)" if report.stopped_early else ""))
    print(json.dumps(harness.journal.summary(), indent=1))


if __name__ == "__main__":
    main()
