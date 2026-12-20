# guardloop

[![tests](https://github.com/yurri775/guardloop/actions/workflows/tests.yml/badge.svg)](https://github.com/yurri775/guardloop/actions/workflows/tests.yml)

**A small harness for production LLM pipelines: the model in the middle, the guardrails around it.**

Calling a model once is easy. Calling it two thousand times to produce content that
ships is not: requests get rate-limited, quotas run out mid-batch, the model returns
well-formed JSON that is wrong, invents a command, slips a fictional company into a
slide, and a crash at item 900 should not cost the first 899.

`guardloop` packages the answers to those problems into a few hundred lines of
dependency-free Python:

| Problem | What guardloop does |
|---|---|
| Rate limits, overloads, network errors | Retries the same model with exponential backoff and jitter |
| A model out of quota | Falls back to the next model in the chain, and remembers it for the rest of the run |
| Every model out of quota | Stops the batch cleanly instead of failing every remaining item |
| A request that can never succeed | Raises immediately; no fallback hides a bug |
| Output that breaks your rules | Validates it and names each problem: `slides[2].bullets[0]: 14 words, max 10` |
| Fixing it | Sends the model its own answer plus the list of violations, asks to fix only those, within a hard pass budget |
| Invented commands | `grounded()` rule: code lines must appear verbatim in the source |
| Crashes and restarts | Each item is saved atomically as it succeeds; a re-run skips what is done |
| "What did this batch cost?" | A JSONL journal of every attempt: model, outcome, latency, tokens, cache reads |

```mermaid
flowchart LR
    S[Source] --> P[Prompt<br/>stable system prompt, cached]
    P --> H{{Harness<br/>retry · fallback · stop}}
    H --> M[Model]
    M --> V[Validator<br/>named violations]
    V -- ok --> D[(Result saved<br/>resumable)]
    V -- violations --> R[Repair prompt<br/>fix only these] --> H
    H -. every attempt .-> J[(Journal<br/>tokens · latency · outcome)]
```

Provider error text stays out of the attempt journal. The journal includes
the outcome and elapsed time for successful and failed attempts. The summary
reports the nearest-rank P95 across timed attempts and the number of samples.
Use an opaque task ID. Attempts in older journals without timing still count
toward outcomes. Handle the errors raised by the library separately when
deciding what information to log.

## Quick start

```bash
git clone https://github.com/yurri775/guardloop && cd guardloop
python -m venv .venv && . .venv/bin/activate
pip install -e ".[anthropic,dev]"

python examples/lesson_slides.py      # offline simulation, no API key needed
pytest                                # 13 tests, no network
```

The offline example replays what happens in a real run: a `429`, an answer that
mentions a fictional company and an invented `kubectl` command (both caught and
repaired on the second pass), then the primary model running out of quota and the
fallback model taking over. Run it twice: the second run skips everything.

With a real model:

```bash
export ANTHROPIC_API_KEY=...
python examples/lesson_slides.py --live
```

## Usage

```python
from guardloop import (AnthropicProvider, Harness, Journal, ResumableRun, Validator,
                       generate_validated, required, max_items, word_range, forbidden, grounded)

harness = Harness(AnthropicProvider(), ["claude-opus-5-5", "claude-sonnet-5-5"],
                  journal=Journal("out/journal.jsonl"))

rules = Validator(
    required("title", "slides"),
    max_items("slides[*].bullets", 4),
    word_range("slides[*].bullets[*]", low=2, high=10),
    forbidden("slides", ["Contoso", "Fabrikam"]),
    grounded("slides[*].code", source_text),
)

result = generate_validated(harness, SYSTEM_PROMPT, prompt, rules, max_passes=3, task="pods")
result.data      # validated JSON
result.passes    # 1 if right the first time
result.repaired  # violations fixed along the way
```

Batches:

```python
report = ResumableRun("out/items").run(items, work)   # work(item_id, item) -> JSON-serialisable
report.done, report.skipped, report.failed, report.stopped_early
```

Writing a rule is writing a function that returns violations:

```python
from guardloop import Violation, select

def no_empty_headings(data):
    return [Violation(where, "empty heading") for where, v in select(data, "slides[*].heading") if not v.strip()]
```

Any model provider works: implement `complete(model, system, prompt, max_tokens) -> Completion`
and translate its errors into `TransientError`, `QuotaExhausted` or `FatalError`.

## Design choices

- **The harness owns retries.** The Anthropic SDK's own retries are disabled so that every
  attempt is visible in the journal and the fallback policy stays in one place.
- **Stable prefix, cached.** The system prompt is sent as a cacheable block: keep it
  identical across calls and put what varies in the user prompt. The journal reports the
  share of input tokens read from cache, so a silent cache miss shows up.
- **Repair, don't regenerate.** Asking the model to fix named problems keeps the parts that
  were right and converges faster than starting over.
- **Bounded loops.** Every loop has a budget (`max_attempts`, `max_passes`). Past it, the item
  is reported as failed, never retried forever.
- **Validation is necessary, not sufficient.** Rules catch structure and known failure
  patterns. They do not prove an explanation is correct; keep a human review before publishing.

## Background

I built the first version of these ideas inside a content-production pipeline that generated
1,800+ training modules with LLMs: about 2,300 journaled calls, 1.26 calls per module on
average, more than half of the input tokens served from cache. Each rule in the
validator started as a real failure in that pipeline. This repository is an independent,
generic rewrite of those lessons.

## License

MIT, see [LICENSE](LICENSE).
