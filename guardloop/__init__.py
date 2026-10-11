"""guardloop: a small harness for production LLM pipelines.

Retries and model fallback, a cost and latency journal, rule-based validation
with targeted repair, and resumable batch runs.
"""
from .errors import (AllModelsExhausted, FatalError, HarnessError, QuotaExhausted,
                     TransientError, ValidationFailed)
from .harness import Harness
from .journal import Journal
from .providers import AnthropicProvider, Completion, FakeProvider, Provider
from .repair import Result, generate_validated
from .store import ResumableRun, RunReport
from .validate import (OutputNotJSON, Validator, Violation, forbidden, grounded, max_items,
                       parse_json, required, select, word_range)

__version__ = "0.1.0"
