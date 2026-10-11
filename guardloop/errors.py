"""Error taxonomy used by the harness.

Providers translate their own exceptions into these three classes, so the retry
policy never has to string-match vendor error messages.
"""


class HarnessError(Exception):
    """Base class for every error raised by guardloop."""


class TransientError(HarnessError):
    """Worth retrying on the same model: rate limit, overload, 5xx, network, timeout."""


class QuotaExhausted(HarnessError):
    """The model cannot serve more requests right now (billing / quota).

    Retrying the same model is pointless; the harness moves to the next model in
    the fallback chain, and stops the run if none is left.
    """


class FatalError(HarnessError):
    """A request that will fail again if replayed (bad request, auth, refusal)."""


class AllModelsExhausted(HarnessError):
    """Every model in the fallback chain is out of quota. The run must stop."""


class ValidationFailed(HarnessError):
    """The output still violates rules after the allowed number of repair passes."""

    def __init__(self, violations, passes):
        self.violations = violations
        self.passes = passes
        lines = "\n".join(f"  - {v}" for v in violations)
        super().__init__(f"output still invalid after {passes} pass(es):\n{lines}")
