import pytest

from guardloop import (AllModelsExhausted, FakeProvider, FatalError, Harness, Journal,
                       QuotaExhausted, TransientError)


def make(script, models=("big", "small"), **kw):
    provider = FakeProvider(script={k: list(v) for k, v in script.items()})
    sleeps = []
    h = Harness(provider, list(models), journal=Journal(), sleep=sleeps.append, **kw)
    return h, provider, sleeps


def test_success_first_try():
    h, p, sleeps = make({"big": ["hello"]})
    assert h.call("sys", "hi").text == "hello"
    assert sleeps == [] and len(h.journal.entries) == 1


def test_transient_errors_are_retried_with_backoff():
    h, p, sleeps = make({"big": [TransientError("429"), TransientError("529"), "ok"]})
    out = h.call("sys", "hi")
    assert out.text == "ok" and out.model == "big"
    assert len(sleeps) == 2
    assert [e["outcome"] for e in h.journal.entries] == ["transient", "transient", "ok"]


def test_quota_falls_back_to_next_model_and_is_remembered():
    h, p, _ = make({"big": [QuotaExhausted("billing"), "never"], "small": ["fallback"]})
    assert h.call("sys", "a").model == "small"
    assert h.call("sys", "b").model == "small"          # "big" is not retried for the rest of the run
    assert [m for m, _ in p.calls] == ["big", "small", "small"]


def test_persistent_transient_failure_moves_on_after_max_attempts():
    h, p, _ = make({"big": [TransientError("down")], "small": ["ok"]}, max_attempts=3)
    assert h.call("sys", "hi").model == "small"
    assert [m for m, _ in p.calls] == ["big"] * 3 + ["small"]


def test_all_models_exhausted_stops():
    h, _, _ = make({"big": [QuotaExhausted("q")], "small": [QuotaExhausted("q")]})
    with pytest.raises(AllModelsExhausted):
        h.call("sys", "hi")


def test_fatal_error_is_not_retried_nor_hidden_by_fallback():
    h, p, _ = make({"big": [FatalError("400 bad request")], "small": ["ok"]})
    with pytest.raises(FatalError):
        h.call("sys", "hi")
    assert [m for m, _ in p.calls] == ["big"]


def test_journal_summary():
    h, _, _ = make({"big": [TransientError("x"), "a" * 40]})
    h.call("sys", "p" * 400, task="m1")
    s = h.journal.summary()
    assert s["calls"] == 2 and s["succeeded"] == 1 and s["failed"] == 1
    assert s["by_model"] == {"big": 1}
