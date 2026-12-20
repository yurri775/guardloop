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


def test_failed_attempt_telemetry_excludes_provider_diagnostics(tmp_path):
    diagnostic = "synthetic customer details returned in an error"
    h, _, _ = make({
        "big": [TransientError(diagnostic), QuotaExhausted(diagnostic)],
        "small": [FatalError(diagnostic)],
    })
    path = tmp_path / "attempts.jsonl"
    h.journal = Journal(path)
    with pytest.raises(FatalError, match=diagnostic):
        h.call("private system prompt", "private user prompt", task="job-1")

    contents = path.read_text(encoding="utf-8")
    assert diagnostic not in contents
    assert "private" not in contents
    entries = Journal.load(path).entries
    assert [entry["outcome"] for entry in entries] == ["transient", "quota", "fatal"]
    assert all(entry["seconds"] >= 0 for entry in entries)


def test_p95_includes_failed_attempts_and_accepts_legacy_entries():
    journal = Journal()
    journal.record(outcome="transient")
    journal.record(outcome="ok", seconds=0.1)
    journal.record(outcome="quota", seconds=2.0)

    assert Journal().summary()["attempt_p95_seconds"] is None
    summary = journal.summary()
    assert summary["median_seconds"] == 0.1
    assert summary["attempts_with_timing"] == 2
    assert summary["attempt_p95_seconds"] == 2.0
