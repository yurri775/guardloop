import json

import pytest

from guardloop import (AllModelsExhausted, FakeProvider, Harness, ResumableRun, ValidationFailed, Validator,
                       forbidden, generate_validated, grounded, max_items, parse_json, required,
                       word_range)

RULES = Validator(
    required("title", "slides"),
    max_items("slides[*].bullets", 3),
    word_range("slides[*].bullets[*]", high=6),
    forbidden("slides", ["Contoso"]),
)


def deck(bullets, title="Kubernetes Pods"):
    return json.dumps({"title": title, "slides": [{"bullets": bullets}]})


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure. {"a": [1, 2]} hope it helps') == {"a": [1, 2]}


def test_violations_say_where_and_what():
    data = json.loads(deck(["a b c d e f g h", "Contoso runs pods", "x", "y"]))
    msgs = [str(v) for v in RULES.check(data)]
    assert "slides[0].bullets: 4 items, max 3" in msgs
    assert "slides[0].bullets[0]: 8 words, max 6" in msgs
    assert any("forbidden term 'Contoso'" in m for m in msgs)


def test_repair_loop_feeds_violations_back_and_succeeds():
    seen = []

    def second_pass(system, prompt):
        seen.append(prompt)
        return deck(["Pods group containers"])

    p = FakeProvider(script={"m": [deck(["one two three four five six seven eight"]), second_pass]})
    r = generate_validated(Harness(p, ["m"], sleep=lambda s: None), "sys", "make a deck", RULES)
    assert r.passes == 2 and r.data["slides"][0]["bullets"] == ["Pods group containers"]
    assert "8 words, max 6" in seen[0] and "Change only what is needed" in seen[0]


def test_repair_budget_is_enforced():
    p = FakeProvider(script={"m": ["not json at all"]})
    with pytest.raises(ValidationFailed) as e:
        generate_validated(Harness(p, ["m"], sleep=lambda s: None), "sys", "x", RULES, max_passes=2)
    assert e.value.passes == 2 and len(p.calls) == 2


def test_grounded_catches_invented_commands():
    source = "kubectl get pods\nkubectl describe pod web"
    rule = grounded("code", source)
    assert rule({"code": ["kubectl get pods"]}) == []
    assert rule({"code": ["kubectl get pods", "kubectl magic --fix"]})[0].message.startswith("50%")


def test_resumable_run_skips_done_items_and_stops_on_quota(tmp_path):
    run = ResumableRun(tmp_path)
    calls = []

    def work(item_id, item):
        calls.append(item_id)
        return {"id": item_id}

    h_items = {"a": 1, "b": 2}
    assert run.run(h_items, work).done == ["a", "b"]
    assert run.run(h_items, work).skipped == ["a", "b"] and calls == ["a", "b"]

    # once no model is left, the batch stops instead of failing every remaining item
    def walled(item_id, item):
        raise AllModelsExhausted("none left")
    report = run.run({"x": 1, "y": 2}, walled)
    assert report.stopped_early and list(report.failed) == ["x"]
