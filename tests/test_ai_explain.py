"""AI "why this pick" notes: only the model's own numbers, checked before use, never required."""

import json

import pytest

from nba_edge import ai_explain as A

FACTS = {"match": "Los Angeles Lakers at Boston Celtics", "home": "Boston Celtics", "away": "Los Angeles Lakers",
         "pick": "Boston Celtics to win", "model win chance": "70%", "models agreeing": "4 of 4",
         "similar past picks": "125 of 142 right (88%)", "Elo rating": {"Boston Celtics": 1553,
                                                                        "Los Angeles Lakers": 1283},
         "net rating, last 10 games": {"Boston Celtics": "+3.2", "Los Angeles Lakers": "-0.8"},
         "players out": {"Boston Celtics": [], "Los Angeles Lakers": ["LeBron James"]},
         "playing the second night of a back-to-back": ["Los Angeles Lakers"],
         "bookmakers": {"best price for the pick": "1.90",
                        "model chance minus bookmakers' chance": "+8.7 percentage points"}}
GOOD = ("All 4 of 4 models back Boston, whose Elo of 1553 dwarfs the Lakers' 1283; LA are also on a back-to-back "
        "without LeBron James, and the bookmakers rate Boston 8.7 points lower.")


def test_good_note_passes():
    assert A.check(GOOD, FACTS) is None


@pytest.mark.parametrize("text, reason", [
    ("Boston have won 9 of their last 10 at home.", "number not in the facts: 9"),
    ("Boston are 72% likely to win.", "number not in the facts: 72"),
    ("Boston look sharper than the Knicks did last week.", "team not in this game: knicks"),
    ("This is a lock for Boston tonight.", "betting language: lock"),
    ("Boston " + "really " * 50 + "good.", "too long"),
    ("   ", "empty"),
])
def test_bad_notes_are_rejected(text, reason):
    assert A.check(text, FACTS) == reason


def test_explain_keeps_only_checked_notes_and_never_raises(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    picks = [{"id": "1", "facts": FACTS}, {"id": "2", "facts": {**FACTS, "model win chance": "61%"}}]
    sent = []

    def post(messages):
        sent.append(messages)
        return json.dumps({"notes": [{"id": "1", "why": GOOD},
                                     {"id": "2", "why": "Boston win 99% of these."},     # invented number
                                     {"id": "7", "why": "Unknown pick."}]})
    assert A.explain(picks, post=post) == {"1": GOOD}
    assert len(sent) == 1                                                  # one request for every pick
    user = sent[0][1]["content"]
    assert "Boston Celtics to win" in user and "test-key" not in user      # facts only; never the key
    assert A.explain(picks, post=lambda m: "not json") == {}
    assert A.explain(picks, post=lambda m: (_ for _ in ()).throw(TimeoutError("slow"))) == {}
    assert A.explain([], post=post) == {}


def test_provider_settings(monkeypatch):
    for k in ("GROQ_API_KEY", "XAI_API_KEY", "NBA_EDGE_AI_MODEL", "NBA_EDGE_AI_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    assert not A.configured()                                              # no key: off
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert A.configured() and A._provider()["model"] == "openai/gpt-oss-20b"
    monkeypatch.setenv("NBA_EDGE_AI_PROVIDER", "off")
    assert not A.configured()
    monkeypatch.setenv("NBA_EDGE_AI_PROVIDER", "xai")
    monkeypatch.setenv("XAI_API_KEY", "x")
    assert not A.configured()                                              # xai needs a model id
    monkeypatch.setenv("NBA_EDGE_AI_MODEL", "grok-model")
    assert A._provider()["url"].startswith("https://api.x.ai/")
    calls = []
    monkeypatch.setattr(A.requests, "post", lambda *a, **k: calls.append(1))
    monkeypatch.setenv("NBA_EDGE_AI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY")
    assert A.explain([{"id": "1", "facts": FACTS}]) == {} and not calls    # not configured: no request
