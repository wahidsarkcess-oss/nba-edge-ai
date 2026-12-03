"""Optional AI preview (nba_edge.cloud.ai_preview) - the HTTP call is faked."""

import pytest
import requests

from nba_edge.cloud import ai_preview

BODY = ("**GSW @ MEM** 8:00 PM ET - MEM 63%, total 231\n  🔥 ML MEM +4.0 pp @ 1.70 (EV +7%)\n\n"
        "**🎯 Over / Under**\n**GSW @ MEM** Over 225.5 @ 1.91 _(tracking)_ · model 231\n\n_Informational only._")


class Resp:
    def __init__(self, status=200, payload=None):
        self.status_code, self._p = status, payload

    def json(self):
        return self._p


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_AI_API_KEY", "test-key")
    monkeypatch.setenv("NBA_EDGE_AI_BASE_URL", "https://ai.example/v1/")
    monkeypatch.setenv("NBA_EDGE_AI_MODEL", "some-model")


def test_not_configured_makes_no_call(monkeypatch):
    for k in ("NBA_EDGE_AI_API_KEY", "NBA_EDGE_AI_BASE_URL", "NBA_EDGE_AI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ai_preview.requests, "post", lambda *a, **k: pytest.fail("called"))
    assert ai_preview.with_preview("T", BODY) == ("T", BODY)


def test_preview_prepended_and_request_shape(env, monkeypatch):
    seen = {}

    def fake_post(url, timeout, headers, json):
        seen.update(url=url, headers=headers, json=json)
        return Resp(200, {"choices": [{"message": {"content": "<think>x</think>Memphis is favoured tonight."}}]})

    monkeypatch.setattr(ai_preview.requests, "post", fake_post)
    title, body = ai_preview.with_preview("T", BODY)
    assert body.startswith("🤖 Memphis is favoured tonight.\n_(AI-written") and body.endswith(BODY)
    assert seen["url"] == "https://ai.example/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-key" and seen["json"]["model"] == "some-model"
    facts = seen["json"]["messages"][1]["content"]
    assert "MEM 63%" in facts and "Informational" not in facts and "*" not in facts


@pytest.mark.parametrize("behaviour", ["http_error", "timeout", "bad_json"])
def test_failures_leave_message_unchanged(env, monkeypatch, behaviour):
    def fake_post(*a, **k):
        if behaviour == "timeout":
            raise requests.Timeout("slow")
        return Resp(429, {}) if behaviour == "http_error" else Resp(200, {"unexpected": 1})

    monkeypatch.setattr(ai_preview.requests, "post", fake_post)
    assert ai_preview.with_preview("T", BODY) == ("T", BODY)
