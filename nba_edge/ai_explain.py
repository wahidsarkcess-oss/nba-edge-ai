"""Plain-English "why this pick" notes written by a language model from the model's own numbers.

The language model never makes a pick or a probability: it only rewords facts that NBA EDGE already computed
(win chance, models agreeing, similar past picks, Elo, recent net rating, rest, players out, bookmaker price).
Every note is checked before it is used and dropped when it
  * mentions a number that is not in that pick's facts (an invented statistic),
  * names an NBA team that is not playing in that game,
  * uses betting-tip language ("lock", "guaranteed", "bet the house", ...), or
  * is longer than ``MAX_WORDS`` words.
One request per day covers every pick, so a free tier is plenty. Without a key, or when the service fails, no
note is shown and nothing else changes.

Settings (environment / GitHub repository secrets and variables)
  NBA_EDGE_AI_PROVIDER  groq (default) | xai | off
  GROQ_API_KEY          Groq key (console.groq.com)  - for provider groq
  XAI_API_KEY           xAI key (console.x.ai)       - for provider xai
  NBA_EDGE_AI_MODEL     model id; default openai/gpt-oss-20b on Groq (required for xai)
"""

from __future__ import annotations

import json
import os
import re

import requests

PROVIDERS = {
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "key": "GROQ_API_KEY",
             "model": "openai/gpt-oss-20b"},
    "xai": {"url": "https://api.x.ai/v1/chat/completions", "key": "XAI_API_KEY", "model": None},
}
MAX_WORDS = 45
TIMEOUT = 40
BANNED = ("lock", "guarantee", "can't lose", "cannot lose", "sure thing", "free money", "bet the house",
          "max bet", "smash", "hammer")

SYSTEM = (
    "You explain a sports prediction model's picks to a casual fan in plain English. "
    "Use ONLY the facts given for each pick. Every number you write must appear exactly as written in that "
    "pick's facts; never calculate, round differently or add statistics, players, history or opinions that are "
    "not in the facts. Do not give betting advice or use words like lock or guaranteed. "
    f"Write one or two short sentences per pick, at most {MAX_WORDS - 10} words, saying the main reasons the "
    "model favours the pick (and, if the facts include them, where the bookmakers differ). "
    'Reply with JSON only: {"notes": [{"id": "<id>", "why": "<text>"}]}.'
)


def _provider() -> dict | None:
    name = os.environ.get("NBA_EDGE_AI_PROVIDER", "groq").strip().lower() or "groq"
    p = PROVIDERS.get(name)
    if p is None:
        return None
    key = os.environ.get(p["key"], "").strip()
    model = os.environ.get("NBA_EDGE_AI_MODEL", "").strip() or p["model"]
    return {**p, "api_key": key, "model": model} if key and model else None


def configured() -> bool:
    return _provider() is not None


# ---------------------------------------------------------------- checks

NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _norm(n: str) -> str:
    n = n.replace(",", "")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n


def _allowed_numbers(facts: dict) -> set[str]:
    out: set[str] = set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif v is not None and not isinstance(v, bool):
            out.update(_norm(m) for m in NUM.findall(str(v)))
    walk(facts)
    return out


def _team_names() -> set[str]:
    try:
        from nba_edge.teams import _names
        names = set()
        for full in _names().values():
            names.add(full.lower())
            names.add(full.split()[-1].lower())          # nickname: "Celtics", "Warriors"
        names.discard("")
        return names
    except Exception:  # noqa: BLE001
        return set()


def check(text: str, facts: dict) -> str | None:
    """The reason a note is rejected, or None when it may be shown."""
    if not text or not text.strip():
        return "empty"
    if len(text.split()) > MAX_WORDS:
        return "too long"
    low = text.lower()
    for b in BANNED:
        if b in low:
            return f"betting language: {b}"
    allowed = _allowed_numbers(facts)
    for n in NUM.findall(text):
        if _norm(n) not in allowed:
            return f"number not in the facts: {n}"
    playing = " ".join(str(facts.get(k, "")) for k in ("home", "away", "pick", "match")).lower()
    for name in _team_names():
        if re.search(rf"\b{re.escape(name)}\b", low) and name not in playing:
            return f"team not in this game: {name}"
    return None


# ---------------------------------------------------------------- the request

def _post(provider: dict, messages: list[dict]) -> str:
    r = requests.post(provider["url"], timeout=TIMEOUT,
                      headers={"Authorization": f"Bearer {provider['api_key']}", "Content-Type": "application/json"},
                      json={"model": provider["model"], "messages": messages, "temperature": 0.2,
                            "max_tokens": 2000, "response_format": {"type": "json_object"}})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def explain(picks: list[dict], post=None) -> dict[str, str]:
    """{pick id: note} for the picks whose note passed every check. ``picks`` are {"id", "facts"}; ``post``
    replaces the HTTP call in tests. Never raises: problems mean fewer (or no) notes."""
    provider = _provider()
    if not picks or (provider is None and post is None):
        return {}
    facts = {str(p["id"]): p["facts"] for p in picks}
    user = "Facts for each pick:\n" + json.dumps([{"id": k, "facts": v} for k, v in facts.items()], indent=1)
    try:
        raw = (post or (lambda m: _post(provider, m)))([{"role": "system", "content": SYSTEM},
                                                        {"role": "user", "content": user}])
        notes = json.loads(raw).get("notes", [])
    except Exception as exc:  # noqa: BLE001 - the briefing goes out without notes
        print(f"ai notes skipped: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return {}
    out = {}
    for n in notes if isinstance(notes, list) else []:
        if not isinstance(n, dict):
            continue
        pid, why = str(n.get("id", "")), str(n.get("why", "")).strip()
        if pid not in facts:
            continue
        problem = check(why, facts[pid])
        if problem:
            print(f"ai note for {pid} dropped: {problem}", flush=True)
            continue
        out[pid] = why
    return out
