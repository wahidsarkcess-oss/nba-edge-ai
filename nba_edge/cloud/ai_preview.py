"""Optional AI-written preview for the daily NBA message, via any OpenAI-compatible chat API (e.g. FreeModel).

Configuration (all three required, otherwise nothing is called):
  NBA_EDGE_AI_API_KEY    API key (repository secret)
  NBA_EDGE_AI_BASE_URL   OpenAI-compatible base URL, e.g. https://<provider>/v1 (repository variable)
  NBA_EDGE_AI_MODEL      model name as listed by the provider (repository variable)

The model only receives the text of the predictions message (team codes, probabilities, lines, model totals)
and is told to use nothing else. One request per daily run; any failure returns None and the normal message is
sent unchanged.
"""

from __future__ import annotations

import os
import re

import requests

SYSTEM = ("You write a short preview of tonight's NBA games for a phone notification. Use ONLY the facts in the "
          "user's message: team codes, model win probabilities, projected totals, betting lines and edges. Do not "
          "add injuries, players, records, news or anything else not given. Do not give betting advice or tell the "
          "reader to bet. Plain text, 3 to 4 sentences, at most 90 words. Mention the most lopsided game, the "
          "closest game and one notable over/under lean if present.")


def configured() -> bool:
    return all(os.environ.get(k, "").strip() for k in ("NBA_EDGE_AI_API_KEY", "NBA_EDGE_AI_BASE_URL",
                                                       "NBA_EDGE_AI_MODEL"))


def _facts(body: str) -> str:
    """The message text without markdown and the footer, capped in length."""
    text = body.split("\n\n_")[0]
    text = re.sub(r"[*_🔥🎯]", "", text)
    return text[:3000]


def preview(body: str, timeout: int = 45) -> str | None:
    if not configured():
        return None
    base = os.environ["NBA_EDGE_AI_BASE_URL"].strip().rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    try:
        r = requests.post(url, timeout=timeout, headers={
            "Authorization": f"Bearer {os.environ['NBA_EDGE_AI_API_KEY'].strip()}",
            "Content-Type": "application/json"}, json={
            "model": os.environ["NBA_EDGE_AI_MODEL"].strip(), "temperature": 0.3, "max_tokens": 220,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "Tonight's model output:\n" + _facts(body)}]})
        if r.status_code >= 300:
            print(f"AI preview: HTTP {r.status_code}", flush=True)  # never log the key or the response body
            return None
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"AI preview failed: {type(exc).__name__}", flush=True)
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models
    return text[:700] or None


def with_preview(title: str, body: str) -> tuple[str, str]:
    """Prepend the AI preview to a predictions message when available."""
    text = preview(body)
    if not text:
        return title, body
    return title, f"🤖 {text}\n_(AI-written from the model's numbers)_\n\n{body}"
