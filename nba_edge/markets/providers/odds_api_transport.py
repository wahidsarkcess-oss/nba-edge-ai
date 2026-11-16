"""HTTPS transport for The Odds API (Phase E5c). Standard library only (urllib); one GET per call; no retries.

Safety rules
    * HTTPS to https://api.the-odds-api.com only, and only the endpoints in ``ENDPOINTS`` (NBA odds).
    * The API key is read from the environment variable ``NBA_EDGE_ODDS_API_KEY`` at call time, sent ONLY in the
      ``x-api-key`` request header (documented: "or in the `x-api-key` request header for extra privacy"), never in
      the URL, never stored on the object, never logged. ``repr``/``str`` show only the variable NAME.
    * Redirects are refused (urllib would otherwise forward request headers - including the key - to the new
      location); a 3xx response is returned like any other HTTP status and is archived for inspection.
    * HTTP error responses (4xx/5xx) are returned as (status, headers, body) so they can be archived.
    * Every other failure raises ``TransportError`` carrying only a fixed category (``CATEGORIES``); the original
      exception is discarded (``from None``) so no message, URL, header or credential can travel with it.
    * The response body is capped (``max_bytes``); a larger body is refused rather than truncated silently.
"""

from __future__ import annotations

import os
import re
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request

API_BASE = "https://api.the-odds-api.com"
KEY_ENV = "NBA_EDGE_ODDS_API_KEY"
TIMEOUT_SECONDS = 30
MAX_RESPONSE_BYTES = 5_000_000
ENDPOINTS = {"GET /v4/sports/basketball_nba/odds": "/v4/sports/basketball_nba/odds"}
CATEGORIES = ("missing_api_key", "invalid_api_key_format", "invalid_request", "timeout", "connection_error",
              "tls_error", "response_too_large", "unexpected_error")
_KEY_FORMAT = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_SECRET_PARAM = re.compile(r"(api[_-]?key|apikey|^key$|token|secret|passw|auth|signature|session|cookie|credential)",
                           re.I)


class TransportError(RuntimeError):
    """A transport failure reduced to a fixed category; never carries the original message."""

    def __init__(self, category: str):
        category = category if category in CATEGORIES else "unexpected_error"
        super().__init__(f"transport failed: {category}")
        self.category = category


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None                      # urllib then raises HTTPError for the 3xx, which ``get`` returns as-is


def _default_opener():
    return urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context()))


class OddsApiHttpTransport:
    name = "the_odds_api_https"

    def __init__(self, key_env: str = KEY_ENV, timeout: float = TIMEOUT_SECONDS, opener=None,
                 max_bytes: int = MAX_RESPONSE_BYTES):
        self._key_env = key_env
        self.timeout = float(timeout)
        self._opener = opener
        self.max_bytes = int(max_bytes)
        self.calls = 0

    def __repr__(self) -> str:
        return f"OddsApiHttpTransport(key_env={self._key_env!r}, timeout={self.timeout:g})"

    __str__ = __repr__

    # ---------------------------------------------------------------- key handling (value never leaves this class)

    def key_present(self) -> bool:
        return bool((os.environ.get(self._key_env) or "").strip())

    def _key(self) -> str:
        key = (os.environ.get(self._key_env) or "").strip()
        if not key:
            raise TransportError("missing_api_key")
        if not _KEY_FORMAT.match(key):
            raise TransportError("invalid_api_key_format")
        return key

    def contains_secret(self, data) -> bool:
        """True if the configured key occurs in ``data`` (bytes or text). Fails closed (True) if the key is set
        but malformed, because a reliable check is then impossible."""
        raw = (os.environ.get(self._key_env) or "").strip()
        if not raw:
            return False
        if not _KEY_FORMAT.match(raw):
            return True
        if isinstance(data, (bytes, bytearray)):
            return raw.encode() in bytes(data)
        return raw in str(data)

    # ---------------------------------------------------------------- the single request

    def url_for(self, endpoint: str, params: dict) -> str:
        """The request URL (no credentials). Raises TransportError('invalid_request') for anything not allowed."""
        path = ENDPOINTS.get(endpoint)
        if path is None or not isinstance(params, dict):
            raise TransportError("invalid_request")
        query = {str(k): str(v) for k, v in params.items() if k != "sport"}
        if any(_SECRET_PARAM.search(k) for k in query):
            raise TransportError("invalid_request")
        url = f"{API_BASE}{path}?{urllib.parse.urlencode(sorted(query.items()))}"
        if not url.startswith("https://"):
            raise TransportError("invalid_request")
        return url

    def get(self, endpoint: str, params: dict):
        """Exactly one HTTPS GET. Returns (status, headers, body_bytes); raises TransportError otherwise."""
        url = self.url_for(endpoint, params)
        key = self._key()
        request = urllib.request.Request(url, method="GET", headers={
            "x-api-key": key, "Accept": "application/json", "User-Agent": "nba-edge-ai-odds-capture"})
        del key
        opener = self._opener or _default_opener()
        self.calls += 1
        try:
            with opener.open(request, timeout=self.timeout) as resp:
                status, headers, body = int(resp.status), dict(resp.headers.items()), resp.read(self.max_bytes + 1)
        except urllib.error.HTTPError as err:
            try:
                status, headers = int(err.code), dict(err.headers.items()) if err.headers else {}
                body = err.read(self.max_bytes + 1) or b""
            except Exception:
                raise TransportError("unexpected_error") from None
        except urllib.error.URLError as err:
            reason = getattr(err, "reason", None)
            category = ("timeout" if isinstance(reason, (socket.timeout, TimeoutError)) else
                        "tls_error" if isinstance(reason, ssl.SSLError) else "connection_error")
            raise TransportError(category) from None
        except (socket.timeout, TimeoutError):
            raise TransportError("timeout") from None
        except ssl.SSLError:
            raise TransportError("tls_error") from None
        except OSError:
            raise TransportError("connection_error") from None
        except Exception:
            raise TransportError("unexpected_error") from None
        finally:
            request.headers.clear()
            request.unredirected_hdrs.clear()
        if len(body) > self.max_bytes:
            raise TransportError("response_too_large")
        return status, headers, bytes(body)
