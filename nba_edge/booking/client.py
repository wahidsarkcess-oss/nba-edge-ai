"""The Manage Bet Codes API calls the app needs, and nothing more (https://managebetcodes.app/docs, read 2026-12-24).

  GET  /bookmakers              which bookmakers the provider supports; needs no key
  POST /events/search           find fixtures by their two teams; 0 credits, 1 data unit per query
  POST /resolve                 turn picks into a plan that is good for 10 minutes; 0 credits, 1 data unit per pick
  POST /book                    create the code of a plan; costs ``CREDITS_PER_CODE`` credits
  GET  /operations/{id}         what became of a request whose answer was lost; 0 credits
  GET  /operations?...          the same, by the request's Idempotency-Key, where no number came back; 0 credits

The key goes only into the ``X-API-Key`` header of requests to ``API``. Redirects are not followed, so it can't be
carried to another address, and it never appears in an error, a log or a repr. Every call is made once: nothing here
retries. For ``/book`` every answer that does not prove what happened is ``OutcomeUnknown``: a code may exist and
credits may be held, so the request must not be repeated blindly (the provider's documentation says the same).
"""

from __future__ import annotations

import json
import re

import requests

API = "https://api.managebetcodes.app/v1"
CREDITS_PER_CODE = 2              # the documented price of POST /book, per code
TIMEOUT = (10, 45)                # seconds to connect, seconds to answer
BOOK_TIMEOUT = (10, 100)          # longer, so that the provider's own time-out, which names the operation, comes first
_UNDECIDED = ("outcome_unknown", "timeout", "idempotency_conflict")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_CODE = re.compile(r"[a-z_]{1,40}")      # an error code: plain words, so that nothing else can be shown in its place

# the provider's documented error codes, in the app's words
MESSAGES = {
    "invalid_key": "Manage Bet Codes did not accept the API key. Check MBC_API_KEY in Streamlit Secrets.",
    "account_blocked": "Manage Bet Codes has blocked this account. Contact their support.",
    "plan_required": "The Manage Bet Codes free trial or plan limit is used up.",
    "free_trial_exhausted": "The Manage Bet Codes free data trial is used up or over.",
    "regular_data_cap_reached": "The monthly data limit of the Manage Bet Codes plan is reached.",
    "email_unverified": "Verify your email address on the Manage Bet Codes dashboard first.",
    "api_terms_not_accepted": "Accept the API terms on the Manage Bet Codes dashboard first.",
    "keys_revoked": "This Manage Bet Codes key was revoked. Create a new one.",
    "plan_expired": "The 10 minutes of this check are over. Check the selections again.",
    "plan_used": "This check was already used for a code. Check the selections again.",
    "plan_not_found": "The provider no longer has this check. Check the selections again.",
    "games_not_bookable": "The bookmaker can't book every selection any more, so no code was created.",
    "odds_changed": "The odds have changed, so no code was created. Check the selections again.",
    "book_unsupported": "The provider can't create codes for this bookmaker.",
    "book_failed": "The bookmaker refused to create the code.",
    "unsupported_bookmaker": "The provider does not support this bookmaker.",
    "bookmaker_unavailable": "The bookmaker did not answer the provider. Try again later.",
    "api_quota_exhausted": "There are not enough Manage Bet Codes credits.",
    "plan_quota_exhausted": "Today's Manage Bet Codes credits are used up.",
    "search_quota_exhausted": "Today's Manage Bet Codes data limit is reached.",
    "rate_limited": "Too many requests in a short time. Wait a minute.",
    "operation_not_found": "The provider has no record of this request.",
}
UNKNOWN = ("The provider's answer did not arrive, so a code may or may not have been created, and credits may be held. The "
           "app has not tried again.")


class ApiError(Exception):
    """A call that failed. ``str()`` is safe to show: it never holds the key or the provider's raw text."""

    def __init__(self, message: str, code: str = "", status: int | None = None, request_id: str = "",
                 operation_id: str = ""):
        super().__init__(message)
        self.code, self.status, self.request_id, self.operation_id = code, status, request_id, operation_id


class OutcomeUnknown(ApiError):
    """A request for a code whose outcome is not known. Never send it again without looking first."""


def _token(value, pattern=_ID) -> str:
    """An id or error code from the provider if it looks like one, else an empty text."""
    return value if isinstance(value, str) and pattern.fullmatch(value) and "mbc_" not in value else ""      # no API key


def _body(response) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _error(response) -> ApiError:
    """The documented envelope {"error": {"code", "message", "request_id", "details"}} as an ``ApiError``."""
    envelope = _body(response).get("error")
    envelope = envelope if isinstance(envelope, dict) else {}
    details = envelope.get("details")
    details = details if isinstance(details, dict) else {}
    code = _token(envelope.get("code"), _CODE)
    message = MESSAGES.get(code) or f"Manage Bet Codes answered with an error ({code or f'HTTP {response.status_code}'})."
    return ApiError(message, code, response.status_code, _token(envelope.get("request_id")),
                    _token(details.get("operation_id")))


class ManageBetCodes:
    def __init__(self, api_key: str):
        if not isinstance(api_key, str) or not re.fullmatch(r"[\x21-\x7e]{8,512}", api_key):
            raise ValueError("The Manage Bet Codes API key is missing or unreadable.")     # never with the value
        self.__key = api_key

    def __repr__(self) -> str:
        return "ManageBetCodes(key hidden)"

    def __reduce__(self):
        raise TypeError("The API client can't be stored or copied.")

    def _headers(self, **more) -> dict:
        return {"X-API-Key": self.__key, "Accept": "application/json", **more}

    def _clean(self, data: dict) -> dict:
        """The answer, or nothing if it repeats the key: what the app shows and records can't hold it then."""
        return {} if self.__key in json.dumps(data) else data

    def _read(self, call) -> dict:
        """One call that makes no code: its JSON object, or ``ApiError``."""
        try:
            response = call()
        except requests.Timeout:
            raise ApiError("Manage Bet Codes took too long to answer. No code was requested.", "client_timeout") from None
        except requests.RequestException:
            raise ApiError("Manage Bet Codes can't be reached right now. No code was requested.", "client_network") from None
        if not 200 <= response.status_code < 300:
            raise _error(response)
        if not (data := self._clean(_body(response))):
            raise ApiError("Manage Bet Codes sent an answer the app can't read. No code was requested.", "bad_response",
                           response.status_code)
        return data

    def bookmakers(self) -> dict:
        """The provider's public list. The key is not sent: it is not needed."""
        return self._read(lambda: requests.get(f"{API}/bookmakers", headers={"Accept": "application/json"}, timeout=TIMEOUT,
                                               allow_redirects=False))

    def search(self, bookmaker: str, sport: str, queries: list[dict]) -> dict:
        payload = {"bookmaker": bookmaker, "sport": sport, "queries": queries, "include_markets": False,
                   "include_unbookable": False, "detail": "agent"}
        return self._read(lambda: requests.post(f"{API}/events/search", json=payload, headers=self._headers(),
                                                timeout=TIMEOUT, allow_redirects=False))

    def resolve(self, bookmaker: str, picks: list[dict]) -> dict:
        payload = {"bookmaker": bookmaker, "picks": picks, "strict": True, "accept_odds_change": False, "detail": "agent"}
        return self._read(lambda: requests.post(f"{API}/resolve", json=payload, headers=self._headers(), timeout=TIMEOUT,
                                                allow_redirects=False))

    def operation(self, operation_id: str) -> dict:
        if not _token(operation_id):
            raise ApiError("The provider gave no number for this request, so it can't be looked up here.", "no_operation")
        return self._read(lambda: requests.get(f"{API}/operations/{operation_id}", headers=self._headers(), timeout=TIMEOUT,
                                               allow_redirects=False))

    def operations(self, idempotency_key: str) -> dict:
        """The provider's entries for the booking request that was sent with this key."""
        asked = {"idempotency_key": idempotency_key, "action": "book", "limit": 10}
        return self._read(lambda: requests.get(f"{API}/operations", params=asked, headers=self._headers(), timeout=TIMEOUT,
                                               allow_redirects=False))

    def book(self, bookmaker: str, plan_id: str, idempotency_key: str) -> dict:
        """SPENDS CREDITS: ask once for the booking code of a plan. All or nothing (strict), and no changed odds.

        ``ApiError``: the provider refused, no code was created. ``OutcomeUnknown``: nobody knows."""
        payload = {"bookmaker": bookmaker, "plan_id": plan_id, "strict": True, "accept_odds_change": False}
        headers = self._headers(**{"Idempotency-Key": idempotency_key})
        try:
            response = requests.post(f"{API}/book", json=payload, headers=headers, timeout=BOOK_TIMEOUT,
                                     allow_redirects=False)
        except requests.RequestException:
            raise OutcomeUnknown(UNKNOWN, "client_timeout") from None
        if 200 <= response.status_code < 300:
            data = self._clean(_body(response))
            if data.get("success") is True and isinstance(data.get("code"), str) and data["code"].strip():
                return data
            raise OutcomeUnknown(UNKNOWN, "bad_response", response.status_code, _token(data.get("request_id")))
        e = _error(response)
        # only a refusal (4xx) proves that no code was created: 5xx, a redirect and a time-out do not, and neither does a
        # conflict with an earlier request under the same Idempotency-Key
        if 400 <= response.status_code < 500 and response.status_code != 408 and e.code not in _UNDECIDED:
            raise e
        raise OutcomeUnknown(UNKNOWN, e.code, e.status, e.request_id, e.operation_id)
