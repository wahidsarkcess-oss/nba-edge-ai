"""The Manage Bet Codes API calls the app needs, and nothing more (https://managebetcodes.app/docs, read 2026-12-24).

  GET  /bookmakers              which bookmakers the provider supports; needs no key
  POST /events/search           find fixtures by their two teams; 0 credits, 1 data unit per query
  POST /resolve                 turn picks into a plan that is good for 10 minutes; 0 credits, 1 data unit per pick
  POST /book                    create the code of a plan; costs ``CREDITS_PER_CODE`` credits
  GET  /operations/{id}         what became of a request whose answer was lost; 0 credits
  GET  /operations?...          the same, by the request's Idempotency-Key, where no number came back; 0 credits
  GET  /usage                   what is left of the account's credits and data units; 0 credits

The key goes only into the ``X-API-Key`` header of requests to ``API``. Redirects are not followed, so it can't be
carried to another address, and it never appears in an error, a log or a repr. Every call is made once: nothing here
retries. For ``/book`` every answer that does not prove what happened is ``OutcomeUnknown``: a code may exist and
credits may be held, so the request must not be repeated blindly (the provider's documentation says the same).

What goes wrong is told in the app's own words (``ApiError``), with what to do about it and with ``Details``: the step, the HTTP status,
the provider's error code, names of fields and its request number. The provider's own sentences are never shown, and every answer goes
through ``nba_edge.booking.answers`` first: one that is absurdly long or deep is not read, and what resembles the key is taken out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

import requests

from nba_edge.booking.answers import NOTHING, PART, WHOLE, Incomplete, KeyFilter, TooMuch, read

API = "https://api.managebetcodes.app/v1"
CREDITS_PER_CODE = 2              # the documented price of POST /book, per code
TIMEOUT = (10, 45)                # seconds to connect, seconds to answer
BOOK_TIMEOUT = (10, 100)          # longer, so that the provider's own time-out, which names the operation, comes first
LONG = 20                         # picks: a slip with more of them takes longer to check
_UNDECIDED = ("outcome_unknown", "timeout", "idempotency_conflict")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_CODE = re.compile(r"[a-z_]{1,40}")      # an error code: plain words, so that nothing else can be shown in its place
_FIELD = re.compile(r"[A-Za-z_]{1,40}")  # the name of a field: no digits, so that no number or key can be shown in its place
_WORD = re.compile(r"[A-Za-z0-9_:+.-]{1,60}")        # a status, a market or a selection: no spaces, so no sentence
_KINDS = {type(None): "nothing", dict: "an object", list: "a list", str: "a text", bool: "yes or no"}
# half of a character (a lone surrogate), as an emoji that was cut in two leaves it: JSON lets it pass, but it can't be written
HALF = re.compile("[\ud800-\udfff]")
_LONGEST_CODE = 100               # a booking code has about ten signs

# the steps of a check, the paid request, and the look-ups: of a request whose outcome is not known, and of what is left
LOOKUP, SEARCH, RESOLVE, VALIDATION, BOOKING = "Bookmaker lookup", "Event search", "Resolve", "Validation", "Booking"
EARLIER, USAGE = "Look-up of an earlier request", "Look-up of your credits"
_WHOSE = ("account", "keys", "recent_charges")       # of GET /usage: whose account it is, its keys and what they were used for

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
    "plan_quota_exhausted": "There are not enough Manage Bet Codes credits left. A plan with daily credits has new ones at midnight, "
                            "Ghana time. The free credits are given only once.",
    "search_quota_exhausted": "Today's Manage Bet Codes data limit is reached.",
    "rate_limited": "Too many requests in a short time. Wait a minute.",
    "operation_not_found": "The provider has no record of this request.",
    "invalid_request": "Manage Bet Codes did not accept the app's request.",
    "too_many_queries": "The app asked for more matches than Manage Bet Codes allows at once.",
    "page_expired": "The provider's list of matches changed during the check.",
    "internal_error": "Manage Bet Codes had a problem of its own.",
    "timeout": "Manage Bet Codes ran out of time.",
}
FORMER = ("Today's Manage Bet Codes credits are used up.",)      # what an earlier version said, as a record can still have it
UNKNOWN = ("The provider's answer did not arrive or was unclear, so a code may or may not have been created, and credits may be "
           "held. The app has not tried again.")
UNREAD = ("The provider's answer is {}, so the app did not read it. A code may or may not have been created, and credits may be held. The "
          "app has not tried again.")
UNUSED = ("The provider's answer holds text that looks like the API key, so the app did not use it. A code may or may not have been "
          "created, and credits may be held. The app has not tried again.")
# errors that the owner can only settle on the provider's dashboard
_ACCOUNT = ("account_blocked", "plan_required", "free_trial_exhausted", "regular_data_cap_reached", "email_unverified",
            "api_terms_not_accepted", "api_quota_exhausted")
_SCREENSHOT = "take a screenshot of the details below. They hold no key, no password and no picks."


@dataclass(frozen=True)
class Details:
    """What is known about a call, for the owner and for support. All of it can be shown: the key, the picks and the provider's own
    sentences have no place in it. Of an answer there are only the names of fields, its error code and its request number."""
    stage: str = ""
    status: int | None = None
    valid_json: bool | None = None       # None: no answer came, or the app did not read it
    code: str = ""                       # the provider's
    missing: tuple[str, ...] = ()        # names of fields that the app needs
    others: tuple[str, ...] = ()         # names of the other fields, if one is missing: a renamed one is among them
    note: str = ""                       # in the app's words
    request_id: str = ""
    withheld: bool = False               # a part of the API key was in the answer: its request number and names of fields are not told,
                                         # and a booking that it was about gets a lasting warning
    earlier: bool = False                # it was in an answer before this one, so what this one says can be told

    def __post_init__(self):
        if self.withheld:
            object.__setattr__(self, "others", ())
            object.__setattr__(self, "request_id", "")

    def rows(self) -> tuple[tuple[str, str], ...]:
        """(name, value) of all that is known; nothing without a step."""
        rows = (("Step", self.stage), ("HTTP status", str(self.status or "")),
                ("Answer", {True: "valid JSON", False: "not valid JSON", None: "not read" if self.status else "none"}[self.valid_json]),
                ("Error code", self.code), ("Missing", ", ".join(self.missing)), ("Other fields", ", ".join(self.others)),
                ("Note", self.note), ("Request number", self.request_id),
                ("Left out", "text that looks like the API key" + ("" if self.withheld else ", in an earlier answer")
                 if self.withheld or self.earlier else ""))
        return tuple((name, value) for name, value in rows if value) if self.stage else ()


class Reply(dict):
    """The JSON object of a successful answer, with what is known about the call."""
    details = Details()


class ApiError(Exception):
    """A call that failed, or an answer that can't be used. ``str()``, ``details`` and ``next_step`` (what the owner can do) are safe to
    show: they never hold the key or the provider's raw text."""

    def __init__(self, message: str, code: str = "", status: int | None = None, request_id: str = "",
                 operation_id: str = "", details: Details | None = None, next_step: str = ""):
        super().__init__(message)
        self.code, self.status, self.request_id, self.operation_id = code, status, request_id, operation_id
        self.details, self.next_step = details or Details(), next_step


class OutcomeUnknown(ApiError):
    """A request for a code whose outcome is not known. Never send it again without looking first. ``facts``: what an answer said that did
    not settle it, in sentences that can be saved and shown."""
    facts: tuple[str, ...] = ()


def _token(value, pattern=_ID) -> str:
    """An id or error code from the provider if it looks like one, else an empty text."""
    return value if isinstance(value, str) and pattern.fullmatch(value) and "mbc_" not in value.lower() else ""      # no API key


def _code(value, withheld: bool) -> str:
    """An error code from the provider, but only a documented one if a part of the API key was in the answer."""
    code = _token(value, _CODE)
    return code if not withheld or code in MESSAGES or code in _UNDECIDED else ""


def kind(value) -> str:
    """What sort of JSON value it is."""
    return next((text for sort, text in _KINDS.items() if isinstance(value, sort)), "a number")


def word(value) -> str:
    """A status, a market or a selection of an answer for a message. Of a text that doesn't look like one only that it is a text."""
    return (_token(value, _WORD) if isinstance(value, str) else str(value)[:20] if isinstance(value, (int, float)) else "") or kind(value)


def name(value) -> str:
    """The name of a team or competition in an answer for a message: letters, digits and what names have between them."""
    if not isinstance(value, str):
        return kind(value)
    text = " ".join(re.sub(r"[^\w .&'()-]+", " ", value).split())[:60]
    return text if text and "mbc_" not in text.lower() else "a text"


def form(value) -> str:
    """How a time is written that the app can't read, for a message: with 0 for every figure and x for every letter, but for those that say
    where it goes on (T) and in which time zone it is. Of a text without a figure, or a long one, only that it is a text."""
    if not isinstance(value, str) or len(value) > 40 or not re.search("[0-9]", value):
        return kind(value)
    like = re.sub("[A-Za-z]+", lambda m: m[0] if m[0] in ("T", "Z", "UTC", "GMT") else "x" * len(m[0]), re.sub("[0-9]", "0", value))
    return f"a text like {re.sub('[^0A-Za-z +:.,/-]', '?', like)}"


def booking_code(value) -> str:
    """The code in an answer, or an empty text if nobody could use what is in its place."""
    code = value.strip() if isinstance(value, str) else ""
    return "" if len(code) > _LONGEST_CODE or HALF.search(code) else code


def gaps(parts: Iterable, needed: Iterable[str], prefix: str = "") -> dict:
    """``missing`` and ``others`` for ``Details`` if one of these parts of an answer lacks a field that the app needs, else nothing. Only
    names, never what the fields hold: at most twelve, and those that don't look like a name are counted."""
    parts, needed = [x if isinstance(x, dict) else {} for x in parts], tuple(needed)
    missing = tuple(f"{prefix}{name}" for name in needed if any(x.get(name) is None for x in parts))
    if not missing:
        return {}
    others = dict.fromkeys(k for x in parts for k in x if k not in needed)
    told = [f"{prefix}{k}" for k in others if _token(k, _FIELD)][:12]
    return {"missing": missing, "others": (*told, *([f"{len(others) - len(told)} more"] if len(others) > len(told) else []))}


def about(answer) -> Details:
    """What is known about the call that brought an answer."""
    return getattr(answer, "details", None) or Details()


def _end(stage: str) -> str:
    return "This look-up changed nothing." if stage in (EARLIER, USAGE) else "No code was requested."


def unusable(answer, what: str, stage: str = "", **more) -> ApiError:
    """The error for an answer that the provider reported as a success and that the app can't use. ``what``: in plain words. ``more``:
    what else ``Details`` should say."""
    seen = about(answer)
    seen = replace(seen, **{"stage": stage or seen.stage, **more})
    return ApiError(f"{seen.stage or 'A step'} failed: {what} {_end(seen.stage)}", "bad_response", seen.status, seen.request_id,
                    details=seen, next_step=f"Try once more in a few minutes. If it stays like this, {_SCREENSHOT}")


def _unclear(status: int, valid: bool | None, sent) -> tuple[str, ...]:
    """What an answer says that has the status of a success and does not clearly bring a code. The owner may have paid for one: so a code
    that it names is not kept from them, and what is different than documented is told, by the names of fields."""
    known, code = Details(BOOKING, status, valid), ""
    if isinstance(sent, dict):
        code = booking_code(sent.get("code"))
        known = replace(known, **gaps([sent], ("success", "code")),
                        note=f"success: {word(sent.get('success'))}, code: {kind(sent.get('code'))}")
    elif valid:
        known = replace(known, note=f"{kind(sent)} instead of an object")
    facts = " · ".join(("Details for support", *(f"{name}: {value}" for name, value in known.rows())))
    if not re.fullmatch("[A-Za-z0-9]{3,32}", code):
        return (facts,)
    return f"The answer names the code {code}, but does not say that it was made. Look it up before you use it.", facts


def _next_step(code: str, status: int, wait: str) -> str:
    """What the owner can do about an answer that is an error. ``wait``: for how long, if the provider says so. Nothing here tells them to
    go on asking."""
    if code in _ACCOUNT:
        return "Open your Manage Bet Codes dashboard and settle it there. Checking again before that changes nothing."
    if code == "plan_quota_exhausted":
        return "Wait for the new credits, or choose a plan on your Manage Bet Codes dashboard. Checking again before that changes nothing."
    if code == "search_quota_exhausted":
        return "This is a limit per day: try again tomorrow. Checking again before that changes nothing."
    if code in ("invalid_key", "keys_revoked") or status == 401:
        return ("Copy the key on your Manage Bet Codes dashboard into MBC_API_KEY in Streamlit Secrets again. Never send it to "
                "anyone.")
    if code == "rate_limited" or status == 429:
        return f"Wait {wait or 'a minute'}, then try once more."
    if status >= 500 or code in ("bookmaker_unavailable", "timeout"):
        return f"Try again in a few minutes. If it stays like this, {_SCREENSHOT}"
    return f"Checking again will most likely bring the same answer. To find the cause, {_SCREENSHOT}"


def soon_over(e: ApiError) -> bool:
    """Whether the same question can have an answer in a few minutes: the provider was busy, out of order or out of reach, and nothing has to
    be settled or changed before."""
    if e.code in (*_ACCOUNT, "plan_quota_exhausted", "search_quota_exhausted", "invalid_key", "keys_revoked"):
        return False
    return e.code in ("client_timeout", "client_network", "bad_response", "bookmaker_unavailable", "timeout") \
        or e.status == 429 or (e.status or 0) >= 500


def _error(status: int, body: dict, withheld: bool) -> ApiError:
    """The documented envelope {"error": {"code", "message", "request_id", "details"}} as an ``ApiError``."""
    envelope = body.get("error")
    envelope = envelope if isinstance(envelope, dict) else {}
    details = envelope.get("details")
    details = details if isinstance(details, dict) else {}
    code = _code(envelope.get("code"), withheld)
    message = MESSAGES.get(code) or f"Manage Bet Codes answered with an error ({code or f'HTTP {status}'})."
    return ApiError(message, code, status, _token(envelope.get("request_id")), _token(details.get("operation_id")))


def without_key(client: ManageBetCodes, saved: list) -> tuple[list, bool]:
    """(what an earlier version of the app saved of the provider, as the client would take it today: None instead of a text that resembles
    the API key; whether there was such a text)."""
    left, found = client._filter.clean(saved)
    return left, found > NOTHING


class ManageBetCodes:
    def __init__(self, api_key: str):
        if not isinstance(api_key, str) or not re.fullmatch(r"[\x21-\x7e]{8,512}", api_key):
            raise ValueError("The Manage Bet Codes API key is missing or unreadable.")     # never with the value
        self.__key, self._filter = api_key, KeyFilter(api_key, (*MESSAGES, *_UNDECIDED))

    def __repr__(self) -> str:
        return "ManageBetCodes(key hidden)"

    def __reduce__(self):
        raise TypeError("The API client can't be stored or copied.")

    def _headers(self, **more) -> dict:
        return {"X-API-Key": self.__key, "Accept": "application/json", **more}

    def _take(self, response, asked: str = "", without: tuple[str, ...] = ()) -> tuple:
        """(the JSON value of an answer without anything that resembles the key; how much of the key was in it; whether it was JSON;
        ``TooMuch`` if the app did not read it). ``asked``: the number of the operation that the answer should be about. ``without``: the
        fields of the answer that nobody here needs. They are dropped before anything looks at them."""
        try:
            sent = read(response)
        except TooMuch as e:
            return None, self._filter.look(response), None, e
        except ValueError:
            return None, self._filter.look(response), False, None
        if without and isinstance(sent, dict):
            sent = {name: x for name, x in sent.items() if name not in without}
        return *self._filter.clean(sent, asked), True, None

    def _number(self, response) -> tuple[str | None, int]:
        """(the request number in the header of an answer; how much of the key was in it)."""
        sent, found = self._filter.clean({"request_id": (getattr(response, "headers", None) or {}).get("X-Request-ID")})
        return sent["request_id"], found

    def _read(self, stage: str, call, asked: str = "", without: tuple[str, ...] = ()) -> Reply:
        """One call that makes no code: its JSON object, or ``ApiError``. ``stage``: what the owner reads as the step that failed.
        ``asked`` and ``without``: as for _take()."""
        later = "Try again in a few minutes."
        try:
            response = call()
        except requests.Timeout:
            raise ApiError(f"Manage Bet Codes took too long to answer. {_end(stage)}", "client_timeout", next_step=later,
                           details=Details(stage, note="no answer in time")) from None
        except requests.RequestException:
            raise ApiError(f"Manage Bet Codes can't be reached right now. {_end(stage)}", "client_network", next_step=later,
                           details=Details(stage, note="no connection")) from None
        sent, found, valid, unread = self._take(response, asked, without)
        data = sent if isinstance(sent, dict) else {}
        envelope = data.get("error") if isinstance(data.get("error"), dict) else {}
        inner = envelope.get("details") if isinstance(envelope.get("details"), dict) else {}
        headers = getattr(response, "headers", None) or {}
        number, there = self._number(response)
        withheld = max(found, there) >= PART
        numbers = (data.get("request_id"), envelope.get("request_id"), number)
        codes = [x for x in (_code(envelope.get("code"), withheld), _code(inner.get("code"), withheld)) if x]
        known = Details(stage, response.status_code, valid, " / ".join(codes), note=f"{unread}, over {unread.limit}" if unread else "",
                        request_id=next((x for x in map(_token, numbers) if x), ""), withheld=withheld)
        if not 200 <= response.status_code < 300:
            e = _error(response.status_code, data, withheld)
            known = replace(known, **gaps([data], ["error"])) if data else known
            wait = re.fullmatch("[1-9][0-9]{0,3}", str(headers.get("Retry-After")))
            wait = f"{wait[0]} seconds" if wait else ""
            said = str(e).removesuffix(" Wait a minute.") if wait else e          # the next step says how long
            raise ApiError(f"{said} {_end(stage)}", e.code, e.status, known.request_id, e.operation_id, known,
                           _next_step(e.code, response.status_code, wait))
        reply = Reply(data)
        reply.details = known
        if unread:
            raise unusable(reply, "Manage Bet Codes did not answer in the agreed format. "
                                  f"Its answer is {unread}, so the app did not read it.")
        if not valid:
            raise unusable(reply, "Manage Bet Codes did not answer in the agreed format.")
        if not isinstance(sent, dict):
            raise unusable(reply, "the answer of Manage Bet Codes is built differently than documented.",
                           note=f"{kind(sent)} instead of an object")
        if found == WHOLE:
            raise unusable(reply, "the answer of Manage Bet Codes repeats the API key, so nothing of it is used.")
        if not data:
            raise unusable(reply, "the answer of Manage Bet Codes is empty.")
        return reply

    def bookmakers(self) -> dict:
        """The provider's public list. The key is not sent: it is not needed."""
        return self._read(LOOKUP, lambda: requests.get(f"{API}/bookmakers", headers={"Accept": "application/json"},
                                                       timeout=TIMEOUT, allow_redirects=False))

    def search(self, bookmaker: str, sport: str, queries: list[dict], start: int = 0) -> dict:
        """The matches for each question. ``start``: where in their lists, for a further page of them."""
        payload = {"bookmaker": bookmaker, "sport": sport, "queries": queries, "include_markets": False,
                   "include_unbookable": False, "detail": "agent", **({"offset": start} if start else {})}
        return self._read(SEARCH, lambda: requests.post(f"{API}/events/search", json=payload, headers=self._headers(),
                                                        timeout=TIMEOUT, allow_redirects=False))

    def resolve(self, bookmaker: str, picks: list[dict]) -> dict:
        payload = {"bookmaker": bookmaker, "picks": picks, "strict": True, "accept_odds_change": False, "detail": "agent"}
        return self._read(RESOLVE, lambda: requests.post(f"{API}/resolve", json=payload, headers=self._headers(),
                                                         timeout=BOOK_TIMEOUT if len(picks) > LONG else TIMEOUT, allow_redirects=False))

    def operation(self, operation_id: str) -> dict:
        if not _token(operation_id):
            raise ApiError("The provider gave no number for this request, so it can't be looked up here.", "no_operation")
        return self._read(EARLIER, lambda: requests.get(f"{API}/operations/{operation_id}", headers=self._headers(),
                                                        timeout=TIMEOUT, allow_redirects=False), operation_id)

    def operations(self, idempotency_key: str) -> dict:
        """The provider's entries for the booking request that was sent with this key."""
        asked = {"idempotency_key": idempotency_key, "action": "book", "limit": 10}
        return self._read(EARLIER, lambda: requests.get(f"{API}/operations", params=asked, headers=self._headers(),
                                                        timeout=TIMEOUT, allow_redirects=False))

    def usage(self) -> dict:
        """What is left on the owner's account. The answer also has their name, a part of their e-mail address, the beginnings of their keys
        and their charges, of which only one is asked for: all of that is dropped unread. See nba_edge.booking.usage."""
        return self._read(USAGE, lambda: requests.get(f"{API}/usage", params={"charges_limit": 1}, headers=self._headers(),
                                                      timeout=TIMEOUT, allow_redirects=False), without=_WHOSE)

    def book(self, bookmaker: str, plan_id: str, idempotency_key: str) -> dict:
        """SPENDS CREDITS: ask once for the booking code of a plan. All or nothing (strict), and no changed odds.

        ``ApiError``: the provider refused, no code was created. ``OutcomeUnknown``: nobody knows. If a part of the API key was in the
        answer, both and the answer itself say so: see about()."""
        payload = {"bookmaker": bookmaker, "plan_id": plan_id, "strict": True, "accept_odds_change": False}
        headers = self._headers(**{"Idempotency-Key": idempotency_key})
        try:
            response = requests.post(f"{API}/book", json=payload, headers=headers, timeout=BOOK_TIMEOUT,
                                     allow_redirects=False)
        except requests.RequestException:
            raise OutcomeUnknown(UNKNOWN, "client_timeout") from None
        sent, found, valid, unread = self._take(response)
        seen = Details(withheld=max(found, self._number(response)[1]) >= PART)
        if unread:                                            # whatever its HTTP status says: nobody knows what is in it
            raise OutcomeUnknown(UNREAD.format(unread), "bad_response", response.status_code, details=seen)
        data = sent if isinstance(sent, dict) else {}
        if 200 <= response.status_code < 300:
            if found < WHOLE and data.get("success") is True and booking_code(data.get("code")):
                answer = data if isinstance(data, Incomplete) else Reply(data)
                answer.details = seen
                return answer
            lost = isinstance(data, Incomplete) and data.get("code", "") is None            # the text that was taken out was in its place
            seen = Details(withheld=seen.withheld or lost)
            e = OutcomeUnknown(UNUSED if seen.withheld else UNKNOWN, "bad_response", response.status_code, _token(data.get("request_id")),
                               details=seen)
            e.facts = () if seen.withheld else _unclear(response.status_code, valid, sent)
            raise e
        e = _error(response.status_code, data, found >= PART)
        e.details = seen
        # only a refusal (4xx) proves that no code was created: 5xx, a redirect and a time-out do not, and neither does a
        # conflict with an earlier request under the same Idempotency-Key
        if 400 <= response.status_code < 500 and response.status_code != 408 and e.code not in _UNDECIDED:
            raise e
        raise OutcomeUnknown(UNKNOWN, e.code, e.status, e.request_id, e.operation_id, seen)
