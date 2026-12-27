"""What every answer of the provider passes before anything else in the app looks at it: ``read``, then ``KeyFilter.clean``.

``read`` refuses an answer that is far longer or nested far deeper than any the provider is known to send (``TooMuch``). Python's reader
and writer of JSON each give up at a depth of their own with a RecursionError, and a program error in the middle of a paid request would
hide what became of it. Nothing here calls itself, so no answer can use up the interpreter's stack.

``KeyFilter`` takes out what resembles the API key. The provider gets the key with every request. If an answer repeats it, in an error
text, a request number or a field for debugging, the page or the lasting record could hold it. An exact copy is only one of the ways:
capitals, signs in between, accents and wide letters make no difference, and six signs of the key in a row are enough, also in the usual
encodings. What was taken out leaves a gap, and a gap must never let anything pass: see ``Incomplete``.

What can't be recognised: a piece of five signs or fewer, as any other text can hold by chance, and a form that somebody thought up. Four
are enough beside the beginning of a key or beside dots or stars, as in "mbc_live_ab12", "ab12...wxyz" and "****wxyz": that is how a key is
written that is not to be shown. The provider's numbers of a request ("req_...") and of an operation ("op_...") count only in the form that
its documentation shows and with four signs in a row at most, and an answer in which a part of the key was found has none at all.
"""

from __future__ import annotations

import base64
import codecs
import hashlib
import re
import unicodedata
from collections.abc import Iterable, Iterator
from urllib.parse import unquote

MAX_BYTES, MAX_DEPTH = 2_000_000, 50       # the longest answer known has 213,000 bytes, the deepest eleven levels
TOO_MUCH = TOO_LONG, TOO_DEEP = "too long", "nested too deeply"
NOTHING, BEGINNING, PART, WHOLE = range(4)      # how much of the key was found
RUN, RUN_IN_A_NUMBER, RUN_IN_A_MASK = 6, 5, 4   # so many of its signs in a row are a part of it
# How every key begins, which is in the provider's documentation and so no secret, with what stands behind it: "mbc_live_ab12...wxyz".
_MARK = re.compile("mbc_(?:(?!mbc_).){0,100}", re.IGNORECASE | re.DOTALL)
# What stands for the signs that nobody is to see: three times the same sign, two stars or bullets, the sign for "and so on", or "xxxx".
_HIDDEN = re.compile("([^\\w\\s]|_)\\1{2,}|[*\u00b7\u2022\u25cf]{2,}|[\u2026\u22ef]|x{4,}", re.IGNORECASE)
_NUMBERS = {"request_id": re.compile(r"req_[A-Za-z0-9_-]{1,40}"), "operation_id": re.compile(r"op_[A-Za-z0-9_-]{1,40}")}
# The names of the fields that the app reads. They are in the provider's documentation and say nothing about a key, so they stay.
_READ = frozenset((
    "action", "api_credits", "billing", "bookable", "bookmaker", "bookmakers", "canonical", "confidence", "created_at", "credits",
    "data_metering", "destination_code", "details", "display", "event_id", "events", "expires_at", "failures", "has_more", "kickoff",
    "league", "market", "next_offset", "operation_id", "outcome", "period", "plan_id", "regular_credits", "remaining", "request_id",
    "results", "snapshot", "status", "success", "supports_book", "supports_resolve", "supports_search", "target", "total_odds",
    "verified"))
# The app never shows or saves a time as the provider wrote it, only what it stands for. So the figures of one are not looked through: a
# key with 200000 in it would else end every check of a match at 20:00:00. Some times come without their zone, or with two.
_TIMES = ("kickoff", "expires_at", "created_at")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]{1,9})?)?(Z|[+-][0-9]{2}:[0-9]{2}Z?)?")
_ESCAPE = re.compile(r"&#([0-9]{1,7});?|(?:&#[xX]([0-9a-fA-F]{1,6});?|\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2}))")


class TooMuch(ValueError):
    """An answer that the app doesn't look at. ``str()``: why, in words that fit behind "The answer is"; ``limit``: what is allowed."""

    def __init__(self, why: str, limit: str):
        super().__init__(why)
        self.limit = limit


class Incomplete(dict):
    """An object of an answer that a text was taken out of. That may have been what speaks against it, another competition for example, so
    a match or a pick like that is refused."""


def read(response):
    """The JSON value of an answer. ``ValueError``: it is no JSON. ``TooMuch``: it is more than any real answer."""
    if len(getattr(response, "content", None) or b"") > MAX_BYTES:
        raise TooMuch(TOO_LONG, f"{MAX_BYTES:,} bytes")
    deep = TooMuch(TOO_DEEP, f"{MAX_DEPTH} levels")
    try:
        data = response.json()
    except RecursionError:                                    # the reader gives up by itself, at some ten thousand levels
        raise deep from None
    level = [data]
    for _ in range(MAX_DEPTH):                                # one level after the other, not one value inside the other
        level = [x for part in level for x in (part.values() if isinstance(part, dict) else part if isinstance(part, list) else ())
                 if isinstance(x, (dict, list))]
        if not level:
            return data
    raise deep


def _plain(text: str) -> str:
    """Its letters and digits alone, all small and without accents."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", text).casefold())


def _written_out(text: str) -> list[str]:
    """The text, and the same without the escapes of web addresses (%6D), HTML (&#109;) and JSON (\\u006d), also if it was escaped twice."""
    texts = [text]
    for _ in range(3):
        text = _ESCAPE.sub(lambda m: chr((int(m[1]) if m[1] else int(m[2] or m[3] or m[4], 16)) % 0x110000), unquote(texts[-1]))
        if text == texts[-1]:
            break
        texts.append(text)
    return texts


def _forms(key: str, secret: str, run: int) -> Iterator[tuple[str, int]]:
    """(the key in another form, how many signs of that form stand for ``run`` signs of the key)."""
    yield from ((secret, run), (secret[::-1], run), (codecs.encode(secret, "rot13"), run), (secret.encode("ascii").hex(), 2 * run))
    yield from ((hashlib.new(kind, key.encode("ascii"), usedforsecurity=False).hexdigest(), 2 * run) for kind in ("md5", "sha1", "sha256"))


def _encoded(secret: str, run: int) -> Iterator[str]:
    """What base64 and base32 make of every ``run`` signs of the key. What stands before them moves them by some bits, so it looks different
    each time. A sign that also holds bits of what stands before or behind them can be any, so it is not part of it."""
    raw = secret.encode("ascii")
    for encode, bits, ways in ((base64.b64encode, 6, 3), (base64.b32encode, 5, 5)):
        for before in range(ways):
            text = encode(bytes(before) + raw).decode("ascii")
            yield from (text[-(-8 * i // bits):8 * (i + run) // bits] for i in range(before, before + len(raw) - run + 1))


def _pieces(key: str, secret: str, run: int) -> dict[int, set[str]]:
    """What to look for: {length: every piece of that length}."""
    pieces = {}
    forms = [(_plain(form), n) for form, n in _forms(key, secret, run)]
    for piece in (*(form[i:i + n] for form, n in forms for i in range(len(form) - n + 1)), *map(_plain, _encoded(secret, run))):
        pieces.setdefault(len(piece), set()).add(piece)
    return pieces


class KeyFilter:
    """Finds the API key in what the provider sends and takes it out. It has to know the key for that, and gives it to nobody.

    ``words``: the values by which the app decides what an error means, the documented error codes. Like the names of fields they say
    nothing about a key, so they stay. Without "outcome_unknown" a request that may have been paid for would count as refused."""

    def __init__(self, key: str, words: Iterable[str] = ()):
        secret = re.sub(r"^mbc_(live|test)_", "", key)
        secret = secret if len(_plain(secret)) >= 8 else key
        self.__key, self.__secret, self.__words = key, _plain(secret), frozenset(words)
        self.__pieces = {run: _pieces(key, secret, run) for run in (RUN, RUN_IN_A_NUMBER)}
        self.__few = {self.__secret[i:i + RUN_IN_A_MASK] for i in range(len(self.__secret) - RUN_IN_A_MASK + 1)}

    def __repr__(self) -> str:
        return "KeyFilter(key hidden)"

    def __reduce__(self):
        raise TypeError("The filter can't be stored or copied.")

    def _masked(self, text: str) -> bool:
        """Whether signs of the key stand right before or behind those that hide the others."""
        n = RUN_IN_A_MASK
        beside = ((text[max(0, m.start() - 3 * n):m.start()], text[m.end():m.end() + 3 * n]) for m in _HIDDEN.finditer(text))
        return any(_plain(before)[-n:] in self.__few or _plain(behind)[:n] in self.__few for before, behind in beside)

    def _found(self, text: str, run: int) -> int:
        """How much of the key is in a text: ``NOTHING``, the ``BEGINNING`` of any key, a ``PART``, or the ``WHOLE`` as a reader sees it."""
        if self.__key in text:
            return WHOLE
        found = NOTHING
        for written in _written_out(text):
            plain, marked = _plain(written), [_plain(x) for x in _MARK.findall(written)]
            if len(self.__secret) >= 8 and self.__secret in plain:
                return WHOLE
            if any(plain[i:i + n] in pieces for n, pieces in self.__pieces[run].items() for i in range(len(plain) - n + 1)) \
                    or any(few in text for text in marked for few in self.__few) or self._masked(written):
                found = PART
            elif marked:
                found = max(found, BEGINNING)
        return found

    def look(self, response) -> int:
        """How much of the key is in an answer that is not read, an error page for example. Nothing of it is used."""
        return self._found((getattr(response, "content", None) or b"")[:MAX_BYTES].decode("utf-8", "replace"), RUN)

    def _judge(self, name, x, known: str) -> tuple[int, bool]:
        """(how much of the key is in a value with this name; whether it can stay)."""
        form = _NUMBERS.get(name)
        if x is None or isinstance(x, bool) or not form and x in self.__words or name in _TIMES and _TIME.fullmatch(str(x)):
            return NOTHING, True
        found = self._found(str(x), RUN_IN_A_NUMBER if form else RUN)
        if form and found:                                    # no number begins like a key, so this is not an example of one
            found = max(found, PART)
        return found, not found and (not form or x == known or bool(form.fullmatch(str(x))))

    def clean(self, answer, known: str = "") -> tuple:
        """(the answer without anything that resembles the key, however deep in it; how much of the key was there).

        What is taken out becomes None, and a field with such a name gets another one. Every object in a list of the answer, a match for
        example, is ``Incomplete`` if a text in it was taken out, and so is the answer itself, wherever in it that was. If a part of the key
        was there, the provider's numbers go too, because nobody can tell what else they hold. Only ``known`` stays: the number that the app
        has asked for."""
        box, owners, numbers, gone, most = [answer], [], [], [], NOTHING
        parts = [(box, -1)]                                   # (a list or an object, which of the owners it belongs to)
        for part, owner in parts:                             # it grows on the way: every list and every object in the answer
            named = isinstance(part, dict)
            for name, x in list(part.items() if named else enumerate(part)):
                if named and name not in _READ and (found := self._found(str(name), RUN)):
                    del part[name]
                    gone.append(owner)
                    name, most = f"left out {len(gone)}", max(most, found)
                    part[name] = x
                if isinstance(x, (dict, list)):
                    if owner < 1 and isinstance(x, dict) and not named:      # the answer itself, then the objects in its lists
                        owners.append((part, name))
                        parts.append((x, len(owners) - 1))
                    else:
                        parts.append((x, owner))
                    continue
                found, stays = self._judge(name, x, known)
                most = max(most, found)
                if not stays:
                    part[name] = None
                if name in _NUMBERS:
                    numbers.append((part, name))
                elif found:
                    gone.append(owner)
        if most >= PART:
            for part, name in numbers:
                part[name] = part[name] if part[name] == known else None
        if gone and isinstance(box[0], dict):                 # the answer itself is the first of the owners then
            gone.append(0)
        for holder, name in (owners[i] for i in set(gone) if i >= 0):
            holder[name] = Incomplete(holder[name])
        return box[0], most
