"""What every answer of the provider passes before anything else in the app looks at it.

``read`` refuses an answer that is far longer or nested far deeper than any the provider is known to send (``TooMuch``). Python's reader
and writer of JSON each give up at a depth of their own with a RecursionError, and a program error in the middle of a paid request would
hide what became of it. Nothing here calls itself, so no answer can use up the interpreter's stack.
"""

from __future__ import annotations

MAX_BYTES, MAX_DEPTH = 2_000_000, 50       # the longest answer known has 213,000 bytes, the deepest eleven levels


class TooMuch(ValueError):
    """An answer that the app doesn't look at. ``str()``: why, in words that fit behind "The answer is"; ``limit``: what is allowed."""

    def __init__(self, why: str, limit: str):
        super().__init__(why)
        self.limit = limit


def read(response):
    """The JSON value of an answer. ``ValueError``: it is no JSON. ``TooMuch``: it is more than any real answer."""
    if len(getattr(response, "content", None) or b"") > MAX_BYTES:
        raise TooMuch("too long", f"{MAX_BYTES:,} bytes")
    deep = TooMuch("nested too deeply", f"{MAX_DEPTH} levels")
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
