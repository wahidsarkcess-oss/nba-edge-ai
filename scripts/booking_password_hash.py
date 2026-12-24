"""Make the owner's password hash for the Booking Codes page, on your own computer (docs/BOOKING_CODES.md).

    python -m pip install argon2-cffi==25.1.0
    python scripts/booking_password_hash.py

It asks for the password twice and puts one line for Streamlit Secrets on the clipboard. Neither the password nor its hash is
shown, saved or sent anywhere. This file needs nothing else of the project, so a copy of it alone works too.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import warnings
from getpass import GetPassWarning, getpass

SETTING = "BOOKING_OWNER_PASSWORD_HASH"
SHORTEST, LONGEST = 15, 1024          # characters: there is no second factor, so the password has to be long
VARIETY = 6                           # different characters at least
CLIPBOARD = {"win32": [["clip"]], "darwin": [["pbcopy"]]}
CLIPBOARD_ELSEWHERE = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]


def problem(password: str) -> str | None:
    """Why this password can't be used, or None."""
    if not password.isprintable():    # Ctrl+V in some Windows consoles types an invisible sign in place of the text
        return "It contains an invisible sign, perhaps from pasting. Type it, or paste with the right mouse button."
    if password != password.strip():
        return "It starts or ends with a space. Leave that out: you can't see it later."
    if len(password) < SHORTEST:
        return f"It is too short. Use at least {SHORTEST} characters, for example four or five random words."
    if len(password) > LONGEST:
        return f"It is too long. Use at most {LONGEST} characters."
    if len(set(password)) < VARIETY:
        return "It repeats the same few characters. Use four or five random words."
    return None


def line(password: str) -> str:
    """The line for Streamlit Secrets: Argon2id with a new random salt every time, as RFC 9106 recommends for small servers."""
    from argon2 import PasswordHasher
    from argon2.profiles import RFC_9106_LOW_MEMORY
    hasher = PasswordHasher.from_parameters(RFC_9106_LOW_MEMORY)
    made = hasher.hash(password)
    hasher.verify(made, password)     # raises if the two did not belong together
    return f'{SETTING} = "{made}"'


def copy(text: str) -> bool:
    """Put ``text`` on the clipboard with the computer's own program for it; False if there is none."""
    for name, *rest in CLIPBOARD.get(sys.platform, CLIPBOARD_ELSEWHERE):
        if program := shutil.which(name):
            try:
                subprocess.run([program, *rest], input=text, text=True, check=True, timeout=15, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError):
                continue
            return True
    return False


def main(arguments: list[str]) -> int:
    if arguments:
        print("Use it without anything behind the name. Never type the password there: the computer remembers such lines.")
        return 2
    try:
        import argon2  # noqa: F401 - asked for before anybody types a password
    except ImportError:
        print("The argon2-cffi package is missing. Install it first:  python -m pip install argon2-cffi==25.1.0")
        return 1
    warnings.simplefilter("error", GetPassWarning)      # a window that would show what is typed: rather stop
    print("A new password for the Booking Codes page. Nothing shows while you type.")
    password = getpass("Password: ")
    if why := problem(password):
        print(why)
        return 1
    if getpass("The same again: ") != password:
        print("The two are not the same. Nothing was made: start again.")
        return 1
    if not copy(line(password)):
        print("The line could not be put on the clipboard, and it is not shown here. Try again, or use another computer.")
        return 1
    print("Done. The line is on the clipboard. Paste it into Streamlit Secrets now, above every line that starts with \"[\",\n"
          "and copy something else afterwards.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except GetPassWarning:
        print("This window would show what you type. Use PowerShell, or a terminal. Nothing was made.")
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was made.")
        sys.exit(1)
