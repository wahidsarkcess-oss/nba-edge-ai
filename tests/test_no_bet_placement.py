"""Safety net: the app can read odds and suggest picks, but it can never place a bet.

These checks read the source code itself, so a future change that adds bet placement, a bookmaker login or a
new outbound write fails the test suite before it can be merged.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_CODE = [ROOT / "streamlit_app.py", *sorted((ROOT / "nba_edge").rglob("*.py")),
            *sorted((ROOT / "app_pages").rglob("*.py")), *sorted((ROOT / "scripts").rglob("*.py"))]

# the only files allowed to send data out, and where they may send it
WRITE_ALLOWED = {
    "nba_edge/cloud/storage.py": ("https://api.github.com", "https://uploads.github.com"),   # the data-store release
    "nba_edge/cloud/notify.py": (),                                                          # ntfy phone alerts
    "nba_edge/cloud/run_watch.py": ("https://api.github.com",),   # one call: start this repository's own pipeline
    "nba_edge/booking/client.py": ("https://api.managebetcodes.app",),   # the owner's booking codes: no bookmaker, no bet
    "nba_edge/booking/ledger.py": ("https://api.github.com",),   # the owner's private record of paid requests: one file
}
HTTP_CLIENTS = {"requests", "httpx", "urllib3", "aiohttp", "session", "client", "http"}
WRITE_METHODS = {"post", "put", "patch", "delete"}

BET_ACTIONS = re.compile(
    r"place[_\s-]?bets?|placebet|submit[_\s-]?(bet|slip|ticket)|confirm[_\s-]?bet|bet[_\s-]?placement"
    r"|/bets?/(place|submit|confirm)|betslip/(place|submit|confirm)|auto[_\s-]?bet", re.IGNORECASE)
BOOKMAKERS = r"(SPORTYBET|BETWAY|BET9JA|1XBET|BETKING|MSPORT|BETPAWA|PINNACLE|BET365|DRAFTKINGS|FANDUEL)"
BOOK_CREDENTIALS = re.compile(BOOKMAKERS + r"_?(PASSWORD|PASS|PIN|USER(NAME)?|LOGIN|PHONE|SESSION|COOKIE|TOKEN)", re.IGNORECASE)
BROWSER_AUTOMATION = {"selenium", "playwright", "pyppeteer", "splinter", "mechanize", "undetected_chromedriver"}

# a line that only explains the rule ("never places bets") is fine; strip comments and docstrings before matching
SAFE_WORDING = re.compile(r"\b(never|no|not|cannot|can't|without|nothing)\b", re.IGNORECASE)


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _code_without_strings(src: str) -> str:
    """Source with comments, docstrings and plain string literals removed, so explanations don't trip the scan."""
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and hasattr(node, "end_lineno"):
            for i in range(node.lineno - 1, node.end_lineno):
                lines[i] = ""
    return "\n".join(re.sub(r"#.*$", "", ln) for ln in lines)


def _receiver(func: ast.AST) -> str:
    v = func.value
    while isinstance(v, ast.Attribute):
        v = v.value
    if isinstance(v, ast.Call):
        return _receiver(v.func) if isinstance(v.func, ast.Attribute) else getattr(v.func, "id", "")
    return getattr(v, "id", "")


def _write_calls(tree: ast.AST) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr.lower() in WRITE_METHODS:
            r = _receiver(f).lower()
            if any(h in r for h in HTTP_CLIENTS):
                out.append((node.lineno, f"{r}.{f.attr}"))
        if isinstance(f, ast.Attribute) and f.attr == "request" and any(h in _receiver(f).lower() for h in HTTP_CLIENTS):
            out.append((node.lineno, "request"))
        for kw in node.keywords:
            if kw.arg == "method" and isinstance(kw.value, ast.Constant) and \
                    str(kw.value.value).upper() in {"POST", "PUT", "PATCH", "DELETE"}:
                out.append((node.lineno, f"method={kw.value.value}"))
    return out


def test_scan_covers_the_app():
    names = {_rel(p) for p in APP_CODE}
    assert "streamlit_app.py" in names and "nba_edge/cloud/storage.py" in names and len(names) > 100


def test_only_known_files_send_data_out():
    found = {}
    for p in APP_CODE:
        calls = _write_calls(ast.parse(p.read_text(encoding="utf-8")))
        if calls:
            found[_rel(p)] = calls
    unexpected = {f: c for f, c in found.items() if f not in WRITE_ALLOWED}
    assert not unexpected, f"new outbound write calls need review (bet placement is never allowed): {unexpected}"


def test_run_watch_only_starts_this_repositorys_pipeline():
    src = (ROOT / "nba_edge/cloud/run_watch.py").read_text(encoding="utf-8")
    assert len(_write_calls(ast.parse(src))) == 1
    assert 'requests.post(f"{storage.API}/repos/{storage._repo()}/actions/workflows/{WORKFLOW}/dispatches"' in src
    assert 'WORKFLOW = "pipeline.yml"' in src
    assert set(re.findall(r"https?://([a-z0-9.-]+)", src)) == {"github.com"}      # the link in the message


def test_the_booking_client_only_talks_to_the_code_provider():
    src = (ROOT / "nba_edge/booking/client.py").read_text(encoding="utf-8")
    calls = re.findall(r'requests\.(\w+)\((f"[^"]*")', src)
    assert sorted(calls) == [("get", 'f"{API}/bookmakers"'), ("get", 'f"{API}/operations"'),
                             ("get", 'f"{API}/operations/{operation_id}"'), ("get", 'f"{API}/usage"'),
                             ("post", 'f"{API}/book"'), ("post", 'f"{API}/events/search"'), ("post", 'f"{API}/resolve"')]
    assert re.search(r'^API = "https://api\.managebetcodes\.app/v1"$', src, re.MULTILINE)
    assert len(re.findall(r"requests\.(?:get|post|put|patch|delete|request|Session)\(", src)) == len(calls) == 7
    assert src.count("allow_redirects=False") == 7                       # the key can't be carried to another address
    assert set(re.findall(r"https?://([a-z0-9.-]+)", src)) == {"api.managebetcodes.app", "managebetcodes.app"}


def test_the_booking_record_is_one_file_of_its_own_on_github():
    src = (ROOT / "nba_edge/booking/ledger.py").read_text(encoding="utf-8")
    assert re.search(r'^GITHUB = "https://api\.github\.com"$', src, re.MULTILINE)
    assert set(re.findall(r"https?://([a-z0-9.-]+)", src)) == {"api.github.com"}
    assert re.findall(r"requests\.(?:get|post|put|patch|delete|request|Session)\([^,]*", src) == [
        "requests.get(url", 'requests.put(f"{GITHUB}/repos/{self.repo}/contents/{FILE}"']
    assert re.findall(r'self\._get\((f"[^"]*")', src) == ['f"{GITHUB}/repos/{self.repo}"', 'f"{GITHUB}/repos/{self.repo}/contents/{FILE}"']
    assert src.count("allow_redirects=False") == 2
    assert not re.search(r"^(from|import) nba_edge", src, re.MULTILINE)      # it knows no other part of the app


def test_storage_writes_only_to_github():
    src = (ROOT / "nba_edge/cloud/storage.py").read_text(encoding="utf-8")
    assert re.search(r'^API\s*=\s*"https://api\.github\.com"', src, re.MULTILINE)
    assert re.search(r'^UPLOADS\s*=\s*"https://uploads\.github\.com"', src, re.MULTILINE)
    hosts = set(re.findall(r"https?://([a-z0-9.-]+)", src))
    assert hosts <= {"api.github.com", "uploads.github.com", "github.com"}, hosts


def test_no_bet_placement_code_anywhere():
    hits = []
    for p in APP_CODE:
        code = _code_without_strings(p.read_text(encoding="utf-8"))
        for i, ln in enumerate(code.splitlines(), 1):
            if BET_ACTIONS.search(ln):
                hits.append(f"{_rel(p)}:{i}: {ln.strip()}")
    assert not hits, "bet placement code is not allowed:\n" + "\n".join(hits)


def test_strings_never_name_a_bet_placement_endpoint():
    hits = []
    for p in APP_CODE:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for url in re.findall(r"https?://\S+", node.value):
                    if BET_ACTIONS.search(url):
                        hits.append(f"{_rel(p)}:{node.lineno}: {url}")
    assert not hits, hits


def test_no_bookmaker_credentials_are_read_or_stored():
    hits = []
    for p in APP_CODE:
        src = p.read_text(encoding="utf-8")
        for i, ln in enumerate(src.splitlines(), 1):
            m = BOOK_CREDENTIALS.search(ln)
            if m and not SAFE_WORDING.search(ln.split("#", 1)[-1] if "#" in ln else ""):
                hits.append(f"{_rel(p)}:{i}: {ln.strip()}")
    assert not hits, "bookmaker logins must never be handled by the app:\n" + "\n".join(hits)


def test_no_browser_automation():
    hits = []
    for p in APP_CODE:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module.split(".")[0]]
            hits += [f"{_rel(p)}:{node.lineno}: {m}" for m in mods if m in BROWSER_AUTOMATION]
    req = "\n".join((ROOT / f).read_text(encoding="utf-8").lower()
                    for f in ("requirements.txt", "requirements-pipeline.txt") if (ROOT / f).exists())
    hits += [f"requirements: {m}" for m in BROWSER_AUTOMATION if re.search(rf"^{m}\b", req, re.MULTILINE)]
    assert not hits, hits


def test_sportybet_module_makes_no_network_calls():
    src = (ROOT / "nba_edge/bookmaker").rglob("*.py")
    for p in src:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imports |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not imports & {"requests", "httpx", "urllib", "urllib3", "aiohttp", "socket", "http"}, _rel(p)


def test_the_guard_catches_a_planted_bet_call():
    planted = 'import requests\nrequests.post("https://www.sportybet.com/api/gh/orders/order/place", json={})\n'
    assert _write_calls(ast.parse(planted))
    assert BET_ACTIONS.search("def place_bet(slip):") and BET_ACTIONS.search("https://x.com/betslip/submit")
    assert BOOK_CREDENTIALS.search('os.environ["SPORTYBET_PASSWORD"]')
