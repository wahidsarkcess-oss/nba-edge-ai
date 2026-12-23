"""After an update the app reads its own modules again, without a reboot (``nba_edge/after_update.py``). Each test runs in
its own process on a small copy, the way the live app does: the process keeps running while its files are replaced."""

import ast
import inspect
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from streamlit.runtime.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def _run(folder: Path, code: str, **env) -> str:
    """Run ``code`` in a new process inside ``folder``; what it printed last."""
    keep = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "NBA_EDGE_DB_PATH")}
    r = subprocess.run([sys.executable, "-c", PUT + textwrap.dedent(code)], cwd=folder, capture_output=True, text=True,
                       check=False, timeout=240, env={**keep, "PYTHONPATH": str(folder), "PYTHONDONTWRITEBYTECODE": "1", **env})
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout.strip().splitlines()[-1]


PUT = '''
import os, sys, time
def put(path, text):          # an update replaces a file: its time is now
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.utime(path, (time.time() + 1, time.time() + 1))
'''


@pytest.fixture
def small(tmp_path):
    """A package of the same name with the real ``after_update`` and a few tiny modules."""
    p = tmp_path / "nba_edge"
    for folder in (p, p / "ui", p / "utils"):
        folder.mkdir()
        (folder / "__init__.py").write_text("")
    shutil.copy(ROOT / "nba_edge" / "after_update.py", p)
    (p / "rules.py").write_text("OLD = 1\n")
    (p / "ui" / "card.py").write_text("from nba_edge.rules import OLD\n")
    (p / "utils" / "logging.py").write_text("handlers = []\n")
    for f in p.rglob("*.py"):
        os.utime(f, (1_700_000_000, 1_700_000_000))          # long before the process starts
    return tmp_path


def test_nothing_happens_without_an_update(small):
    out = _run(small, """
        from nba_edge import rules
        from nba_edge.after_update import renew
        looks = [renew() for _ in range(3)]
        import nba_edge.rules as again
        print(looks, again is rules)
    """)
    assert out == "[False, False, False] True"


def test_new_files_are_read_in_the_order_they_need_each_other(small):
    """The case that stopped every page: a module that was never loaded needs a part that only the new version of a
    loaded one has."""
    out = _run(small, """
        import streamlit as st
        from nba_edge import rules, utils
        from nba_edge.utils import logging as log
        from nba_edge.after_update import renew
        log.handlers.append("one")
        @st.cache_data
        def remembered(): return len(calls)
        @st.cache_resource
        def held(): return len(calls)
        calls = ["a"]; remembered(); held(); calls.append("b")
        renew()
        put("nba_edge/rules.py", "NEW = 2\\n")
        put("nba_edge/ui/quality.py", "from nba_edge.rules import NEW\\n")
        try:
            from nba_edge.ui import quality
            before = "worked"
        except ImportError:
            before = "failed"
        first, second = renew(), renew()
        from nba_edge import rules as now
        from nba_edge.ui import quality
        from nba_edge.utils import logging as log2
        print(before, first, second, now is rules, quality.NEW, log2.handlers, remembered(), held(), rules.OLD)
    """)
    # the log keeps its handler, Streamlit's old results are gone, and code that still holds the old module keeps working
    assert out == "failed True False False 2 ['one'] 2 2 1"


def test_a_process_from_before_this_file_existed_is_renewed_on_its_first_look(small):
    out = _run(small, """
        from nba_edge import rules
        time.sleep(.05)
        put("nba_edge/rules.py", "NEW = 2\\n")
        from nba_edge.after_update import renew
        first = renew()
        from nba_edge import rules as now
        print(first, now.NEW, renew())
    """)
    assert out == "True 2 False"


def test_a_file_that_goes_away_during_the_look_only_postpones_it(small):
    out = _run(small, """
        from nba_edge import rules
        from nba_edge import after_update as U
        U.renew()
        real = U._files
        def gone(): raise FileNotFoundError("being replaced")
        U._files = gone
        put("nba_edge/rules.py", "NEW = 2\\n")
        first = U.renew()
        U._files = real
        print(first, U.renew())
    """)
    assert out == "False True"


def test_page_files_are_read_again_too(small):
    out = _run(small, """
        from types import SimpleNamespace as NS
        from nba_edge import after_update as U
        U.renew()
        pages = {"home": "compiled"}
        U.runtime = NS(exists=lambda: True, get_instance=lambda: NS(_script_cache=pages))
        same = U.renew(), dict(pages)
        put("nba_edge/rules.py", "NEW = 2\\n")
        print(same, U.renew(), pages)
    """)
    assert out == "(False, {'home': 'compiled'}) True {}"
    # a private name: a newer Streamlit may call it otherwise
    assert "self._script_cache = ScriptCache()" in inspect.getsource(Runtime)


def test_the_app_looks_before_it_imports_anything_else():
    body = ast.parse((ROOT / "streamlit_app.py").read_text(encoding="utf-8")).body
    own = [i for i, n in enumerate(body) if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("nba_edge")
           or isinstance(n, ast.Import) and any(a.name.startswith("nba_edge") for a in n.names)]
    call = next(i for i, n in enumerate(body) if isinstance(n, ast.If) and ast.unparse(n.test).startswith("renew()"))
    assert ast.unparse(body[own[0]]) == "from nba_edge.after_update import renew" and own[0] < call < own[1]


def test_every_page_opens_after_an_update_that_moved_a_rule(tmp_path):
    """The whole app: a process that has the accumulator's rules from before ``points_line`` existed, and has not loaded
    the quality checks that need it (somebody opened the Builder from a bookmark), gets the current files."""
    shutil.copytree(ROOT / "nba_edge", tmp_path / "nba_edge", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "app_pages", tmp_path / "app_pages", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "streamlit_app.py", tmp_path)
    out = _run(tmp_path, """
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        real, again = st.rerun, []
        st.rerun = lambda **kw: (again.append(1), real(**kw))
        path = "nba_edge/accumulator.py"
        current = open(path, encoding="utf-8").read()
        put(path, current.replace("def points_line(", "def points_line_of_before("))
        import nba_edge.accumulator
        assert "nba_edge.acc_quality" not in sys.modules
        put(path, current)
        at = AppTest.from_file("streamlit_app.py", default_timeout=120).run()
        errors = [e.message for e in at.exception]
        for page in ("accumulator", "mixed_slip", "today"):
            errors += [e.message for e in at.switch_page(f"app_pages/{page}.py").run().exception]
        new_visit = len(again)                      # not started again: that would lose the page in its address
        # the next update arrives while this session is open: a rule moves again, and the menu file greets
        put(path, current + "\\ndef brand_new(): return 'hello'\\n")
        put("nba_edge/acc_quality.py", open("nba_edge/acc_quality.py", encoding="utf-8").read().replace(
            "from nba_edge.accumulator import points_line", "from nba_edge.accumulator import brand_new, points_line"))
        at.session_state["acc_legs"] = ["a:1:pick"]
        at.run()
        import nba_edge.acc_quality as Q
        print(errors, [e.message for e in at.exception], at.title[0].value, at.session_state["acc_legs"], Q.brand_new(),
              new_visit, len(again))
    """, NBA_EDGE_DB_PATH=str(tmp_path / "t.db"), NBA_EDGE_STORAGE_REPO="", NBA_EDGE_NTFY_TOPIC="", NBA_EDGE_QUERY_TASKS="0",
               NBA_EDGE_MIXED_SLIPS_PATH=str(tmp_path / "m.json"), NBA_EDGE_PRICE_CHECKS_PATH=str(tmp_path / "p.json"))
    assert out == "[] [] Today (all sports) ['a:1:pick'] hello 0 1"
