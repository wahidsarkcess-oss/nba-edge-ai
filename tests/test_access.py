"""Phase 3A access control: Personal vs Pro, enforced on the server (registered pages + page/feature checks)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import access
from nba_edge.ui import password_gate
from tests.test_intelligence import CHAMPS, league  # noqa: F401 - fixture with settled games

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
OWNER, PRO_PW = "owner-pass-1", "pro-pass-2"
PERSONAL_ONLY = ("intelligence", "workspace", "data_center", "model_training", "accumulator", "live_performance",
                 "mapping_review", "prediction_tracker")


@pytest.fixture
def gated(db_path, monkeypatch, tmp_path):
    monkeypatch.setattr(password_gate, "_wait", lambda box: 0)              # no waiting after a wrong password
    monkeypatch.setenv(password_gate.SECRET, OWNER)
    monkeypatch.setenv(access.PRO_SECRET, PRO_PW)
    monkeypatch.setenv("NBA_EDGE_NOTES_PATH", str(tmp_path / "notes.json"))
    monkeypatch.delenv("NBA_EDGE_STORAGE_REPO", raising=False)
    return db_path


def _login(password: str) -> AppTest:
    import streamlit as st
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_input[0].input(password)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def _texts(at: AppTest) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info])


@pytest.mark.parametrize(("linked", "password", "title"), [
    ("goals_screener", OWNER, "Goals Screener"), ("performance_record", PRO_PW, "Performance Record"),
    ("goals_screener", PRO_PW, "Match Centre"),            # not in that menu: the start page, as without a link
    ("no_such_page", OWNER, "Home"), ("", OWNER, "Home")])
def test_a_link_opens_its_page_after_signing_in(gated, monkeypatch, linked, password, title):
    monkeypatch.setattr(password_gate, "_linked_page", lambda: linked)
    sent, real = [], st.switch_page
    monkeypatch.setattr(st, "switch_page", lambda p, **kw: (sent.append(p.url_path), real(p, **kw)))
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert [t.label for t in at.text_input] == ["Password"] and not at.sidebar.children       # nothing before signing in
    monkeypatch.setattr(password_gate, "_linked_page", lambda: "")       # the browser's address has changed by then
    for typed in ("wrong", password):
        at.text_input[0].input(typed)
        at.button[0].click().run()
    assert not at.exception and at.title[0].value == title
    assert sent == ([linked] if title in ("Goals Screener", "Performance Record") else [])     # else no "page not found"
    at.switch_page("app_pages/match_centre.py").run()                    # and it is followed only once
    assert at.run().title[0].value == "Match Centre"


def test_the_page_in_the_address(monkeypatch):
    for url, page in (("https://x.streamlit.app/goals_screener", "goals_screener"), ("https://x.streamlit.app/~/+/leagues/", "leagues"),
                      ("https://x.streamlit.app/", ""), ("https://x.streamlit.app", ""), (None, ""), (7, "")):
        monkeypatch.setattr(password_gate, "st", SimpleNamespace(context=SimpleNamespace(url=url)))
        assert password_gate._linked_page() == page


# ------------------------------------------------------------------ rules (pure)

def test_feature_and_page_rules():
    assert access.allowed("match_centre", access.PRO) and access.allowed("performance_record", access.PRO)
    for f in ("model_intelligence", "research_notes", "system_health", "team_analytics_full", "internal_pages"):
        assert not access.allowed(f, access.PRO) and access.allowed(f, access.PERSONAL)
    for p in access.PRO_PAGES:
        assert access.page_allowed(p, access.PRO)
    for p in PERSONAL_ONLY:
        assert not access.page_allowed(p, access.PRO) and access.page_allowed(p, access.PERSONAL)


def test_password_adapter_maps_secrets_to_roles(monkeypatch):
    monkeypatch.setenv(password_gate.SECRET, OWNER)
    monkeypatch.setenv(access.PRO_SECRET, PRO_PW)
    a = access.PasswordAdapter()
    assert a.gate_active()
    assert a.role_for_secret(OWNER) == access.PERSONAL and a.role_for_secret(PRO_PW) == access.PRO
    assert a.role_for_secret("wrong") is None and a.role_for_secret("") is None
    monkeypatch.delenv(password_gate.SECRET)
    monkeypatch.delenv(access.PRO_SECRET)
    assert not a.gate_active()


def test_unknown_role_state_never_grants_personal(monkeypatch):
    import streamlit as st
    monkeypatch.setenv(password_gate.SECRET, OWNER)
    st.session_state.clear()
    st.session_state[access.ROLE_KEY] = "admin"
    assert access.signed_in_role() == access.PRO
    st.session_state.clear()


# ------------------------------------------------------------------ the running app

def test_no_password_is_personal(db_path, monkeypatch, tmp_path):
    monkeypatch.delenv(password_gate.SECRET, raising=False)
    monkeypatch.delenv(access.PRO_SECRET, raising=False)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    at.switch_page("app_pages/workspace.py").run()                     # local run: full workspace, as before
    assert not at.exception and not at.error


def test_pro_session_cannot_reach_personal_pages(gated):
    at = _login(PRO_PW)
    assert at.session_state[access.ROLE_KEY] == access.PRO
    assert not at.error                                                 # the landing page (default) opens
    for p in access.PRO_PAGES:
        at.switch_page(f"app_pages/{p}.py").run()
        assert not at.exception and not at.error, (p, at.exception, [e.value for e in at.error])
    for p in PERSONAL_ONLY:                                             # not registered for Pro: not served
        with pytest.raises(ValueError, match="Could not find a navigation page"):
            at.switch_page(f"app_pages/{p}.py")
    assert not any(t.label == "Preview as Pro" for t in at.toggle)


def test_personal_session_has_every_page_and_can_preview_pro(gated):
    at = _login(OWNER)
    assert at.session_state[access.ROLE_KEY] == access.PERSONAL
    assert not at.error
    for p in ("intelligence", "workspace", "data_center", *access.PRO_PAGES):
        at.switch_page(f"app_pages/{p}.py").run()
        assert not at.exception and not at.error, (p, at.exception, [e.value for e in at.error])
    at.toggle(key=access.PREVIEW_KEY).set_value(True).run()
    assert not at.exception
    with pytest.raises(ValueError):
        at.switch_page("app_pages/workspace.py")                      # preview really is the Pro experience


def test_require_stops_private_pages_server_side(gated):
    """Even if a private page were somehow executed for a Pro session, its own check stops it."""
    for p in ("workspace", "intelligence"):
        page = AppTest.from_file(str(Path(APP).parent / "app_pages" / f"{p}.py"), default_timeout=60)
        page.session_state[access.ROLE_KEY] = access.PRO
        page.run()
        assert [e.value for e in page.error] == ["This section is part of the personal workspace."]
        assert not page.metric and not page.dataframe


def test_private_notes_never_reach_pro(gated):
    from nba_edge import research_notes as RN
    RN.add("Secret angle", "PRIVATE-RESEARCH-7731 do not share")
    owner = _login(OWNER)
    owner.switch_page("app_pages/workspace.py").run()
    assert "PRIVATE-RESEARCH-7731" in _texts(owner)
    pro = _login(PRO_PW)
    for p in access.PRO_PAGES:
        pro.switch_page(f"app_pages/{p}.py").run()
        assert "PRIVATE-RESEARCH-7731" not in _texts(pro)


def test_pro_team_insights_are_the_selected_subset(gated, league, monkeypatch):
    monkeypatch.setattr("nba_edge.ui.intel.active_champions", lambda *a, **k: CHAMPS)
    owner = _login(OWNER)
    owner.switch_page("app_pages/team_intelligence.py").run()
    assert not owner.exception
    assert [t.label for t in owner.tabs] == ["Game situations", "Matchups"]
    assert owner.selectbox(key="ti_v_moneyline").options                 # personal: model history available
    pro = _login(PRO_PW)
    pro.switch_page("app_pages/team_intelligence.py").run()
    assert not pro.exception
    assert [t.label for t in pro.tabs] == []                          # no situations / matchups for Pro
    assert not any(sb.key == "ti_v_moneyline" for sb in pro.selectbox)  # Pro: active model only
    splits = pro.dataframe[1].value
    assert set(splits["split"]) == {"Venue"}                          # no schedule / Elo splits


def test_old_session_without_role_signs_in_again(gated):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["_gate_ok"] = True                                # signed in before roles existed
    at.run()
    assert [t.label for t in at.text_input] == ["Password"]


# ------------------------------------------------------------------ release review regressions

def test_pro_lands_on_match_centre_not_a_lock_screen(gated, league, monkeypatch):
    """The default page's URL path is '' in Streamlit; the page check must use the script, not the URL."""
    monkeypatch.setattr("nba_edge.active_models.active_champions", lambda *a, **k: CHAMPS)
    at = _login(PRO_PW)
    assert not at.error
    assert any("Stored model predictions" in c.value for c in at.caption)      # Match Centre rendered


def test_page_key_uses_the_script_not_the_url():
    import streamlit as st
    default = access.tag_page(st.Page(str(Path(APP).parent / "app_pages" / "match_centre.py"), title="M",
                                      default=True), "app_pages/match_centre.py")
    assert default.url_path == "" and access.page_key(default) == "match_centre"
    assert access.page_allowed(access.page_key(default), access.PRO)
    private = access.tag_page(st.Page(str(Path(APP).parent / "app_pages" / "workspace.py"), title="W",
                                      default=True), "app_pages/workspace.py")
    assert not access.page_allowed(access.page_key(private), access.PRO)
    untagged = st.Page(str(Path(APP).parent / "app_pages" / "match_centre.py"), title="U", default=True)
    assert access.page_key(untagged) == "" and not access.page_allowed("", access.PRO)


def test_same_password_for_both_roles_only_opens_pro(monkeypatch):
    monkeypatch.setenv(password_gate.SECRET, "same-pass")
    monkeypatch.setenv(access.PRO_SECRET, "same-pass")
    assert access.PasswordAdapter().role_for_secret("same-pass") == access.PRO   # least privilege


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_or_blank_pro_secret_is_not_a_password(monkeypatch, value):
    monkeypatch.setenv(password_gate.SECRET, OWNER)
    monkeypatch.setenv(access.PRO_SECRET, value)
    a = access.PasswordAdapter()
    assert set(a.passwords()) == {access.PERSONAL}
    assert a.role_for_secret(value) is None and a.role_for_secret("") is None
    assert a.role_for_secret(OWNER) == access.PERSONAL


def test_missing_pro_secret_keeps_the_owner_gate(db_path, monkeypatch, tmp_path):
    monkeypatch.setattr(password_gate, "_wait", lambda box: 0)              # no waiting after a wrong password
    monkeypatch.setenv(password_gate.SECRET, OWNER)
    monkeypatch.delenv(access.PRO_SECRET, raising=False)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_input[0].input(PRO_PW)                                          # not configured: rejected
    at.button[0].click().run()
    assert [e.value for e in at.error] == ["Incorrect password."]
    at.text_input[0].input(OWNER)
    at.button[0].click().run()
    assert at.session_state[access.ROLE_KEY] == access.PERSONAL and not at.error


def test_wrong_password_with_both_configured(gated):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_input[0].input("nope")
    at.button[0].click().run()
    assert [e.value for e in at.error] == ["Incorrect password."]
    assert not at.session_state["_gate_ok"]
    assert access.ROLE_KEY not in at.session_state                          # no role granted
