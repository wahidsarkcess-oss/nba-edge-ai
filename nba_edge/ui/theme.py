"""App-wide look ("Black & Gold Glass"): a glass design system (panels, cards, stat cards, floating sidebar,
navigation items, buttons), page header, hero cards, terminal tables and a phone layout (compact spacing, 2-up stat
grid, bottom tab bar). One dark look on every device. The stylesheet itself is nba_edge/ui/assets/edge.css.

``apply()`` is called once per run from ``streamlit_app.py`` (after the password gate). CSS (plus a tiny container
tagger) on top of the theme (colours, fonts) in ``.streamlit/config.toml``; no page logic depends on it.
Phone rules apply at <= 640 px wide.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitPageNotFoundError

# bottom tab bar on phones: (page file, label, icon). From the day's picks to the slip, then everything else: "More" opens
# the Search page, which lists every page of the app
MOBILE_TABS = (
    ("app_pages/terminal_overview.py", "Home", ":material/space_dashboard:"),
    ("app_pages/today.py", "Today", ":material/today:"),
    ("app_pages/accumulator.py", "Builder", ":material/playlist_add_check:"),
    ("app_pages/mixed_slip.py", "My Slips", ":material/receipt:"),
    ("app_pages/search.py", "More", ":material/apps:"),
)
PRO_TABS = (
    ("app_pages/match_centre.py", "Games", ":material/stadium:"),
    ("app_pages/performance_record.py", "Record", ":material/workspace_premium:"),
    ("app_pages/team_intelligence.py", "Teams", ":material/groups_2:"),
)

_CSS_FILE = Path(__file__).parent / "assets" / "edge.css"


def css() -> str:
    """The app stylesheet (nba_edge/ui/assets/edge.css) as a style block, read fresh so a deployed update to the
    file applies on the next run even when Streamlit Cloud keeps this module loaded."""
    return "<style>\n" + _CSS_FILE.read_text(encoding="utf-8") + "\n</style>"


CSS = css()

# Streamlit gives bordered containers no stable attribute, so this marks them data-glass="card" for the glass
# rules in edge.css (and unmarks a reused one that lost its border). Runs once per browser tab; it only reads
# computed styles and sets that one attribute. Without it the containers keep Streamlit's plain border.
GLASS_JS = """<script>
(() => {
  if (window.__edgeGlass) return;
  window.__edgeGlass = true;
  let queued = false;
  const tag = () => {
    queued = false;
    document.querySelectorAll('[data-testid="stVerticalBlock"]').forEach((el) => {
      const bordered = parseFloat(getComputedStyle(el).borderTopWidth) > 0;
      if (bordered && el.dataset.glass !== "card") el.dataset.glass = "card";
      else if (!bordered && el.dataset.glass) delete el.dataset.glass;
    });
  };
  const queue = () => { if (!queued) { queued = true; requestAnimationFrame(tag); } };
  new MutationObserver(queue).observe(document.body, {childList: true, subtree: true, attributes: true,
                                                      attributeFilter: ["class"]});
  queue();
})();
</script>"""


def apply(current_page=None, tabs=MOBILE_TABS, counts: dict[str, int] | None = None) -> None:
    """Inject the app styles and the phone tab bar (call once per run, before ``page.run()``).
    ``current_page`` (the ``st.navigation`` result) highlights its tab; ``tabs`` are the role's tab pages; ``counts``
    ({page file: number}) puts a number on a tab, such as the picked legs on the Builder's."""
    st.html(css() + GLASS_JS, unsafe_allow_javascript=True)
    current = getattr(current_page, "url_path", None)
    with st.container(key="edge_mobile_nav", horizontal=True):
        for i, (path, label, icon) in enumerate(tabs):
            slug = path.rsplit("/", 1)[-1].removesuffix(".py")
            active = current == slug or (current == "" and i == 0)
            if n := (counts or {}).get(path):
                label += f" :orange-badge[{n}]"
            with st.container(key="edge_tab_active" if active else f"edge_tab_{i}"):
                st.page_link(path, label=label, icon=icon, help="")  # no page tooltip on tap


def tiles(pages, key: str) -> None:
    """A grid of large links to pages of the app, two per row on a phone: (page file, title, icon) of each. A page
    that this menu does not have is left out."""
    with st.container(horizontal=True, key=f"edge_tiles_{key}"):
        for path, title, icon in pages:
            try:
                st.page_link(path, label=title, icon=icon, help="", width="stretch")   # no page tooltip on tap
            except StreamlitPageNotFoundError:
                pass


def page_kicker(text: str) -> None:
    """Small gold label above the page title naming the page's section (for example "NBA Centre")."""
    import html
    if text:
        st.html(f'<div class="edge-page-kicker">{html.escape(text)}</div>')
