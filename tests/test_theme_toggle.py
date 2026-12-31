"""Dashboard color-scheme toggle: Default / Light / Dark, no Settings trip.

The maintainer asked for a scheme switch at the top of the dashboard. The
choice lives in a data-theme attribute on <html>, styled by
frontend/static/theme.css (palette variables plus overrides for the Tailwind
utilities the templates use), persisted per browser in localStorage, and
applied by a small head script before first paint.

These tests pin the pieces the browser behavior depends on:

* the select with its three options sits in the page header (not buried in
  the Settings modal) and is wired to setTheme();
* the head bootstrap and the page script agree on the storage key, and both
  run before the body exists, so a reload never flashes the wrong scheme;
* every --ls-* variable defined for the default palette is also redefined
  by the light and dark themes (a missing override would silently render
  default colors inside an alternate theme);
* the default palette reproduces the hex values the custom styles used to
  hardcode, i.e. "Default" is pixel-identical to the pre-feature scheme;
* light flips the surfaces and text ramp while dark keeps white text;
* in the light section the chromatic-background rules that force white text
  come after the .text-white rule (same specificity, so order decides) or
  buttons on colored backgrounds would go dark-on-color.

The chat page loads the same stylesheet and head bootstrap (with its own copy
of the selector) and themes its markdown surfaces the same way; its original
hardcoded palette (page tint #0f0f1a, GitHub-dark code blocks, link blue)
lives on in the chat-specific variables, so the default scheme stays
identical there too. The highlight.js stylesheet follows the scheme: code
blocks only exist after a reply renders, so the swap never flashes.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from templates import jinja_env  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CSS = (ROOT / "frontend" / "static" / "theme.css").read_text(encoding="utf-8")
INDEX = (ROOT / "frontend" / "templates" / "index.html").read_text(encoding="utf-8")
CHAT = (ROOT / "frontend" / "templates" / "chat.html").read_text(encoding="utf-8")

INDEX_CTX = dict(
    config_incomplete=False,
    config_error=None,
    app_version="0.0.0-test",
    app_edition="test edition",
    store_button_html="",
    auto_load_on_startup=False,
    keep_sessions_on_shutdown=False,
)

CHAT_CTX = dict(endpoint="", studio_title=None, app_version="0.0.0-test")


def _index():
    return jinja_env.get_template("index.html").render(**INDEX_CTX)


def _chat():
    return jinja_env.get_template("chat.html").render(**CHAT_CTX)


def _theme_block(selector):
    """Return the body of a bare `selector { ... }` block (variable defs)."""
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert m, f"block {selector!r} not found in theme.css"
    return m.group(1)


def _theme_vars(selector):
    return {
        name: value.strip()
        for name, value in re.findall(r"(--ls-[a-z0-9-]+)\s*:\s*([^;]+);", _theme_block(selector))
    }


def test_theme_select_sits_in_header_with_three_options():
    html = _index()
    header = html[html.index("<header"): html.index("</header>")]
    assert 'id="theme-select"' in header
    assert 'onchange="setTheme(this.value)"' in header
    for value, label in (("default", "Default"), ("light", "Light"), ("dark", "Dark")):
        assert f'<option value="{value}">' in header
        assert f"{label}</option>" in header
    # The switch is on the dashboard itself, not inside the Settings modal
    # (the page script's getElementById reference aside).
    settings_modal = html[html.index('id="settings-modal"'):]
    assert '<select id="theme-select"' not in settings_modal


def test_head_bootstraps_the_saved_theme_before_paint():
    html = _index()
    head = html[: html.index("<body")]
    assert "/static/theme.css" in head
    assert "localStorage.getItem('llama-studio-theme')" in head
    assert "data-theme" in head


def test_set_theme_defined_and_persists_under_the_same_key():
    assert "function setTheme(" in INDEX
    assert "function initThemeSelect()" in INDEX
    # The head bootstrap and the page script must agree on the storage key.
    head_key = re.search(r"localStorage\.getItem\('([^']+)'\)", INDEX).group(1)
    assert head_key == "llama-studio-theme"
    assert INDEX.count("llama-studio-theme") >= 2


def test_every_variable_is_redefined_by_both_alternate_themes():
    default = _theme_vars(":root")
    light = _theme_vars('html[data-theme="light"]')
    dark = _theme_vars('html[data-theme="dark"]')
    assert default, "no --ls-* variables found for the default palette"
    assert set(default) <= set(light), f"missing in light: {set(default) - set(light)}"
    assert set(default) <= set(dark), f"missing in dark: {set(default) - set(dark)}"


def test_default_palette_matches_the_original_hardcoded_scheme():
    # Regression guard: "Default" must stay pixel-identical to the scheme the
    # templates hardcoded before the feature (old body bg, table header,
    # model rows, borders, muted text).
    root = _theme_vars(":root")
    assert root["--ls-bg-page"] == "#111827"
    assert root["--ls-bg-surface"] == "#1f2937"
    assert root["--ls-bg-row"] == "#1a1a2e"
    assert root["--ls-bg-row-hover"] == "#22223a"
    assert root["--ls-border"] == "#374151"
    assert root["--ls-text-muted"] == "#9ca3af"
    assert root["--ls-text-primary"] == "#ffffff"


def test_light_flips_surfaces_and_text_dark_keeps_white_text():
    light = _theme_vars('html[data-theme="light"]')
    dark = _theme_vars('html[data-theme="dark"]')
    # Light: light page, near-black primary text.
    assert light["--ls-bg-page"] == "#f3f4f6"
    assert light["--ls-text-primary"] == "#111827"
    # Dark: page darker than the default scheme, text stays white.
    assert dark["--ls-bg-page"] == "#0a0e17"
    assert dark["--ls-text-primary"] == "#ffffff"
    for theme in (light, dark):
        assert theme["--ls-bg-page"] != _theme_vars(":root")["--ls-bg-page"]


def test_custom_styles_use_variables_and_body_background_moved_to_css():
    assert "background: var(--ls-bg-row);" in INDEX
    assert "background-color: var(--ls-bg-page);" in INDEX  # body rule
    assert "#1a1a2e" not in INDEX  # old hardcoded row color is gone
    body_tag = re.search(r"<body[^>]*>", INDEX).group(0)
    assert "bg-gray-900" not in body_tag  # page bg now comes from the variable
    assert "min-h-screen" in body_tag


def test_chat_page_loads_the_theme_system():
    html = _chat()
    head = html[: html.index("<body")]
    assert "/static/theme.css" in head
    assert "localStorage.getItem('llama-studio-theme')" in head
    # The highlight.js stylesheet carries an id so setTheme() can swap it.
    assert 'id="hljs-theme"' in head


def test_chat_page_has_the_scheme_selector():
    html = _chat()
    header = html[html.index("<header"): html.index("</header>")]
    assert 'id="theme-select"' in header
    assert 'onchange="setTheme(this.value)"' in header
    for value in ("default", "light", "dark"):
        assert f'<option value="{value}">' in header


def test_chat_theme_functions_defined_and_code_theme_follows_scheme():
    assert "function setTheme(" in CHAT
    assert "function applyCodeTheme(" in CHAT
    assert "styles/github.min.css" in CHAT       # light highlighting theme
    assert "styles/github-dark.min.css" in CHAT  # default and dark


def test_chat_custom_styles_use_variables():
    # The chat's original hardcoded palette lives in theme.css now, so the
    # default scheme stays identical while light/dark can move it.
    for hex_value in ("#0f0f1a", "#1f2937", "#0d1117", "#30363d", "#60a5fa",
                      "#4b5563", "#9ca3af", "#374151", "#e5e7eb", "#111827", "#d1d5db"):
        assert hex_value not in CHAT, f"{hex_value} still hardcoded in chat.html"
    assert "background: var(--ls-bg-chat);" in CHAT
    assert "var(--ls-code-block-bg)" in CHAT
    assert "var(--ls-link)" in CHAT


def test_chat_palette_defaults_match_the_original():
    root = _theme_vars(":root")
    assert root["--ls-bg-chat"] == "#0f0f1a"          # original body tint
    assert root["--ls-chip-bg"] == "#1f2937"          # inline code / table headers
    assert root["--ls-code-block-bg"] == "#0d1117"    # GitHub-dark code blocks
    assert root["--ls-code-block-border"] == "#30363d"
    assert root["--ls-link"] == "#60a5fa"


def test_chromatic_text_rules_follow_the_text_white_rule():
    # Same specificity, so source order decides: the light-theme rules that
    # force white text on chromatic backgrounds must come after the
    # .text-white override, or light-mode buttons on colored backgrounds
    # (Save, Delete, Store, Browse, ...) would render dark-on-color.
    text_white = CSS.index('html[data-theme="light"] .text-white {')
    chromatic = CSS.index('html[data-theme="light"] .bg-green-500,')
    assert text_white < chromatic