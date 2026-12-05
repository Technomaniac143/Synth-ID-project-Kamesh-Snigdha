"""web/protect.html's Content-Security-Policy pins its one inline script and stylesheet by hash."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import csp_hashes  # scripts/ is not a package, so it is imported from its folder

HTML = csp_hashes.PAGE.read_text(encoding="utf-8")


def _csp(html: str) -> str:
    m = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', html)
    assert m, "no CSP meta tag"
    return m.group(1)


def test_page_csp_is_up_to_date() -> None:
    assert csp_hashes.main(["--check"]) == 0, "run: python scripts/csp_hashes.py"


def test_csp_allows_no_inline_code_by_default() -> None:
    csp = _csp(HTML)
    assert "'unsafe-inline'" not in csp
    assert "'unsafe-eval'" not in csp
    assert re.search(r"default-src 'none'|default-src 'self'", csp)
    assert re.search(r"script-src 'sha256-[A-Za-z0-9+/=]{44}';", csp)
    assert re.search(r"style-src 'sha256-[A-Za-z0-9+/=]{44}';", csp)


def test_an_edited_script_no_longer_matches() -> None:
    edited = HTML.replace("<script>", "<script>alert(1);", 1)
    assert csp_hashes.pinned(edited) != edited
    assert csp_hashes.expected_sources(edited)["script-src"] != csp_hashes.expected_sources(HTML)["script-src"]


def test_pinning_is_idempotent() -> None:
    assert csp_hashes.pinned(csp_hashes.pinned(HTML)) == csp_hashes.pinned(HTML)
