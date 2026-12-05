"""Pin the inline <script> and <style> of web/protect.html in its Content-Security-Policy.

    python scripts/csp_hashes.py           # rewrite the CSP after editing the page
    python scripts/csp_hashes.py --check   # exit 1 if the CSP is out of date (tests run this)

The page runs offline from a single file, so its code is inline. Instead of allowing every inline
script (``'unsafe-inline'``), the CSP lists the SHA-256 of the one script and the one stylesheet the
page ships; anything injected later does not match and the browser refuses to run it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import re
import sys
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "web" / "protect.html"
_CSP = re.compile(r"(script-src|style-src) [^;]*;")


def _hash(body: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode() + "'"


def expected_sources(html: str) -> dict[str, str]:
    """Return the CSP source list for ``script-src`` and ``style-src`` that matches ``html``."""
    out = {}
    for tag, directive in (("script", "script-src"), ("style", "style-src")):
        bodies = re.findall(rf"<{tag}>(.*?)</{tag}>", html, flags=re.S)
        out[directive] = " ".join(_hash(b) for b in bodies)
    return out


def pinned(html: str) -> str:
    """Return ``html`` with its CSP ``script-src`` and ``style-src`` set to the inline hashes."""
    src = expected_sources(html)
    return _CSP.sub(lambda m: f"{m.group(1)} {src[m.group(1)]};", html)


def main(argv: list[str] | None = None) -> int:
    """Rewrite (or with ``--check`` verify) the CSP hashes of web/protect.html."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only verify; exit 1 if out of date")
    a = ap.parse_args(argv)
    html = PAGE.read_text(encoding="utf-8")
    new = pinned(html)
    if a.check:
        if new != html:
            print("web/protect.html: CSP hashes are out of date; run python scripts/csp_hashes.py", file=sys.stderr)
            return 1
        return 0
    PAGE.write_text(new, encoding="utf-8", newline="")
    print("web/protect.html: CSP pinned to", ", ".join(expected_sources(new).values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
