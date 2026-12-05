"""The browser page and Python must agree bit for bit on the web watermark.

``web/protect.html`` embeds owner marks that ``python -m synthid verify`` reads back with
``WebKey``. Both sides derive the cell layout, owner tag and error-correcting code on their own,
so this runs the page's code under Node and compares it with ``synthid.wm_image``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from synthid import payload
from synthid.wm_image import DEMO_WEB_KEY, WebKey, layout, web_owner_tag

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

OWNERS = ["Alice", "  bob  ", "", "Zoë Ünicode"]


def _page(key: str) -> dict:
    assert NODE is not None
    out = subprocess.run([NODE, str(ROOT / "tests" / "js" / "dump_core.mjs"), key, *OWNERS],
                         capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
    return json.loads(out.stdout)


@pytest.mark.parametrize("key", [DEMO_WEB_KEY, WebKey("ab" * 32)], ids=["demo key", "vault key"])
def test_layout_matches(key: WebKey) -> None:
    page, ours = _page(key.key), layout(key)
    np.testing.assert_array_equal(np.array(page["chips"]), ours.chips.ravel())
    np.testing.assert_array_equal(np.array(page["bitOf"]), ours.bit_of.ravel())


@pytest.mark.parametrize("key", [DEMO_WEB_KEY, WebKey("ab" * 32)], ids=["demo key", "vault key"])
def test_owner_tags_and_codes_match(key: WebKey) -> None:
    page = _page(key.key)["owners"]
    for owner in OWNERS:
        tag = web_owner_tag(key, owner)
        assert page[owner]["tag"] == tag, owner
        np.testing.assert_array_equal(np.array(page[owner]["code"]), payload.encode_owner(tag))
