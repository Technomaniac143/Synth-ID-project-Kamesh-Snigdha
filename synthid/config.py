"""Shared config: configs/default.yaml (protect/eval keys plus the ``synthid:`` section)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: str | None = None) -> dict:
    """Load configs/default.yaml through eval.config, or plain YAML if eval is unavailable."""
    try:
        from eval.config import load_config  # eval's loader (needs pyyaml only)
        return load_config(path)
    except ImportError:
        import yaml
        p = Path(path) if path else ROOT / "configs" / "default.yaml"
        return yaml.safe_load(p.read_text()) or {}
