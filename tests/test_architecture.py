"""Structural rules from ARCHITECTURE.md, checked by parsing the source (no imports executed).

    protect/  <->  eval/   maths: PGD engine and differentiable codec (eval may import only protect.hub)
    synthid/  ->   protect/, eval/            the end-to-end workflow
    detect/   ->   nothing in the repo        the live detector stands alone
    demo/, scripts/                           entry points; no package imports them

detect/guard.py holds the security-critical input checks, so it must stay pure: standard library
only, no server, no I/O.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("protect", "eval", "synthid", "detect", "demo")
MAX_MODULE_LINES = 450


def _modules(pkg: str) -> list[Path]:
    return sorted((ROOT / pkg).glob("*.py"))


def _repo_imports(path: Path) -> set[str]:
    """Dotted names of the repo modules a file imports (absolute imports only)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return {n for n in names if n.split(".")[0] in PACKAGES}


def _violations(pkg: str, allowed) -> list[str]:
    return [
        f"{p.relative_to(ROOT).as_posix()} imports {name}"
        for p in _modules(pkg)
        for name in sorted(_repo_imports(p))
        if name.split(".")[0] != pkg and not allowed(name)
    ]


def test_detect_stands_alone():
    assert _violations("detect", lambda name: False) == []


def test_eval_uses_only_the_model_pins_from_protect():
    assert _violations("eval", lambda name: name == "protect.hub") == []


def test_protect_does_not_depend_on_the_workflow_or_apps():
    assert _violations("protect", lambda name: name.startswith("eval")) == []


def test_synthid_depends_only_on_the_engine():
    assert _violations("synthid", lambda name: name.split(".")[0] in ("protect", "eval")) == []


@pytest.mark.parametrize("pkg", ["protect", "eval", "synthid", "detect"])
def test_no_package_imports_the_apps(pkg):
    assert _violations(pkg, lambda name: not name.startswith("demo")) == []


def test_guard_is_pure_standard_library():
    tree = ast.parse((ROOT / "detect" / "guard.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "json", "collections", "dataclasses", "typing"}


def test_modules_stay_small():
    large = [
        f"{p.relative_to(ROOT).as_posix()} ({n} lines)"
        for pkg in PACKAGES
        for p in _modules(pkg)
        if (n := len(p.read_text(encoding="utf-8").splitlines())) > MAX_MODULE_LINES
    ]
    assert large == []


def test_model_downloads_are_pinned():
    """Every from_pretrained call passes a pinned revision (protect/hub.py)."""
    unpinned = []
    for pkg in ("protect", "eval", "synthid", "scripts"):
        for p in sorted((ROOT / pkg).glob("*.py")):
            for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "from_pretrained"
                ):
                    keys = {k.arg for k in node.keywords}
                    if "revision" not in keys and None not in keys:  # None = **kwargs carrying the pin
                        unpinned.append(f"{p.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert unpinned == []
