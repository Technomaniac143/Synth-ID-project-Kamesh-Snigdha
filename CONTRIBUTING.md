# Contributing to Synth-ID

## Set up

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-dev.txt
npm ci                                                    # ESLint and jsdom for the browser code (Node 20+)
```

## Before you push

```bash
ruff check .                              # lint, zero findings
mypy                                      # types, zero errors (settings in pyproject.toml)
pytest --cov                              # offline: stub models, no downloads; fails under 88% coverage
bandit -c pyproject.toml -r protect eval synthid detect demo scripts --severity-level medium
npm run lint && npm test                  # extension/ ESLint, overlay + web watermark tests
python scripts/csp_hashes.py              # after editing web/protect.html: re-pin its CSP hashes
```

CI runs the same checks on every push and pull request (`.github/workflows/ci.yml`), plus CodeQL (`.github/workflows/codeql.yml`).

## Rules the code follows

| Rule | Enforced by |
| --- | --- |
| Cyclomatic complexity ≤ 10 per function | ruff `C90` |
| Imports sorted, no unused names, modern syntax | ruff `I`, `F`, `UP` |
| Likely bugs and security smells fail the build | ruff `B`, `S`; bandit |
| Every public module, class, method and function has a docstring | ruff `D100`–`D104` |
| Every function is fully type-annotated and type-checks | ruff `ANN`, mypy `disallow_untyped_defs` |
| ≤ 12 branches, ≤ 50 statements, ≤ 8 arguments per function | ruff `PLR0912`, `PLR0915`, `PLR0913` |
| No bare `except Exception` without a stated reason | ruff `BLE` |
| Browser code: recommended rules, `===`, no `var`, no shadowed `window` globals | ESLint (`eslint.config.mjs`) |
| The web tool's CSP matches its inline code | `scripts/csp_hashes.py --check`, `tests/test_csp.py` |
| The browser watermark matches Python bit for bit | `tests/test_web_parity.py` |
| Package layering (see ARCHITECTURE.md), modules ≤ 450 lines, pinned model downloads | `tests/test_architecture.py` |
| Model downloads pinned to a commit | `protect/hub.py` |
| Input from outside the process is validated before use | e.g. `detect/guard.py`, `synthid/router.py` |

Two keyword-only entry points (`eval.harness.evaluate`, `eval.transforms.default_suite`) take one argument per config key and carry a `noqa: PLR0913` with that reason. The code base is not auto-formatted yet, so open branches merge cleanly; `ruff format` will follow once they land.

## Tests

Every change comes with tests. Unit tests use stub or toy encoders, so they run offline on CPU. Claims about real protection need `scripts/edit_check.py` (SD 1.5 img2img) on a GPU.

## Commits

Use small commits with imperative messages that say what changed and why. Never commit `.env`, `models/` or anything from `~/.synthid`.
