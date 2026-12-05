# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on this repository ("Security" → "Report a vulnerability") with a description, steps to reproduce and the impact you expect.

Synth-ID is a hackathon prototype and has not been audited.

## Threat model

| Threat | Mitigation | Evidence |
| --- | --- | --- |
| A web page in another tab connects to the local detector (`ws://127.0.0.1:8765`) | WebSocket `Origin` checked at the handshake: only `chrome-extension://` or non-browser local clients; web pages get close code 1008 | `detect/guard.py`, `tests/test_guard.py::test_server_refuses_web_page_origin` |
| Oversized or malformed messages crash or exhaust the detector | 4 MiB message cap, type byte and float32 alignment checked, invalid JPEGs dropped, at most 2 concurrent sessions | `detect/guard.py`, `tests/test_guard.py` (incl. 2,000 random byte strings) |
| Clickjacking or content sniffing on the detector's HTTP endpoint | `nosniff`, `X-Frame-Options: DENY`, `CSP default-src 'none'`, `no-store` on every response; API docs not served | `detect/server.py`, `tests/test_guard.py::test_health_sends_security_headers` |
| A changed or hijacked model repository swaps the weights | Every Hugging Face download is pinned to a commit hash; `use_safetensors=True` where available, so no pickle is loaded | `protect/hub.py` |
| Records or keys leak from disk | Records AES-256-GCM encrypted; keys derived with HKDF; `master.key` created `0600` with `O_EXCL`; no pixels or original hashes stored | `synthid/vault.py` |
| A malformed shared watermark key | `SYNTHID_WM_KEY` must be exactly 64 hex characters, otherwise startup fails | `synthid/vault.py::parse_wm_key` |
| Decompression-bomb images | Pillow's `DecompressionBombError` is not swallowed by modality detection | `synthid/router.py` |
| Shell injection through file names | ffmpeg runs with a fixed argument list, never through a shell; the binary is resolved to a full path | `synthid/media_io.py` |
| Internal errors shown to users | The Gradio UI shows the error type only and logs details locally; uploads capped at 500 MB; a warning is printed before `--share` or a non-local host | `demo/app.py` |
| The static web tool leaks files | `web/protect.html` runs with `connect-src 'none'`: it cannot send anything anywhere; no third-party fonts or scripts | `web/protect.html` |
| Script injected into the web tool (e.g. by a hosting page or extension) | The CSP has no `'unsafe-inline'`: it allows only the page's own script and stylesheet by SHA-256, so anything else is refused | `scripts/csp_hashes.py`, `tests/test_csp.py` |
| A moved or compromised GitHub Action tag changes CI | Every action is pinned to a full commit SHA; Dependabot proposes updates as reviewable PRs; checkout does not persist credentials | `.github/workflows/`, `.github/dependabot.yml` |

## Privacy

- All protection and detection run on the user's machine. Photos, video and call audio are never uploaded.
- The live detector keeps audio and frames in RAM ring buffers only and wipes them when a call ends. Nothing is recorded or logged.

## Checks in CI

- `bandit` (fails on medium or high), `pip-audit` on `requirements.txt` and `npm audit` (both block the build), and ruff's `S` (security) rules.
- CodeQL `security-extended` queries for Python, JavaScript and the workflows themselves, on every push and weekly.
- Dependabot: weekly update PRs for GitHub Actions, pip and npm dependencies.
- Accepted findings: subprocess calls with fixed argv (B603) and `random` for augmentation (B311), never for secrets.
