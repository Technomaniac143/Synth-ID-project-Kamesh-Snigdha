# Synth-ID architecture

Synth-ID has two defences that share nothing at runtime:

- **Protect before posting** (`synthid/`, `protect/`, `eval/`): an owner-ID watermark plus an adversarial perturbation that survives social-media compression.
- **Detect during a call** (`detect/`, `extension/`): a Chrome extension streams a call tab to a local service that scores face and voice every second.

```mermaid
flowchart TB
  subgraph Apps["Entry points"]
    UI["demo/app.py<br/>Gradio: Photo · Video · Voice · Verify"]
    CLI["python -m synthid<br/>protect · verify · key"]
    WEB["web/protect.html<br/>offline browser tool"]
    EXT["extension/<br/>Chrome MV3"]
  end
  subgraph Pipeline["synthid/: workflow"]
    R[router: sniff modality] --> P[pipeline: watermark, then PGD]
    P --> VID[video: per-GOP PGD + audio mark]
    P --> WM[wm_image · wm_audio]
    P --> DS[disrupt: tiled PGD]
    P --> V[(vault: AES-GCM records)]
  end
  subgraph Engine["protect/ + eval/: maths"]
    A[attack.protect: PGD + EoT] --> ENC[encoder · ensemble]
    A --> COD[eval.codec: differentiable JPEG]
    H[hub: pinned model revisions] --> ENC
    HAR[eval.harness: survival benchmark]
  end
  subgraph Live["detect/: live detector"]
    G[guard: origin + message checks] --> S[server: FastAPI WebSocket]
    S --> E[engine.Session] --> F[fusion: EMA + hysteresis]
  end
  UI & CLI --> Pipeline
  DS --> A
  EXT -->|ws://127.0.0.1:8765| G
```

## Layers and rules

| Package | Holds | May import |
| --- | --- | --- |
| `protect/` | PGD attack, encoders, pinned model ids | `eval.codec` (lazily, for the default codec) |
| `eval/` | Differentiable codec, real-world attack suite, metrics, survival harness | `protect.hub` (model pins only) |
| `synthid/` | The end-to-end workflow: routing, watermarking, disruption, vault | `protect/`, `eval/` |
| `detect/` | Live detector; `guard.py` is pure (no I/O) | nothing else in the repo |
| `demo/`, `scripts/` | Entry points only, no business logic | anything |

`tests/test_architecture.py` fails if an import breaks these rules, if `detect/guard.py` gains a non-standard-library import, if a module grows past 450 lines, or if a model download is not pinned.

## Design decisions

| Decision | Why |
| --- | --- |
| Optimise through a differentiable JPEG plus random resize, crop, shift and blur (EoT) | Perturbations that skip the codec are stripped by the first upload |
| Watermark first, PGD second, one shared L∞ budget | The PGD is optimised on the exact pixels that ship, and the total change stays within `eps` |
| Optimise at ≤ 512 px, then upscale δ to full resolution | Editors work at that size; it keeps 4K photos fast and sharp |
| Detector on localhost only, with an Origin check | The call never leaves the machine, and other web pages cannot use the service |
| Pure input checks in `detect/guard.py` | The security-critical parsing can be tested exhaustively, without a server |
