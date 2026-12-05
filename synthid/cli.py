"""Command line.

  python -m synthid protect photo.jpg clip.mp4 voice.wav --owner "kamesh"
  python -m synthid verify photo.protected.jpg
  python -m synthid records list | delete --id ID | delete --owner NAME | purge
  python -m synthid key                      # watermark key for web/protect.html
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .vault import Vault


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m synthid", description="Compression-surviving protective watermarking")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("protect", help="protect image / video / audio files")
    p.add_argument("files", nargs="+")
    p.add_argument("--owner", required=True, help="owner name or handle (stored only inside the encrypted record)")
    p.add_argument("--out", help="output file (single input) or folder")
    p.add_argument("--config", help="YAML config (default configs/default.yaml)")
    p.add_argument("--eps", type=float, dest="eps_255", help="total L-inf budget in /255 (default 10)")
    p.add_argument("--wm-strength", type=float, dest="wm_strength_255", help="watermark share of eps, /255 (default 3)")
    p.add_argument("--disrupt", choices=["auto", "on", "off"], help="AI-disruption layer (PGD)")
    p.add_argument("--voice-disrupt", choices=["auto", "on", "off"])
    p.add_argument("--preset", help="configs/protect/<preset>.json: fast | pipeline | codec_eot | baseline")
    p.add_argument("--no-codec", action="store_true", help="identity codec in the PGD loop (ablation)")
    p.add_argument("--ensemble", help="attack several encoders, e.g. sd_vae_ft_mse=1,sdxl_vae=1,clip_laion_b32=0.5")
    p.add_argument("--crf", type=int, dest="video_crf")
    p.add_argument("--retention-days", type=float)
    p.add_argument("--delete-original", action="store_true", help="delete each input after it is protected")
    p.add_argument("--device")

    v = sub.add_parser("verify", help="recover the owner ID from (possibly re-encoded) media")
    v.add_argument("files", nargs="+")

    r = sub.add_parser("records", help="manage encrypted verification records")
    r.add_argument("action", choices=["list", "delete", "purge"])
    r.add_argument("--id")
    r.add_argument("--owner")
    r.add_argument("--all", action="store_true", help="list: include expired records")

    sub.add_parser("key", help="print the watermark key for web/protect.html, so verify reads browser marks")
    return ap


def _output_for(a: argparse.Namespace, f: str, out_dir: Path | None) -> str | Path | None:
    """Where one input goes: ``--out`` as a file, a file inside the ``--out`` folder, or the default."""
    if a.out and out_dir is None:
        return a.out
    if out_dir is None:
        return None
    from .pipeline import default_output
    from .router import detect_modality
    return out_dir / default_output(Path(f), detect_modality(f)[0]).name


def _cmd_protect(a: argparse.Namespace, vault: Vault) -> int:
    from .config import load
    from .pipeline import Settings, protect_file
    cfg = load(a.config)
    st = Settings.from_config(cfg, eps_255=a.eps_255, wm_strength_255=a.wm_strength_255, disrupt=a.disrupt,
                              voice_disrupt=a.voice_disrupt, preset=a.preset, video_crf=a.video_crf,
                              retention_days=a.retention_days, device=a.device, ensemble=a.ensemble,
                              delete_original=True if a.delete_original else None,
                              use_codec=False if a.no_codec else None)
    out_dir = Path(a.out) if a.out and (len(a.files) > 1 or Path(a.out).is_dir()) else None
    rc = 0
    for f in a.files:
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                rep = protect_file(f, a.owner, _output_for(a, f, out_dir), st, vault, cfg)
            rep["warnings"] = sorted({str(w.message) for w in ws})
            _print(rep)
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch; the error is reported
            rc = 1
            _print({"input": f, "error": f"{type(e).__name__}: {e}"})
    return rc


def _cmd_verify(a: argparse.Namespace, vault: Vault) -> int:
    from .pipeline import verify_file
    rc = 0
    for f in a.files:
        try:
            res = verify_file(f, vault=vault)
            _print(res)
            rc |= 0 if res.get("detected") else 2
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch; the error is reported
            rc = 1
            _print({"file": f, "error": f"{type(e).__name__}: {e}"})
    return rc


def _cmd_key(a: argparse.Namespace, vault: Vault) -> int:
    _print({"web_key": vault.wm_key.hex(), "key_id": vault.wm_key_id,
            "use": "paste into the 'Watermark key' field of web/protect.html; "
                   "python -m synthid verify then attributes the browser's marks to this vault",
            "keep_private": "anyone holding this key can read your marks and forge new ones"})
    return 0


def _cmd_records(a: argparse.Namespace, vault: Vault) -> int:
    if a.action == "list":
        recs = vault.records(include_expired=a.all)
        for rec in recs:
            for k in ("created", "expires"):
                if rec.get(k):
                    rec[k] = time.strftime("%Y-%m-%d", time.localtime(rec[k]))
        _print(recs)
    elif a.action == "delete":
        _print({"deleted": vault.delete(record_id=a.id, owner=a.owner)})
    else:
        _print({"purged_expired": vault.purge_expired()})
    return 0


COMMANDS = {"protect": _cmd_protect, "verify": _cmd_verify, "key": _cmd_key, "records": _cmd_records}


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: ``protect``, ``verify``, ``records`` and ``key`` subcommands."""
    a = _parser().parse_args(argv)
    from .vault import Vault
    return COMMANDS[a.cmd](a, Vault())


if __name__ == "__main__":
    sys.exit(main())
