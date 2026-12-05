"""Video protection (pipeline step 3-4 for video): one GOP at a time, constant memory.

Each GOP's perturbation (owner-ID watermark + luma-only PGD on its keyframe) is computed once and
reused on every frame of the GOP, strongest on the I-frame, so inter-frame coding keeps it and it
does not flicker. The audio track carries the same owner ID (cross-modal binding).
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import media_io, wm_image
from .masks import image_mask
from .pipeline import Progress, Settings, _protect_audio_array, _want_disrupt, get_image_disruptor, psnr

if TYPE_CHECKING:
    from .disrupt import ImageDisruptor


def _video_audio(src: Path, dst: Path, tmp: str, info: media_io.VideoInfo, tag: int, key: bytes,
                 st: Settings) -> tuple[str, dict]:
    """Watermark the audio track with the same owner ID (cross-modal binding); returns (path, report)."""
    x, sr = media_io.read_audio(src)
    ares = _protect_audio_array(x, sr, tag, key, st)
    ext = ".opus" if dst.suffix.lower() == ".webm" else ".m4a"
    audio_path = os.path.join(tmp, "audio" + ext)
    media_io.write_audio(audio_path, ares.pop("audio"), sr, bit_rate=(info.audio or {}).get("bit_rate", 0))
    return audio_path, ares


def _bitrate_cap(info: media_io.VideoInfo, st: Settings, report: dict) -> int | None:
    """Peak bitrate near the source's (small size change), but never below ``video_min_bpp``."""
    if not (st.match_bitrate and info.bit_rate):
        return None
    floor = st.video_min_bpp * info.width * info.height * info.fps
    target = info.bit_rate * (1 + st.video_size_allowance)
    maxrate = int(max(target, floor))
    report["bitrate_cap_kbps"] = round(maxrate / 1000)
    report["bitrate_floor_applied"] = maxrate > target
    return maxrate


def _apply_gop_delta(frames: np.ndarray, delta: np.ndarray, eps_255: float) -> np.ndarray:
    """Add one GOP's delta: full strength on the I-frame, 85% on the rest.

    Frames are integers, so rint(f + d) == f + rint(d): one int16 delta per weight, then one add.
    """
    dq_i = np.rint(np.clip(delta, -eps_255, eps_255)).astype(np.int16)
    dq_p = np.rint(np.clip(0.85 * delta, -eps_255, eps_255)).astype(np.int16)
    out = np.empty_like(frames)
    for a in range(0, len(frames), 8):                   # 8-frame slabs bound the int16 copy
        b = min(a + 8, len(frames))
        slab = frames[a:b].astype(np.int16)
        slab[1 if a == 0 else 0:] += dq_p
        if a == 0:
            slab[0] += dq_i
        np.clip(slab, 0, 255, out=slab)
        out[a:b] = slab
    return out


def _gop_delta(key_frame: np.ndarray, pattern: np.ndarray, dis: ImageDisruptor | None, eps_adv: float,
               seed: int, st: Settings) -> np.ndarray:
    """Watermark + luma-only PGD perturbation for one GOP, from its keyframe (one mask per GOP: no flicker)."""
    from .disrupt import luma_only
    mask = image_mask(key_frame, floor=st.video_mask_floor)
    wm = st.wm_strength_255 * mask * pattern
    adv = np.zeros((*key_frame.shape[:2], 3), np.float32)
    if dis is not None and eps_adv > 0:
        kf_wm = np.clip(np.rint(key_frame + wm[..., None]), 0, 255).astype(np.uint8)
        if st.video_pgd_side:
            adv = luma_only(dis.perturbation_lowres(kf_wm, eps_adv, mask, seed, st.video_pgd_side))
        else:
            adv = luma_only(dis.perturbation(kf_wm, eps_adv, mask, seed))
    return wm[..., None] + adv


def protect_video(src: Path, dst: Path, tag: int, key: bytes, st: Settings, cfg: dict, seed: int,
                  progress: Progress = None) -> dict:
    """Protect a video one GOP at a time: watermark + keyframe PGD reused across the GOP,
    owner ID also in the audio track, re-encoded near the source bitrate."""
    report_progress = progress or (lambda f, t: None)
    info = media_io.video_info(src)
    gop = max(1, round(info.fps * st.gop_seconds))
    total = info.total_frames()
    dis = get_image_disruptor(replace(st, preset=st.video_pgd_preset), cfg) if _want_disrupt(st, "video") else None
    eps_adv = max(0.0, math.floor(st.eps_255 - math.ceil(st.wm_strength_255)))
    k = wm_image.embed_scale(info.height, info.width, video=True)
    pattern = wm_image.tiled(wm_image.tile_pattern(key, tag, k), info.height, info.width)
    report: dict = {"width": info.width, "height": info.height, "fps": round(info.fps, 3), "gop": gop,
                    "rotation": info.rotation, "wm_grid_scale": k,
                    "disrupted": dis is not None, "frames": 0}
    if dis is not None:
        report["pgd"] = {"preset": st.video_pgd_preset, "short_side": st.video_pgd_side or None}
    with tempfile.TemporaryDirectory(prefix="synthid_") as tmp:
        audio_path = None
        if info.has_audio:
            report_progress(0.0, "Watermarking audio…")
            audio_path, report["audio"] = _video_audio(src, dst, tmp, info, tag, key, st)
        codec = "libx265" if info.codec in ("hevc", "h265") else "libx264"
        maxrate = _bitrate_cap(info, st, report)
        w = media_io.VideoWriter(dst, info, gop, st.video_crf, st.video_preset, codec, audio_path, maxrate)
        psnrs: list[float] = []
        try:
            for g_i, frames in enumerate(media_io.iter_frames(src, info, gop)):
                out = _apply_gop_delta(frames, _gop_delta(frames[0], pattern, dis, eps_adv, seed + g_i, st), st.eps_255)
                if g_i < 4:
                    psnrs.append(psnr(frames[0], out[0]))
                w.write(out)
                report["frames"] += len(frames)
                done = min(report["frames"], total)
                report_progress(0.95 * done / total, f"Protecting… frame {done}/{total}")
        finally:
            report_progress(0.96, "Encoding…")
            w.close()
    report["psnr_db_keyframes"] = round(float(np.mean(psnrs)), 2) if psnrs else None
    report["bytes"] = dst.stat().st_size
    report["size_delta_pct_vs_source"] = round(100.0 * (dst.stat().st_size / src.stat().st_size - 1), 2)
    return report
