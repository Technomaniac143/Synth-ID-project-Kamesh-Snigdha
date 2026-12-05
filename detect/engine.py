"""One live-call session: buffers in, one event per tick out.

Privacy contract (tested in tests/test_detect.py):
  * audio and frames are kept only in RAM ring buffers and dropped after scoring
  * the timeline holds numbers only (scores, levels, box coordinates), no media
  * nothing is written to disk; close() wipes everything
"""

from __future__ import annotations

import logging
import time
import warnings
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

import numpy as np

from .audio import AudioDetector, OnnxAudioModel
from .config import resolve
from .fusion import Fuser
from .stream import AudioRing, FrameQueue
from .video import HaarFaceDetector, IouTracker, OnnxFaceModel, VideoDetector

log = logging.getLogger(__name__)
T = TypeVar("T")


def build_detectors(cfg: dict) -> tuple[AudioDetector, VideoDetector]:
    """Load models named in the config. A missing model is reported, not fatal."""
    a, v = cfg["audio"], cfg["video"]

    def load(kind: str, path: str | None, factory: Callable[[Path], T]) -> T | None:
        p = resolve(path)
        if p is None:
            return None
        if not p.exists():
            warnings.warn(f"{kind} model not found at {p}; that branch is disabled")
            return None
        return factory(p)

    fast = load("fast audio", a.get("fast_model"),
                lambda p: OnnxAudioModel(p, a["fake_index"], a["activation"]))
    accurate = load("audio", a.get("accurate_model"),
                    lambda p: OnnxAudioModel(p, a["fake_index"], a["activation"]))
    audio = AudioDetector(fast, accurate, a["sample_rate"], a["gate"], a["min_speech_ratio"], a["vad_db"])

    face = load("face", v.get("model"),
                lambda p: OnnxFaceModel(p, v["input_size"], v["normalize"], v["fake_index"], v["activation"]))
    video = VideoDetector(face, HaarFaceDetector(v["min_face"]) if face else None, v["margin"],
                          v["max_faces"], v["heatmap_threshold"], v["heatmap_grid"])
    return audio, video


class Session:
    """One live call: buffers audio and frames in RAM and turns them into a verdict per tick."""
    def __init__(self, cfg: dict, audio: AudioDetector, video: VideoDetector, clock: Callable[[], float] = time.monotonic,
                 background_heatmaps: bool = False) -> None:
        a, v = cfg["audio"], cfg["video"]
        self.frames_per_tick = max(1, int(v.get("frames_per_tick", 2)))
        self.background_heatmaps = background_heatmaps
        self.heatmap_every = float(v.get("heatmap_every_seconds", 5))
        self._heat: dict = {}
        self._heat_job: Future[list[list[float]]] | None = None
        self._heat_job_meta: tuple[int, float] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1) if background_heatmaps else None
        self.audio, self.video = audio, video
        self.ring = AudioRing(a["sample_rate"], a["window_seconds"])
        self.min_seconds = a["min_seconds"]
        self.frames = FrameQueue(maxlen=5)
        self.tracker = IouTracker()
        self.fuser = Fuser.from_config(cfg["fusion"])
        self.timeline: deque = deque(maxlen=int(cfg.get("timeline_max_seconds", 7200)))
        self.clock = clock
        self.t0 = clock()

    # --- input -----------------------------------------------------------
    def push_audio(self, pcm: np.ndarray) -> None:
        """Add mono 16 kHz PCM to the rolling audio window."""
        self.ring.push(pcm)

    def push_frame(self, bgr: np.ndarray) -> None:
        """Queue a BGR video frame for the next tick."""
        self.frames.push(bgr)

    # --- one verdict ------------------------------------------------------
    def tick(self) -> dict:
        """Score the last second: voice, faces, fused verdict and alert level."""
        t = round(self.clock() - self.t0, 2)

        audio_p, stage = None, None
        if self.ring.seconds >= self.min_seconds:
            r = self.audio.score(self.ring.window())
            if r:
                audio_p, stage = r["p"], r["stage"]

        faces: list[dict] = []
        # newest frames only, so a heavy face model can't make ticks fall behind; all dropped after
        frames = self.frames.drain()[-self.frames_per_tick:]
        for i, f in enumerate(frames):
            last = i == len(frames) - 1
            # heatmaps only on the newest frame: they cost grid*grid extra inferences
            faces = self.video.process(f, self.tracker, heatmaps=last and not self.background_heatmaps,
                                       keep_crops=last and self.background_heatmaps)
        del frames
        if self.background_heatmaps:
            self._background_heat(faces)
        video_p = max((f["p"] for f in faces), default=None)

        fused, level = self.fuser.update(audio_p, video_p)
        point = {
            "t": t,
            "audio_p": None if audio_p is None else round(audio_p, 4),
            "video_p": None if video_p is None else round(video_p, 4),
            "fused": None if fused is None else round(fused, 4),
            "level": level,
        }
        self.timeline.append(point)
        return {**point, "type": "tick", "audio_stage": stage, "faces": faces,
                "segments": self.segments(),
                "models": {"audio": self.audio.available, "video": self.video.available}}

    def _background_heat(self, faces: list[dict]) -> None:
        """Heatmaps take grid*grid extra inferences (seconds on a slow CPU), so build them on a
        worker thread and show the latest one per face; the 1 s verdict never waits for them."""
        if self._heat_job is not None and self._heat_job.done():
            assert self._heat_job_meta is not None   # set together with _heat_job
            tid, t_done = self._heat_job_meta
            try:
                self._heat[tid] = (self._heat_job.result(), t_done)
            except Exception:  # a failed heatmap only loses the overlay; the verdict is unaffected
                log.debug("heatmap job failed", exc_info=True)
            self._heat_job = None
        now = self.clock()
        for f in faces:
            crop = f.pop("_crop", None)  # RAM only; dropped here or after the job finishes
            cached = self._heat.get(f["id"])
            f["heat"] = cached[0] if cached and f["p"] >= self.video.heatmap_threshold else None
            stale = cached is None or now - cached[1] >= self.heatmap_every
            if (crop is not None and self._pool is not None and self._heat_job is None and stale
                    and f["p"] >= self.video.heatmap_threshold):
                self._heat_job = self._pool.submit(self.video.heatmap, crop)
                self._heat_job_meta = (f["id"], now)

    def segments(self, levels: tuple[str, ...] = ("amber", "red")) -> list[dict]:
        """Merge consecutive suspicious seconds into [start, end] ranges."""
        segs: list[dict] = []
        for p in self.timeline:
            if p["level"] in levels:
                if segs and segs[-1]["open"]:
                    segs[-1]["end"] = p["t"]
                    if p["level"] == "red":
                        segs[-1]["level"] = "red"
                else:
                    segs.append({"start": p["t"], "end": p["t"], "level": p["level"], "open": True})
            elif segs:
                segs[-1]["open"] = False
        return [{k: s[k] for k in ("start", "end", "level")} for s in segs]

    def close(self) -> None:
        """Stop the heatmap worker and drop every buffered sample and frame."""
        self.ring.clear()
        self.frames.clear()
        self.tracker.reset()
        self.fuser.reset()
        self.timeline.clear()
        self._heat.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        self._heat_job = None
