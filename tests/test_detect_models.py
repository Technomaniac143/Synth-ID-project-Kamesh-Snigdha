"""ONNX model wrappers of the live detector, run against a fake ONNX Runtime session.

The wrappers own the parts that are easy to get wrong silently: window length, normalisation,
NCHW vs NHWC layout, which output column is "fake", and logits vs probabilities.
"""
from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

from detect import audio as audio_mod
from detect import video as video_mod
from detect.onnx_util import make_session, to_prob


class _Session:
    """Records the input it is fed and returns ``reply(x)``."""

    def __init__(self, shape: list[Any], reply: Any, name: str = "input") -> None:
        self.inp = types.SimpleNamespace(name=name, shape=shape)
        self.reply = reply
        self.fed: list[np.ndarray] = []

    def get_inputs(self) -> list[types.SimpleNamespace]:
        return [self.inp]

    def run(self, outputs: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        (x,) = feed.values()
        self.fed.append(x)
        return [self.reply(x)]


def _patch(monkeypatch: pytest.MonkeyPatch, module: types.ModuleType, sess: _Session) -> None:
    monkeypatch.setattr(module, "make_session", lambda path: sess)


# ----------------------------------------------------------------------------- audio
def test_audio_model_pads_short_windows_and_normalises(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _Session(["batch", 16000], lambda x: np.array([[0.0, 2.0]]))
    _patch(monkeypatch, audio_mod, sess)
    model = audio_mod.OnnxAudioModel("voice.onnx")
    p = model(np.linspace(-1, 1, 8000))
    fed = sess.fed[0]
    assert fed.shape == (1, 16000)
    assert fed.dtype == np.float32
    assert abs(float(fed.mean())) < 1e-4
    assert fed[0, :8000].std() == 0                 # zero padding goes in front (oldest samples)
    assert p == pytest.approx(1 / (1 + np.exp(-2.0)))   # logits -> softmax, column 1 is "fake"


def test_audio_model_keeps_the_newest_samples_of_a_long_window(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _Session([1, 1, 4], lambda x: np.array([[0.25]]))
    _patch(monkeypatch, audio_mod, sess)
    model = audio_mod.OnnxAudioModel("voice.onnx", normalize=False)
    assert model(np.arange(10, dtype=np.float32)) == pytest.approx(0.25)
    np.testing.assert_array_equal(sess.fed[0], [[[6, 7, 8, 9]]])


def test_audio_model_with_dynamic_length_feeds_the_whole_window(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _Session(["batch", "time"], lambda x: np.array([[0.9, 0.1]]))
    _patch(monkeypatch, audio_mod, sess)
    model = audio_mod.OnnxAudioModel("voice.onnx", fake_index=0)
    assert model.fixed_len is None
    assert model(np.random.default_rng(0).normal(size=3000)) == pytest.approx(0.9)
    assert sess.fed[0].shape == (1, 3000)


def test_detector_without_models_scores_nothing() -> None:
    det = audio_mod.AudioDetector()
    assert not det.available
    assert det.score(np.ones(16000)) is None


def test_accurate_only_detector_scores_speech_and_skips_silence() -> None:
    det = audio_mod.AudioDetector(accurate=lambda w: 0.8)
    speech = np.random.default_rng(1).normal(scale=0.1, size=16000)
    assert det.score(speech) == {"p": 0.8, "stage": "accurate"}
    assert det.score(np.zeros(16000)) is None
    assert det.score(np.zeros(0)) is None


def test_speech_ratio_of_a_too_short_window_is_zero() -> None:
    assert audio_mod.speech_ratio(np.ones(10), 16000) == 0.0


# ----------------------------------------------------------------------------- video
def test_face_model_resizes_scales_and_transposes_to_nchw(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _Session(["n", 3, 32, 32], lambda x: np.full((len(x), 1), 0.7))
    _patch(monkeypatch, video_mod, sess)
    model = video_mod.OnnxFaceModel("face.onnx")
    crops = [np.full((50, 40, 3), 255, np.uint8), np.zeros((20, 20, 3), np.uint8)]
    p = model(crops)
    fed = sess.fed[0]
    assert model.size == 32
    assert fed.shape == (2, 3, 32, 32)
    assert fed.max() == pytest.approx(1.0)
    np.testing.assert_allclose(p, [0.7, 0.7])


def test_face_model_imagenet_normalisation_and_nhwc(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _Session(["n", 24, 24, 3], lambda x: np.array([[2.0, -2.0]] * len(x)))
    _patch(monkeypatch, video_mod, sess)
    model = video_mod.OnnxFaceModel("face.onnx", normalize="imagenet")
    p = model([np.full((24, 24, 3), 124, np.uint8)])
    fed = sess.fed[0]
    assert fed.shape == (1, 24, 24, 3)
    assert abs(float(fed[0, 0, 0, 0])) < 0.01        # 124/255 is about the ImageNet red mean
    assert p[0] == pytest.approx(1 / (1 + np.exp(4.0)))


def test_face_model_without_static_size_defaults_to_128(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, video_mod, _Session(["n", 3, "h", "w"], lambda x: np.zeros((len(x), 1))))
    assert video_mod.OnnxFaceModel("face.onnx").size == 128
    assert video_mod.OnnxFaceModel("face.onnx", input_size=64).size == 64


def test_haar_detector_finds_no_faces_in_a_blank_frame() -> None:
    cv2 = pytest.importorskip("cv2")
    if not hasattr(cv2, "CascadeClassifier"):
        pytest.skip(f"OpenCV {cv2.__version__} has no Haar cascades")
    det = video_mod.HaarFaceDetector(max_side=160)
    assert det(np.zeros((480, 640, 3), np.uint8)) == []


def test_haar_detector_explains_a_missing_cascade(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(__version__="5.0.0"))
    with pytest.raises(RuntimeError, match="Install 4.x"):
        video_mod.HaarFaceDetector()


def test_heatmap_needs_a_face_model() -> None:
    vd = video_mod.VideoDetector(model=None)
    with pytest.raises(RuntimeError, match="no face model"):
        vd.heatmap(np.zeros((32, 32, 3), np.uint8))


# ----------------------------------------------------------------------------- onnx_util
@pytest.mark.parametrize(("out", "kw", "want"), [
    (np.array([0.2, 0.9]), {}, [0.2, 0.9]),                            # (N,) probabilities
    (np.array([[0.2]]), {"fake_index": 0}, [0.8]),                     # single column, "real" output
    (np.array([[3.0]]), {}, [1 / (1 + np.exp(-3.0))]),                 # single logit
    (np.array([[0.3, 0.7]]), {"activation": "prob"}, [0.7]),
    (np.array([[1.0, 1.0]]), {"activation": "logits"}, [0.5]),
])
def test_to_prob(out: np.ndarray, kw: dict, want: list[float]) -> None:
    np.testing.assert_allclose(to_prob(out, **kw), want)


def test_make_session_picks_only_available_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _Opts:
        log_severity_level = 0

    def session(path: str, sess_options: _Opts, providers: list[str]) -> str:
        seen.update(path=path, providers=providers, level=sess_options.log_severity_level)
        return "session"

    fake = types.SimpleNamespace(SessionOptions=_Opts, InferenceSession=session,
                                 get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"])
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake)
    assert make_session("m.onnx") == "session"
    assert seen == {"path": "m.onnx", "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"], "level": 3}
