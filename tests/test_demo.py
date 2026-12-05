import sys
from pathlib import Path

import pytest
import torch

gr = pytest.importorskip("gradio")

from demo import lab as app
from eval.data import SyntheticImages
from eval.transforms import to_pil

sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/ helpers (test_synthid)
from test_synthid import _clip, natural_image, speechlike


@pytest.fixture(scope="module")
def protected():
    img = to_pil(SyntheticImages(1, 72)[0][:, :70, :] )  # 72x70 -> cropped to 72x64
    return app.do_protect(img, 8, app.STUB, True)


def test_build_ui():
    assert isinstance(app.build_ui(), gr.Blocks)


def test_protect_outputs(protected):
    prot, delta, table, path, state = protected
    assert prot.size == (72, 64)
    assert delta.size == (72, 64)
    assert state["x"].shape == (64, 72, 3)
    assert state["xa"].dtype.name == "uint8"
    assert int(abs(state["xa"].astype(int) - state["x"].astype(int)).max()) <= 8
    assert path.endswith(".png")
    assert "PSNR (dB)" in set(table["metric"])


def test_attack_and_survival(protected):
    state = protected[-1]
    a_orig, a_prot, table = app.do_attack(state, "jpeg_q75", False)
    assert a_orig.size == a_prot.size == (72, 64)
    assert len(table) == 3
    assert app.do_survival(state, False) is not None


def test_requires_state():
    with pytest.raises(gr.Error):
        app.do_attack(None, "jpeg_q75", False)


def test_prepare_crops_to_multiple_of_8():
    t = app.prepare(to_pil(torch.rand(3, 700, 1030)))
    assert t.shape[1] % 8 == 0
    assert t.shape[2] % 8 == 0
    assert max(t.shape[1:]) <= 512


@pytest.fixture
def product(tmp_path, monkeypatch):
    from demo import app as product
    home = tmp_path / "vault"
    home.mkdir()
    (home / "master.key").write_bytes(bytes(range(32)))   # fixed key: deterministic marks (see test_synthid.vault)
    monkeypatch.setenv("SYNTHID_HOME", str(home))
    monkeypatch.delenv("SYNTHID_WM_KEY", raising=False)
    product._VAULT.clear()
    monkeypatch.setitem(product.CFG, "synthid", {**product.CFG.get("synthid", {}), "disrupt": "off", "voice_disrupt": "off"})
    yield product
    product._VAULT.clear()


def _noop(*a, **k):
    return None


def test_product_app_returns_same_resolution(tmp_path, product):
    from PIL import Image
    src = tmp_path / "photo.png"
    Image.fromarray(natural_image(361, 452, seed=3)).save(src)        # odd size, not a multiple of 8
    path, status = product.protect_photo(str(src), "me", progress=_noop)
    assert path.endswith("photo.protected.png")
    assert Image.open(path).size == (452, 361)
    assert status.startswith("✓ Protected")
    assert "Owner: **me** · exact file as protected" in product.verify(path)
    edited = tmp_path / "reposted.jpg"
    Image.open(path).save(edited, quality=85)                             # what a social network does
    assert "Owner: **me** · changed since it was protected" in product.verify(str(edited))


def test_product_app_video_tab_and_verify(tmp_path, product):
    from synthid import media_io
    if not media_io.have_ffmpeg():
        pytest.skip("ffmpeg not installed")
    src = _clip(tmp_path / "clip.mp4", 320, 240, seconds=4, audio=True)
    with pytest.raises(gr.Error):                                       # a video on the Photo tab
        product.protect_photo(str(src), "me", progress=_noop)
    path, status = product.protect_video(str(src), "me", progress=_noop)
    assert path.endswith("clip.protected.mp4")
    assert media_io.video_info(path).width == 320
    assert status.startswith("✓ Protected · owner ID in frames + audio")
    assert "Owner: **me** · frames + audio match" in product.verify(path)
    assert product.verify(str(src)) == "No Synth-ID mark found."


def test_product_app_voice_tab_and_verify(tmp_path, product):
    from synthid import media_io
    if not media_io.have_ffmpeg():
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "voice.wav"
    x, sr = speechlike(6, 44100, seed=2)
    media_io.write_audio(src, x, sr)
    with pytest.raises(gr.Error, match="use the Voice tab"):             # a voice clip on the Photo tab
        product.protect_photo(str(src), "me", progress=_noop)
    path, status = product.protect_voice(str(src), "me", progress=_noop)
    assert path.endswith("voice.protected.wav")
    assert status.startswith("✓ Protected · owner ID verified · voice-clone shield off")
    assert "Owner: **me**" in product.verify(path)
