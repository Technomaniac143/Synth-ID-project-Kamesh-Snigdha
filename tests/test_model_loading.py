"""Model loaders, run against small fake Hugging Face / open_clip modules (no downloads).

These check what the loaders do around the real libraries: pinned revisions and safetensors are
always requested, fp16 falls back to full weights, caches are reused, and the wrappers scale,
crop and normalise inputs the way the models expect.
"""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn

from protect import encoder as protect_encoder
from protect import ensemble
from protect.hub import MODEL_REVISIONS, NO_SAFETENSORS, pinned_revision, use_safetensors

CALLS: list[tuple[str, str, dict[str, Any]]] = []


class _FakeVAE(nn.Module):
    """Stride-8 conv "VAE": 3 -> 4 channels, like an SD latent."""

    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.enc = nn.Conv2d(3, 4, 8, 8).to(dtype)
        self.dec = nn.ConvTranspose2d(4, 3, 8, 8).to(dtype)
        self.config = types.SimpleNamespace(scaling_factor=0.5)

    @classmethod
    def from_pretrained(cls, model_id: str, **kw: Any) -> _FakeVAE:
        CALLS.append(("vae", model_id, kw))
        return cls(kw.get("torch_dtype", torch.float32))

    def encode(self, x: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mean=self.enc(x)))

    def decode(self, z: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(sample=torch.tanh(self.dec(z)))


class _FakePipe:
    fail_fp16 = True

    @classmethod
    def from_pretrained(cls, model_id: str, **kw: Any) -> _FakePipe:
        CALLS.append(("img2img", model_id, kw))
        if kw.get("variant") == "fp16" and cls.fail_fp16:
            raise OSError("no fp16 variant")
        return cls()

    def set_progress_bar_config(self, **kw: Any) -> None:
        self.progress = kw

    def to(self, device: torch.device) -> _FakePipe:
        return self

    def __call__(self, *, prompt: list[str], image: torch.Tensor, generator: list, **kw: Any) -> types.SimpleNamespace:
        self.last = {"prompt": prompt, "n_gen": len(generator), **kw}
        return types.SimpleNamespace(images=1.0 - image)


class _Tower(nn.Module):
    def __init__(self, dim_in: int, dim: int = 8) -> None:
        super().__init__()
        self.lin = nn.Linear(dim_in, dim)

    def forward(self, **kw: torch.Tensor) -> types.SimpleNamespace:
        x = kw.get("pixel_values")
        x = x.mean(dim=(2, 3)) if x is not None else kw["input_ids"].float()
        return types.SimpleNamespace(pooler_output=self.lin(x))


class _FakeCLIPModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(vision_config=types.SimpleNamespace(image_size=16))
        self.vision_model, self.text_model = _Tower(3), _Tower(4)
        self.visual_projection, self.text_projection = nn.Linear(8, 5), nn.Linear(8, 5)

    @classmethod
    def from_pretrained(cls, model_id: str, **kw: Any) -> _FakeCLIPModel:
        CALLS.append(("clip", model_id, kw))
        return cls()


class _Tokens(dict):
    def to(self, device: torch.device) -> _Tokens:
        return self


class _FakeTokenizer:
    @classmethod
    def from_pretrained(cls, model_id: str, **kw: Any) -> _FakeTokenizer:
        CALLS.append(("tokenizer", model_id, kw))
        return cls()

    def __call__(self, texts: list[str], **kw: Any) -> _Tokens:
        ids = torch.tensor([[len(t), 1.0, 2.0, 3.0] for t in texts])
        return _Tokens(input_ids=ids, attention_mask=torch.ones_like(ids))


class _FakeVisionProj(nn.Module):
    offline = True   # first call with local_files_only=True fails, as on a fresh machine

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 6)
        self.config = types.SimpleNamespace(image_size=16)

    @classmethod
    def from_pretrained(cls, model_id: str, **kw: Any) -> _FakeVisionProj:
        CALLS.append(("clip_vision", model_id, kw))
        if kw.get("local_files_only") and cls.offline:
            raise OSError("not cached")
        return cls()

    def forward(self, pixel_values: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(image_embeds=self.lin(pixel_values.mean(dim=(2, 3))))


class _FakeOpenCLIP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 7)
        self.visual = types.SimpleNamespace(image_size=(16, 16), image_mean=None, image_std=(0.5, 0.5, 0.5))

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x.mean(dim=(2, 3)))


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict[str, Any]]]:
    """Install fake ``diffusers``, ``transformers`` and ``open_clip`` modules; return the call log."""
    CALLS.clear()
    hf_logging = types.SimpleNamespace(disable_progress_bar=lambda: None, set_verbosity_error=lambda: None)
    mods = {
        "diffusers": types.SimpleNamespace(AutoencoderKL=_FakeVAE, StableDiffusionImg2ImgPipeline=_FakePipe),
        "transformers": types.SimpleNamespace(CLIPModel=_FakeCLIPModel, CLIPTokenizer=_FakeTokenizer,
                                              CLIPVisionModelWithProjection=_FakeVisionProj),
        "transformers.utils": types.SimpleNamespace(logging=hf_logging),
        "open_clip": types.SimpleNamespace(
            create_model_and_transforms=lambda arch, pretrained: (_FakeOpenCLIP(), None, None)),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(protect_encoder, "_CACHE", {})
    monkeypatch.setattr(ensemble, "_CACHE", {})
    return CALLS


def _pinned(kw: dict[str, Any], model_id: str) -> None:
    assert kw["revision"] == pinned_revision(model_id)
    assert kw["use_safetensors"] == use_safetensors(model_id)


# ----------------------------------------------------------------------------- protect/hub.py
def test_every_pinned_revision_is_a_full_commit_hash() -> None:
    for model_id, rev in MODEL_REVISIONS.items():
        assert len(rev) == 40, model_id
        int(rev, 16)


def test_unknown_models_use_main_and_library_default_weights() -> None:
    assert pinned_revision("someone/else") == "main"
    assert use_safetensors("someone/else") is None


def test_known_models_refuse_pickle_weights_unless_listed() -> None:
    for model_id in MODEL_REVISIONS:
        assert use_safetensors(model_id) is (None if model_id in NO_SAFETENSORS else True)


# ----------------------------------------------------------------------------- protect/encoder.py
def test_vae_encoder_latent_and_round_trip(fake_hf: list) -> None:
    enc = protect_encoder.load_vae_encoder("stabilityai/sd-vae-ft-mse", None)
    x = torch.rand(2, 3, 32, 32)
    z = enc(x)
    assert z.shape == (2, 4, 4, 4)
    assert z.dtype == torch.float32
    assert enc.scaling_factor == 0.5
    y = enc.decode(z)
    assert y.shape == x.shape
    assert 0 <= y.min() <= y.max() <= 1
    assert not any(p.requires_grad for p in enc.parameters())
    _pinned(fake_hf[0][2], "stabilityai/sd-vae-ft-mse")


def test_vae_encoder_is_cached_per_model_device_and_dtype(fake_hf: list) -> None:
    a = protect_encoder.load_vae_encoder("stabilityai/sd-vae-ft-mse", None)
    b = protect_encoder.load_vae_encoder("stabilityai/sd-vae-ft-mse", None)
    c = protect_encoder.load_vae_encoder("stabilityai/sd-vae-ft-mse", None, dtype=torch.float64)
    assert a is b
    assert c is not a
    assert c.dtype == torch.float64
    assert len(fake_hf) == 2


# ----------------------------------------------------------------------------- protect/ensemble.py
def test_clip_member_falls_back_to_download_with_the_same_pin(fake_hf: list) -> None:
    enc = ensemble.load_member("clip_openai_l14")
    out = enc(torch.rand(2, 3, 40, 24))
    assert out.shape == (2, 6)
    local, remote = fake_hf
    assert local[2]["local_files_only"] is True
    assert "local_files_only" not in remote[2]
    for call in (local, remote):
        _pinned(call[2], "openai/clip-vit-large-patch14")


def test_clip_preprocess_crops_to_square_and_normalises(fake_hf: list) -> None:
    enc = ensemble.load_member("clip_laion_b32")
    pv = enc.preprocess(torch.full((1, 3, 30, 60), 0.5))
    assert pv.shape == (1, 3, 16, 16)
    torch.testing.assert_close(pv[0, :, 0, 0], (0.5 - enc.mean.view(3)) / enc.std.view(3))


def test_openclip_member_uses_model_stats_where_given(fake_hf: list) -> None:
    enc = ensemble.load_member("openclip_vit_h14")
    assert enc.size == 16
    torch.testing.assert_close(enc.std.view(3), torch.tensor([0.5, 0.5, 0.5]))
    torch.testing.assert_close(enc.mean.view(3), torch.tensor(ensemble.CLIP_MEAN))
    assert enc(torch.rand(1, 3, 20, 20)).shape == (1, 7)
    assert ensemble.load_member("openclip_vit_h14") is enc


def test_vae_member_goes_through_the_vae_loader(fake_hf: list) -> None:
    enc = ensemble.load_member("sd_vae_ft_mse")
    assert isinstance(enc, protect_encoder.VAEEncoder)


def test_openclip_member_without_pretrained_weights_is_refused(fake_hf: list, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ensemble.REGISTRY["openclip_vit_h14"]
    monkeypatch.setitem(ensemble.REGISTRY, "bare", type(spec)("openclip", "ViT-B-32"))
    with pytest.raises(ValueError, match="needs `pretrained`"):
        ensemble.load_member("bare")


# ----------------------------------------------------------------------------- eval/models.py
def test_eval_vae_encoder_floors_to_multiples_of_8(fake_hf: list) -> None:
    from eval.models import VAEEncoder

    enc = VAEEncoder("stabilityai/sd-vae-ft-mse", device="cpu")
    assert enc(torch.rand(1, 3, 37, 45)).shape == (1, 4, 4, 5)
    _pinned(fake_hf[0][2], "stabilityai/sd-vae-ft-mse")


def test_eval_clip_encoder_image_and_text_embeddings_are_unit_norm(fake_hf: list) -> None:
    from eval.models import CLIPImageEncoder

    enc = CLIPImageEncoder("openai/clip-vit-base-patch32", device="cpu")
    img = enc(torch.rand(3, 3, 20, 28))
    txt = enc.encode_text(["a cat", "a photo of a dog"])
    assert img.shape == (3, 5)
    assert txt.shape == (2, 5)
    torch.testing.assert_close(img.norm(dim=-1), torch.ones(3))
    torch.testing.assert_close(txt.norm(dim=-1), torch.ones(2))
    clip_call = next(c for c in fake_hf if c[0] == "clip")
    _pinned(clip_call[2], "openai/clip-vit-base-patch32")


def test_img2img_falls_back_from_fp16_and_is_seeded_per_image(fake_hf: list) -> None:
    from eval.models import Img2Img

    edit = Img2Img("stable-diffusion-v1-5/stable-diffusion-v1-5", prompt="make it a painting",
                   strength=0.4, steps=3, device="cpu", dtype=torch.float16)
    variants = [c[2].get("variant") for c in fake_hf if c[0] == "img2img"]
    assert variants == ["fp16", None]
    for c in fake_hf:
        assert c[2]["safety_checker"] is None
        _pinned(c[2], "stable-diffusion-v1-5/stable-diffusion-v1-5")

    x = torch.rand(2, 3, 20, 19)
    out = edit(x, steps=5)
    assert out.shape == (2, 3, 16, 16)
    assert edit.pipe.last["prompt"] == ["make it a painting"] * 2
    assert edit.pipe.last["n_gen"] == 2
    assert edit.pipe.last["num_inference_steps"] == 5
    assert edit.pipe.last["strength"] == 0.4
    assert edit.pipe.progress == {"disable": True}


def test_build_encoders_skips_failures_unless_strict(fake_hf: list) -> None:
    from eval.models import ToyEncoder, build_encoders

    cfg = {"vae": "stabilityai/sd-vae-ft-mse", "clip": "openai/clip-vit-base-patch32"}
    with pytest.warns(UserWarning, match="unknown encoder 'nope'"):
        encs = build_encoders(cfg, names=("vae", "clip", "toy", "nope"), device="cpu")
    assert sorted(encs) == ["clip", "toy", "vae"]
    assert isinstance(encs["toy"], ToyEncoder)
    with pytest.raises(KeyError, match="unknown encoder"):
        build_encoders(cfg, names=("nope",), strict=True)
