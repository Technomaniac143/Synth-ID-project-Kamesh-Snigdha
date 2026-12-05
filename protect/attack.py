"""PGD protector: push the VAE latent of codec(aug(x + delta)) toward a junk target.

    minimise  L(E(codec(aug(x + delta))))   s.t.  ||delta||_inf <= eps,  0 <= x + delta <= 1

Loss modes
    target : dist(z, z_target)                      (junk target latent, default)
    shift  : -dist(z, z_orig)                       (push away from the original)
    hybrid : dist(z, z_target) - w * dist(z, z_orig)
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import torch
import torch.nn.functional as F

from .codec import identity_codec

if TYPE_CHECKING:
    from .ensemble import EncoderEnsemble

LOSS_MODES = ("target", "shift", "hybrid")
DIST_FNS = ("l2", "cosine")


@dataclass
class ProtectConfig:
    """All PGD settings: budget, steps, schedule, loss mode, EoT and perceptual shaping."""
    eps: float = 8 / 255
    iters: int = 200
    step_size: float | None = None       # None -> eps / 10
    step_schedule: str = "cosine"            # "cosine" | "linear" | "constant"
    min_step_frac: float = 0.1               # final step = step_size * min_step_frac
    mode: str = "target"                     # see LOSS_MODES
    dist: str = "l2"                         # see DIST_FNS
    target: str = "gray"                     # "gray" | "pattern" | "noise" | image path
    hybrid_weight: float = 0.5
    random_start: bool = True
    quality_range: tuple[float, float] | None = None  # sampled per iter, passed as codec(x, quality=q)
    eot_samples: int = 1                     # gradient samples averaged per step
    resize_range: tuple[float, float] | None = None   # EoT random rescale, e.g. (0.75, 1.0)
    max_shift: int = 0                       # EoT random translation (px, circular), 0 = off
    grad_smooth: int = 0                     # odd box-blur kernel on the gradient (low-freq bias), 0 = off
    rate_weight: float = 0.0                 # weight of the bitrate proxy (total variation of delta), 0 = off
    seed: int = 0
    log_every: int = 0                       # print every N iters, 0 = silent

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProtectConfig:
        """Build from a JSON dict; unknown keys raise, list ranges become tuples."""
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown ProtectConfig keys: {sorted(unknown)}")
        d = dict(d)
        for k in ("quality_range", "resize_range"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        """Plain dict of every setting (JSON-serialisable)."""
        return asdict(self)

    def validate(self) -> None:
        """Raise ``ValueError`` if any setting is out of range."""
        if not (0 < self.eps <= 1):
            raise ValueError("eps must be in (0, 1] (pixel scale [0,1]; e.g. 8/255)")
        if self.iters < 1 or self.eot_samples < 1:
            raise ValueError("iters and eot_samples must be >= 1")
        if self.mode not in LOSS_MODES:
            raise ValueError(f"mode must be one of {LOSS_MODES}")
        if self.dist not in DIST_FNS:
            raise ValueError(f"dist must be one of {DIST_FNS}")
        if self.step_schedule not in ("cosine", "linear", "constant"):
            raise ValueError("step_schedule must be cosine|linear|constant")
        if self.grad_smooth and self.grad_smooth % 2 == 0:
            raise ValueError("grad_smooth must be odd (or 0)")
        if self.rate_weight < 0:
            raise ValueError("rate_weight must be >= 0")


# ----------------------------------------------------------------------------- helpers

def _dist(z: torch.Tensor, ref: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-sample distance, shape (B,)."""
    if kind == "l2":
        return (z - ref).pow(2).flatten(1).mean(1)
    return 1.0 - F.cosine_similarity(z.flatten(1), ref.flatten(1), dim=1)


def _match(ref: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Resize/expand a reference latent to z's shape (needed if codec/aug changed H, W)."""
    if ref.shape[-2:] != z.shape[-2:]:
        ref = F.interpolate(ref, size=z.shape[-2:], mode="bilinear", align_corners=False)
    if ref.shape[0] != z.shape[0]:
        ref = ref.expand(z.shape[0], *ref.shape[1:])
    return ref


def _step_at(cfg: ProtectConfig, base: float, i: int) -> float:
    if cfg.step_schedule == "constant" or cfg.iters == 1:
        return base
    t = i / (cfg.iters - 1)
    lo = base * cfg.min_step_frac
    if cfg.step_schedule == "linear":
        return base + (lo - base) * t
    return lo + 0.5 * (base - lo) * (1 + math.cos(math.pi * t))


def _sample_aug(cfg: ProtectConfig, h: int, w: int, gen: torch.Generator) -> Callable[[torch.Tensor], torch.Tensor]:
    """Sample one differentiable geometric transform (same params usable on x and x_adv)."""
    ops = []
    if cfg.resize_range is not None:
        lo, hi = cfg.resize_range
        s = lo + (hi - lo) * torch.rand(1, generator=gen).item()
        nh, nw = max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)
        if (nh, nw) != (h, w):
            ops.append(lambda x, nh=nh, nw=nw: F.interpolate(x, size=(nh, nw), mode="bilinear",
                                                              align_corners=False, antialias=True))
    if cfg.max_shift > 0:
        dy, dx = torch.randint(-cfg.max_shift, cfg.max_shift + 1, (2,), generator=gen).tolist()
        if dy or dx:
            ops.append(lambda x, dy=dy, dx=dx: torch.roll(x, shifts=(dy, dx), dims=(2, 3)))

    def apply(x: torch.Tensor) -> torch.Tensor:
        for op in ops:
            x = op(x)
        return x

    return apply


def _call_codec(codec: Callable[..., torch.Tensor], x: torch.Tensor, quality: float | None) -> torch.Tensor:
    return codec(x) if quality is None else codec(x, quality=quality)


def _rate_proxy(delta: torch.Tensor) -> torch.Tensor:
    """Differentiable bitrate proxy: mean absolute neighbour difference (total variation) of delta.
    High-frequency perturbation energy is what costs bits after JPEG/H.264, so penalising TV keeps
    the file-size delta small. Summed over the batch like the disruption loss."""
    tv_h = (delta[..., 1:, :] - delta[..., :-1, :]).abs().flatten(1).mean(1)
    tv_w = (delta[..., :, 1:] - delta[..., :, :-1]).abs().flatten(1).mean(1)
    return (tv_h + tv_w).sum()


def _identity(t: torch.Tensor) -> torch.Tensor:
    return t


def _as_batch(image: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """(3,H,W) or (B,3,H,W) in [0,1] -> detached float (B,3,H,W), and whether to squeeze back."""
    squeeze = image.dim() == 3
    x = (image.unsqueeze(0) if squeeze else image).detach().float()
    if x.dim() != 4 or x.shape[1] != 3:
        raise ValueError(f"image must be (B,3,H,W) or (3,H,W), got {tuple(image.shape)}")
    if x.min() < 0 or x.max() > 1:
        raise ValueError("image values must be in [0,1]")
    return x, squeeze


def _bound(x: torch.Tensor, eps: float, mask: torch.Tensor | None) -> torch.Tensor:
    """Per-pixel L-inf cap: ``eps * mask`` (perceptual budget) or the plain scalar ``eps``."""
    if mask is None:
        return torch.full_like(x, eps)
    mask = mask.to(x.device).float()
    if mask.dim() == 2:
        mask = mask[None, None]
    elif mask.dim() == 3:
        mask = mask[None]
    if mask.min() < 0 or mask.max() > 1:
        raise ValueError("mask values must be in [0,1]")
    return (eps * mask).expand_as(x)


def _init_delta(x: torch.Tensor, bound: torch.Tensor, cfg: ProtectConfig, gen: torch.Generator) -> torch.Tensor:
    """Random start inside half the budget (or zero), kept inside the valid pixel range."""
    if cfg.random_start:
        delta = (torch.rand(x.shape, generator=gen) * 2 - 1).to(x.device) * bound * 0.5
    else:
        delta = torch.zeros_like(x)
    return (x + delta).clamp(0, 1) - x


def _sample_eot(cfg: ProtectConfig, h: int, w: int, gen: torch.Generator,
                use_aug: bool) -> tuple[float | None, Callable[[torch.Tensor], torch.Tensor]]:
    """One Expectation-over-Transformation draw: codec quality (or None) and a geometric transform."""
    q = None
    if cfg.quality_range is not None:
        lo, hi = cfg.quality_range
        q = lo + (hi - lo) * torch.rand(1, generator=gen).item()
    return q, (_sample_aug(cfg, h, w, gen) if use_aug else _identity)


def _pgd_step(x: torch.Tensor, delta: torch.Tensor, grad: torch.Tensor, bound: torch.Tensor,
              cfg: ProtectConfig, step: float) -> torch.Tensor:
    """Signed-gradient descent step, then project onto the budget and the [0, 1] pixel range."""
    with torch.no_grad():
        if cfg.grad_smooth:
            k = cfg.grad_smooth
            grad = F.avg_pool2d(grad, k, stride=1, padding=k // 2, count_include_pad=False)
        delta = delta.detach() - step * grad.sign()
        delta = torch.maximum(torch.minimum(delta, bound), -bound)
        return (x + delta).clamp(0, 1) - x


def _log(cfg: ProtectConfig, i: int, text: str) -> None:
    if cfg.log_every and (i % cfg.log_every == 0 or i == cfg.iters - 1):
        print(f"[protect] iter {i + 1}/{cfg.iters} {text}")


def _need(ref: torch.Tensor | None) -> torch.Tensor:
    """The reference latent this loss mode needs (set up by ``_protect_single``)."""
    if ref is None:
        raise ValueError("this loss mode needs a reference latent")
    return ref


def _latent_loss(cfg: ProtectConfig, target_latent: torch.Tensor | None) -> Callable[..., torch.Tensor]:
    """The single-encoder objective for ``cfg.mode`` (see the module docstring)."""
    def loss_fn(z: torch.Tensor, z_ref: torch.Tensor | None) -> torch.Tensor:
        if cfg.mode == "target":
            per = _dist(z, _match(_need(target_latent), z), cfg.dist)
        elif cfg.mode == "shift":
            per = -_dist(z, _match(_need(z_ref), z), cfg.dist)
        else:
            per = (_dist(z, _match(_need(target_latent), z), cfg.dist)
                   - cfg.hybrid_weight * _dist(z, _match(_need(z_ref), z), cfg.dist))
        return per.sum()  # sum keeps per-sample gradients independent of batch size
    return loss_fn


# ----------------------------------------------------------------------------- main API

@overload
def protect(
    image: torch.Tensor,
    eps: float | None = None,
    codec: Callable[..., torch.Tensor] = identity_codec,
    *,
    config: ProtectConfig | None = None,
    encoder: torch.nn.Module | EncoderEnsemble | None = None,
    target_latent: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    return_info: Literal[False] = False,
    **overrides: Any,
) -> torch.Tensor: ...


@overload
def protect(
    image: torch.Tensor,
    eps: float | None = None,
    codec: Callable[..., torch.Tensor] = identity_codec,
    *,
    config: ProtectConfig | None = None,
    encoder: torch.nn.Module | EncoderEnsemble | None = None,
    target_latent: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    return_info: Literal[True],
    **overrides: Any,
) -> tuple[torch.Tensor, dict[str, Any]]: ...


def protect(
    image: torch.Tensor,
    eps: float | None = None,
    codec: Callable[..., torch.Tensor] = identity_codec,
    *,
    config: ProtectConfig | None = None,
    encoder: torch.nn.Module | EncoderEnsemble | None = None,
    target_latent: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    return_info: bool = False,
    **overrides: Any,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Return a protected copy of `image`.

    Args:
        image: (B,3,H,W) or (3,H,W) tensor in [0,1]. H, W should be multiples of 8.
        eps: L-inf budget in [0,1] pixel units (8/255 default). Overrides config.eps.
        codec: differentiable compression layer, `codec(x, quality=None)`; identity stub by default.
        config: ProtectConfig; keyword `overrides` (e.g. iters=100) are applied on top.
        encoder: module mapping [0,1] images -> latents. Default: SD 1.5 VAE encoder on image.device.
        target_latent: precomputed junk latent (1,C,h,w); default built from config.target.
        mask: optional perceptual budget map in [0,1], broadcastable to (B,1,H,W) or (B,3,H,W).
            The per-pixel cap becomes eps * mask (textured regions get the full budget, flat
            regions less). Without it the cap is the plain scalar eps.
        return_info: also return a dict with loss history, timings and final distances.

    Returns:
        protected tensor (same shape as input, detached), or (protected, info).
    """
    cfg = ProtectConfig(**{**(config.to_dict() if config else {}), **overrides})
    if eps is not None:
        cfg.eps = float(eps)
    cfg.validate()
    x, squeeze = _as_batch(image)
    if encoder is None:
        from .encoder import load_vae_encoder
        encoder = load_vae_encoder(device=x.device)
    bound = _bound(x, cfg.eps, mask)
    if hasattr(encoder, "loss_and_grad"):                  # protect.ensemble.EncoderEnsemble
        return _protect_ensemble(x, codec, cfg, cast("EncoderEnsemble", encoder), bound, return_info, squeeze)
    return _protect_single(x, codec, cfg, cast("torch.nn.Module", encoder), bound, target_latent, return_info, squeeze)


def _protect_single(x: torch.Tensor, codec: Callable[..., torch.Tensor], cfg: ProtectConfig,
                    encoder: Callable[[torch.Tensor], torch.Tensor], bound: torch.Tensor,
                    target_latent: torch.Tensor | None, return_info: bool,
                    squeeze: bool) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """PGD against one encoder (the default SD VAE path)."""
    B, _, H, W = x.shape
    gen = torch.Generator().manual_seed(cfg.seed)
    t0 = time.perf_counter()
    with torch.no_grad():
        z_orig = encoder(x)
        if cfg.mode in ("target", "hybrid") and target_latent is None:
            from .targets import make_target_latent
            target_latent = make_target_latent(encoder, cfg.target, H, W, device=x.device, seed=cfg.seed)
        if target_latent is not None:
            target_latent = target_latent.to(x.device).float()
    loss_fn = _latent_loss(cfg, target_latent)

    base_step = cfg.step_size if cfg.step_size is not None else cfg.eps / 10
    delta = _init_delta(x, bound, cfg, gen)
    use_aug = cfg.resize_range is not None or cfg.max_shift > 0
    history = []
    for i in range(cfg.iters):
        delta.requires_grad_(True)
        grad = torch.zeros_like(x)
        loss_val = 0.0
        for _ in range(cfg.eot_samples):
            q, aug = _sample_eot(cfg, H, W, gen, use_aug)
            z = encoder(_call_codec(codec, aug(x + delta), q))
            z_ref = None
            if cfg.mode != "target":
                with torch.no_grad():
                    z_ref = encoder(aug(x)) if use_aug else z_orig
            loss = loss_fn(z, z_ref)
            if cfg.rate_weight > 0:
                loss = loss + cfg.rate_weight * _rate_proxy(delta)
            g, = torch.autograd.grad(loss, delta)
            grad += g
            loss_val += loss.item() / (B * cfg.eot_samples)
        delta = _pgd_step(x, delta, grad, bound, cfg, _step_at(cfg, base_step, i))
        history.append(loss_val)
        _log(cfg, i, f"loss {loss_val:.5f}")

    x_adv = (x + delta).clamp(0, 1).detach()
    out = x_adv.squeeze(0) if squeeze else x_adv
    if not return_info:
        return out
    with torch.no_grad():
        z_adv = encoder(x_adv)
        info: dict[str, Any] = {
            "config": cfg.to_dict(),
            "loss_history": history,
            "seconds": time.perf_counter() - t0,
            "linf": delta.abs().max().item(),
            "latent_shift_l2": _dist(z_adv, z_orig, "l2").tolist(),
        }
        if target_latent is not None:
            info["target_dist_l2_before"] = _dist(z_orig, _match(target_latent, z_orig), "l2").tolist()
            info["target_dist_l2_after"] = _dist(z_adv, _match(target_latent, z_adv), "l2").tolist()
    return out, info


def _protect_ensemble(x: torch.Tensor, codec: Callable[..., torch.Tensor], cfg: ProtectConfig, ens: EncoderEnsemble,
                      bound: torch.Tensor, return_info: bool,
                      squeeze: bool) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """PGD against several encoders at once (``protect.ensemble.EncoderEnsemble``).

    Same loop as the single-encoder path (budget, mask, EoT, codec, step schedule, gradient
    smoothing, rate penalty); the loss is the ensemble's normalised, per-member balanced
    objective (each member's mode / distance comes from the ensemble, not from ``cfg.mode``).
    The ensemble gives dL/dy at the codec output y; it is pulled back through codec and
    augmentation to delta with one extra backward pass."""
    from .targets import make_target_image

    _, _, H, W = x.shape
    gen = torch.Generator().manual_seed(cfg.seed)
    t0 = time.perf_counter()
    ens.setup(x, make_target_image(cfg.target, H, W, device=x.device, seed=cfg.seed))

    base_step = cfg.step_size if cfg.step_size is not None else cfg.eps / 10
    delta = _init_delta(x, bound, cfg, gen)
    use_aug = cfg.resize_range is not None or cfg.max_shift > 0
    history: list[float] = []
    member_hist: dict[str, list[float]] = {n: [] for n in ens.names}
    for i in range(cfg.iters):
        delta.requires_grad_(True)
        grad = torch.zeros_like(x)
        sums = {n: 0.0 for n in ens.names}
        for _ in range(cfg.eot_samples):
            q, aug = _sample_eot(cfg, H, W, gen, use_aug)
            y = _call_codec(codec, aug(x + delta), q)
            with torch.no_grad():
                ref = aug(x) if use_aug else None
            g_y, losses = ens.loss_and_grad(y, ref)
            g, = torch.autograd.grad(y, delta, grad_outputs=g_y.to(y.dtype),
                                     retain_graph=cfg.rate_weight > 0)
            if cfg.rate_weight > 0:
                g = g + torch.autograd.grad(cfg.rate_weight * _rate_proxy(delta), delta)[0]
            grad += g
            for n, v in losses.items():
                sums[n] += v / cfg.eot_samples
        delta = _pgd_step(x, delta, grad, bound, cfg, _step_at(cfg, base_step, i))
        w = ens.weights()
        history.append(sum(w[n] * v for n, v in sums.items()))
        for n, v in sums.items():
            member_hist[n].append(v)
        _log(cfg, i, " ".join(f"{n} {v:.4f}" for n, v in sums.items()))

    x_adv = (x + delta).clamp(0, 1).detach()
    out = x_adv.squeeze(0) if squeeze else x_adv
    if not return_info:
        return out
    info: dict[str, Any] = {
        "config": cfg.to_dict(), "loss_history": history, "member_loss_history": member_hist,
        "weights": ens.weights(), "members": ens.measure(x_adv), "skipped": dict(ens.skipped),
        "seconds": time.perf_counter() - t0, "linf": delta.abs().max().item(),
    }
    return out, info
