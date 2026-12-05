"""Pinned Hugging Face model revisions.

Every ``from_pretrained`` call in the repo passes ``revision=pinned_revision(model_id)``, so a
model repository changed upstream (or taken over) cannot silently change the weights Synth-ID
runs. Where the repository ships safetensors, ``use_safetensors=True`` is passed as well, so no
pickle file is ever deserialised.

To move to a newer model, update the commit hash here, run the tests and ``scripts/edit_check.py``.
"""

from __future__ import annotations

MODEL_REVISIONS: dict[str, str] = {
    "stable-diffusion-v1-5/stable-diffusion-v1-5": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    "stabilityai/sd-vae-ft-mse": "31f26fdeee1355a5c34592e401dd41e45d25a493",
    "madebyollin/sdxl-vae-fp16-fix": "207b116dae70ace3637169f1ddd2434b91b3a8cd",
    "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K": "1a25a446712ba5ee05982a381eed697ef9b435cf",
}
"""Commit hash per model repository, checked on 2026-12-05."""

NO_SAFETENSORS = frozenset({"openai/clip-vit-base-patch32"})
"""Repositories that publish only ``.bin`` weights (transformers loads them with ``weights_only``)."""


def pinned_revision(model_id: str) -> str:
    """The pinned commit for a known model; ``"main"`` for a model id the user supplied."""
    return MODEL_REVISIONS.get(model_id, "main")


def use_safetensors(model_id: str) -> bool | None:
    """``True`` to refuse pickle weights for known models; ``None`` (library default) otherwise."""
    if model_id in MODEL_REVISIONS and model_id not in NO_SAFETENSORS:
        return True
    return None
