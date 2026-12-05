"""Image I/O and junk targets used by the PGD protector (protect/io.py, protect/targets.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from protect.io import list_images, load_image, save_image, to_pil
from protect.targets import TARGET_KINDS, make_target_image, make_target_latent


def _photo(path: Path, w: int = 50, h: int = 30) -> Path:
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)
    return path


@pytest.mark.parametrize(("size", "shape"), [(16, (16, 16)), ((24, 40), (24, 40)), (None, (24, 48))])
def test_load_image_sizes(tmp_path: Path, size: int | tuple[int, int] | None, shape: tuple[int, int]) -> None:
    x = load_image(_photo(tmp_path / "a.png"), size=size)
    assert x.shape == (1, 3, *shape)          # None keeps the size, snapped down to a multiple of 8
    assert x.dtype == torch.float32
    assert 0 <= x.min() <= x.max() <= 1


def test_png_round_trip_is_lossless(tmp_path: Path) -> None:
    x = torch.rand(1, 3, 16, 24)
    out = tmp_path / "deep" / "dir" / "x.png"
    save_image(x, out)
    y = load_image(out, size=None)
    assert torch.equal(y, (x * 255).round() / 255)


def test_save_image_forwards_encoder_options(tmp_path: Path) -> None:
    x = torch.rand(1, 3, 64, 64)
    save_image(x, tmp_path / "lo.jpg", quality=10)
    save_image(x, tmp_path / "hi.jpg", quality=95)
    assert (tmp_path / "lo.jpg").stat().st_size < (tmp_path / "hi.jpg").stat().st_size


def test_to_pil_clamps_out_of_range_values() -> None:
    img = to_pil(torch.tensor([-1.0, 0.5, 2.0]).view(1, 3, 1, 1))
    assert img.getpixel((0, 0)) == (0, 128, 255)


def test_list_images_filters_and_sorts(tmp_path: Path) -> None:
    for name in ("b.JPG", "a.png", "notes.txt", "c.webp"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in list_images(tmp_path)] == ["a.png", "b.JPG", "c.webp"]
    assert list_images(tmp_path / "a.png") == [tmp_path / "a.png"]


def test_gray_and_pattern_targets() -> None:
    gray = make_target_image("gray", 8, 8)
    assert torch.all(gray == 0.5)
    board = make_target_image("pattern", 32, 32)
    assert board.shape == (1, 3, 32, 32)
    assert board[0, 0, 0, 0] == 0
    assert board[0, 0, 0, 16] == 1
    assert board[0, 0, 16, 16] == 0


def test_noise_target_is_seeded() -> None:
    a, b = make_target_image("noise", 32, 48, seed=1), make_target_image("noise", 32, 48, seed=1)
    assert torch.equal(a, b)
    assert not torch.equal(a, make_target_image("noise", 32, 48, seed=2))


def test_image_file_target_is_resized(tmp_path: Path) -> None:
    t = make_target_image(str(_photo(tmp_path / "t.png")), 16, 24)
    assert t.shape == (1, 3, 16, 24)


def test_unknown_target_lists_the_choices() -> None:
    with pytest.raises(ValueError, match="gray"):
        make_target_image("no-such-target", 8, 8)
    assert set(TARGET_KINDS) == {"gray", "pattern", "noise"}


def test_target_latent_runs_the_encoder_without_grad() -> None:
    def encoder(x: torch.Tensor) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        return x.mean(dim=1, keepdim=True)

    z = make_target_latent(encoder, "gray", 8, 8)
    assert z.shape == (1, 1, 8, 8)
