"""Visualização de cortes axiais com janela de HU e sobreposição da lesão.

Convenção radiológica: lado DIREITO do paciente aparece à ESQUERDA da tela.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

# (nível, largura) em HU
WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "Cérebro (L40 / W80)": (40.0, 80.0),
    "AVC (L40 / W40)": (40.0, 40.0),
    "AVC estreito (L32 / W8)": (32.0, 8.0),
    "Subdural (L75 / W215)": (75.0, 215.0),
    "Osso (L600 / W2800)": (600.0, 2800.0),
}
DEFAULT_WINDOW = "AVC (L40 / W40)"
OVERLAY_RGB = (255, 40, 40)


@dataclass
class DisplayVolume:
    """Volume reorientado para RAS canônico, pronto para exibição axial."""

    image: np.ndarray            # int16, HU, eixos (x, y, z)
    mask: np.ndarray | None      # uint8, mesmos eixos
    prob: np.ndarray | None      # float16, mesmos eixos
    spacing: tuple[float, float, float]

    @property
    def n_slices(self) -> int:
        return int(self.image.shape[2])

    def lesion_slices(self) -> list[int]:
        if self.mask is None:
            return []
        return [int(k) for k in np.flatnonzero(self.mask.any(axis=(0, 1)))]

    def best_slice(self) -> int:
        if self.mask is not None and self.mask.any():
            return int(np.argmax(self.mask.sum(axis=(0, 1))))
        return self.n_slices // 2


def load_display_volume(
    ct_path: str | Path, mask_path: str | Path | None = None, prob_path: str | Path | None = None
) -> DisplayVolume:
    ct = nib.as_closest_canonical(nib.load(str(ct_path)))
    img = np.asarray(ct.dataobj, dtype=np.float32)
    img = np.clip(np.rint(img), -1024, 3071).astype(np.int16)
    spacing = tuple(float(z) for z in ct.header.get_zooms()[:3])

    def _aligned(path, dtype):
        if path is None:
            return None
        other = nib.as_closest_canonical(nib.load(str(path)))
        if other.shape[:3] != img.shape or not np.allclose(other.affine, ct.affine, atol=1e-3):
            raise ValueError(f"Geometria de {Path(path).name} não coincide com a TC.")
        return np.asarray(other.dataobj).astype(dtype)

    return DisplayVolume(
        image=img,
        mask=_aligned(mask_path, np.uint8),
        prob=_aligned(prob_path, np.float16),
        spacing=spacing,
    )


def apply_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    lo, hi = level - width / 2.0, level + width / 2.0
    out = (np.clip(hu.astype(np.float32), lo, hi) - lo) / max(hi - lo, 1e-6)
    return (out * 255.0).astype(np.uint8)


def _to_screen(slice_xy: np.ndarray) -> np.ndarray:
    # (x, y) em RAS -> linhas = anterior no topo, colunas = direita do paciente à esquerda
    return slice_xy.T[::-1, ::-1]


def render_axial(
    vol: DisplayVolume,
    k: int,
    window: str = DEFAULT_WINDOW,
    show_overlay: bool = True,
    alpha: float = 0.40,
    target_width: int = 512,
) -> np.ndarray:
    k = int(np.clip(k, 0, vol.n_slices - 1))
    level, width = WINDOW_PRESETS.get(window, WINDOW_PRESETS[DEFAULT_WINDOW])
    gray = _to_screen(apply_window(vol.image[:, :, k], level, width))
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)

    if show_overlay and vol.mask is not None:
        m = _to_screen(vol.mask[:, :, k].astype(bool))
        if m.any():
            color = np.array(OVERLAY_RGB, dtype=np.float32)
            rgb[m] = (1 - alpha) * rgb[m] + alpha * color
            edge = m & ~ndimage.binary_erosion(m)
            rgb[edge] = color

    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    # Corrige proporção física do pixel (sx, sy) e redimensiona para exibição.
    sx, sy = vol.spacing[0], vol.spacing[1]
    h_px, w_px = gray.shape
    w_mm, h_mm = w_px * sx, h_px * sy
    new_w = target_width
    new_h = max(1, int(round(target_width * h_mm / w_mm)))
    out = out.resize((new_w, new_h), Image.Resampling.BILINEAR)

    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=max(12, target_width // 28))
    fs = font.size
    draw.text((6, new_h // 2 - fs // 2), "D", fill=(255, 220, 0), font=font)
    draw.text((new_w - fs, new_h // 2 - fs // 2), "E", fill=(255, 220, 0), font=font)
    draw.text((6, new_h - fs - 6), f"Corte {k + 1}/{vol.n_slices}", fill=(255, 220, 0), font=font)
    return np.asarray(out)
