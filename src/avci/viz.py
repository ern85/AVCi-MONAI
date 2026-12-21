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
# Cores por índice de classe (1 = primeira classe da configuração). Vermelho x azul-ciano é
# distinguível também por pessoas com as formas mais comuns de daltonismo (vermelho-verde).
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    1: (255, 45, 45),
    2: (40, 170, 255),
    3: (255, 210, 0),
    4: (200, 80, 255),
}


def class_color(index: int) -> tuple[int, int, int]:
    return CLASS_COLORS.get(index, (255, 255, 255))


def color_hex(index: int) -> str:
    r, g, b = class_color(index)
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class DisplayVolume:
    """Volume reorientado para RAS canônico, pronto para exibição axial."""

    image: np.ndarray            # int16, HU, eixos (x, y, z)
    mask: np.ndarray | None      # uint8, rótulos 0..K, mesmos eixos
    spacing: tuple[float, float, float]

    @property
    def n_slices(self) -> int:
        return int(self.image.shape[2])

    def _sel(self, class_index: int | None) -> np.ndarray | None:
        if self.mask is None:
            return None
        return self.mask > 0 if class_index is None else self.mask == class_index

    def lesion_slices(self, class_index: int | None = None) -> list[int]:
        sel = self._sel(class_index)
        return [] if sel is None else [int(k) for k in np.flatnonzero(sel.any(axis=(0, 1)))]

    def best_slice(self, class_index: int | None = None) -> int | None:
        """Corte com maior área da classe (ou de qualquer lesão). None se a classe não aparece."""
        sel = self._sel(class_index)
        if sel is not None and sel.any():
            return int(np.argmax(sel.sum(axis=(0, 1))))
        return None if class_index is not None else self.n_slices // 2


def load_display_volume(ct_path: str | Path, mask_path: str | Path | None = None) -> DisplayVolume:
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

    return DisplayVolume(image=img, mask=_aligned(mask_path, np.uint8), spacing=spacing)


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
    visible_classes: set[int] | None = None,
    alpha: float = 0.40,
    target_width: int = 512,
) -> np.ndarray:
    k = int(np.clip(k, 0, vol.n_slices - 1))
    level, width = WINDOW_PRESETS.get(window, WINDOW_PRESETS[DEFAULT_WINDOW])
    gray = _to_screen(apply_window(vol.image[:, :, k], level, width))
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)

    if show_overlay and vol.mask is not None:
        lab = _to_screen(vol.mask[:, :, k])
        for c in np.unique(lab):
            c = int(c)
            if c == 0 or (visible_classes is not None and c not in visible_classes):
                continue
            m = lab == c
            color = np.array(class_color(c), dtype=np.float32)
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
