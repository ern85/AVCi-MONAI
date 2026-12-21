"""Pós-processamento e métricas volumétricas (numpy puro, fácil de testar)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# Conectividade 26 (vizinhança 3x3x3 completa) para componentes 3D.
_STRUCT = np.ones((3, 3, 3), dtype=bool)


def remove_small_components(mask: np.ndarray, voxel_ml: float, min_component_ml: float) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if min_component_ml <= 0 or not mask.any():
        return mask
    labels, n = ndimage.label(mask, structure=_STRUCT)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    min_voxels = min_component_ml / voxel_ml
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[labels]


def lesion_stats(mask: np.ndarray, voxel_ml: float) -> dict[str, float | int]:
    mask = np.asarray(mask, dtype=bool)
    n_vox = int(mask.sum())
    if n_vox == 0:
        return {"volume_ml": 0.0, "n_components": 0, "largest_component_ml": 0.0}
    labels, n = ndimage.label(mask, structure=_STRUCT)
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "volume_ml": round(n_vox * voxel_ml, 3),
        "n_components": int(n),
        "largest_component_ml": round(float(sizes.max()) * voxel_ml, 3),
    }


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice binário. Ambos vazios -> 1.0 (acerto); só um vazio -> 0.0."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def clean_label_map(labels: np.ndarray, n_classes: int, voxel_ml: float, min_component_ml: float) -> np.ndarray:
    """Remove componentes pequenos de cada classe de um mapa de rótulos (0 = fundo)."""
    labels = np.asarray(labels, dtype=np.uint8)
    out = np.zeros_like(labels)
    for c in range(1, n_classes + 1):
        keep = remove_small_components(labels == c, voxel_ml, min_component_ml)
        out[keep] = c
    return out


def class_stats(labels: np.ndarray, class_names: list[str], voxel_ml: float) -> dict[str, dict]:
    return {name: lesion_stats(labels == i + 1, voxel_ml) for i, name in enumerate(class_names)}
