"""Dados sintéticos para testes (nenhum dado real é usado)."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from avci.config import Config


def make_head_array(shape_zyx=(16, 64, 64), lesion=True, old_lesion=True, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """Cabeça sintética em HU: ar, crânio, parênquima e lesões.

    Rótulo 1 = infarto agudo (hipodensidade sutil, ~22 HU, hemisfério esquerdo da imagem).
    Rótulo 2 = infarto antigo (densidade próxima ao líquor, ~8 HU, hemisfério oposto).
    """
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[: shape_zyx[0], : shape_zyx[1], : shape_zyx[2]]
    cz, cy, cx = (s / 2 for s in shape_zyx)
    r = ((x - cx) / (shape_zyx[2] * 0.42)) ** 2 + ((y - cy) / (shape_zyx[1] * 0.45)) ** 2 + (
        (z - cz) / (shape_zyx[0] * 0.6)
    ) ** 2
    arr = np.full(shape_zyx, -1000.0, dtype=np.float32)
    arr[r < 1.0] = 700.0  # crânio
    arr[r < 0.8] = 35.0   # parênquima
    brain = r < 0.8
    label = np.zeros(shape_zyx, dtype=np.uint8)
    if lesion:
        lr = ((x - cx * 1.3) / 6) ** 2 + ((y - cy) / 7) ** 2 + ((z - cz) / 3) ** 2
        label[(lr < 1.0) & brain] = 1
        arr[label == 1] = 22.0
    if old_lesion:
        orr = ((x - cx * 0.7) / 4) ** 2 + ((y - cy * 0.8) / 5) ** 2 + ((z - cz) / 2.5) ** 2
        label[(orr < 1.0) & brain] = 2
        arr[label == 2] = 8.0
    arr += rng.normal(0, 3, size=shape_zyx).astype(np.float32)
    return arr, label


def array_to_image(arr: np.ndarray, spacing=(0.8, 0.8, 4.0)) -> sitk.Image:
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin((-25.0, -25.0, -30.0))
    return img


@pytest.fixture
def tiny_cfg() -> Config:
    return Config.from_dict(
        {
            "preprocessing": {"target_spacing": [1.6, 1.6, 4.0], "hu_min": 0, "hu_max": 80},
            "model": {
                "name": "unet",
                "unet": {"channels": [4, 8, 16], "strides": [2, 2], "num_res_units": 0, "dropout": 0.0},
            },
            "train": {
                "roi_size": [32, 32, 8],
                "batch_size": 1,
                "num_samples_per_volume": 2,
                "max_epochs": 2,
                "val_every": 1,
                "num_workers": 0,
                "cache_rate": 0.0,
                "amp": False,
            },
            "inference": {"roi_size": [32, 32, 8], "sw_batch_size": 2, "amp": False, "min_component_ml": 0.0},
            "input_limits": {"min_slices": 8},
        }
    )


@pytest.fixture
def ct_nifti(tmp_path: Path) -> Path:
    arr, _ = make_head_array()
    path = tmp_path / "ct.nii.gz"
    sitk.WriteImage(array_to_image(arr), str(path))
    return path


@pytest.fixture
def labeled_case(tmp_path: Path):
    def _make(name: str, seed: int = 0):
        arr, lab = make_head_array(seed=seed)
        img_p = tmp_path / f"{name}_ct.nii.gz"
        lab_p = tmp_path / f"{name}_mask.nii.gz"
        sitk.WriteImage(array_to_image(arr), str(img_p))
        sitk.WriteImage(array_to_image(lab.astype(np.uint8)), str(lab_p))
        return img_p, lab_p

    return _make


def write_dicom_series(arr: np.ndarray, out_dir: Path, spacing=(0.8, 0.8, 4.0), extra_tags=None,
                       modality="CT", series_uid=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = sitk.Cast(array_to_image(np.rint(arr), spacing), sitk.sitkInt16)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    stamp = time.strftime("%Y%m%d")
    uid = series_uid or f"1.2.826.0.1.3680043.2.1125.{int(time.time() * 1e6) % 10**12}"
    base = {
        "0008|0060": modality,
        "0020|000d": uid + ".1",
        "0020|000e": uid,
        "0008|0020": stamp,
        "0010|0010": "ANON-001",
        "0020|0037": "1\\0\\0\\0\\1\\0",
        "0028|1050": "40",
        "0028|1051": "80",
    }
    base.update(extra_tags or {})
    for i in range(img.GetDepth()):
        sl = img[:, :, i]
        for k, v in base.items():
            sl.SetMetaData(k, v)
        sl.SetMetaData("0020|0032", "\\".join(map(str, img.TransformIndexToPhysicalPoint((0, 0, i)))))
        sl.SetMetaData("0020|0013", str(i + 1))
        sl.SetMetaData("0008|0018", f"{uid}.{i + 1}")
        writer.SetFileName(str(out_dir / f"IM{i:04d}.dcm"))
        writer.Execute(sl)
    return out_dir


def zip_dir(src: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(src.parent))
    return zip_path


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)
    np.random.seed(0)
