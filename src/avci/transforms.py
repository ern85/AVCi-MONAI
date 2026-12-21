"""Transformações MONAI — fonte ÚNICA de pré-processamento para treino, avaliação e app.

Regra de ouro: se o pré-processamento do app divergir do treino, o modelo falha em silêncio.
Por isso existe uma só função `base_transforms`, usada por todos.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from avci.config import Config


class BinarizeLabeld(MapTransform):
    """Converte a máscara em binária: 1 se o valor estiver em `foreground`, senão 0."""

    def __init__(self, keys: KeysCollection, foreground: Sequence[int], allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.foreground = [int(v) for v in foreground]

    def __call__(self, data: Mapping[Hashable, object]) -> dict:
        d = dict(data)
        for key in self.key_iterator(d):
            lab = d[key]
            if isinstance(lab, torch.Tensor):
                # Operações em MetaTensor preservam afim e histórico de transformações.
                values = torch.tensor(self.foreground, dtype=torch.float32, device=lab.device)
                d[key] = torch.isin(torch.round(lab.float()), values).to(torch.uint8)
            else:
                arr = np.rint(np.asarray(lab))
                d[key] = np.isin(arr, self.foreground).astype(np.uint8)
        return d


def base_transforms(cfg: Config, with_label: bool) -> list:
    """Carregamento + orientação + reamostragem + normalização. Determinístico e invertível."""
    keys = ["image", "label"] if with_label else ["image"]
    modes = ["bilinear", "nearest"] if with_label else ["bilinear"]
    p = cfg.preprocessing
    t: list = [
        LoadImaged(keys=keys, reader="NibabelReader", image_only=True),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=keys, pixdim=p.target_spacing, mode=modes),
        ScaleIntensityRanged(keys=["image"], a_min=p.hu_min, a_max=p.hu_max, b_min=0.0, b_max=1.0, clip=True),
    ]
    if with_label:
        t.append(BinarizeLabeld(keys=["label"], foreground=cfg.data.foreground_labels))
    t.append(EnsureTyped(keys=keys, dtype=[torch.float32] + ([torch.uint8] if with_label else [])))
    return t


def inference_transforms(cfg: Config) -> Compose:
    return Compose(base_transforms(cfg, with_label=False))


def eval_transforms(cfg: Config) -> Compose:
    return Compose(base_transforms(cfg, with_label=True))


def train_transforms(cfg: Config) -> Compose:
    tr = cfg.train
    keys = ["image", "label"]
    return Compose(
        base_transforms(cfg, with_label=True)
        + [
            SpatialPadd(keys=keys, spatial_size=tr.roi_size),
            RandCropByPosNegLabeld(
                keys=keys,
                label_key="label",
                spatial_size=tr.roi_size,
                pos=tr.pos_neg_ratio[0],
                neg=tr.pos_neg_ratio[1],
                num_samples=tr.num_samples_per_volume,
                image_key="image",
                image_threshold=0.0,
                allow_smaller=False,
            ),
            # Espelhamento esquerda-direita: o cérebro é aproximadamente simétrico.
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandAffined(
                keys=keys,
                prob=0.3,
                rotate_range=(0.0, 0.0, 0.26),  # ~15° no plano axial
                scale_range=(0.1, 0.1, 0.0),
                mode=("bilinear", "nearest"),
                padding_mode="zeros",
            ),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.3),
            RandShiftIntensityd(keys=["image"], offsets=0.05, prob=0.3),
            RandGaussianNoised(keys=["image"], prob=0.2, std=0.02),
            EnsureTyped(keys=keys, dtype=[torch.float32, torch.uint8]),
        ]
    )
