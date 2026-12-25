"""Transformações MONAI — fonte ÚNICA de pré-processamento para treino, avaliação e app.

Regra de ouro: se o pré-processamento do app divergir do treino, o modelo falha em silêncio.
Por isso existe uma só função `base_transforms`, usada por todos.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping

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
    RandCropByLabelClassesd,
    RandFlipd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from avci.config import Config


class MapLabelsd(MapTransform):
    """Converte valores da máscara original em índices de classe (0 = fundo, 1..K = classes).

    Valores fora do mapeamento viram 0. Ex.: {1: 1, 2: 2, 5: 1} agrupa os valores 1 e 5 na classe 1.
    """

    def __init__(self, keys: KeysCollection, mapping: Mapping[int, int], allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.mapping = {int(k): int(v) for k, v in mapping.items()}

    def __call__(self, data: Mapping[Hashable, object]) -> dict:
        d = dict(data)
        for key in self.key_iterator(d):
            lab = d[key]
            if isinstance(lab, torch.Tensor):
                # Operações em MetaTensor preservam afim e histórico de transformações.
                src = torch.round(lab.float())
                out = torch.zeros_like(src, dtype=torch.uint8)
                for value, idx in self.mapping.items():
                    out[src == value] = idx
            else:
                src = np.rint(np.asarray(lab))
                out = np.zeros(src.shape, dtype=np.uint8)
                for value, idx in self.mapping.items():
                    out[src == value] = idx
            d[key] = out
        return d


def base_transforms(cfg: Config, with_label: bool, clip: bool = True) -> list:
    """Carregamento + orientação + reamostragem + normalização. Determinístico e invertível.

    `clip=False` só é usado pela análise de intervalos (avci.intervals), que desloca o HU antes de
    recortar a janela; o recorte é então aplicado lá, com o mesmo resultado para deslocamento zero.
    """
    keys = ["image", "label"] if with_label else ["image"]
    modes = ["bilinear", "nearest"] if with_label else ["bilinear"]
    p = cfg.preprocessing
    t: list = [
        LoadImaged(keys=keys, reader="NibabelReader", image_only=True),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=keys, pixdim=p.target_spacing, mode=modes),
        ScaleIntensityRanged(keys=["image"], a_min=p.hu_min, a_max=p.hu_max, b_min=0.0, b_max=1.0, clip=clip),
    ]
    if with_label:
        t.append(MapLabelsd(keys=["label"], mapping=cfg.data.value_to_index()))
    t.append(EnsureTyped(keys=keys, dtype=[torch.float32] + ([torch.uint8] if with_label else [])))
    return t


def inference_transforms(cfg: Config, clip: bool = True) -> Compose:
    return Compose(base_transforms(cfg, with_label=False, clip=clip))


def eval_transforms(cfg: Config) -> Compose:
    return Compose(base_transforms(cfg, with_label=True))


def train_transforms(cfg: Config) -> Compose:
    tr = cfg.train
    keys = ["image", "label"]
    return Compose(
        base_transforms(cfg, with_label=True)
        + [
            SpatialPadd(keys=keys, spatial_size=tr.roi_size),
            RandCropByLabelClassesd(
                keys=keys,
                label_key="label",
                spatial_size=tr.roi_size,
                ratios=tr.crop_class_ratios,
                num_classes=cfg.data.n_classes + 1,
                num_samples=tr.num_samples_per_volume,
                image_key="image",
                image_threshold=0.0,
                warn=False,  # volumes sem alguma classe são normais (ex.: só infarto agudo)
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
