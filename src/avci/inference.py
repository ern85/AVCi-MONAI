"""Inferência ponta a ponta: NIfTI canônico -> máscara de lesão no espaço ORIGINAL do exame.

Este é o único caminho de inferência do projeto. O app, a CLI `avci predict` e a
avaliação `avci evaluate` chamam `Predictor.predict`, então o que é avaliado é
exatamente o que o usuário vê.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import SlidingWindowInferer
from monai.transforms import Invertd

from avci.model import LoadedModel, load_checkpoint
from avci.postprocess import class_stats, clean_label_map
from avci.transforms import inference_transforms


@dataclass
class ClassResult:
    name: str
    volume_ml: float
    n_components: int
    largest_component_ml: float
    max_probability: float
    probability_path: Path


@dataclass
class Prediction:
    mask_path: Path             # mapa de rótulos uint8 (0 = fundo, 1..K = classes) na geometria do exame
    classes: list[ClassResult]  # uma entrada por classe, na ordem da configuração
    runtime_s: float
    device: str
    warnings: list[str] = field(default_factory=list)

    @property
    def total_volume_ml(self) -> float:
        return round(sum(c.volume_ml for c in self.classes), 3)

    def by_name(self, name: str) -> ClassResult:
        return next(c for c in self.classes if c.name == name)


def select_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Predictor:
    def __init__(self, model: LoadedModel, device: str | torch.device | None = None):
        self.model = model
        self.cfg = model.cfg
        self.device = select_device(str(device) if device else None)
        self.network = model.network.to(self.device).eval()
        self.preprocess = inference_transforms(self.cfg)
        ic = self.cfg.inference
        self.inferer = SlidingWindowInferer(
            roi_size=ic.roi_size,
            sw_batch_size=ic.sw_batch_size,
            overlap=ic.overlap,
            mode="gaussian",
            padding_mode="constant",
            cval=0.0,
        )
        self.invert = Invertd(
            keys="pred",
            transform=self.preprocess,
            orig_keys="image",
            nearest_interp=False,  # interpola a probabilidade; o limiar é aplicado depois
            to_tensor=True,
        )

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | None = None, expected_sha256: str | None = None):
        return cls(load_checkpoint(path, map_location="cpu", expected_sha256=expected_sha256), device)

    @torch.inference_mode()
    def predict(self, nifti_path: str | Path, out_dir: str | Path) -> Prediction:
        t0 = time.perf_counter()
        nifti_path = Path(nifti_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ic = self.cfg.inference

        data = self.preprocess({"image": str(nifti_path)})
        image = data["image"].unsqueeze(0).to(self.device)

        use_amp = bool(ic.amp and self.device.type == "cuda")
        with torch.autocast(device_type=self.device.type, enabled=use_amp):
            logits = self.inferer(image, self.network)
        prob = torch.softmax(logits.float(), dim=1)  # (1, 1+K, ...)

        # Volta para a geometria original (desfaz reamostragem e reorientação).
        data["pred"] = prob[0].cpu()
        data["image"] = data["image"].cpu()
        inverted = self.invert(data)
        probs = inverted["pred"].numpy().astype(np.float32)  # (1+K, X, Y, Z)

        ref = nib.load(str(nifti_path))
        if probs.shape[1:] != ref.shape[:3]:
            raise RuntimeError(
                f"Inconsistência geométrica: predição {probs.shape[1:]} vs exame {ref.shape[:3]}"
            )
        spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])
        voxel_ml = float(np.prod(spacing)) / 1000.0

        # Decisão em dois passos:
        #  1) é lesão?   P(lesão) = 1 - P(fundo) >= limiar
        #  2) qual classe? a de maior probabilidade entre as classes de lesão
        names = self.cfg.data.class_names
        lesion_prob = 1.0 - probs[0]
        cls = np.argmax(probs[1:], axis=0).astype(np.uint8) + 1
        labels = np.where(lesion_prob >= ic.probability_threshold, cls, 0).astype(np.uint8)
        labels = clean_label_map(labels, len(names), voxel_ml, ic.min_component_ml)
        stats = class_stats(labels, names, voxel_ml)

        mask_path = out_dir / "mascara_classes.nii.gz"
        _save_like(ref, labels, mask_path)
        results = []
        for i, name in enumerate(names, start=1):
            prob_path = out_dir / f"probabilidade_{name}.nii.gz"
            _save_like(ref, probs[i], prob_path)
            st = stats[name]
            results.append(ClassResult(name=name, volume_ml=st["volume_ml"], n_components=st["n_components"],
                                       largest_component_ml=st["largest_component_ml"],
                                       max_probability=float(probs[i].max()), probability_path=prob_path))

        warnings: list[str] = []
        if not labels.any():
            warnings.append("Nenhuma região acima do limiar foi detectada.")
        return Prediction(mask_path=mask_path, classes=results, runtime_s=time.perf_counter() - t0,
                          device=str(self.device), warnings=warnings)


def _save_like(ref: nib.Nifti1Image, array: np.ndarray, path: Path) -> None:
    img = nib.Nifti1Image(array, ref.affine)
    img.header.set_qform(ref.affine, code=1)
    img.header.set_sform(ref.affine, code=1)
    img.header.set_data_dtype(array.dtype)
    nib.save(img, str(path))
