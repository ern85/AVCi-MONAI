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
from avci.postprocess import lesion_stats, remove_small_components
from avci.transforms import inference_transforms


@dataclass
class Prediction:
    mask_path: Path             # máscara binária (uint8) com a mesma geometria do NIfTI de entrada
    probability_path: Path      # mapa de probabilidade (float32, 0..1) na mesma geometria
    volume_ml: float
    n_components: int
    largest_component_ml: float
    max_probability: float
    runtime_s: float
    device: str
    warnings: list[str] = field(default_factory=list)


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
        prob = torch.softmax(logits.float(), dim=1)[:, 1:2]  # canal da lesão

        # Volta para a geometria original (desfaz reamostragem e reorientação).
        data["pred"] = prob[0].cpu()
        data["image"] = data["image"].cpu()
        inverted = self.invert(data)
        prob_orig = inverted["pred"][0].numpy().astype(np.float32)

        ref = nib.load(str(nifti_path))
        if prob_orig.shape != ref.shape[:3]:
            raise RuntimeError(
                f"Inconsistência geométrica: predição {prob_orig.shape} vs exame {ref.shape[:3]}"
            )
        spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])
        voxel_ml = float(np.prod(spacing)) / 1000.0

        mask = prob_orig >= ic.probability_threshold
        mask = remove_small_components(mask, voxel_ml=voxel_ml, min_component_ml=ic.min_component_ml)
        stats = lesion_stats(mask, voxel_ml)

        mask_path = out_dir / "mascara_lesao.nii.gz"
        prob_path = out_dir / "probabilidade.nii.gz"
        _save_like(ref, mask.astype(np.uint8), mask_path)
        _save_like(ref, prob_orig, prob_path)

        warnings: list[str] = []
        if stats["volume_ml"] == 0.0:
            warnings.append("Nenhuma região acima do limiar foi detectada.")
        return Prediction(
            mask_path=mask_path,
            probability_path=prob_path,
            volume_ml=stats["volume_ml"],
            n_components=stats["n_components"],
            largest_component_ml=stats["largest_component_ml"],
            max_probability=float(prob_orig.max()),
            runtime_s=time.perf_counter() - t0,
            device=str(self.device),
            warnings=warnings,
        )


def _save_like(ref: nib.Nifti1Image, array: np.ndarray, path: Path) -> None:
    img = nib.Nifti1Image(array, ref.affine)
    img.header.set_qform(ref.affine, code=1)
    img.header.set_sform(ref.affine, code=1)
    img.header.set_data_dtype(array.dtype)
    nib.save(img, str(path))
