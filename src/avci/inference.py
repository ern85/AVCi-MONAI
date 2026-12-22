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

from avci.explain import ProcessingTrace, count_parameters, flip_disagreement, uncertainty_summary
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
    lesion_probability_path: Path            # P(infarto) = 1 - P(fundo), qualquer classe
    uncertainty_path: Path | None = None     # discordância normal x espelhada (só com flip_tta)
    uncertainty: dict | None = None          # resumo da incerteza por classe
    trace: ProcessingTrace = field(default_factory=ProcessingTrace)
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

    def describe(self) -> dict:
        """Descrição do modelo para o relatório de processamento."""
        m, cfg = self.model, self.cfg
        arch = cfg.model.name
        details = cfg.model.unet if arch == "unet" else cfg.model.segresnet
        return {
            "arquitetura": {"unet": "UNet 3D (MONAI)", "segresnet": "SegResNet 3D (MONAI)"}[arch],
            "hiperparametros_arquitetura": details,
            "canais_entrada": cfg.model.in_channels,
            "canais_saida": cfg.model.out_channels,
            "classes": ["fundo", *cfg.data.class_names],
            "valores_de_mascara_por_classe": {c["name"]: c["label_values"] for c in cfg.data.classes},
            "valores_de_mascara_ignorados_no_treino": cfg.data.ignore_label_values,
            "parametros_treinaveis": count_parameters(self.network),
            "checkpoint_sha256": m.sha256,
            "checkpoint_criado_utc": m.created_utc,
            "treino": m.train_info or "não registrado",
            "ambiente_do_treino": m.environment,
        }

    def _forward(self, image: torch.Tensor) -> torch.Tensor:
        use_amp = bool(self.cfg.inference.amp and self.device.type == "cuda")
        with torch.autocast(device_type=self.device.type, enabled=use_amp):
            logits = self.inferer(image, self.network)
        return torch.softmax(logits.float(), dim=1)

    def _n_windows(self, spatial: tuple[int, ...]) -> int:
        ic = self.cfg.inference
        n = 1
        for size, roi in zip(spatial, ic.roi_size, strict=True):
            step = max(1, int(roi * (1 - ic.overlap)))
            n *= 1 if size <= roi else int(np.ceil((size - roi) / step)) + 1
        return n

    @torch.inference_mode()
    def predict(self, nifti_path: str | Path, out_dir: str | Path) -> Prediction:
        t0 = time.perf_counter()
        nifti_path = Path(nifti_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ic, pp = self.cfg.inference, self.cfg.preprocessing
        names = self.cfg.data.class_names
        trace = ProcessingTrace()
        ref = nib.load(str(nifti_path))
        spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])

        with trace.step("Pré-processamento",
                        "Reorientação para RAS, reamostragem para o espaçamento do treino e normalização de "
                        "intensidade pela janela de HU (idêntico ao treino).") as st:
            data = self.preprocess({"image": str(nifti_path)})
            image = data["image"].unsqueeze(0).to(self.device)
            st.parametros.update(
                orientacao_original="".join(nib.aff2axcodes(ref.affine)),
                orientacao_modelo="RAS",
                espacamento_original_mm=[round(v, 3) for v in spacing],
                espacamento_modelo_mm=pp.target_spacing,
                forma_original=list(ref.shape[:3]),
                forma_modelo=list(image.shape[2:]),
                janela_hu=[pp.hu_min, pp.hu_max],
                normalizacao="HU recortado na janela e escalado para [0, 1]",
            )

        with trace.step("Inferência",
                        "Rede neural aplicada por janela deslizante; as saídas das janelas sobrepostas são "
                        "combinadas com peso gaussiano e convertidas em probabilidades (softmax).") as st:
            prob = self._forward(image)
            st.parametros.update(
                dispositivo=str(self.device), tamanho_janela=ic.roi_size, sobreposicao=ic.overlap,
                janelas_aprox=self._n_windows(tuple(image.shape[2:])), lote_janelas=ic.sw_batch_size,
                precisao_mista=bool(ic.amp and self.device.type == "cuda"),
            )

        unc = None
        if ic.flip_tta:
            with trace.step("Inferência espelhada (TTA)",
                            "Mesma inferência com a imagem espelhada esquerda-direita; o resultado é desespelhado. "
                            "A média das duas predições é o resultado final e a discordância entre elas forma o "
                            "mapa de incerteza.") as st:
                prob_f = torch.flip(self._forward(torch.flip(image, dims=[2])), dims=[2])
                p_np, pf_np = prob[0].cpu().numpy(), prob_f[0].cpu().numpy()
                unc = flip_disagreement(p_np, pf_np)
                prob = (prob + prob_f) / 2.0
                st.parametros.update(eixo="esquerda-direita",
                                     medida_incerteza="distância de variação total entre as duas predições (0 a 1)")

        with trace.step("Reversão geométrica",
                        "Probabilidades levadas de volta à grade original do exame (desfaz reamostragem e "
                        "reorientação), para que máscara e volume correspondam ao exame enviado.") as st:
            channels = prob[0].cpu()
            if unc is not None:
                channels = torch.cat([channels, torch.from_numpy(unc)[None]], dim=0)
            data["pred"] = channels
            data["image"] = data["image"].cpu()
            inverted = self.invert(data)["pred"].numpy().astype(np.float32)
            probs = inverted[: 1 + len(names)]
            unc_orig = np.clip(inverted[1 + len(names)], 0.0, 1.0) if unc is not None else None
            if probs.shape[1:] != ref.shape[:3]:
                raise RuntimeError(
                    f"Inconsistência geométrica: predição {probs.shape[1:]} vs exame {ref.shape[:3]}"
                )
            st.parametros.update(interpolacao="bilinear (antes do limiar)", forma_final=list(probs.shape[1:]))

        voxel_ml = float(np.prod(spacing)) / 1000.0
        with trace.step("Pós-processamento",
                        "Decisão em dois passos: (1) é infarto se P(infarto) = 1 − P(fundo) ≥ limiar; "
                        "(2) a classe é a de maior probabilidade entre agudo e antigo. Regiões menores que o "
                        "mínimo são descartadas.") as st:
            lesion_prob = 1.0 - probs[0]
            cls = np.argmax(probs[1:], axis=0).astype(np.uint8) + 1
            raw = np.where(lesion_prob >= ic.probability_threshold, cls, 0).astype(np.uint8)
            labels = clean_label_map(raw, len(names), voxel_ml, ic.min_component_ml)
            stats = class_stats(labels, names, voxel_ml)
            st.parametros.update(
                limiar_probabilidade=ic.probability_threshold, regiao_minima_ml=ic.min_component_ml,
                conectividade="26 vizinhos (3D)", volume_voxel_ml=round(voxel_ml, 6),
                voxels_removidos_por_tamanho=int((raw > 0).sum() - (labels > 0).sum()),
            )

        with trace.step("Gravação dos resultados", "Máscara e mapas gravados em NIfTI com a mesma geometria do exame."):
            mask_path = out_dir / "mascara_classes.nii.gz"
            _save_like(ref, labels, mask_path)
            lesion_path = out_dir / "probabilidade_infarto.nii.gz"
            _save_like(ref, lesion_prob.astype(np.float32), lesion_path)
            unc_path = None
            if unc_orig is not None:
                unc_path = out_dir / "incerteza.nii.gz"
                _save_like(ref, unc_orig.astype(np.float32), unc_path)
            results = []
            for i, name in enumerate(names, start=1):
                prob_path = out_dir / f"probabilidade_{name}.nii.gz"
                _save_like(ref, probs[i], prob_path)
                stc = stats[name]
                results.append(ClassResult(name=name, volume_ml=stc["volume_ml"], n_components=stc["n_components"],
                                           largest_component_ml=stc["largest_component_ml"],
                                           max_probability=float(probs[i].max()), probability_path=prob_path))

        warnings: list[str] = []
        if not labels.any():
            warnings.append("Nenhuma região acima do limiar foi detectada.")
        return Prediction(
            mask_path=mask_path, classes=results, runtime_s=time.perf_counter() - t0, device=str(self.device),
            lesion_probability_path=lesion_path, uncertainty_path=unc_path,
            uncertainty=uncertainty_summary(unc_orig, labels, names) if unc_orig is not None else None,
            trace=trace, warnings=warnings,
        )


def _save_like(ref: nib.Nifti1Image, array: np.ndarray, path: Path) -> None:
    img = nib.Nifti1Image(array, ref.affine)
    img.header.set_qform(ref.affine, code=1)
    img.header.set_sform(ref.affine, code=1)
    img.header.set_data_dtype(array.dtype)
    nib.save(img, str(path))
