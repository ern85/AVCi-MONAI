"""Volumetria intervalar: o volume do infarto como intervalo [mínimo, máximo], não como um número só.

Ideia (nível 1 da linha de pesquisa em Aritmética Intervalar):

1. A MESMA rede é aplicada ao exame sob um conjunto finito de perturbações plausíveis da aquisição:
   espelhamento esquerda-direita e deslocamento de ±δ HU (variação de calibração entre tomógrafos).
2. Cada perturbação passa pela MESMA regra de decisão do app (limiar + classe + região mínima),
   gerando um mapa de rótulos.
3. Por classe, o voxel é "certamente da classe" se todas as perturbações concordam e "possivelmente
   da classe" se pelo menos uma o marca. Isso dá o intervalo de contagem [n_min, n_max].
4. O volume de um voxel também é um intervalo (tolerância relativa no espaçamento do cabeçalho);
   a aritmética intervalar propaga as duas fontes: V = [n_min, n_max] × [v_voxel_min, v_voxel_max].

O que o intervalo GARANTE: que qualquer perturbação do conjunto, julgada pela regra do app, dá um
volume dentro dele. O que ele NÃO garante: que o volume verdadeiro esteja dentro. Isso é uma
hipótese empírica, medida pela cobertura em `avci evaluate-intervals`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import Invertd

from avci.inference import Predictor
from avci.postprocess import clean_label_map
from avci.transforms import inference_transforms


@dataclass(frozen=True)
class Interval:
    """Intervalo fechado [lo, hi] com as operações da aritmética intervalar usadas aqui."""

    lo: float
    hi: float

    def __post_init__(self):
        if not (np.isfinite(self.lo) and np.isfinite(self.hi)):
            raise ValueError("Intervalo com limite não finito")
        if self.lo > self.hi:
            raise ValueError(f"Intervalo inválido: [{self.lo}, {self.hi}]")

    @classmethod
    def point(cls, x: float) -> Interval:
        return cls(float(x), float(x))

    @classmethod
    def around(cls, x: float, rel_tol: float) -> Interval:
        if rel_tol < 0:
            raise ValueError("Tolerância relativa não pode ser negativa")
        a, b = x * (1 - rel_tol), x * (1 + rel_tol)
        return cls(min(a, b), max(a, b))

    def __add__(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __mul__(self, other: Interval | float) -> Interval:
        if not isinstance(other, Interval):
            other = Interval.point(other)
        p = (self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi)
        return Interval(min(p), max(p))

    __rmul__ = __mul__

    @property
    def width(self) -> float:
        return self.hi - self.lo

    @property
    def mid(self) -> float:
        return (self.lo + self.hi) / 2

    def contains(self, x: float, tol: float = 1e-9) -> bool:
        return self.lo - tol <= x <= self.hi + tol

    def rounded(self, nd: int = 3) -> list[float]:
        return [round(self.lo, nd), round(self.hi, nd)]


def voxel_volume_interval(spacing_mm: tuple[float, ...], rel_tol: float = 0.0) -> Interval:
    """Volume de um voxel em mL, com cada lado do voxel incerto em ±rel_tol (aritmética intervalar)."""
    v = Interval.point(1.0)
    for s in spacing_mm[:3]:
        v = v * Interval.around(float(s), rel_tol)
    return v * (1.0 / 1000.0)


@dataclass(frozen=True)
class Perturbation:
    name: str
    flip: bool = False
    hu_shift: float = 0.0


def default_perturbations(hu_delta: float = 5.0, flip: bool = True) -> list[Perturbation]:
    """Identidade, espelhamento e deslocamentos de ±hu_delta HU (combinados com o espelhamento)."""
    if hu_delta < 0:
        raise ValueError("hu_delta não pode ser negativo")
    flips = [False, True] if flip else [False]
    shifts = [0.0] if hu_delta == 0 else [0.0, -hu_delta, hu_delta]
    out = []
    for f in flips:
        for d in shifts:
            name = ("espelhada" if f else "original") + (f" {d:+g} HU" if d else "")
            out.append(Perturbation(name=name, flip=f, hu_shift=d))
    return out


def decision_hull(label_maps: list[np.ndarray], n_classes: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Por classe: (certa = todas as perturbações marcam a classe, possível = alguma marca)."""
    if not label_maps:
        raise ValueError("É preciso pelo menos um mapa de rótulos")
    stack = np.stack(label_maps)
    return {c: ((stack == c).all(axis=0), (stack == c).any(axis=0)) for c in range(1, n_classes + 1)}


@dataclass
class ClassInterval:
    name: str
    volume_ml: float               # estimativa pontual (mesma regra e mesma TTA do app)
    interval_ml: Interval          # [mínimo, máximo] sobre as perturbações e a tolerância do voxel
    certain_voxels: int
    possible_voxels: int
    volumes_por_perturbacao_ml: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "volume_pontual_ml": round(self.volume_ml, 3),
            "intervalo_ml": self.interval_ml.rounded(),
            "largura_ml": round(self.interval_ml.width, 3),
            "voxels_certos": self.certain_voxels,
            "voxels_possiveis": self.possible_voxels,
            "volumes_por_perturbacao_ml": {k: round(v, 3) for k, v in self.volumes_por_perturbacao_ml.items()},
        }


@dataclass
class IntervalPrediction:
    classes: list[ClassInterval]
    perturbations: list[Perturbation]
    spacing_mm: tuple[float, float, float]
    spacing_rel_tol: float
    runtime_s: float
    point_labels: np.ndarray = field(repr=False)
    certain: dict[int, np.ndarray] = field(repr=False)
    possible: dict[int, np.ndarray] = field(repr=False)

    def by_name(self, name: str) -> ClassInterval:
        return next(c for c in self.classes if c.name == name)

    def to_dict(self) -> dict:
        return {
            "metodo": "envelope de decisões sob perturbações + aritmética intervalar no volume do voxel",
            "perturbacoes": [p.__dict__ for p in self.perturbations],
            "espacamento_mm": [round(s, 4) for s in self.spacing_mm],
            "tolerancia_relativa_espacamento": self.spacing_rel_tol,
            "tempo_s": round(self.runtime_s, 2),
            "classes": {c.name: c.to_dict() for c in self.classes},
            "garantia": "Todo volume obtido por uma perturbação do conjunto, com a regra de decisão do app, "
            "está dentro do intervalo. Não é garantia de conter o volume verdadeiro (ver cobertura).",
        }


class IntervalPredictor:
    """Aplica o Predictor do app sob perturbações e devolve volumes intervalares."""

    def __init__(self, predictor: Predictor, perturbations: list[Perturbation] | None = None,
                 spacing_rel_tol: float = 0.0):
        if spacing_rel_tol < 0:
            raise ValueError("spacing_rel_tol não pode ser negativo")
        self.p = predictor
        self.cfg = predictor.cfg
        self.perturbations = perturbations or default_perturbations()
        self.spacing_rel_tol = float(spacing_rel_tol)
        # Mesmo pré-processamento do app, mas sem recortar a janela: o recorte é feito depois do
        # deslocamento de HU, para que deslocar o HU seja exatamente deslocar a imagem original.
        self.preprocess = inference_transforms(self.cfg, clip=False)
        self.invert = Invertd(keys="pred", transform=self.preprocess, orig_keys="image",
                              nearest_interp=False, to_tensor=True)
        pp = self.cfg.preprocessing
        self._hu_scale = 1.0 / float(pp.hu_max - pp.hu_min)

    def _probs(self, unclipped: torch.Tensor, pert: Perturbation) -> torch.Tensor:
        x = torch.clamp(unclipped + pert.hu_shift * self._hu_scale, 0.0, 1.0)
        if pert.flip:
            return torch.flip(self.p._forward(torch.flip(x, dims=[2])), dims=[2])
        return self.p._forward(x)

    def _to_original(self, data: dict, prob: torch.Tensor) -> np.ndarray:
        d = dict(data)
        d["pred"] = prob[0].cpu()
        return self.invert(d)["pred"].numpy().astype(np.float32)

    def _decide(self, probs: np.ndarray, voxel_ml: float) -> np.ndarray:
        ic, k = self.cfg.inference, len(self.cfg.data.class_names)
        lesion = 1.0 - probs[0]
        cls = np.argmax(probs[1:], axis=0).astype(np.uint8) + 1
        raw = np.where(lesion >= ic.probability_threshold, cls, 0).astype(np.uint8)
        return clean_label_map(raw, k, voxel_ml, ic.min_component_ml)

    @torch.inference_mode()
    def predict(self, nifti_path: str | Path) -> IntervalPrediction:
        t0 = time.perf_counter()
        names = self.cfg.data.class_names
        ref = nib.load(str(nifti_path))
        spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])
        voxel_ml = float(np.prod(spacing)) / 1000.0

        data = self.preprocess({"image": str(nifti_path)})
        image = data["image"].unsqueeze(0).to(self.p.device)
        data["image"] = data["image"].cpu()

        maps: dict[str, np.ndarray] = {}
        point_probs = []
        for pert in self.perturbations:
            prob = self._probs(image, pert)
            if pert.hu_shift == 0 and (not pert.flip or self.cfg.inference.flip_tta):
                point_probs.append(prob)  # a estimativa pontual repete exatamente o app
            probs = self._to_original(data, prob)
            if probs.shape[1:] != ref.shape[:3]:
                raise RuntimeError(f"Inconsistência geométrica: {probs.shape[1:]} vs {ref.shape[:3]}")
            maps[pert.name] = self._decide(probs, voxel_ml)
        if not point_probs:  # conjunto sem a identidade: calcula a pontual à parte
            point_probs.append(self._probs(image, Perturbation("original")))
        point = self._decide(self._to_original(data, sum(point_probs) / len(point_probs)), voxel_ml)

        all_maps = [*maps.values(), point]  # a pontual também está dentro do envelope, por construção
        hull = decision_hull(all_maps, len(names))
        vox = voxel_volume_interval(spacing, self.spacing_rel_tol)
        classes = []
        for i, name in enumerate(names, start=1):
            certain, possible = hull[i]
            n = Interval(float(certain.sum()), float(possible.sum()))
            classes.append(ClassInterval(
                name=name,
                volume_ml=float((point == i).sum()) * voxel_ml,
                interval_ml=n * vox,
                certain_voxels=int(certain.sum()),
                possible_voxels=int(possible.sum()),
                volumes_por_perturbacao_ml={k: float((m == i).sum()) * voxel_ml for k, m in maps.items()},
            ))
        return IntervalPrediction(
            classes=classes, perturbations=list(self.perturbations), spacing_mm=spacing,
            spacing_rel_tol=self.spacing_rel_tol, runtime_s=time.perf_counter() - t0,
            point_labels=point, certain={i: hull[i][0] for i in hull}, possible={i: hull[i][1] for i in hull},
        )
