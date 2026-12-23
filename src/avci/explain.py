"""Transparência e explicabilidade (XAI) do processamento.

Duas camadas:
  1. Transparência: `ProcessingTrace` registra cada etapa, com parâmetros e tempo.
  2. Explicação do resultado:
     * incerteza por concordância entre a predição normal e a espelhada (TTA);
     * comparação de densidade (HU) entre a região segmentada e a região espelhada
       no hemisfério oposto — o mesmo raciocínio visual do radiologista.

Tudo aqui é descritivo. Nenhuma saída deste módulo é um laudo ou uma interpretação clínica.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Faixas gerais de densidade em TC sem contraste (valores aproximados de referência didática).
HU_REFERENCES = {
    "substância cinzenta": "≈ 35–45 HU",
    "substância branca": "≈ 20–30 HU",
    "líquor": "≈ 0–15 HU",
}
# Faixa de HU considerada na comparação: exclui ar, gordura, osso e calcificações.
HU_COMPARE_RANGE = (-20.0, 100.0)
UNCERTAINTY_HIGH = 0.2


@dataclass
class Step:
    etapa: str
    descricao: str
    parametros: dict[str, Any] = field(default_factory=dict)
    duracao_s: float = 0.0


class ProcessingTrace:
    """Registro ordenado das etapas do processamento, com tempo de cada uma."""

    def __init__(self) -> None:
        self.steps: list[Step] = []

    @contextmanager
    def step(self, etapa: str, descricao: str, **parametros: Any):
        s = Step(etapa=etapa, descricao=descricao, parametros=dict(parametros))
        t0 = time.perf_counter()
        try:
            yield s
        finally:
            s.duracao_s = round(time.perf_counter() - t0, 3)
            self.steps.append(s)

    def extend(self, other: ProcessingTrace) -> None:
        self.steps.extend(other.steps)

    def to_list(self) -> list[dict[str, Any]]:
        return [
            {"etapa": s.etapa, "descricao": s.descricao, "parametros": s.parametros, "duracao_s": s.duracao_s}
            for s in self.steps
        ]

    @property
    def total_s(self) -> float:
        return round(sum(s.duracao_s for s in self.steps), 3)


# --------------------------------------------------------------------------- incerteza


def flip_disagreement(probs: np.ndarray, probs_flipped_back: np.ndarray) -> np.ndarray:
    """Distância de variação total entre duas distribuições por voxel: 0 = idênticas, 1 = opostas.

    `probs` e `probs_flipped_back` têm forma (C, X, Y, Z) e somam 1 no eixo C.
    """
    return 0.5 * np.abs(probs - probs_flipped_back).sum(axis=0)


def uncertainty_summary(uncertainty: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict:
    out: dict[str, Any] = {"limiar_alta_incerteza": UNCERTAINTY_HIGH, "classes": {}}
    lesion = labels > 0
    out["media_na_lesao"] = round(float(uncertainty[lesion].mean()), 4) if lesion.any() else None
    out["media_no_volume"] = round(float(uncertainty.mean()), 4)
    for i, name in enumerate(class_names, start=1):
        sel = labels == i
        if not sel.any():
            out["classes"][name] = None
            continue
        u = uncertainty[sel]
        out["classes"][name] = {
            "media": round(float(u.mean()), 4),
            "percentual_voxels_alta_incerteza": round(100.0 * float((u > UNCERTAINTY_HIGH).mean()), 1),
        }
    return out


# --------------------------------------------------------------------------- comparação hemisférica


def estimate_midline_x(image_hu: np.ndarray) -> float:
    """Linha média aproximada (eixo x em RAS) pelo centroide da cabeça (voxels acima de -300 HU)."""
    head = image_hu > -300
    if not head.any():
        return (image_hu.shape[0] - 1) / 2.0
    xs = np.nonzero(head)[0]
    return float(xs.mean())


def mirror_comparison(image_hu: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict:
    """Compara a densidade de cada região segmentada com a região espelhada no hemisfério oposto.

    `image_hu` e `labels` devem estar em orientação RAS canônica (eixo 0 = esquerda→direita).
    Limitação: a linha média é estimada pelo centroide da cabeça; rotação da cabeça no exame
    desloca o espelhamento.
    """
    lo, hi = HU_COMPARE_RANGE
    xm = estimate_midline_x(image_hu)
    nx = image_hu.shape[0]
    result: dict[str, Any] = {
        "linha_media_x_voxel": round(xm, 1),
        "faixa_hu_considerada": [lo, hi],
        "referencias_gerais_hu": HU_REFERENCES,
        "classes": {},
    }
    lesion_any = labels > 0
    for i, name in enumerate(class_names, start=1):
        xs, ys, zs = np.nonzero(labels == i)
        if xs.size == 0:
            result["classes"][name] = None
            continue
        xmir = np.rint(2.0 * xm - xs).astype(np.int64)
        ok = (xmir >= 0) & (xmir < nx)
        xs, ys, zs, xmir = xs[ok], ys[ok], zs[ok], xmir[ok]
        # descarta pares cujo lado espelhado também é lesão (comparação seria contaminada)
        ok = ~lesion_any[xmir, ys, zs]
        xs, ys, zs, xmir = xs[ok], ys[ok], zs[ok], xmir[ok]
        hu_les = image_hu[xs, ys, zs].astype(np.float32)
        hu_mir = image_hu[xmir, ys, zs].astype(np.float32)
        ok = (hu_les >= lo) & (hu_les <= hi) & (hu_mir >= lo) & (hu_mir <= hi)
        n_total = int((labels == i).sum())
        if ok.sum() < 10:
            result["classes"][name] = {
                "comparavel": False,
                "motivo": "poucos voxels comparáveis (região na linha média, fora da faixa de HU ou espelho também lesionado)",
            }
            continue
        a, b = hu_les[ok], hu_mir[ok]
        delta = float(a.mean() - b.mean())
        result["classes"][name] = {
            "comparavel": True,
            "hu_media_regiao": round(float(a.mean()), 1),
            "hu_dp_regiao": round(float(a.std()), 1),
            "hu_media_espelho": round(float(b.mean()), 1),
            "hu_dp_espelho": round(float(b.std()), 1),
            "diferenca_hu": round(delta, 1),
            "percentual_regiao_comparada": round(100.0 * ok.sum() / n_total, 1),
            "descricao": (
                f"A região classificada como '{name}' tem densidade média de {a.mean():.1f} HU, "
                f"{abs(delta):.1f} HU {'abaixo' if delta < 0 else 'acima'} da região espelhada no hemisfério "
                f"oposto ({b.mean():.1f} HU)."
            ),
        }
    return result


def count_parameters(network) -> int:
    return int(sum(p.numel() for p in network.parameters()))
