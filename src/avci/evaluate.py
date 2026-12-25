"""Avaliação no conjunto de teste usando EXATAMENTE o mesmo caminho de inferência do app.

Métricas por classe:
  * Dice nos casos em que a classe existe na referência (com IC95% por bootstrap);
  * volume previsto x referência (erro absoluto médio e correlação);
  * detecção por caso (a classe está presente?): sensibilidade e especificidade;
  * matriz de confusão entre classes, voxel a voxel (ex.: quanto do agudo real virou "antigo").
"""

from __future__ import annotations

import csv
import json
import logging
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from avci.config import IGNORE_INDEX
from avci.data import read_datalist
from avci.inference import Predictor
from avci.postprocess import dice

log = logging.getLogger(__name__)


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n, arr.size), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def map_reference(label: np.ndarray, value_to_index: dict[int, int]) -> np.ndarray:
    src = np.rint(label)
    out = np.zeros(src.shape, dtype=np.uint8)
    for v, i in value_to_index.items():
        out[src == v] = i
    return out


def _class_summary(rows: list[dict], name: str) -> dict:
    present = [r for r in rows if r[f"{name}_ref"]]
    dices = [r[f"{name}_dice"] for r in present]
    tp = sum(r[f"{name}_ref"] and r[f"{name}_pred"] for r in rows)
    fn = sum(r[f"{name}_ref"] and not r[f"{name}_pred"] for r in rows)
    tn = sum(not r[f"{name}_ref"] and not r[f"{name}_pred"] for r in rows)
    fp = sum(not r[f"{name}_ref"] and r[f"{name}_pred"] for r in rows)
    vr = np.array([r[f"{name}_vol_ref_ml"] for r in rows])
    vp = np.array([r[f"{name}_vol_pred_ml"] for r in rows])
    return {
        "casos_com_a_classe": len(present),
        "dice_medio": float(np.mean(dices)) if dices else None,
        "dice_ic95_bootstrap": bootstrap_ci(dices) if len(dices) > 1 else None,
        "dice_mediana": float(np.median(dices)) if dices else None,
        "erro_absoluto_volume_ml_medio": float(np.mean(np.abs(vp - vr))),
        "correlacao_volume_pearson": float(np.corrcoef(vr, vp)[0, 1])
        if len(rows) > 2 and vr.std() > 0 and vp.std() > 0 else None,
        "deteccao_por_caso": {
            "VP": tp, "FN": fn, "VN": tn, "FP": fp,
            "sensibilidade": tp / (tp + fn) if tp + fn else None,
            "especificidade": tn / (tn + fp) if tn + fp else None,
        },
    }


def evaluate(checkpoint: str | Path, datalist_path: str | Path, output_dir: str | Path, split: str = "test",
             device: str | None = None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = Predictor.from_checkpoint(checkpoint, device=device)
    names = predictor.cfg.data.class_names
    v2i = predictor.cfg.data.value_to_index()
    k = len(names)
    cases = read_datalist(datalist_path)[split]
    if not cases:
        raise ValueError(f"A divisão '{split}' está vazia.")

    rows = []
    confusion = np.zeros((k + 1, k + 1), dtype=np.int64)  # linhas = referência, colunas = predição
    for n, c in enumerate(cases, 1):
        with tempfile.TemporaryDirectory() as tmp:
            pred = predictor.predict(c["image"], tmp)
            pm = np.asarray(nib.load(str(pred.mask_path)).dataobj).astype(np.uint8)
        lab = nib.load(c["label"])
        gt = map_reference(np.asarray(lab.dataobj), v2i)
        if gt.shape != pm.shape:
            raise RuntimeError(f"{c['id']}: forma da máscara de referência difere da predição")
        valid = gt != IGNORE_INDEX  # regiões ignoradas (ex.: AISD 5) ficam fora das métricas
        confusion += np.bincount((gt[valid].astype(np.int64) * (k + 1) + pm[valid]),
                                 minlength=(k + 1) ** 2).reshape(k + 1, k + 1)
        voxel_ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000.0
        row: dict = {"id": c["id"], "voxels_ignorados": int((~valid).sum())}
        for i, name in enumerate(names, start=1):
            g, p = gt == i, (pm == i) & valid
            row.update({
                f"{name}_dice": round(dice(p, g), 4),
                f"{name}_vol_ref_ml": round(float(g.sum()) * voxel_ml, 3),
                f"{name}_vol_pred_ml": round(float(p.sum()) * voxel_ml, 3),
                f"{name}_ref": bool(g.any()),
                f"{name}_pred": bool(p.any()),
            })
        row["tempo_s"] = round(pred.runtime_s, 2)
        rows.append(row)
        log.info("[%d/%d] %s %s", n, len(cases), c["id"],
                 " ".join(f"{nm}: Dice={row[f'{nm}_dice']:.3f} vol={row[f'{nm}_vol_pred_ml']:.1f}/"
                          f"{row[f'{nm}_vol_ref_ml']:.1f} mL" for nm in names))

    with (output_dir / f"avaliacao_{split}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    labels = ["fundo", *names]
    summary = {
        "split": split,
        "n_casos": len(rows),
        "checkpoint_sha256": predictor.model.sha256,
        "classes": {name: _class_summary(rows, name) for name in names},
        "confusao_voxels": {
            "linhas_referencia_colunas_predicao": labels,
            "matriz": confusion.tolist(),
        },
        "valores_ignorados": predictor.cfg.data.ignore_label_values,
        "nota_regioes_ignoradas": "Voxels com valores ignorados foram excluídos de Dice, volumes de "
        "referência/predição usados nas métricas e matriz de confusão.",
        "aviso": "Métricas de pesquisa em dados públicos; não representam desempenho clínico.",
    }
    (output_dir / f"resumo_{split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    from scipy.stats import spearmanr

    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(spearmanr(x, y).statistic)


def _interval_summary(rows: list[dict], name: str) -> dict:
    """Cobertura e largura dos intervalos de volume de uma classe."""

    def block(sel: list[dict]) -> dict:
        if not sel:
            return {"n": 0}
        cov = [r[f"{name}_coberto"] for r in sel]
        w = [r[f"{name}_largura_ml"] for r in sel]
        err = [abs(r[f"{name}_vol_pontual_ml"] - r[f"{name}_vol_ref_ml"]) for r in sel]
        rel = [r[f"{name}_largura_ml"] / r[f"{name}_vol_ref_ml"] for r in sel if r[f"{name}_vol_ref_ml"] > 0]
        return {
            "n": len(sel),
            "cobertura": float(np.mean(cov)),
            "cobertura_ic95_bootstrap": bootstrap_ci([float(c) for c in cov]) if len(sel) > 1 else None,
            "largura_ml_media": float(np.mean(w)),
            "largura_ml_mediana": float(np.median(w)),
            "largura_relativa_mediana": float(np.median(rel)) if rel else None,
            "erro_pontual_ml_medio": float(np.mean(err)),
            "spearman_largura_x_erro": _spearman(w, err),
        }

    present = [r for r in rows if r[f"{name}_vol_ref_ml"] > 0]
    return {
        "todos_os_casos": block(rows),
        "casos_com_a_classe": block(present),
        "por_espessura_de_corte": {
            "ate_5mm": block([r for r in rows if r["espessura_mm"] <= 5.0 + 1e-6]),
            "acima_5mm": block([r for r in rows if r["espessura_mm"] > 5.0 + 1e-6]),
        },
    }


def evaluate_intervals(checkpoint: str | Path, datalist_path: str | Path, output_dir: str | Path,
                       split: str = "validation", hu_delta: float = 5.0, spacing_rel_tol: float = 0.0,
                       device: str | None = None) -> dict:
    """Mede se o volume de referência cai dentro do intervalo de volume previsto (cobertura)."""
    from avci.intervals import Interval, IntervalPredictor, default_perturbations, voxel_volume_interval

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = Predictor.from_checkpoint(checkpoint, device=device)
    ip = IntervalPredictor(predictor, default_perturbations(hu_delta), spacing_rel_tol)
    names = predictor.cfg.data.class_names
    v2i = predictor.cfg.data.value_to_index()
    cases = read_datalist(datalist_path)[split]
    if not cases:
        raise ValueError(f"A divisão '{split}' está vazia.")

    rows = []
    for n, c in enumerate(cases, 1):
        res = ip.predict(c["image"])
        lab = nib.load(c["label"])
        gt = map_reference(np.asarray(lab.dataobj), v2i)
        if gt.shape != res.point_labels.shape:
            raise RuntimeError(f"{c['id']}: forma da máscara de referência difere da predição")
        valid = gt != IGNORE_INDEX
        spacing = tuple(float(z) for z in lab.header.get_zooms()[:3])
        voxel_ml = float(np.prod(spacing)) / 1000.0
        vox = voxel_volume_interval(spacing, spacing_rel_tol)
        row: dict = {"id": c["id"], "espessura_mm": round(spacing[2], 3), "tempo_s": round(res.runtime_s, 2)}
        for i, name in enumerate(names, start=1):
            lo = float((res.certain[i] & valid).sum())
            hi = float((res.possible[i] & valid).sum())
            itv = Interval(lo, hi) * vox
            ref_ml = float((gt == i).sum()) * voxel_ml
            row.update({
                f"{name}_vol_ref_ml": round(ref_ml, 3),
                f"{name}_vol_pontual_ml": round(float(((res.point_labels == i) & valid).sum()) * voxel_ml, 3),
                f"{name}_int_min_ml": round(itv.lo, 3),
                f"{name}_int_max_ml": round(itv.hi, 3),
                f"{name}_largura_ml": round(itv.width, 3),
                f"{name}_coberto": bool(itv.contains(ref_ml, tol=1e-6)),
            })
        rows.append(row)
        log.info("[%d/%d] %s %s", n, len(cases), c["id"], " ".join(
            f"{nm}: ref={row[f'{nm}_vol_ref_ml']:.1f} [{row[f'{nm}_int_min_ml']:.1f}, "
            f"{row[f'{nm}_int_max_ml']:.1f}] mL {'✓' if row[f'{nm}_coberto'] else '✗'}" for nm in names))

    with (output_dir / f"intervalos_{split}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "split": split,
        "n_casos": len(rows),
        "checkpoint_sha256": predictor.model.sha256,
        "perturbacoes": [p.__dict__ for p in ip.perturbations],
        "hu_delta": hu_delta,
        "tolerancia_relativa_espacamento": spacing_rel_tol,
        "classes": {name: _interval_summary(rows, name) for name in names},
        "leitura": "cobertura = fração de casos em que o volume de referência cai dentro do intervalo; "
        "largura = máximo − mínimo. Bom resultado: cobertura alta com largura pequena, e largura que cresce "
        "com o erro (Spearman positivo).",
        "aviso": "Métricas de pesquisa em dados públicos; não representam desempenho clínico.",
    }
    (output_dir / f"resumo_intervalos_{split}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
