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
