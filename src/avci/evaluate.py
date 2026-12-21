"""Avaliação no conjunto de teste usando EXATAMENTE o mesmo caminho de inferência do app."""

from __future__ import annotations

import csv
import json
import logging
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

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


def evaluate(checkpoint: str | Path, datalist_path: str | Path, output_dir: str | Path, split: str = "test",
             device: str | None = None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = Predictor.from_checkpoint(checkpoint, device=device)
    fg = predictor.cfg.data.foreground_labels
    cases = read_datalist(datalist_path)[split]
    if not cases:
        raise ValueError(f"A divisão '{split}' está vazia.")

    rows = []
    for i, c in enumerate(cases, 1):
        with tempfile.TemporaryDirectory() as tmp:
            pred = predictor.predict(c["image"], tmp)
            pm = np.asarray(nib.load(str(pred.mask_path)).dataobj).astype(bool)
        lab = nib.load(c["label"])
        gt = np.isin(np.rint(np.asarray(lab.dataobj)), fg)
        if gt.shape != pm.shape:
            raise RuntimeError(f"{c['id']}: forma da máscara de referência difere da predição")
        voxel_ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000.0
        gt_ml = float(gt.sum()) * voxel_ml
        rows.append({
            "id": c["id"],
            "dice": round(dice(pm, gt), 4),
            "volume_ref_ml": round(gt_ml, 3),
            "volume_pred_ml": round(pred.volume_ml, 3),
            "erro_volume_ml": round(pred.volume_ml - gt_ml, 3),
            "lesao_ref": bool(gt.any()),
            "lesao_pred": bool(pm.any()),
            "tempo_s": round(pred.runtime_s, 2),
        })
        log.info("[%d/%d] %s Dice=%.3f vol_ref=%.1f vol_pred=%.1f", i, len(cases), c["id"], rows[-1]["dice"],
                 gt_ml, pred.volume_ml)

    with (output_dir / f"avaliacao_{split}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    dices = [r["dice"] for r in rows if r["lesao_ref"]]
    abs_err = [abs(r["erro_volume_ml"]) for r in rows]
    tp = sum(r["lesao_ref"] and r["lesao_pred"] for r in rows)
    fn = sum(r["lesao_ref"] and not r["lesao_pred"] for r in rows)
    tn = sum(not r["lesao_ref"] and not r["lesao_pred"] for r in rows)
    fp = sum(not r["lesao_ref"] and r["lesao_pred"] for r in rows)
    vr = np.array([r["volume_ref_ml"] for r in rows])
    vp = np.array([r["volume_pred_ml"] for r in rows])
    summary = {
        "split": split,
        "n_casos": len(rows),
        "checkpoint_sha256": predictor.model.sha256,
        "dice_medio_casos_com_lesao": float(np.mean(dices)) if dices else None,
        "dice_ic95_bootstrap": bootstrap_ci(dices) if dices else None,
        "dice_mediana": float(np.median(dices)) if dices else None,
        "erro_absoluto_volume_ml_medio": float(np.mean(abs_err)),
        "correlacao_volume_pearson": float(np.corrcoef(vr, vp)[0, 1]) if len(rows) > 2 and vr.std() > 0 and vp.std() > 0 else None,
        "deteccao_por_caso": {
            "VP": tp, "FN": fn, "VN": tn, "FP": fp,
            "sensibilidade": tp / (tp + fn) if tp + fn else None,
            "especificidade": tn / (tn + fp) if tn + fp else None,
        },
        "aviso": "Métricas de pesquisa em dados públicos; não representam desempenho clínico.",
    }
    (output_dir / f"resumo_{split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
