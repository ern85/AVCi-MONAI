"""Conversão do AISD (github.com/GriffinLiang/AISD) para NIfTI, com verificação de alinhamento.

Estrutura esperada (após descompactar image.zip, mask.zip e dicom-*.tar.gz):
    <raiz>/image/<id>/000.png ...   cortes em PNG 8 bits, janela de -10 a 90 HU (só para verificação)
    <raiz>/mask/<id>/000.png ...    máscaras por corte (valores 0-5, legenda abaixo)
    <raiz>/dicom/<id>/CT/*.dcm      TC original em HU (fonte das intensidades e da geometria)

Legenda oficial das máscaras: 1 = remoto (antigo), 2 = agudo nítido, 3 = agudo borrado,
4 = agudo invisível, 5 = infarto. A conversão preserva os valores; o agrupamento em classes é
feito por `data.classes` na configuração.

Por que usar o DICOM e não os PNGs de imagem: os PNGs não têm HU (são uma janela recortada em
8 bits) nem tamanho de voxel. Os PNGs de imagem servem para conferir, corte a corte, que cada
máscara cai no corte e na orientação corretos do DICOM.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from avci.config import InputLimitsConfig
from avci.ingest import InputError, read_dicom_series, validate_geometry

log = logging.getLogger(__name__)

PNG_WINDOW_HU = (-10.0, 90.0)   # janela medida nos PNGs do AISD (2,55 tons por HU)
MIN_SLICE_CORRELATION = 0.95    # abaixo disto o corte é considerado desalinhado
VALID_MASK_VALUES = {0, 1, 2, 3, 4, 5}


@dataclass
class CaseReport:
    id: str
    status: str                      # "ok" | "recusado"
    motivo: str = ""
    cortes: int = 0
    espacamento_mm: str = ""
    correlacao_minima: float = float("nan")
    valores_mascara: str = ""
    voxels_por_valor: dict[int, int] = field(default_factory=dict)
    avisos: str = ""


def _numeric_sorted_pngs(folder: Path) -> list[Path]:
    files = [p for p in folder.glob("*.png") if re.fullmatch(r"\d+", p.stem)]
    return sorted(files, key=lambda p: int(p.stem))


def _stack_pngs(files: list[Path]) -> np.ndarray:
    arrays = []
    for f in files:
        with Image.open(f) as im:
            if im.mode not in ("L", "P", "I", "I;16"):
                im = im.convert("L")
            arrays.append(np.asarray(im))
    return np.stack(arrays).astype(np.float32)


def _zscore(a: np.ndarray) -> np.ndarray:
    a = a - a.mean()
    return a / (a.std() + 1e-6)


def slice_correlations(hu: np.ndarray, png: np.ndarray) -> np.ndarray:
    """Correlação por corte entre a TC (janelada como os PNGs) e os PNGs. Formas (z, y, x)."""
    lo, hi = PNG_WINDOW_HU
    ref = np.clip(hu, lo, hi)
    out = np.empty(len(hu), dtype=np.float32)
    for k in range(len(hu)):
        if png[k].std() < 1e-3 or ref[k].std() < 1e-3:   # corte vazio (ex.: fora da cabeça)
            out[k] = 1.0 if abs(png[k].std() - ref[k].std()) < 1e-3 else 0.0
            continue
        out[k] = float(np.mean(_zscore(ref[k]) * _zscore(png[k])))
    return out


def convert_case(case_id: str, root: Path, out_images: Path, out_masks: Path,
                 limits: InputLimitsConfig) -> CaseReport:
    rep = CaseReport(id=case_id, status="recusado")
    img_dir, msk_dir = root / "image" / case_id, root / "mask" / case_id
    ct_dir = root / "dicom" / case_id / "CT"
    if not ct_dir.is_dir():
        ct_dir = root / "dicom" / case_id  # tolera DICOM direto na pasta do caso
    if not (root / "dicom" / case_id).is_dir():
        rep.motivo = "sem DICOM (baixe todos os dicom-*.tar.gz)"
        return rep
    if not msk_dir.is_dir():
        rep.motivo = "sem máscara"
        return rep
    try:
        image, warnings = read_dicom_series(ct_dir, limits)
        warnings += validate_geometry(image, limits)
    except InputError as exc:
        rep.motivo = f"DICOM: {exc}"
        return rep

    hu = sitk.GetArrayFromImage(image).astype(np.float32)  # (z, y, x), ordem anatômica
    mask_files = _numeric_sorted_pngs(msk_dir)
    rep.cortes = len(hu)
    rep.espacamento_mm = "×".join(f"{s:.3f}" for s in image.GetSpacing())
    if len(mask_files) != len(hu):
        rep.motivo = f"número de máscaras ({len(mask_files)}) difere do número de cortes DICOM ({len(hu)})"
        return rep
    mask = _stack_pngs(mask_files)
    if mask.shape != hu.shape:
        rep.motivo = f"dimensão das máscaras {mask.shape[1:]} difere do DICOM {hu.shape[1:]}"
        return rep

    # Verificação de alinhamento com os PNGs de imagem (mesma grade das máscaras).
    img_files = _numeric_sorted_pngs(img_dir) if img_dir.is_dir() else []
    if len(img_files) == len(hu):
        png = _stack_pngs(img_files)
        if png.shape != hu.shape:
            rep.motivo = "dimensão dos PNGs de imagem difere do DICOM"
            return rep
        corr = slice_correlations(hu, png)
        if corr.min() < MIN_SLICE_CORRELATION:
            corr_rev = slice_correlations(hu[::-1], png)
            if corr_rev.min() >= MIN_SLICE_CORRELATION:
                rep.motivo = "PNGs em ordem inversa à do DICOM (não corrigido automaticamente; revisar)"
            else:
                bad = int(np.argmin(corr))
                rep.motivo = f"desalinhamento PNG x DICOM (corte {bad}: correlação {corr[bad]:.3f})"
            rep.correlacao_minima = round(float(corr.min()), 4)
            return rep
        rep.correlacao_minima = round(float(corr.min()), 4)
    else:
        warnings.append("PNGs de imagem ausentes ou incompletos: alinhamento não verificado")

    values = np.rint(mask).astype(np.int64)
    present = set(np.unique(values).tolist())
    if not present <= VALID_MASK_VALUES:
        rep.motivo = f"valores inesperados na máscara: {sorted(present - VALID_MASK_VALUES)}"
        return rep

    case_img_dir, case_msk_dir = out_images / case_id, out_masks / case_id
    case_img_dir.mkdir(parents=True, exist_ok=True)
    case_msk_dir.mkdir(parents=True, exist_ok=True)
    for key in image.GetMetaDataKeys():
        image.EraseMetaData(key)
    ct_out = sitk.Cast(sitk.Clamp(image, lowerBound=-1024, upperBound=3071), sitk.sitkInt16)
    sitk.WriteImage(ct_out, str(case_img_dir / "ct.nii.gz"), useCompression=True)
    mask_img = sitk.GetImageFromArray(values.astype(np.uint8))
    mask_img.CopyInformation(image)
    sitk.WriteImage(mask_img, str(case_msk_dir / "mask.nii.gz"), useCompression=True)

    rep.status = "ok"
    rep.valores_mascara = ",".join(str(v) for v in sorted(present))
    rep.voxels_por_valor = {int(v): int((values == v).sum()) for v in sorted(present) if v != 0}
    rep.avisos = " | ".join(warnings)
    return rep


def convert_aisd(root: str | Path, output: str | Path, limits: InputLimitsConfig | None = None,
                 limit: int | None = None) -> list[CaseReport]:
    root, output = Path(root), Path(output)
    limits = limits or InputLimitsConfig()
    sitk.ProcessObject_SetGlobalWarningDisplay(False)  # avisos do ITK por caso poluem o log
    ids = sorted(p.name for p in (root / "mask").iterdir() if p.is_dir())
    if limit:
        ids = ids[:limit]
    out_images, out_masks = output / "images", output / "masks"
    reports = []
    for n, cid in enumerate(ids, 1):
        r = convert_case(cid, root, out_images, out_masks, limits)
        reports.append(r)
        log.info("[%d/%d] %s: %s%s", n, len(ids), cid, r.status, f" ({r.motivo})" if r.motivo else "")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "relatorio_conversao.csv").open("w", newline="", encoding="utf-8") as fh:
        rows = [asdict(r) for r in reports]
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    return reports
