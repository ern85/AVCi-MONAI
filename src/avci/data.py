"""Preparação de dados: pareamento imagem/máscara, checagem de geometria e divisão por paciente.

Formato do datalist (JSON):
{
  "meta": {...},
  "training":   [{"id": "...", "image": "caminho.nii.gz", "label": "caminho.nii.gz"}, ...],
  "validation": [...],
  "test":       [...]
}
Os caminhos são relativos à pasta do próprio datalist, para o projeto poder ser movido.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

log = logging.getLogger(__name__)


class DataError(ValueError):
    pass


def case_id(path: Path, root: Path, mode: str, regex: str | None) -> str:
    rel = path.relative_to(root).as_posix()
    if regex:
        m = re.search(regex, rel)
        if not m:
            raise DataError(f"Regex de ID não casou com {rel!r}")
        return m.group(1) if m.groups() else m.group(0)
    if mode == "parent":
        return path.parent.name
    if mode == "stem":
        name = path.name
        for suf in (".nii.gz", ".nii"):
            if name.endswith(suf):
                return name[: -len(suf)]
        return path.stem
    raise DataError(f"Modo de ID desconhecido: {mode}")


def pair_cases(
    images_dir: Path,
    labels_dir: Path,
    image_pattern: str,
    label_pattern: str,
    id_mode: str = "parent",
    id_regex: str | None = None,
) -> tuple[list[dict], list[str]]:
    images = {case_id(p, images_dir, id_mode, id_regex): p for p in sorted(images_dir.glob(image_pattern))}
    labels = {case_id(p, labels_dir, id_mode, id_regex): p for p in sorted(labels_dir.glob(label_pattern))}
    if not images:
        raise DataError(f"Nenhuma imagem encontrada em {images_dir} com o padrão {image_pattern!r}")
    if not labels:
        raise DataError(f"Nenhuma máscara encontrada em {labels_dir} com o padrão {label_pattern!r}")
    problems = [f"sem máscara: {i}" for i in sorted(set(images) - set(labels))]
    problems += [f"sem imagem: {i}" for i in sorted(set(labels) - set(images))]
    cases = [{"id": i, "image": str(images[i]), "label": str(labels[i])} for i in sorted(set(images) & set(labels))]
    return cases, problems


def check_geometry(cases: list[dict], atol: float = 1e-3) -> list[str]:
    """Imagem e máscara precisam compartilhar grade e matriz afim — erro clássico e silencioso."""
    problems = []
    for c in cases:
        im, lb = nib.load(c["image"]), nib.load(c["label"])
        if im.shape[:3] != lb.shape[:3]:
            problems.append(f"{c['id']}: formas diferentes {im.shape[:3]} vs {lb.shape[:3]}")
        elif not np.allclose(im.affine, lb.affine, atol=atol):
            problems.append(f"{c['id']}: matrizes afins diferentes entre imagem e máscara")
    return problems


def split_cases(cases: list[dict], val_frac: float, test_frac: float, seed: int) -> dict[str, list[dict]]:
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise DataError("Frações de validação/teste inválidas")
    ids = sorted({c["id"] for c in cases})
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = round(n * test_frac)
    n_val = round(n * val_frac)
    test_ids, val_ids = set(ids[:n_test]), set(ids[n_test : n_test + n_val])
    out = {"training": [], "validation": [], "test": []}
    for c in sorted(cases, key=lambda c: c["id"]):
        key = "test" if c["id"] in test_ids else "validation" if c["id"] in val_ids else "training"
        out[key].append(c)
    return out


def split_hash(split: dict[str, list[dict]]) -> str:
    """Identificador curto da divisão, gravado no checkpoint para rastreabilidade."""
    canon = json.dumps({k: sorted(c["id"] for c in v) for k, v in split.items()}, sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def write_datalist(split: dict[str, list[dict]], out_path: Path, meta: dict) -> None:
    out_path = Path(out_path).resolve()
    base = out_path.parent

    def rel(p: str) -> str:
        pp = Path(p).resolve()
        try:
            return pp.relative_to(base).as_posix()
        except ValueError:
            return str(pp)

    payload = {"meta": {**meta, "split_hash": split_hash(split)}}
    for k, v in split.items():
        payload[k] = [{"id": c["id"], "image": rel(c["image"]), "label": rel(c["label"])} for c in v]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_datalist(path: str | Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise DataError(f"Datalist não encontrado: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    for key in ("training", "validation", "test"):
        items = raw.get(key, [])
        for c in items:
            for f in ("image", "label"):
                p = Path(c[f])
                c[f] = str(p if p.is_absolute() else (base / p).resolve())
        raw[key] = items
    ids = [c["id"] for k in ("training", "validation", "test") for c in raw[k]]
    dup = [i for i, n in Counter(ids).items() if n > 1]
    if dup:
        raise DataError(f"Vazamento de dados: IDs presentes em mais de uma divisão: {dup[:5]}")
    return raw


def inspect_labels(cases: list[dict], max_cases: int | None = None) -> dict:
    """Valores presentes nas máscaras e quantos casos contêm cada valor."""
    voxel_counts: Counter = Counter()
    case_counts: Counter = Counter()
    empty = 0
    for c in cases[:max_cases]:
        arr = np.rint(np.asarray(nib.load(c["label"]).dataobj)).astype(np.int64)
        vals, counts = np.unique(arr, return_counts=True)
        for v, n in zip(vals.tolist(), counts.tolist(), strict=True):
            voxel_counts[v] += n
            case_counts[v] += 1
        if set(vals.tolist()) <= {0}:
            empty += 1
    return {
        "cases_inspected": min(len(cases), max_cases or len(cases)),
        "cases_without_lesion": empty,
        "values": {int(v): {"voxels": int(voxel_counts[v]), "cases": int(case_counts[v])} for v in sorted(voxel_counts)},
    }
