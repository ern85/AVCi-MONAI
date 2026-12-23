"""Teste de fumaça do fluxo completo: prepare -> train -> evaluate -> predict (CPU, dados sintéticos)."""

import json

import numpy as np
import pytest
import SimpleITK as sitk

from avci.cli import main
from avci.data import DataError, read_datalist, split_cases
from tests.conftest import array_to_image, make_head_array


@pytest.fixture
def dataset(tmp_path):
    img_dir, lab_dir = tmp_path / "imagens", tmp_path / "mascaras"
    for i in range(6):
        arr, lab = make_head_array(seed=i, old_lesion=bool(i % 2))
        lab[lab == 2] = 5 if i % 3 == 0 else 2  # valor 5 = região a ignorar (como no AISD)
        (img_dir / f"caso{i:02d}").mkdir(parents=True)
        (lab_dir / f"caso{i:02d}").mkdir(parents=True)
        sitk.WriteImage(array_to_image(arr), str(img_dir / f"caso{i:02d}" / "CT.nii.gz"))
        sitk.WriteImage(array_to_image(lab), str(lab_dir / f"caso{i:02d}" / "mask.nii.gz"))
    return img_dir, lab_dir


def test_split_has_no_leakage():
    cases = [{"id": f"c{i}", "image": "x", "label": "y"} for i in range(20)]
    s = split_cases(cases, 0.2, 0.2, seed=1)
    ids = [c["id"] for k in s for c in s[k]]
    assert len(ids) == len(set(ids)) == 20
    assert split_cases(cases, 0.2, 0.2, seed=1) == s  # determinístico


def test_rejects_leaky_datalist(tmp_path):
    p = tmp_path / "dl.json"
    c = {"id": "a", "image": "i.nii.gz", "label": "l.nii.gz"}
    p.write_text(json.dumps({"training": [c], "validation": [c], "test": []}))
    with pytest.raises(DataError, match="Vazamento"):
        read_datalist(p)


def test_prepare_detects_geometry_mismatch(tmp_path, dataset):
    img_dir, lab_dir = dataset
    arr, lab = make_head_array(seed=0)
    sitk.WriteImage(array_to_image(lab, spacing=(1.0, 1.0, 4.0)), str(lab_dir / "caso00" / "mask.nii.gz"))
    rc = main(["prepare", "--images-dir", str(img_dir), "--labels-dir", str(lab_dir),
               "--out", str(tmp_path / "dl.json")])
    assert rc == 2


def test_full_pipeline(tmp_path, dataset, tiny_cfg):
    img_dir, lab_dir = dataset
    dl = tmp_path / "data" / "datalist.json"
    assert main(["prepare", "--images-dir", str(img_dir), "--labels-dir", str(lab_dir),
                 "--val", "0.34", "--test", "0.17", "--out", str(dl)]) == 0
    tiny_cfg.data.classes = [{"name": "agudo", "label_values": [1]}, {"name": "antigo", "label_values": [2]}]
    tiny_cfg.data.ignore_label_values = [5]
    tiny_cfg.validate()
    cfg_path = tmp_path / "cfg.yaml"
    tiny_cfg.save(cfg_path)

    run = tmp_path / "run"
    assert main(["train", "--config", str(cfg_path), "--datalist", str(dl), "--output", str(run),
                 "--device", "cpu"]) == 0
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    assert (run / "metricas.csv").read_text(encoding="utf-8").count("\n") >= 3

    # proteção: rodar de novo sem --resume na mesma pasta é recusado (não sobrescreve o treino)
    best_before = (run / "best.pt").read_bytes()
    assert main(["train", "--config", str(cfg_path), "--datalist", str(dl), "--output", str(run),
                 "--device", "cpu"]) == 1
    assert (run / "best.pt").read_bytes() == best_before

    # retomada: estende o treino em 1 época a partir de last.pt
    tiny_cfg.train.max_epochs = 3
    tiny_cfg.save(cfg_path)
    assert main(["train", "--config", str(cfg_path), "--datalist", str(dl), "--output", str(run),
                 "--resume", str(run / "last.pt"), "--device", "cpu"]) == 0
    epochs = [line.split(",")[0] for line in (run / "metricas.csv").read_text(encoding="utf-8").splitlines()[1:]]
    assert epochs == ["1", "2", "3"]

    ev = tmp_path / "eval"
    assert main(["evaluate", "--checkpoint", str(run / "best.pt"), "--datalist", str(dl), "--output", str(ev),
                 "--device", "cpu"]) == 0
    summary = json.loads((ev / "resumo_test.json").read_text(encoding="utf-8"))
    assert summary["n_casos"] >= 1
    assert set(summary["classes"]) == {"agudo", "antigo"}
    assert 0.0 <= summary["classes"]["agudo"]["dice_medio"] <= 1.0
    conf = np.array(summary["confusao_voxels"]["matriz"])
    assert conf.shape == (3, 3) and conf.sum() > 0
    assert summary["valores_ignorados"] == [5]
    per_case = (ev / "avaliacao_test.csv").read_text(encoding="utf-8")
    assert "voxels_ignorados" in per_case.splitlines()[0]
    header = (run / "metricas.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "dice_agudo" in header and "dice_antigo" in header
    assert "dice_agudo_presente" in header and "dice_antigo_presente" in header

    out = tmp_path / "pred"
    case = read_datalist(dl)["test"][0]["image"]
    assert main(["predict", "--checkpoint", str(run / "best.pt"), "--input", case, "--output", str(out),
                 "--device", "cpu"]) == 0
    assert (out / "mascara_classes.nii.gz").exists()
    m = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "mascara_classes.nii.gz")))
    assert set(np.unique(m)) <= {0, 1, 2}
