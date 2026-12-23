"""Conversor do AISD com dados sintéticos no mesmo formato (DICOM + PNGs por corte)."""

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

from avci.aisd import PNG_WINDOW_HU, convert_aisd
from avci.cli import main
from tests.conftest import make_head_array, write_dicom_series


def _png_window(hu: np.ndarray) -> np.ndarray:
    lo, hi = PNG_WINDOW_HU
    return np.rint((np.clip(hu, lo, hi) - lo) * 2.55).astype(np.uint8)


def _make_case(root, cid, reverse_png=False, drop_mask=False, mask_value_shift=0):
    arr, lab = make_head_array(seed=hash(cid) % 100)
    aisd_lab = np.where(lab == 1, 2, np.where(lab == 2, 1, 0)).astype(np.uint8)  # 2 = agudo nítido, 1 = remoto
    aisd_lab[aisd_lab > 0] += mask_value_shift
    write_dicom_series(arr, root / "dicom" / cid / "CT", series_uid=f"1.2.3.{abs(hash(cid)) % 10**8}")
    # PNGs seguem a ordem anatômica do leitor de série (a mesma de GetArrayFromImage)
    hu = sitk.GetArrayFromImage(sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        str(root / "dicom" / cid / "CT")))).astype(np.float32)
    (root / "image" / cid).mkdir(parents=True)
    (root / "mask" / cid).mkdir(parents=True)
    order = list(range(len(hu)))[::-1] if reverse_png else list(range(len(hu)))
    for k, src in enumerate(order):
        Image.fromarray(_png_window(hu[src])).save(root / "image" / cid / f"{k:03d}.png")
    n_masks = len(hu) - 1 if drop_mask else len(hu)
    for k in range(n_masks):
        Image.fromarray(aisd_lab[k]).save(root / "mask" / cid / f"{k:03d}.png")
    return arr, aisd_lab


def test_converts_and_preserves_hu_geometry_and_labels(tmp_path):
    root = tmp_path / "aisd"
    arr, lab = _make_case(root, "0000001")
    reports = convert_aisd(root, tmp_path / "out")
    assert [r.status for r in reports] == ["ok"]
    assert reports[0].correlacao_minima > 0.99
    ct = sitk.ReadImage(str(tmp_path / "out" / "images" / "0000001" / "ct.nii.gz"))
    mk = sitk.ReadImage(str(tmp_path / "out" / "masks" / "0000001" / "mask.nii.gz"))
    np.testing.assert_allclose(sitk.GetArrayFromImage(ct), np.rint(arr), atol=1)   # HU preservado
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mk), lab)                 # rótulos AISD preservados
    assert ct.GetSpacing() == pytest.approx(mk.GetSpacing())
    a, b = nib.load(str(tmp_path / "out" / "images" / "0000001" / "ct.nii.gz")), \
        nib.load(str(tmp_path / "out" / "masks" / "0000001" / "mask.nii.gz"))
    np.testing.assert_allclose(a.affine, b.affine, atol=1e-4)
    assert reports[0].voxels_por_valor.keys() == {1, 2}
    keys = sitk.ReadImage(str(tmp_path / "out" / "images" / "0000001" / "ct.nii.gz")).GetMetaDataKeys()
    assert not [k for k in keys if "|" in k]  # nenhuma tag DICOM (formato "gggg|eeee") no NIfTI


def test_rejects_reversed_png_order(tmp_path):
    root = tmp_path / "aisd"
    _make_case(root, "0000002", reverse_png=True)
    r = convert_aisd(root, tmp_path / "out")[0]
    assert r.status == "recusado" and "ordem inversa" in r.motivo
    assert not (tmp_path / "out" / "images" / "0000002").exists()


def test_rejects_slice_count_mismatch(tmp_path):
    root = tmp_path / "aisd"
    _make_case(root, "0000003", drop_mask=True)
    r = convert_aisd(root, tmp_path / "out")[0]
    assert r.status == "recusado" and "número de máscaras" in r.motivo


def test_rejects_unknown_mask_values(tmp_path):
    root = tmp_path / "aisd"
    _make_case(root, "0000004", mask_value_shift=10)
    r = convert_aisd(root, tmp_path / "out")[0]
    assert r.status == "recusado" and "valores inesperados" in r.motivo


def test_reports_missing_dicom(tmp_path):
    root = tmp_path / "aisd"
    (root / "mask" / "0000005").mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(root / "mask" / "0000005" / "000.png")
    r = convert_aisd(root, tmp_path / "out")[0]
    assert r.status == "recusado" and "sem DICOM" in r.motivo


def test_cli_then_prepare(tmp_path, capsys):
    root = tmp_path / "aisd"
    for cid in ("0000010", "0000011", "0000012"):
        _make_case(root, cid)
    out = tmp_path / "convertido"
    assert main(["convert-aisd", "--aisd-root", str(root), "--output", str(out)]) == 0
    assert "Convertidos: 3 de 3" in capsys.readouterr().out
    assert (out / "relatorio_conversao.csv").exists()
    assert main(["prepare", "--images-dir", str(out / "images"), "--labels-dir", str(out / "masks"),
                 "--dataset-name", "AISD", "--val", "0.34", "--test", "0.0",
                 "--out", str(tmp_path / "dl.json")]) == 0
