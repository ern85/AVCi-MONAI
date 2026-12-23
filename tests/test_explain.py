import json

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from avci.explain import ProcessingTrace, flip_disagreement, mirror_comparison, uncertainty_summary
from avci.inference import Predictor
from avci.model import build_network, save_checkpoint
from avci.report_md import explanation_md, model_md, processing_md
from avci.service import AnalysisService
from avci.viz import OVERLAY_MODES, load_display_volume, render_axial
from tests.conftest import array_to_image, make_head_array


def test_trace_records_steps_in_order():
    tr = ProcessingTrace()
    with tr.step("A", "primeira", x=1) as st:
        st.parametros["y"] = 2
    with tr.step("B", "segunda"):
        pass
    out = tr.to_list()
    assert [s["etapa"] for s in out] == ["A", "B"]
    assert out[0]["parametros"] == {"x": 1, "y": 2}
    assert all(s["duracao_s"] >= 0 for s in out)


def test_trace_records_step_even_on_error():
    tr = ProcessingTrace()
    with pytest.raises(ValueError), tr.step("falha", "etapa que falha"):
        raise ValueError("x")
    assert tr.to_list()[0]["etapa"] == "falha"


def test_flip_disagreement_bounds():
    p = np.zeros((3, 2, 2, 2), np.float32)
    p[0] = 1.0
    q = np.zeros_like(p)
    q[2] = 1.0
    assert np.allclose(flip_disagreement(p, p), 0.0)
    assert np.allclose(flip_disagreement(p, q), 1.0)


def test_uncertainty_summary_per_class():
    unc = np.zeros((10, 10, 10), np.float32)
    lab = np.zeros((10, 10, 10), np.uint8)
    lab[:5] = 1
    unc[:5, :5] = 0.5  # metade da classe 1 com incerteza alta
    s = uncertainty_summary(unc, lab, ["agudo", "antigo"])
    assert s["classes"]["agudo"]["percentual_voxels_alta_incerteza"] == pytest.approx(50.0)
    assert s["classes"]["antigo"] is None


def test_mirror_comparison_detects_hypodensity():
    img = np.full((60, 40, 10), -1000, np.int16)
    img[5:55, 5:35, :] = 35          # cabeça simétrica centrada em x = 29.5
    lab = np.zeros(img.shape, np.uint8)
    lab[10:20, 15:25, 3:7] = 1
    img[lab == 1] = 25               # agudo: 10 HU abaixo do lado oposto
    lab[40:48, 10:18, 3:7] = 2
    img[lab == 2] = 8                # antigo: densidade de líquor
    r = mirror_comparison(img, lab, ["agudo", "antigo"])
    assert r["linha_media_x_voxel"] == pytest.approx(29.5, abs=0.5)
    assert r["classes"]["agudo"]["diferenca_hu"] == pytest.approx(-10.0, abs=0.5)
    assert r["classes"]["antigo"]["diferenca_hu"] == pytest.approx(-27.0, abs=0.5)
    assert r["classes"]["agudo"]["comparavel"]


def test_mirror_comparison_handles_absent_class():
    img = np.full((20, 20, 10), 35, np.int16)
    lab = np.zeros(img.shape, np.uint8)
    r = mirror_comparison(img, lab, ["agudo"])
    assert r["classes"]["agudo"] is None


def _ckpt(tmp_path, cfg, flip):
    cfg.inference.flip_tta = flip
    path = tmp_path / f"m_{flip}.pt"
    save_checkpoint(path, build_network(cfg), cfg, train_info={"best_val_dice": 0.5, "best_epoch": 1})
    return path


def test_flip_tta_produces_uncertainty_map(tmp_path, tiny_cfg, ct_nifti):
    pred = Predictor.from_checkpoint(_ckpt(tmp_path, tiny_cfg, True), device="cpu").predict(ct_nifti, tmp_path / "o")
    ref = nib.load(str(ct_nifti))
    u = nib.load(str(pred.uncertainty_path))
    assert u.shape == ref.shape and np.allclose(u.affine, ref.affine, atol=1e-4)
    arr = u.get_fdata()
    assert arr.min() >= 0.0 and arr.max() <= 1.0
    steps = [s.etapa for s in pred.trace.steps]
    assert "Inferência espelhada (TTA)" in steps
    assert pred.uncertainty is not None


def test_without_flip_no_uncertainty(tmp_path, tiny_cfg, ct_nifti):
    pred = Predictor.from_checkpoint(_ckpt(tmp_path, tiny_cfg, False), device="cpu").predict(ct_nifti, tmp_path / "o")
    assert pred.uncertainty_path is None and pred.uncertainty is None
    assert "Inferência espelhada (TTA)" not in [s.etapa for s in pred.trace.steps]


def test_full_report_from_service(tmp_path, tiny_cfg, ct_nifti, monkeypatch):
    monkeypatch.setenv("AVCI_WORK_DIR", str(tmp_path / "w"))
    monkeypatch.setenv("AVCI_LOG_DIR", str(tmp_path / "l"))
    svc = AnalysisService(checkpoint=_ckpt(tmp_path, tiny_cfg, True), device="cpu")
    res = svc.analyze(ct_nifti)
    rep = json.loads(res.report_path.read_text(encoding="utf-8"))
    assert rep == json.loads(json.dumps(res.report, default=str))
    etapas = [s["etapa"] for s in rep["etapas"]]
    assert etapas[0] == "Leitura e validação da entrada" and etapas[-1] == "Comparação hemisférica"
    assert rep["modelo"]["parametros_treinaveis"] > 0
    assert len(rep["modelo"]["checkpoint_sha256"]) == 64
    assert set(rep["resultado"]["classes"]) == {"agudo", "antigo"}
    assert "incerteza_tta" in rep["explicabilidade"] and "comparacao_hemisferica" in rep["explicabilidade"]
    assert rep["tempo_total_s"] > 0
    for md in (processing_md(rep), model_md(rep), explanation_md(rep)):
        assert isinstance(md, str) and len(md) > 50
    assert res.display.lesion_prob is not None and res.display.uncertainty is not None


def test_render_overlay_modes_differ(tmp_path):
    arr, lab = make_head_array()
    paths = {}
    for name, a in {"ct": arr, "mk": lab, "pr": (lab > 0).astype(np.float32) * 0.9,
                    "un": (lab > 0).astype(np.float32) * 0.4}.items():
        paths[name] = tmp_path / f"{name}.nii.gz"
        sitk.WriteImage(array_to_image(a), str(paths[name]))
    vol = load_display_volume(paths["ct"], paths["mk"], paths["pr"], paths["un"])
    k = vol.best_slice(1)
    imgs = [render_axial(vol, k, mode=m) for m in OVERLAY_MODES]
    assert all(i.shape == imgs[0].shape for i in imgs)
    assert (imgs[0] != imgs[1]).any() and (imgs[1] != imgs[2]).any()


def test_report_formats_ranges_and_dimensions():
    from avci.report_md import _fmt_value

    assert _fmt_value([0.0, 80.0]) == "0 a 80"
    assert _fmt_value([64, 64, 16]) == "64×64×16"
    assert _fmt_value(["a", "b"]) == "a, b"
