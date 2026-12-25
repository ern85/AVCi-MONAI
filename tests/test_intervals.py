import json

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from avci.inference import Predictor
from avci.intervals import (
    Interval,
    IntervalPredictor,
    Perturbation,
    decision_hull,
    default_perturbations,
    voxel_volume_interval,
)
from avci.model import build_network, save_checkpoint
from tests.conftest import array_to_image, make_head_array

# ---------- aritmética intervalar ----------

def test_interval_operations():
    a, b = Interval(1, 2), Interval(-3, 4)
    assert a + b == Interval(-2, 6)
    assert a * b == Interval(-6, 8)
    assert 2 * a == Interval(2, 4)
    assert (a * -1) == Interval(-2, -1)
    assert a.width == 1 and a.mid == 1.5
    assert a.contains(1.5) and not a.contains(2.1)


def test_interval_rejects_invalid():
    with pytest.raises(ValueError):
        Interval(2, 1)
    with pytest.raises(ValueError):
        Interval(0, float("inf"))
    with pytest.raises(ValueError):
        Interval.around(1.0, -0.1)


def test_interval_product_encloses_every_sample():
    """Propriedade fundamental: o produto intervalar contém todo produto de pontos dos intervalos."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        lo1, lo2 = rng.uniform(-5, 5, 2)
        a, b = Interval(lo1, lo1 + rng.uniform(0, 3)), Interval(lo2, lo2 + rng.uniform(0, 3))
        ab = a * b
        x, y = rng.uniform(a.lo, a.hi, 50), rng.uniform(b.lo, b.hi, 50)
        assert np.all((x * y >= ab.lo - 1e-12) & (x * y <= ab.hi + 1e-12))


def test_voxel_volume_interval():
    exact = voxel_volume_interval((0.5, 0.5, 5.0))
    assert exact.lo == exact.hi == pytest.approx(0.00125)
    tol = voxel_volume_interval((0.5, 0.5, 5.0), rel_tol=0.02)
    assert tol.lo == pytest.approx(0.00125 * 0.98 ** 3)
    assert tol.hi == pytest.approx(0.00125 * 1.02 ** 3)


# ---------- envelope de decisões ----------

def test_default_perturbations():
    names = [p.name for p in default_perturbations(5)]
    assert len(names) == 6 and len(set(names)) == 6
    assert len(default_perturbations(0)) == 2
    assert len(default_perturbations(5, flip=False)) == 3
    with pytest.raises(ValueError):
        default_perturbations(-1)


def test_decision_hull_bounds_every_map():
    rng = np.random.default_rng(1)
    maps = [rng.integers(0, 3, size=(6, 6, 6)).astype(np.uint8) for _ in range(5)]
    hull = decision_hull(maps, 2)
    for c, (certain, possible) in hull.items():
        assert (certain <= possible).all()
        for m in maps:
            n = (m == c).sum()
            assert certain.sum() <= n <= possible.sum()


# ---------- ponta a ponta (dados sintéticos, pesos aleatórios) ----------

@pytest.fixture
def predictor(tmp_path, tiny_cfg):
    path = tmp_path / "model.pt"
    save_checkpoint(path, build_network(tiny_cfg), tiny_cfg, train_info={"note": "pesos aleatórios - só teste"})
    return Predictor.from_checkpoint(path, device="cpu")


def test_identity_reproduces_app_prediction(tmp_path, predictor, ct_nifti):
    """Sem perturbações, o intervalo degenera no volume que o app mostra."""
    app = predictor.predict(ct_nifti, tmp_path / "app")
    res = IntervalPredictor(predictor, [Perturbation("original")]).predict(ct_nifti)
    labels = np.asarray(nib.load(str(app.mask_path)).dataobj)
    np.testing.assert_array_equal(res.point_labels, labels)
    for c_app, c_int in zip(app.classes, res.classes, strict=True):
        assert c_int.volume_ml == pytest.approx(c_app.volume_ml, abs=1e-3)
        assert c_int.interval_ml.width == pytest.approx(0.0, abs=1e-9)


def test_interval_contains_point_and_every_perturbation(predictor, ct_nifti):
    res = IntervalPredictor(predictor, default_perturbations(10), spacing_rel_tol=0.01).predict(ct_nifti)
    assert len(res.classes) == 2
    for c in res.classes:
        assert c.interval_ml.contains(c.volume_ml)
        assert len(c.volumes_por_perturbacao_ml) == 6
        for v in c.volumes_por_perturbacao_ml.values():
            assert c.interval_ml.contains(v)
    json.dumps(res.to_dict())  # relatório serializável


def test_evaluate_intervals_end_to_end(tmp_path, tiny_cfg):
    from avci.evaluate import evaluate_intervals

    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, build_network(tiny_cfg), tiny_cfg, train_info={"note": "pesos aleatórios"})
    cases = []
    for i, thick in enumerate((4.0, 8.0)):
        arr, lab = make_head_array(seed=i)
        im, lb = tmp_path / f"ct{i}.nii.gz", tmp_path / f"lb{i}.nii.gz"
        sitk.WriteImage(array_to_image(arr, spacing=(0.8, 0.8, thick)), str(im))
        sitk.WriteImage(array_to_image(lab, spacing=(0.8, 0.8, thick)), str(lb))
        cases.append({"id": f"c{i}", "image": str(im), "label": str(lb)})
    dl = tmp_path / "datalist.json"
    dl.write_text(json.dumps({"training": [], "validation": cases, "test": []}), encoding="utf-8")

    summary = evaluate_intervals(ckpt, dl, tmp_path / "out", split="validation", hu_delta=5, device="cpu")
    assert summary["n_casos"] == 2
    for name in ("agudo", "antigo"):
        s = summary["classes"][name]
        assert 0.0 <= s["todos_os_casos"]["cobertura"] <= 1.0
        assert s["por_espessura_de_corte"]["ate_5mm"]["n"] == 1
        assert s["por_espessura_de_corte"]["acima_5mm"]["n"] == 1
    assert (tmp_path / "out" / "intervalos_validation.csv").exists()
    assert (tmp_path / "out" / "resumo_intervalos_validation.json").exists()
