import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from avci.inference import Predictor
from avci.model import CheckpointError, build_network, load_checkpoint, save_checkpoint
from avci.postprocess import dice, lesion_stats, remove_small_components
from avci.viz import load_display_volume, render_axial
from tests.conftest import array_to_image, make_head_array


def _ckpt(tmp_path, cfg):
    path = tmp_path / "model.pt"
    save_checkpoint(path, build_network(cfg), cfg, train_info={"note": "pesos aleatórios - só teste"})
    return path


def test_volume_of_known_cube():
    mask = np.zeros((20, 20, 20), bool)
    mask[5:15, 5:15, 5:15] = True  # 1000 voxels
    stats = lesion_stats(mask, voxel_ml=0.5 * 0.5 * 5.0 / 1000)  # 1.25 uL por voxel
    assert stats["volume_ml"] == pytest.approx(1.25)
    assert stats["n_components"] == 1


def test_remove_small_components():
    mask = np.zeros((20, 20, 20), bool)
    mask[0:10, 0:10, 0:10] = True  # 1000 voxels
    mask[15, 15, 15] = True        # 1 voxel isolado
    out = remove_small_components(mask, voxel_ml=0.001, min_component_ml=0.01)
    assert out.sum() == 1000


def test_dice_edge_cases():
    a = np.zeros((4, 4), bool)
    assert dice(a, a) == 1.0
    b = a.copy()
    b[0, 0] = True
    assert dice(a, b) == 0.0
    assert dice(b, b) == 1.0


def test_checkpoint_roundtrip_and_tamper_detection(tmp_path, tiny_cfg):
    path = _ckpt(tmp_path, tiny_cfg)
    m = load_checkpoint(path)
    assert m.cfg.to_dict() == tiny_cfg.to_dict()
    with pytest.raises(CheckpointError, match="SHA-256"):
        load_checkpoint(path, expected_sha256="0" * 64)


def test_rejects_foreign_pickle(tmp_path):
    p = tmp_path / "estranho.pt"
    torch.save({"state_dict": {}}, p)
    with pytest.raises(CheckpointError, match="format"):
        load_checkpoint(p)


def test_prediction_matches_input_geometry(tmp_path, tiny_cfg):
    """A máscara precisa sair na MESMA grade do exame, inclusive em orientação não-RAS."""
    arr, _ = make_head_array(shape_zyx=(14, 70, 58))
    img = array_to_image(arr, spacing=(0.7, 0.9, 4.5))
    img.SetDirection((-1, 0, 0, 0, 1, 0, 0, 0, -1))  # orientação incomum de propósito
    ct = tmp_path / "ct.nii.gz"
    sitk.WriteImage(img, str(ct))

    pred = Predictor.from_checkpoint(_ckpt(tmp_path, tiny_cfg), device="cpu").predict(ct, tmp_path / "out")

    ref, m = nib.load(str(ct)), nib.load(str(pred.mask_path))
    assert m.shape == ref.shape
    np.testing.assert_allclose(m.affine, ref.affine, atol=1e-4)
    labels = np.asarray(m.dataobj)
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert [c.name for c in pred.classes] == ["agudo", "antigo"]
    for i, c in enumerate(pred.classes, start=1):
        probs = nib.load(str(c.probability_path)).get_fdata()
        assert probs.shape == ref.shape
        assert probs.min() >= 0.0 and probs.max() <= 1.0
        expected_ml = float((labels == i).sum()) * 0.7 * 0.9 * 4.5 / 1000
        assert c.volume_ml == pytest.approx(expected_ml, abs=1e-3)
    assert pred.total_volume_ml == pytest.approx(sum(c.volume_ml for c in pred.classes), abs=1e-3)


def test_prediction_is_deterministic(tmp_path, tiny_cfg, ct_nifti):
    p = Predictor.from_checkpoint(_ckpt(tmp_path, tiny_cfg), device="cpu")
    a = p.predict(ct_nifti, tmp_path / "a")
    b = p.predict(ct_nifti, tmp_path / "b")
    for ca, cb in zip(a.classes, b.classes, strict=True):
        np.testing.assert_array_equal(
            nib.load(str(ca.probability_path)).get_fdata(), nib.load(str(cb.probability_path)).get_fdata()
        )


def test_render_overlay_per_class(tmp_path):
    arr, lab = make_head_array()
    ct, mk = tmp_path / "ct.nii.gz", tmp_path / "mk.nii.gz"
    sitk.WriteImage(array_to_image(arr), str(ct))
    sitk.WriteImage(array_to_image(lab), str(mk))
    vol = load_display_volume(ct, mk)
    k = vol.best_slice(1)
    assert k in vol.lesion_slices(1)
    both = render_axial(vol, k, show_overlay=True)
    none = render_axial(vol, k, show_overlay=False)
    only_old = render_axial(vol, k, show_overlay=True, visible_classes={2})
    assert both.dtype == np.uint8 and both.shape[2] == 3
    assert (both != none).any()
    # cor do agudo (vermelho forte) presente com as duas classes, ausente quando só o antigo é exibido
    red = lambda im: ((im[..., 0] > 200) & (im[..., 1] < 80) & (im[..., 2] < 80)).sum()  # noqa: E731
    assert red(both) > 0 and red(only_old) == 0
    assert np.mean(none[..., 0] == none[..., 1]) > 0.98


def test_clean_label_map_per_class():
    from avci.postprocess import class_stats, clean_label_map

    lab = np.zeros((20, 20, 20), np.uint8)
    lab[0:10, 0:10, 0:10] = 1
    lab[12:20, 12:20, 12:20] = 2
    lab[11, 0, 0] = 2  # ruído isolado da classe 2
    out = clean_label_map(lab, n_classes=2, voxel_ml=0.001, min_component_ml=0.01)
    st = class_stats(out, ["agudo", "antigo"], voxel_ml=0.001)
    assert st["agudo"]["volume_ml"] == pytest.approx(1.0)
    assert st["antigo"]["volume_ml"] == pytest.approx(0.512)
    assert st["antigo"]["n_components"] == 1
