import zipfile

import numpy as np
import pytest
import SimpleITK as sitk

from avci.config import InputLimitsConfig
from avci.ingest import InputError, find_identifiers, load_ct
from tests.conftest import array_to_image, make_head_array, write_dicom_series, zip_dir

LIMITS = InputLimitsConfig(min_slices=8)


def test_nifti_roundtrip_preserves_geometry(ct_nifti, tmp_path):
    vol = load_ct(ct_nifti, tmp_path / "job", LIMITS)
    assert vol.source_type == "nifti"
    assert vol.shape_xyz == (64, 64, 16)
    assert vol.spacing_xyz == pytest.approx((0.8, 0.8, 4.0))
    assert vol.warnings == []
    out = sitk.ReadImage(str(vol.nifti_path))
    assert out.GetSize() == (64, 64, 16)
    assert len(vol.input_sha256) == 64


def test_dicom_zip_is_read_in_hounsfield(tmp_path):
    arr, _ = make_head_array()
    series = write_dicom_series(arr, tmp_path / "estudo" / "serie1")
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    vol = load_ct(z, tmp_path / "job", LIMITS)
    assert vol.source_type == "dicom"
    assert vol.shape_xyz == (64, 64, 16)
    img = sitk.GetArrayFromImage(sitk.ReadImage(str(vol.nifti_path)))
    assert img.min() < -900 and img.max() > 600
    # DICOM extraído não deve permanecer em disco
    assert not (tmp_path / "job" / "dicom").exists()
    assert series.exists()


def test_multiple_series_warns_and_uses_largest(tmp_path):
    arr, _ = make_head_array()
    write_dicom_series(arr, tmp_path / "estudo" / "a", series_uid="1.2.3.4.100")
    small, _ = make_head_array(shape_zyx=(10, 64, 64))
    write_dicom_series(small, tmp_path / "estudo" / "b", series_uid="1.2.3.4.200")
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    vol = load_ct(z, tmp_path / "job", LIMITS)
    assert vol.shape_xyz[2] == 16
    assert any("séries DICOM" in w for w in vol.warnings)


def test_rejects_non_ct_modality(tmp_path):
    arr, _ = make_head_array()
    write_dicom_series(arr, tmp_path / "estudo" / "s", modality="MR")
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    with pytest.raises(InputError, match="apenas TC"):
        load_ct(z, tmp_path / "job", LIMITS)


def test_rejects_identifiable_dicom(tmp_path):
    arr, _ = make_head_array()
    write_dicom_series(arr, tmp_path / "estudo" / "s", extra_tags={"0010|0010": "SILVA^JOAO", "0010|0030": "19600101"})
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    with pytest.raises(InputError, match="anonimizados"):
        load_ct(z, tmp_path / "job", LIMITS)


@pytest.mark.parametrize(
    "tags,expected",
    [
        ({"0010|0010": "0091465"}, []),
        ({"0010|0010": "ANONYMOUS"}, []),
        ({"0010|0010": "Doe^John"}, ["PatientName"]),
        ({"0010|0030": "19700101"}, ["PatientBirthDate"]),
        ({"0008|0080": "Hospital X"}, ["InstitutionName"]),
    ],
)
def test_find_identifiers(tags, expected):
    assert find_identifiers(tags) == expected


def test_zip_slip_is_blocked(tmp_path):
    z = tmp_path / "mal.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../fora.txt", "x")
    with pytest.raises(InputError, match="inseguro"):
        load_ct(z, tmp_path / "job", LIMITS)
    assert not (tmp_path / "fora.txt").exists()


def test_zip_bomb_ratio_is_blocked(tmp_path):
    z = tmp_path / "bomba.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.bin", b"\0" * (20 * 1024 * 1024))
    with pytest.raises(InputError, match="zip-bomb"):
        load_ct(z, tmp_path / "job", LIMITS)


def test_rejects_unsupported_extension(tmp_path):
    p = tmp_path / "foto.png"
    p.write_bytes(b"\x89PNG")
    with pytest.raises(InputError, match="Formato"):
        load_ct(p, tmp_path / "job", LIMITS)


def test_rejects_too_few_slices(tmp_path):
    arr, _ = make_head_array(shape_zyx=(4, 64, 64))
    p = tmp_path / "fino.nii.gz"
    sitk.WriteImage(array_to_image(arr), str(p))
    with pytest.raises(InputError, match="cortes"):
        load_ct(p, tmp_path / "job", LIMITS)


def test_warns_when_not_hounsfield(tmp_path):
    arr, _ = make_head_array()
    norm = (arr - arr.min()) / (arr.max() - arr.min())
    p = tmp_path / "norm.nii.gz"
    sitk.WriteImage(array_to_image(norm.astype(np.float32)), str(p))
    vol = load_ct(p, tmp_path / "job", LIMITS)
    assert any("Hounsfield" in w for w in vol.warnings)


def test_institution_name_only_warns_by_default(tmp_path):
    arr, _ = make_head_array()
    write_dicom_series(arr, tmp_path / "estudo" / "s", extra_tags={"0008|0080": "Hospital Publico X"})
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    vol = load_ct(z, tmp_path / "job", LIMITS)
    assert any("InstitutionName" in w for w in vol.warnings)
    # nenhum metadado DICOM sobrevive no NIfTI gerado
    img = sitk.ReadImage(str(vol.nifti_path))
    assert "0008|0080" not in img.GetMetaDataKeys()


def test_institution_name_rejected_when_configured(tmp_path):
    arr, _ = make_head_array()
    write_dicom_series(arr, tmp_path / "estudo" / "s", extra_tags={"0008|0080": "Hospital Publico X"})
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    strict = InputLimitsConfig(min_slices=8, reject_institution_name=True)
    with pytest.raises(InputError, match="InstitutionName"):
        load_ct(z, tmp_path / "job", strict)


def test_patient_identifiers_still_rejected_with_institution(tmp_path):
    arr, _ = make_head_array()
    write_dicom_series(arr, tmp_path / "estudo" / "s",
                       extra_tags={"0008|0080": "Hospital Publico X", "0010|0030": "19600101"})
    z = zip_dir(tmp_path / "estudo", tmp_path / "exame.zip")
    with pytest.raises(InputError, match="PatientBirthDate"):
        load_ct(z, tmp_path / "job", LIMITS)
