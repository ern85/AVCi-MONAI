import json

import pytest

from avci.ingest import InputError
from avci.model import build_network, save_checkpoint
from avci.service import AnalysisService


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AVCI_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("AVCI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("AVCI_MODEL_PATH", str(tmp_path / "nao_existe.pt"))
    monkeypatch.delenv("AVCI_MODEL_REPO", raising=False)
    return tmp_path


def test_viewer_only_mode(env, ct_nifti):
    svc = AnalysisService()
    assert not svc.model_info().available
    res = svc.analyze(ct_nifti)
    assert res.prediction is None
    assert res.display.mask is None


def test_analysis_with_model_and_audit(env, ct_nifti, tiny_cfg):
    ck = env / "m.pt"
    save_checkpoint(ck, build_network(tiny_cfg), tiny_cfg)
    svc = AnalysisService(checkpoint=ck, device="cpu")
    info = svc.model_info()
    assert info.available and len(info.sha256) == 64
    res = svc.analyze(ct_nifti)
    assert res.prediction is not None
    assert res.display.mask.shape == res.display.image.shape
    rec = json.loads((env / "logs" / "auditoria.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == "ok" and rec["model_sha256"] == info.sha256
    assert set(rec["volumes_ml"]) == {"agudo", "antigo"} and rec["input_sha256"] == res.ct.input_sha256


def test_tampered_model_is_refused(env, tiny_cfg, monkeypatch):
    ck = env / "m.pt"
    save_checkpoint(ck, build_network(tiny_cfg), tiny_cfg)
    monkeypatch.setenv("AVCI_MODEL_SHA256", "f" * 64)
    svc = AnalysisService(checkpoint=ck)
    info = svc.model_info()
    assert not info.available and "SHA-256" in info.message


def test_rejected_input_is_audited(env, tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("oi", encoding="utf-8")
    svc = AnalysisService()
    with pytest.raises(InputError):
        svc.analyze(bad)
    rec = json.loads((env / "logs" / "auditoria.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == "recusado"
