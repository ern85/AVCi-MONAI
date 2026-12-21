"""Camada de serviço do app: independente de interface, testável e com trilha de auditoria.

Variáveis de ambiente:
  AVCI_MODEL_PATH    caminho do checkpoint (padrão: models/model.pt)
  AVCI_MODEL_REPO    repositório no Hugging Face Hub para baixar o checkpoint, se não houver arquivo local
  AVCI_MODEL_FILE    nome do arquivo no repositório (padrão: model.pt)
  AVCI_MODEL_SHA256  SHA-256 esperado do checkpoint (recomendado)
  AVCI_CONFIG        configuração usada quando NÃO há modelo (padrão: configs/baseline.yaml)
  AVCI_DEVICE        força dispositivo (cpu / cuda)
  AVCI_WORK_DIR      pasta de trabalho temporária (padrão: diretório temporário do sistema)
  AVCI_LOG_DIR       pasta da trilha de auditoria JSONL (padrão: logs)
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from avci.config import Config
from avci.inference import Prediction, Predictor
from avci.ingest import CTVolume, InputError, load_ct
from avci.model import CheckpointError
from avci.viz import DisplayVolume, load_display_volume

log = logging.getLogger(__name__)
JOB_MAX_AGE_S = 3600


@dataclass
class ModelInfo:
    available: bool
    message: str
    sha256: str = ""
    created_utc: str = ""
    train_info: dict = field(default_factory=dict)
    environment: dict = field(default_factory=dict)
    device: str = ""
    config: dict = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    job_id: str
    ct: CTVolume
    display: DisplayVolume
    prediction: Prediction | None
    warnings: list[str]


def _resolve_checkpoint() -> Path | None:
    local = Path(os.environ.get("AVCI_MODEL_PATH", "models/model.pt"))
    if local.is_file():
        return local
    repo = os.environ.get("AVCI_MODEL_REPO")
    if repo:
        from huggingface_hub import hf_hub_download

        fname = os.environ.get("AVCI_MODEL_FILE", "model.pt")
        log.info("Baixando checkpoint %s de %s", fname, repo)
        return Path(hf_hub_download(repo_id=repo, filename=fname))
    return None


class AnalysisService:
    def __init__(self, checkpoint: str | Path | None = None, device: str | None = None):
        self.work_root = Path(os.environ.get("AVCI_WORK_DIR", tempfile.gettempdir())) / "avci_jobs"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(os.environ.get("AVCI_LOG_DIR", "logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # uma inferência por vez por processo (GPU única)
        self.predictor: Predictor | None = None
        device = device or os.environ.get("AVCI_DEVICE") or None

        try:
            ckpt = Path(checkpoint) if checkpoint else _resolve_checkpoint()
        except Exception as exc:  # noqa: BLE001 - falha de download não pode derrubar o app
            log.exception("Falha ao obter checkpoint")
            ckpt, self._load_error = None, f"Falha ao obter o modelo: {exc}"
        else:
            self._load_error = ""

        if ckpt is not None:
            try:
                self.predictor = Predictor.from_checkpoint(
                    ckpt, device=device, expected_sha256=os.environ.get("AVCI_MODEL_SHA256") or None
                )
            except CheckpointError as exc:
                log.error("Checkpoint recusado: %s", exc)
                self._load_error = str(exc)

        if self.predictor:
            self.cfg = self.predictor.cfg
        else:
            cfg_path = Path(os.environ.get("AVCI_CONFIG", "configs/baseline.yaml"))
            self.cfg = Config.load(cfg_path) if cfg_path.is_file() else Config()

    # ------------------------------------------------------------------ info
    def model_info(self) -> ModelInfo:
        if not self.predictor:
            msg = self._load_error or (
                "Nenhum modelo configurado. O app funciona só como visualizador até que um checkpoint "
                "treinado seja informado (AVCI_MODEL_PATH ou AVCI_MODEL_REPO)."
            )
            return ModelInfo(available=False, message=msg)
        m = self.predictor.model
        return ModelInfo(
            available=True,
            message="Modelo carregado.",
            sha256=m.sha256,
            created_utc=m.created_utc,
            train_info=m.train_info,
            environment=m.environment,
            device=str(self.predictor.device),
            config=m.cfg.to_dict(),
            class_names=m.cfg.data.class_names,
        )

    # ------------------------------------------------------------------ análise
    def analyze(self, upload_path: str | Path, run_model: bool = True) -> AnalysisResult:
        self._purge_old_jobs()
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_root / job_id
        job_dir.mkdir(mode=0o700)
        t0 = time.perf_counter()
        record: dict = {"job_id": job_id, "status": "erro"}
        try:
            ct = load_ct(upload_path, job_dir, self.cfg.input_limits)
            record.update(input_sha256=ct.input_sha256, source=ct.source_type, shape=ct.shape_xyz,
                          spacing=[round(s, 4) for s in ct.spacing_xyz])
            warnings = list(ct.warnings)
            prediction = None
            if run_model and self.predictor:
                with self._lock:
                    prediction = self._predict(ct.nifti_path, job_dir / "saida")
                warnings += prediction.warnings
                record.update(model_sha256=self.predictor.model.sha256, device=prediction.device,
                              volumes_ml={c.name: c.volume_ml for c in prediction.classes},
                              components={c.name: c.n_components for c in prediction.classes})
            display = load_display_volume(ct.nifti_path, prediction.mask_path if prediction else None)
            record.update(status="ok", warnings=warnings)
            return AnalysisResult(job_id, ct, display, prediction, warnings)
        except InputError as exc:
            record.update(status="recusado", error=str(exc))
            raise
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}")
            log.exception("Falha no job %s", job_id)
            raise
        finally:
            record["runtime_s"] = round(time.perf_counter() - t0, 2)
            self._audit(record)

    def _predict(self, nifti_path: Path, out_dir: Path) -> Prediction:
        # Ponto único de entrada na GPU; o app pode envolver este método (ex.: ZeroGPU).
        return self.predictor.predict(nifti_path, out_dir)

    # ------------------------------------------------------------------ utilidades
    def _audit(self, record: dict) -> None:
        record = {"utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), **record}
        try:
            with (self.log_dir / "auditoria.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            log.exception("Não foi possível gravar a auditoria")

    def _purge_old_jobs(self) -> None:
        now = time.time()
        for d in self.work_root.iterdir():
            try:
                if d.is_dir() and now - d.stat().st_mtime > JOB_MAX_AGE_S:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                continue
