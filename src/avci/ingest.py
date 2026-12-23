"""Entrada segura de exames de TC.

Aceita:
  * NIfTI (.nii / .nii.gz)
  * .zip contendo UMA série DICOM de TC (subpastas permitidas)

Garantias:
  * extração de zip protegida contra zip-slip, links simbólicos e zip-bomb;
  * validação de geometria (3D, nº de cortes, espaçamento, tamanho);
  * DICOM: confere Modality == CT e recusa arquivos com identificadores aparentes
    (política do piloto: somente dados anonimizados);
  * nenhum metadado DICOM é persistido: a saída é um NIfTI canônico só com pixels e geometria.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import stat
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
import SimpleITK as sitk

from avci.config import InputLimitsConfig

log = logging.getLogger(__name__)

NIFTI_SUFFIXES = (".nii", ".nii.gz")
MAX_COMPRESSION_RATIO = 200  # razão descompactado/compactado acima disto = suspeita de zip-bomb

# Tags DICOM que, se preenchidas, indicam dado possivelmente identificável.
# Identificadores de pessoas (paciente e médico) => recusa (input_limits.reject_identifiable_dicom).
# Nome da instituição => apenas aviso por padrão: não identifica o paciente (não está entre os
# identificadores da HIPAA Safe Harbor) e é comum em bases públicas; o app não armazena metadados DICOM.
# Para recusar também a instituição: input_limits.reject_institution_name = true.
_INSTITUTIONAL_TAGS = {"InstitutionName"}
_IDENTIFYING_TAGS = {
    "0010|0010": "PatientName",
    "0010|0030": "PatientBirthDate",
    "0010|1040": "PatientAddress",
    "0010|1001": "OtherPatientNames",
    "0010|2154": "PatientTelephoneNumbers",
    "0008|0090": "ReferringPhysicianName",
    "0008|0080": "InstitutionName",
}
_ANON_MARKERS = {"", "anonymous", "anonymized", "anon", "removed", "unknown", "none", "n/a", "na", "x"}


class InputError(ValueError):
    """Exame recusado. A mensagem é apresentada ao usuário (em português)."""


@dataclass
class CTVolume:
    """Volume de TC validado, gravado como NIfTI canônico em `nifti_path`."""

    nifti_path: Path
    source_type: str  # "nifti" | "dicom"
    shape_xyz: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    input_sha256: str
    warnings: list[str] = field(default_factory=list)

    @property
    def voxel_volume_ml(self) -> float:
        return float(np.prod(self.spacing_xyz)) / 1000.0


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _is_nifti(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(s) for s in NIFTI_SUFFIXES)


# --------------------------------------------------------------------------- zip seguro


def safe_extract_zip(zip_path: Path, dest: Path, limits: InputLimitsConfig) -> Path:
    """Extrai `zip_path` em `dest` com verificações de segurança. Retorna `dest`."""
    max_bytes = limits.max_upload_mb * 1024 * 1024 * 4  # limite do descompactado: 4x o upload
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise InputError("Arquivo .zip inválido ou corrompido.") from exc

    with zf:
        members = zf.infolist()
        if len(members) > limits.max_zip_members:
            raise InputError(
                f"O .zip tem {len(members)} arquivos; o limite é {limits.max_zip_members}."
            )
        total = sum(m.file_size for m in members)
        compressed = sum(m.compress_size for m in members) or 1
        if total > max_bytes:
            raise InputError("Conteúdo descompactado do .zip excede o limite permitido.")
        if total / compressed > MAX_COMPRESSION_RATIO:
            raise InputError("Taxa de compressão anômala no .zip (possível zip-bomb). Arquivo recusado.")

        dest_resolved = dest.resolve()
        for m in members:
            name = m.filename
            pure = PurePosixPath(name.replace("\\", "/"))
            if pure.is_absolute() or ".." in pure.parts or (len(name) > 1 and name[1] == ":"):
                raise InputError(f"Caminho inseguro dentro do .zip: {name!r}")
            mode = (m.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise InputError(f"Links simbólicos não são permitidos no .zip: {name!r}")
            target = (dest / pure).resolve()
            if not target.is_relative_to(dest_resolved):
                raise InputError(f"Caminho inseguro dentro do .zip: {name!r}")
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
    return dest


# --------------------------------------------------------------------------- DICOM


def _discover_series(root: Path) -> dict[str, list[str]]:
    """Mapeia SeriesInstanceUID -> lista ordenada de arquivos, varrendo subpastas."""
    series: dict[str, list[str]] = {}
    reader = sitk.ImageSeriesReader()
    dirs = {root} | {p for p in root.rglob("*") if p.is_dir()}
    for d in sorted(dirs):
        # ignora pastas ocultas e metadados do macOS
        if any(part.startswith((".", "__MACOSX")) for part in d.relative_to(root).parts):
            continue
        for uid in reader.GetGDCMSeriesIDs(str(d)) or ():
            files = reader.GetGDCMSeriesFileNames(str(d), uid)
            if files:
                series.setdefault(uid, []).extend(files)
    return series


def _read_tags(path: str) -> dict[str, str]:
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    r.LoadPrivateTagsOff()
    r.ReadImageInformation()
    return {k: r.GetMetaData(k).strip() for k in r.GetMetaDataKeys()}


def find_identifiers(tags: dict[str, str]) -> list[str]:
    """Retorna nomes de tags DICOM que parecem conter identificadores reais."""
    found = []
    for tag, name in _IDENTIFYING_TAGS.items():
        value = tags.get(tag, "").strip().strip("\x00").strip()
        if value.lower() in _ANON_MARKERS:
            continue
        # PatientName: IDs alfanuméricos (ex.: "0091465", "sub-001") são comuns em bases anonimizadas.
        # Nome de pessoa no formato DICOM PN usa '^' ou contém espaço entre palavras.
        if tag == "0010|0010" and "^" not in value and " " not in value:
            continue
        found.append(name)
    return found


def read_dicom_series(root: Path, limits: InputLimitsConfig) -> tuple[sitk.Image, list[str]]:
    warnings: list[str] = []
    series = _discover_series(root)
    if not series:
        raise InputError("Nenhuma série DICOM encontrada (pasta vazia ou sem arquivos DICOM legíveis).")
    uid, files = max(series.items(), key=lambda kv: len(kv[1]))
    if len(series) > 1:
        warnings.append(
            f"O .zip contém {len(series)} séries DICOM; foi usada a maior ({len(files)} imagens). "
            "Para evitar ambiguidade, envie uma série por arquivo."
        )

    tags = _read_tags(files[0])
    modality = tags.get("0008|0060", "").upper()
    if modality and modality != "CT":
        raise InputError(f"A série DICOM é de modalidade '{modality}'; este piloto aceita apenas TC (CT).")
    if not modality:
        warnings.append("Tag Modality ausente; assumindo TC.")

    ids = find_identifiers(tags)
    personal = [i for i in ids if i not in _INSTITUTIONAL_TAGS]
    institutional = [i for i in ids if i in _INSTITUTIONAL_TAGS]
    if personal:
        msg = (
            "O DICOM parece conter dados identificáveis de pessoas (" + ", ".join(personal) + "). "
            "Este ambiente aceita apenas exames anonimizados."
        )
        if limits.reject_identifiable_dicom:
            raise InputError(msg)
        warnings.append(msg)
    if institutional:
        if limits.reject_institution_name:
            raise InputError(
                "O DICOM contém o nome da instituição de origem (InstitutionName), e esta configuração "
                "exige que ele seja removido. Anonimize o exame ou ajuste input_limits.reject_institution_name."
            )
        warnings.append(
            "O DICOM contém o nome da instituição de origem (InstitutionName). O exame foi aceito porque esse "
            "campo não identifica o paciente; nenhum metadado DICOM é armazenado pelo app."
        )

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOff()
    try:
        image = reader.Execute()  # aplica RescaleSlope/Intercept -> HU
    except RuntimeError as exc:
        raise InputError(f"Falha ao ler a série DICOM: {exc}") from exc
    return image, warnings


# --------------------------------------------------------------------------- validação


def validate_geometry(image: sitk.Image, limits: InputLimitsConfig) -> list[str]:
    warnings: list[str] = []
    if image.GetDimension() != 3:
        raise InputError(f"Esperado volume 3D; recebido {image.GetDimension()}D.")
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise InputError("Imagem com múltiplos canais por voxel não é suportada (esperado TC monocanal).")
    size = image.GetSize()
    if min(size) < limits.min_slices:
        raise InputError(
            f"Volume com apenas {min(size)} cortes em um eixo; mínimo exigido: {limits.min_slices}."
        )
    n_vox = int(np.prod(size))
    if n_vox > limits.max_voxels:
        raise InputError(f"Volume muito grande ({n_vox:,} voxels).")
    spacing = image.GetSpacing()
    if any(s < limits.min_spacing_mm or s > limits.max_spacing_mm for s in spacing):
        raise InputError(
            f"Espaçamento de voxel fora do esperado: {tuple(round(s, 3) for s in spacing)} mm."
        )
    if max(spacing) / min(spacing) > 12:
        warnings.append("Voxels muito anisotrópicos; resultados podem ser menos confiáveis.")
    return warnings


def check_hounsfield(image: sitk.Image) -> list[str]:
    """Heurística: TC de crânio em HU tem ar (~ -1000) e osso (> 300)."""
    arr = sitk.GetArrayViewFromImage(image)
    sample = arr[:: max(1, arr.shape[0] // 16), ::4, ::4]
    p1, p99 = np.percentile(sample, [1, 99])
    warnings = []
    if p1 > -500 or p99 < 100:
        warnings.append(
            f"As intensidades não parecem estar em Unidades Hounsfield (p1={p1:.0f}, p99={p99:.0f}). "
            "Verifique se o exame não foi normalizado ou recortado (skull-strip) antes do envio."
        )
    return warnings


# --------------------------------------------------------------------------- API pública


def load_ct(upload: str | Path, workdir: str | Path, limits: InputLimitsConfig) -> CTVolume:
    """Valida o arquivo enviado e grava um NIfTI canônico em `workdir`.

    `workdir` deve ser um diretório temporário exclusivo da requisição.
    """
    upload = Path(upload)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if not upload.is_file():
        raise InputError("Arquivo não encontrado.")
    size_mb = upload.stat().st_size / (1024 * 1024)
    if size_mb > limits.max_upload_mb:
        raise InputError(f"Arquivo com {size_mb:.0f} MB excede o limite de {limits.max_upload_mb} MB.")

    digest = sha256_file(upload)
    warnings: list[str] = []
    name = upload.name.lower()

    if _is_nifti(upload):
        source = "nifti"
        try:
            image = sitk.ReadImage(str(upload))
        except RuntimeError as exc:
            raise InputError(f"Não foi possível ler o NIfTI: {exc}") from exc
    elif name.endswith(".zip"):
        source = "dicom"
        extract_dir = workdir / "dicom"
        extract_dir.mkdir()
        safe_extract_zip(upload, extract_dir, limits)
        image, w = read_dicom_series(extract_dir, limits)
        warnings += w
        shutil.rmtree(extract_dir, ignore_errors=True)  # não manter DICOM (metadados) em disco
    else:
        raise InputError("Formato não suportado. Envie .nii, .nii.gz ou .zip com uma série DICOM.")

    warnings += validate_geometry(image, limits)
    image = sitk.Cast(image, sitk.sitkFloat32)
    warnings += check_hounsfield(image)

    # Remove qualquer metadado herdado e grava NIfTI só com pixels + geometria.
    for key in image.GetMetaDataKeys():
        image.EraseMetaData(key)
    out = workdir / "ct.nii.gz"
    sitk.WriteImage(image, str(out), useCompression=True)
    os.chmod(out, 0o600)

    return CTVolume(
        nifti_path=out,
        source_type=source,
        shape_xyz=tuple(int(v) for v in image.GetSize()),
        spacing_xyz=tuple(float(v) for v in image.GetSpacing()),
        input_sha256=digest,
        warnings=warnings,
    )
