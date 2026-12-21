"""Configuração tipada e validada.

A configuração completa é serializada dentro de cada checkpoint. Assim, a inferência
sempre reproduz o pré-processamento usado no treino, mesmo que o YAML mude depois.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Configuração inválida."""


def _check_triplet(name: str, value: list[float], positive: bool = True) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{name} deve ter 3 valores [x, y, z]; recebido {value!r}")
    out = [float(v) for v in value]
    if positive and any(v <= 0 for v in out):
        raise ConfigError(f"{name} deve conter apenas valores positivos; recebido {value!r}")
    return out


@dataclass
class DataConfig:
    foreground_labels: list[int] = field(default_factory=lambda: [1])

    def validate(self) -> None:
        if not self.foreground_labels or any(int(v) <= 0 for v in self.foreground_labels):
            raise ConfigError("data.foreground_labels deve conter inteiros > 0")
        self.foreground_labels = [int(v) for v in self.foreground_labels]


@dataclass
class PreprocessingConfig:
    target_spacing: list[float] = field(default_factory=lambda: [1.0, 1.0, 5.0])
    hu_min: float = 0.0
    hu_max: float = 80.0

    def validate(self) -> None:
        self.target_spacing = _check_triplet("preprocessing.target_spacing", self.target_spacing)
        if self.hu_max <= self.hu_min:
            raise ConfigError("preprocessing.hu_max deve ser maior que hu_min")


@dataclass
class ModelConfig:
    name: str = "unet"
    in_channels: int = 1
    out_channels: int = 2
    unet: dict[str, Any] = field(
        default_factory=lambda: {
            "channels": [16, 32, 64, 128, 256],
            "strides": [2, 2, 2, 2],
            "num_res_units": 2,
            "dropout": 0.1,
        }
    )
    segresnet: dict[str, Any] = field(
        default_factory=lambda: {
            "init_filters": 16,
            "blocks_down": [1, 2, 2, 4],
            "blocks_up": [1, 1, 1],
            "dropout_prob": 0.1,
        }
    )

    def validate(self) -> None:
        if self.name not in {"unet", "segresnet"}:
            raise ConfigError(f"model.name desconhecido: {self.name!r} (use unet ou segresnet)")
        if self.in_channels != 1:
            raise ConfigError("Este piloto usa TC monocanal: model.in_channels deve ser 1")
        if self.out_channels != 2:
            raise ConfigError("Segmentação binária: model.out_channels deve ser 2 (fundo + lesão)")
        if self.name == "unet" and len(self.unet["channels"]) != len(self.unet["strides"]) + 1:
            raise ConfigError("model.unet: len(channels) deve ser len(strides) + 1")


@dataclass
class TrainConfig:
    roi_size: list[int] = field(default_factory=lambda: [160, 160, 32])
    batch_size: int = 2
    num_samples_per_volume: int = 4
    pos_neg_ratio: list[float] = field(default_factory=lambda: [2, 1])
    max_epochs: int = 300
    val_every: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    early_stopping_patience: int = 15
    cache_rate: float = 1.0
    num_workers: int = 4
    amp: bool = True

    def validate(self) -> None:
        self.roi_size = [int(v) for v in _check_triplet("train.roi_size", self.roi_size)]
        if self.batch_size < 1 or self.max_epochs < 1 or self.val_every < 1:
            raise ConfigError("train.batch_size, max_epochs e val_every devem ser >= 1")
        if not 0.0 <= self.cache_rate <= 1.0:
            raise ConfigError("train.cache_rate deve estar entre 0 e 1")
        if len(self.pos_neg_ratio) != 2 or min(self.pos_neg_ratio) < 0 or sum(self.pos_neg_ratio) <= 0:
            raise ConfigError("train.pos_neg_ratio deve ser [pos, neg] com valores >= 0")


@dataclass
class InferenceConfig:
    roi_size: list[int] = field(default_factory=lambda: [160, 160, 32])
    sw_batch_size: int = 4
    overlap: float = 0.5
    probability_threshold: float = 0.5
    min_component_ml: float = 0.05
    amp: bool = True

    def validate(self) -> None:
        self.roi_size = [int(v) for v in _check_triplet("inference.roi_size", self.roi_size)]
        if not 0.0 <= self.overlap < 1.0:
            raise ConfigError("inference.overlap deve estar em [0, 1)")
        if not 0.0 < self.probability_threshold < 1.0:
            raise ConfigError("inference.probability_threshold deve estar em (0, 1)")
        if self.min_component_ml < 0:
            raise ConfigError("inference.min_component_ml não pode ser negativo")


@dataclass
class InputLimitsConfig:
    min_slices: int = 10
    max_voxels: int = 300_000_000
    min_spacing_mm: float = 0.1
    max_spacing_mm: float = 10.0
    max_upload_mb: int = 1024
    max_zip_members: int = 5000
    reject_identifiable_dicom: bool = True

    def validate(self) -> None:
        if self.min_slices < 1 or self.max_voxels < 1:
            raise ConfigError("input_limits inválido")
        if not 0 < self.min_spacing_mm < self.max_spacing_mm:
            raise ConfigError("input_limits: 0 < min_spacing_mm < max_spacing_mm")


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    input_limits: InputLimitsConfig = field(default_factory=InputLimitsConfig)

    def validate(self) -> Config:
        for f in fields(self):
            value = getattr(self, f.name)
            if is_dataclass(value):
                value.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> Config:
        raw = dict(raw or {})
        sections = {
            "data": DataConfig,
            "preprocessing": PreprocessingConfig,
            "model": ModelConfig,
            "train": TrainConfig,
            "inference": InferenceConfig,
            "input_limits": InputLimitsConfig,
        }
        unknown = set(raw) - set(sections) - {"seed"}
        if unknown:
            raise ConfigError(f"Seções desconhecidas na configuração: {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        if "seed" in raw:
            kwargs["seed"] = int(raw["seed"])
        for name, klass in sections.items():
            section = raw.get(name) or {}
            valid = {f.name for f in fields(klass)}
            bad = set(section) - valid
            if bad:
                raise ConfigError(f"Chaves desconhecidas em '{name}': {sorted(bad)}")
            kwargs[name] = klass(**section)
        return cls(**kwargs).validate()

    @classmethod
    def load(cls, path: str | Path) -> Config:
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"Arquivo de configuração não encontrado: {path}")
        with path.open("r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)
