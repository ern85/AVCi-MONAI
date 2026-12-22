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


_NAME_OK = set("abcdefghijklmnopqrstuvwxyz0123456789_")
# Índice reservado no rótulo para regiões ignoradas: não contam na perda nem nas métricas.
IGNORE_INDEX = 255


@dataclass
class DataConfig:
    """Classes de lesão. Cada classe agrupa um ou mais valores da máscara original.

    Índice no modelo: 0 = fundo; 1..K = classes na ordem declarada.
    Valores da máscara que não pertencem a nenhuma classe viram fundo.
    `foreground_labels` é o formato antigo (v0.1, binário) e é convertido para uma classe "lesao".
    """

    classes: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"name": "agudo", "label_values": [2, 3]},  # AISD: agudo nítido, agudo borrado
            {"name": "antigo", "label_values": [1]},    # AISD: remoto
        ]
    )
    # Valores da máscara IGNORADOS no treino e nas métricas (nem lesão, nem fundo).
    # Use quando a categoria é incerta: marcá-la como fundo ensinaria o modelo a ignorar lesões reais.
    # Padrão neutro; as configurações do AISD declaram [5] (infarto sem fase definida).
    ignore_label_values: list[int] = field(default_factory=list)
    foreground_labels: list[int] | None = None  # legado v0.1

    def validate(self) -> None:
        if self.foreground_labels is not None:
            self.classes = [{"name": "lesao", "label_values": list(self.foreground_labels)}]
            self.foreground_labels = None
        if not self.classes:
            raise ConfigError("data.classes deve declarar ao menos uma classe")
        seen_values: dict[int, str] = {}
        names: set[str] = set()
        clean = []
        for c in self.classes:
            if set(c) - {"name", "label_values"}:
                raise ConfigError(f"Chaves desconhecidas na classe {c!r}")
            name = str(c.get("name", "")).strip()
            if not name or set(name) - _NAME_OK:
                raise ConfigError(f"Nome de classe inválido {name!r}: use minúsculas, números e '_'")
            if name in names:
                raise ConfigError(f"Classe repetida: {name}")
            values = [int(v) for v in c.get("label_values", [])]
            if not values or any(v <= 0 for v in values):
                raise ConfigError(f"Classe {name}: label_values deve conter inteiros > 0")
            for v in values:
                if v in seen_values:
                    raise ConfigError(f"Valor {v} aparece nas classes {seen_values[v]} e {name}")
                seen_values[v] = name
            names.add(name)
            clean.append({"name": name, "label_values": values})
        self.classes = clean
        self.ignore_label_values = sorted({int(v) for v in self.ignore_label_values})
        if any(v <= 0 for v in self.ignore_label_values):
            raise ConfigError("data.ignore_label_values deve conter inteiros > 0")
        both = set(self.ignore_label_values) & set(seen_values)
        if both:
            raise ConfigError(f"Valores {sorted(both)} estão ao mesmo tempo em uma classe e em ignore_label_values")

    @property
    def class_names(self) -> list[str]:
        return [c["name"] for c in self.classes]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def value_to_index(self) -> dict[int, int]:
        """Valor da máscara original -> índice no rótulo (1..K classes, IGNORE_INDEX ignorado)."""
        mapping = {v: i + 1 for i, c in enumerate(self.classes) for v in c["label_values"]}
        mapping.update({v: IGNORE_INDEX for v in self.ignore_label_values})
        return mapping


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
    out_channels: int | None = None  # derivado: 1 (fundo) + número de classes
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
        if self.name == "unet" and len(self.unet["channels"]) != len(self.unet["strides"]) + 1:
            raise ConfigError("model.unet: len(channels) deve ser len(strides) + 1")


@dataclass
class TrainConfig:
    roi_size: list[int] = field(default_factory=lambda: [160, 160, 32])
    batch_size: int = 2
    num_samples_per_volume: int = 4
    # Proporção de recortes centrados em cada classe: [fundo, classe1, classe2, ...].
    # None => fundo 1 e cada classe 2 (favorece lesões, que ocupam poucos voxels).
    crop_class_ratios: list[float] | None = None
    max_epochs: int = 300
    val_every: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    early_stopping_patience: int = 15
    # Métrica para escolher o melhor modelo e para a parada antecipada:
    #   "dice_presente": média, entre as classes, do Dice só nos casos em que a classe existe (padrão).
    #   "dice_todos": inclui casos sem a classe (conta 1.0 se nada for marcado). NÃO recomendado:
    #     premia um modelo que nunca marca uma classe rara (ver docs/DECISOES.md, D-007).
    selection_metric: str = "dice_presente"
    cache_rate: float = 1.0
    num_workers: int = 4
    amp: bool = True

    def validate(self) -> None:
        self.roi_size = [int(v) for v in _check_triplet("train.roi_size", self.roi_size)]
        if self.batch_size < 1 or self.max_epochs < 1 or self.val_every < 1:
            raise ConfigError("train.batch_size, max_epochs e val_every devem ser >= 1")
        if not 0.0 <= self.cache_rate <= 1.0:
            raise ConfigError("train.cache_rate deve estar entre 0 e 1")
        if self.selection_metric not in {"dice_presente", "dice_todos"}:
            raise ConfigError("train.selection_metric deve ser 'dice_presente' ou 'dice_todos'")
        if self.crop_class_ratios is not None:
            self.crop_class_ratios = [float(v) for v in self.crop_class_ratios]
            if min(self.crop_class_ratios) < 0 or sum(self.crop_class_ratios) <= 0:
                raise ConfigError("train.crop_class_ratios deve ter valores >= 0 e soma > 0")


@dataclass
class InferenceConfig:
    roi_size: list[int] = field(default_factory=lambda: [160, 160, 32])
    sw_batch_size: int = 4
    overlap: float = 0.5
    probability_threshold: float = 0.5
    min_component_ml: float = 0.05
    amp: bool = True
    # Inferência extra com a imagem espelhada (esquerda-direita). A média das duas é o resultado
    # e a discordância entre elas é o mapa de incerteza. Dobra o tempo de inferência.
    flip_tta: bool = False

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
    max_spacing_mm: float = 12.0  # cortes de 10-11 mm são comuns em protocolos clínicos (e no AISD)
    max_upload_mb: int = 1024
    max_zip_members: int = 5000
    reject_identifiable_dicom: bool = True   # recusa DICOM com identificadores de pessoas
    reject_institution_name: bool = False    # True => também recusa DICOM com InstitutionName preenchido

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
        expected = 1 + self.data.n_classes
        if self.train.crop_class_ratios is None:
            self.train.crop_class_ratios = [1.0] + [2.0] * self.data.n_classes
        elif len(self.train.crop_class_ratios) != expected:
            raise ConfigError(f"train.crop_class_ratios deve ter {expected} valores: [fundo, classes...]")
        if self.model.out_channels is None:
            self.model.out_channels = expected
        elif self.model.out_channels != expected:
            raise ConfigError(
                f"model.out_channels={self.model.out_channels}, mas há {self.data.n_classes} classe(s): "
                f"esperado {expected}. Remova out_channels da configuração para derivar automaticamente."
            )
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
