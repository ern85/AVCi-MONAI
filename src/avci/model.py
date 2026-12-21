"""Fábrica de redes e formato de checkpoint versionado e seguro.

O checkpoint é carregado com `torch.load(weights_only=True)`: arquivos .pt arbitrários
podem executar código ao serem desserializados; `weights_only` impede isso.
"""

from __future__ import annotations

import datetime as _dt
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import monai
import torch
from monai.networks.nets import SegResNet, UNet

from avci.config import Config
from avci.ingest import sha256_file

CHECKPOINT_FORMAT = "avci-checkpoint"
CHECKPOINT_VERSION = 1


class CheckpointError(ValueError):
    pass


def build_network(cfg: Config) -> torch.nn.Module:
    m = cfg.model
    if m.name == "unet":
        u = m.unet
        return UNet(
            spatial_dims=3,
            in_channels=m.in_channels,
            out_channels=m.out_channels,
            channels=tuple(u["channels"]),
            strides=tuple(u["strides"]),
            num_res_units=int(u["num_res_units"]),
            dropout=float(u.get("dropout", 0.0)),
        )
    if m.name == "segresnet":
        s = m.segresnet
        return SegResNet(
            spatial_dims=3,
            in_channels=m.in_channels,
            out_channels=m.out_channels,
            init_filters=int(s["init_filters"]),
            blocks_down=tuple(s["blocks_down"]),
            blocks_up=tuple(s["blocks_up"]),
            dropout_prob=float(s.get("dropout_prob", 0.0)),
        )
    raise CheckpointError(f"Rede desconhecida: {m.name}")


def environment_info() -> dict[str, str]:
    # str() explícito: torch.__version__ é um objeto TorchVersion, recusado por weights_only=True.
    return {
        "python": str(platform.python_version()),
        "torch": str(torch.__version__),
        "monai": str(monai.__version__),
        "platform": str(platform.platform()),
    }


def save_checkpoint(
    path: str | Path,
    network: torch.nn.Module,
    cfg: Config,
    train_info: dict[str, Any] | None = None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Grava checkpoint autocontido. `extra_state` (otimizador etc.) é opcional, para retomar treino."""
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "environment": environment_info(),
        "train_info": train_info or {},
        "state_dict": {k: v.detach().cpu() for k, v in network.state_dict().items()},
    }
    if extra_state:
        payload["extra_state"] = extra_state
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # gravação atômica: nunca deixa checkpoint pela metade


@dataclass
class LoadedModel:
    network: torch.nn.Module
    cfg: Config
    sha256: str
    path: Path
    created_utc: str
    environment: dict[str, str]
    train_info: dict[str, Any] = field(default_factory=dict)
    extra_state: dict[str, Any] | None = None


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu", expected_sha256: str | None = None
) -> LoadedModel:
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint não encontrado: {path}")
    digest = sha256_file(path)
    if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
        raise CheckpointError(
            f"SHA-256 do checkpoint não confere (esperado {expected_sha256[:12]}…, obtido {digest[:12]}…)."
        )
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - qualquer falha de desserialização é recusada
        raise CheckpointError(f"Checkpoint ilegível ou inseguro: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError("Arquivo não é um checkpoint do avci (campo 'format' ausente ou diferente).")
    if int(payload.get("format_version", -1)) > CHECKPOINT_VERSION:
        raise CheckpointError("Checkpoint gerado por versão mais nova do avci; atualize o código.")

    cfg = Config.from_dict(payload["config"])
    net = build_network(cfg)
    try:
        net.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"Pesos incompatíveis com a arquitetura declarada: {exc}") from exc
    net.eval()
    return LoadedModel(
        network=net,
        cfg=cfg,
        sha256=digest,
        path=path,
        created_utc=str(payload.get("created_utc", "")),
        environment=dict(payload.get("environment", {})),
        train_info=dict(payload.get("train_info", {})),
        extra_state=payload.get("extra_state"),
    )
