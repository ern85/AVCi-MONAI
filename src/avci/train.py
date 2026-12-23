"""Treino supervisionado com MONAI (reprodutível, com retomada e parada antecipada)."""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, Dataset, list_data_collate
from monai.inferers import SlidingWindowInferer
from monai.utils import set_determinism

from avci.config import IGNORE_INDEX, Config
from avci.data import read_datalist
from avci.inference import select_device
from avci.losses import MaskedDiceCELoss
from avci.model import build_network, environment_info, load_checkpoint, save_checkpoint
from avci.postprocess import dice
from avci.transforms import eval_transforms, train_transforms

log = logging.getLogger(__name__)


def _dataset(items, transform, cache_rate: float, num_workers: int):
    if cache_rate > 0:
        return CacheDataset(items, transform=transform, cache_rate=cache_rate, num_workers=num_workers or None)
    return Dataset(items, transform=transform)


def _fmt(v: float | None) -> str:
    return "" if v is None or math.isnan(v) else f"{v:.5f}"


@torch.inference_mode()
def validate(network, loader, inferer, device, amp: bool, class_names: list[str],
             selection_metric: str = "dice_presente") -> dict[str, float]:
    """Métricas de validação por classe.

    * `dice_<classe>`: média sobre TODOS os casos. Caso sem a
      classe na referência e sem predição dela conta 1.0; com predição indevida conta 0.0. Penaliza
      falsos positivos, mas fica inflada quando a classe falta em muitos casos.
    * `dice_<classe>_presente`: média só nos casos em que a classe existe na referência. É a métrica
      comparável à literatura e à de `avci evaluate`.
    * `n_<classe>_presente`: em quantos casos de validação a classe existe.
    * `val_dice`: métrica de seleção, conforme `selection_metric` (padrão: média de dice_<classe>_presente).
    """
    if network is not None:
        network.eval()
    all_cases: dict[str, list[float]] = {n: [] for n in class_names}
    present: dict[str, list[float]] = {n: [] for n in class_names}
    for batch in loader:
        image = batch["image"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = inferer(image, network)
        pred = logits.argmax(dim=1).cpu().numpy()
        gt = batch["label"][:, 0].cpu().numpy()
        for p, g in zip(pred, gt, strict=True):
            valid = g != IGNORE_INDEX  # regiões ignoradas não contam na métrica
            for i, name in enumerate(class_names, start=1):
                d = dice((p == i) & valid, g == i)
                all_cases[name].append(d)
                if (g == i).any():
                    present[name].append(d)
    out: dict[str, float] = {}
    for n in class_names:
        out[f"dice_{n}"] = float(np.mean(all_cases[n])) if all_cases[n] else float("nan")
    for n in class_names:
        out[f"dice_{n}_presente"] = float(np.mean(present[n])) if present[n] else float("nan")
        out[f"n_{n}_presente"] = float(len(present[n]))
    key = "dice_{}_presente" if selection_metric == "dice_presente" else "dice_{}"
    vals = [out[key.format(n)] for n in class_names if not np.isnan(out[key.format(n)])]
    out["val_dice"] = float(np.mean(vals)) if vals else float("nan")
    return out


def train(cfg: Config, datalist_path: str | Path, output_dir: str | Path, resume: str | Path | None = None,
          device: str | None = None, overwrite: bool = False) -> Path:
    output_dir = Path(output_dir)
    existing = [p.name for p in (output_dir / "last.pt", output_dir / "best.pt") if p.exists()]
    if existing and not resume and not overwrite:
        raise FileExistsError(
            f"{output_dir} já contém um treino ({', '.join(existing)}). Para continuar, use "
            f"--resume {output_dir / 'last.pt'}. Para recomeçar do zero e sobrescrever, use --overwrite "
            "(ou escolha outra pasta em --output)."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    ck = None
    if resume:
        ck = load_checkpoint(resume, map_location="cpu")
        # Modelo, dados e pré-processamento vêm do checkpoint (precisam ser idênticos);
        # hiperparâmetros de treino (épocas, LR, paciência...) vêm da configuração atual.
        locked = ("model", "data", "preprocessing")
        diffs = [k for k in locked if ck.cfg.to_dict()[k] != cfg.to_dict()[k]]
        if diffs:
            log.warning("Seções %s diferem do checkpoint; mantendo as do checkpoint.", diffs)
        ck.cfg.train = cfg.train
        cfg = ck.cfg
    set_determinism(seed=cfg.seed)
    dev = select_device(device)
    tr = cfg.train

    datalist = read_datalist(datalist_path)
    train_items, val_items = datalist["training"], datalist["validation"]
    if not train_items or not val_items:
        raise ValueError("O datalist precisa ter casos em 'training' e 'validation'.")
    split_id = datalist.get("meta", {}).get("split_hash", "desconhecido")
    log.info("Dispositivo: %s | treino: %d | validação: %d | split %s", dev, len(train_items), len(val_items), split_id)

    meta = datalist.get("meta", {})
    provenance = {
        "dataset": meta.get("dataset_name", "não informado"),
        "divisao": {k: meta.get(k) for k in ("seed", "val_frac", "test_frac")},
        "n_casos": {"treino": len(train_items), "validacao": len(val_items), "teste": len(datalist.get("test", []))},
        "perda": "Dice + entropia cruzada (softmax, sem o fundo no Dice), ignorando voxels com valores ignorados",
        "valores_ignorados": cfg.data.ignore_label_values,
        "otimizador": f"AdamW (lr={tr.learning_rate}, weight_decay={tr.weight_decay})",
        "agendador_lr": f"CosineAnnealingLR (T_max={tr.max_epochs})",
        "recorte_treino": {"tamanho": tr.roi_size, "por_volume": tr.num_samples_per_volume,
                           "proporcao_classes": tr.crop_class_ratios},
        "aumentos_de_dados": "espelhamento E-D, rotação axial ±15°, escala ±10%, intensidade, ruído gaussiano",
        "selecao_do_modelo": (
            "maior média entre as classes do Dice de validação só nos casos com a classe"
            if tr.selection_metric == "dice_presente" else
            "maior média entre as classes do Dice de validação em todos os casos"),
        "semente": cfg.seed,
    }
    cfg.save(output_dir / "config_usada.yaml")
    (output_dir / "ambiente.json").write_text(json.dumps(environment_info(), indent=2), encoding="utf-8")

    train_ds = _dataset(train_items, train_transforms(cfg), tr.cache_rate, tr.num_workers)
    val_ds = _dataset(val_items, eval_transforms(cfg), tr.cache_rate, tr.num_workers)
    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=tr.batch_size, shuffle=True, num_workers=tr.num_workers,
                              collate_fn=list_data_collate, generator=g, pin_memory=dev.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=tr.num_workers)

    network = build_network(cfg).to(dev)
    loss_fn = MaskedDiceCELoss(include_background=False)
    optimizer = torch.optim.AdamW(network.parameters(), lr=tr.learning_rate, weight_decay=tr.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tr.max_epochs)
    use_amp = tr.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    inferer = SlidingWindowInferer(roi_size=cfg.inference.roi_size, sw_batch_size=cfg.inference.sw_batch_size,
                                   overlap=cfg.inference.overlap, mode="gaussian")

    start_epoch, best, best_epoch, bad_evals = 1, -math.inf, 0, 0
    if ck is not None:
        network.load_state_dict(ck.network.state_dict())
        st = ck.extra_state or {}
        if "optimizer" in st:
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(ck.train_info.get("epoch", 0)) + 1
        best = float(ck.train_info.get("best_val_dice", -math.inf))
        best_epoch = int(ck.train_info.get("best_epoch", 0))
        bad_evals = int(st.get("bad_evals", 0))
        log.info("Retomando a partir da época %d (melhor Dice %.4f)", start_epoch, best)

    metrics_path = output_dir / "metricas.csv"
    new_file = not metrics_path.exists() or not resume
    with metrics_path.open("w" if new_file else "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        class_cols = [f"dice_{n}" for n in cfg.data.class_names] + \
            [f"dice_{n}_presente" for n in cfg.data.class_names]
        if new_file:
            writer.writerow(["epoch", "train_loss", "val_dice", *class_cols, "lr", "seconds"])

        for epoch in range(start_epoch, tr.max_epochs + 1):
            t0 = time.perf_counter()
            network.train()
            losses = []
            for batch in train_loader:
                x, y = batch["image"].to(dev), batch["label"].to(dev)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    loss = loss_fn(network(x), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Perda não finita na época {epoch}; verifique dados e taxa de aprendizado.")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
            scheduler.step()
            train_loss = float(np.mean(losses))
            val_dice, val = float("nan"), {}

            if epoch % tr.val_every == 0 or epoch == tr.max_epochs:
                val = validate(network, val_loader, inferer, dev, tr.amp, cfg.data.class_names, tr.selection_metric)
                val_dice = val["val_dice"]
                if val_dice > best:
                    best, best_epoch, bad_evals = val_dice, epoch, 0
                    save_checkpoint(output_dir / "best.pt", network, cfg, train_info={
                        "epoch": epoch, "best_val_dice": best, "best_epoch": epoch, "split_hash": split_id,
                        "val_dice_por_classe": {n: val[f"dice_{n}"] for n in cfg.data.class_names},
                        "val_dice_casos_com_a_classe": {n: val[f"dice_{n}_presente"] for n in cfg.data.class_names},
                        "n_train": len(train_items), "n_val": len(val_items), "procedencia": provenance})
                else:
                    bad_evals += 1

            secs = time.perf_counter() - t0
            writer.writerow([epoch, f"{train_loss:.5f}", _fmt(val_dice), *[_fmt(val.get(c)) for c in class_cols],
                             f"{scheduler.get_last_lr()[0]:.3e}", f"{secs:.1f}"])
            fh.flush()
            detail = " ".join(
                f"{n}={val[f'dice_{n}']:.3f} [só casos com {n}: {val[f'dice_{n}_presente']:.3f}, "
                f"n={int(val[f'n_{n}_presente'])}]"
                for n in cfg.data.class_names if f"dice_{n}" in val)
            log.info("época %d | perda %.4f | Dice val %s %s | melhor %.4f (ép. %d) | %.0fs", epoch, train_loss,
                     "-" if math.isnan(val_dice) else f"{val_dice:.4f}", f"({detail})" if detail else "",
                     best, best_epoch, secs)

            save_checkpoint(output_dir / "last.pt", network, cfg,
                            train_info={"epoch": epoch, "best_val_dice": best, "best_epoch": best_epoch,
                                        "split_hash": split_id},
                            extra_state={"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                         "scaler": scaler.state_dict(), "bad_evals": bad_evals})

            if bad_evals >= tr.early_stopping_patience:
                log.info("Parada antecipada: %d avaliações sem melhora.", bad_evals)
                break

    log.info("Treino concluído. Melhor Dice de validação %.4f na época %d.", best, best_epoch)
    return output_dir / "best.pt"
