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
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from avci.config import Config
from avci.data import read_datalist
from avci.inference import select_device
from avci.model import build_network, environment_info, load_checkpoint, save_checkpoint
from avci.postprocess import dice
from avci.transforms import eval_transforms, train_transforms

log = logging.getLogger(__name__)


def _dataset(items, transform, cache_rate: float, num_workers: int):
    if cache_rate > 0:
        return CacheDataset(items, transform=transform, cache_rate=cache_rate, num_workers=num_workers or None)
    return Dataset(items, transform=transform)


@torch.inference_mode()
def validate(network, loader, inferer, device, amp: bool) -> dict[str, float]:
    network.eval()
    scores = []
    for batch in loader:
        image = batch["image"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = inferer(image, network)
        pred = logits.argmax(dim=1).cpu().numpy()
        gt = batch["label"][:, 0].cpu().numpy()
        scores += [dice(p, g) for p, g in zip(pred, gt, strict=True)]
    return {"val_dice": float(np.mean(scores)) if scores else float("nan"), "n_val": len(scores)}


def train(cfg: Config, datalist_path: str | Path, output_dir: str | Path, resume: str | Path | None = None,
          device: str | None = None) -> Path:
    output_dir = Path(output_dir)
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

    cfg.save(output_dir / "config_usada.yaml")
    (output_dir / "ambiente.json").write_text(json.dumps(environment_info(), indent=2), encoding="utf-8")

    train_ds = _dataset(train_items, train_transforms(cfg), tr.cache_rate, tr.num_workers)
    val_ds = _dataset(val_items, eval_transforms(cfg), tr.cache_rate, tr.num_workers)
    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=tr.batch_size, shuffle=True, num_workers=tr.num_workers,
                              collate_fn=list_data_collate, generator=g, pin_memory=dev.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=tr.num_workers)

    network = build_network(cfg).to(dev)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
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
        if new_file:
            writer.writerow(["epoch", "train_loss", "val_dice", "lr", "seconds"])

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
            val_dice = float("nan")

            if epoch % tr.val_every == 0 or epoch == tr.max_epochs:
                val_dice = validate(network, val_loader, inferer, dev, tr.amp)["val_dice"]
                if val_dice > best:
                    best, best_epoch, bad_evals = val_dice, epoch, 0
                    save_checkpoint(output_dir / "best.pt", network, cfg, train_info={
                        "epoch": epoch, "best_val_dice": best, "best_epoch": epoch, "split_hash": split_id,
                        "n_train": len(train_items), "n_val": len(val_items)})
                else:
                    bad_evals += 1

            secs = time.perf_counter() - t0
            writer.writerow([epoch, f"{train_loss:.5f}", "" if math.isnan(val_dice) else f"{val_dice:.5f}",
                             f"{scheduler.get_last_lr()[0]:.3e}", f"{secs:.1f}"])
            fh.flush()
            log.info("época %d | perda %.4f | Dice val %s | melhor %.4f (ép. %d) | %.0fs", epoch, train_loss,
                     "-" if math.isnan(val_dice) else f"{val_dice:.4f}", best, best_epoch, secs)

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
