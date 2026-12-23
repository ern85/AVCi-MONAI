"""Perda Dice + entropia cruzada que ignora voxels marcados com IGNORE_INDEX.

Equivale ao DiceCELoss do MONAI (softmax, Dice por amostra e por classe, sem o fundo no Dice),
mas os voxels ignorados não entram em nenhum dos dois termos: o modelo não é premiado nem
punido pelo que prever ali.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from avci.config import IGNORE_INDEX


class MaskedDiceCELoss(nn.Module):
    def __init__(self, include_background: bool = False, ignore_index: int = IGNORE_INDEX,
                 smooth_nr: float = 1e-5, smooth_dr: float = 1e-5):
        super().__init__()
        self.include_background = include_background
        self.ignore_index = ignore_index
        self.smooth_nr = smooth_nr
        self.smooth_dr = smooth_dr

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """`logits`: (B, C, ...); `target`: (B, 1, ...) com índices de classe ou ignore_index."""
        logits = logits.float()
        t = target[:, 0].long() if target.dim() == logits.dim() else target.long()
        valid = t != self.ignore_index
        n_classes = logits.shape[1]

        # Entropia cruzada: média só sobre voxels válidos.
        if valid.any():
            ce = F.cross_entropy(logits, t.masked_fill(~valid, self.ignore_index), ignore_index=self.ignore_index)
        else:
            ce = logits.sum() * 0.0

        # Dice: probabilidades e alvo zerados nos voxels ignorados.
        probs = torch.softmax(logits, dim=1)
        vmask = valid.unsqueeze(1).to(probs.dtype)
        onehot = F.one_hot(t.masked_fill(~valid, 0), n_classes).movedim(-1, 1).to(probs.dtype)
        probs, onehot = probs * vmask, onehot * vmask
        if not self.include_background:
            probs, onehot = probs[:, 1:], onehot[:, 1:]
        dims = tuple(range(2, probs.dim()))
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = 1.0 - (2.0 * inter + self.smooth_nr) / (denom + self.smooth_dr)
        return dice.mean() + ce
