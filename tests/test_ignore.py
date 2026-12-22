"""Valores de máscara ignorados (ex.: AISD 5 = infarto sem fase definida)."""

import numpy as np
import pytest
import torch
from monai.losses import DiceCELoss

from avci.config import IGNORE_INDEX, Config, ConfigError
from avci.losses import MaskedDiceCELoss
from avci.transforms import MapLabelsd


def test_mapping_marks_ignored_values():
    cfg = Config.load("configs/local_cpu.yaml")
    out = MapLabelsd(keys="label", mapping=cfg.data.value_to_index())(
        {"label": torch.tensor([[[[0, 1, 2, 3, 4, 5]]]], dtype=torch.float32)})["label"]
    assert out.flatten().tolist() == [0, 2, 1, 1, 0, IGNORE_INDEX]  # 4 vira fundo; 5 é ignorado


def test_config_rejects_value_in_class_and_ignore():
    with pytest.raises(ConfigError, match="ao mesmo tempo"):
        Config.from_dict({"data": {"classes": [{"name": "agudo", "label_values": [2, 5]}],
                                   "ignore_label_values": [5]}})


def test_loss_matches_monai_without_ignored_voxels():
    torch.manual_seed(0)
    x, y = torch.randn(2, 3, 8, 8, 4), torch.randint(0, 3, (2, 1, 8, 8, 4))
    ref = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)(x, y)
    assert MaskedDiceCELoss()(x, y).item() == pytest.approx(ref.item(), abs=1e-6)


def test_ignored_voxels_receive_no_gradient():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 8, 8, 4, requires_grad=True)
    y = torch.randint(0, 3, (1, 1, 8, 8, 4))
    y[..., :4, :, :] = IGNORE_INDEX
    MaskedDiceCELoss()(x, y).backward()
    g = x.grad.abs().sum(dim=1)[0]
    assert g[:4].max().item() == 0.0      # região ignorada: nenhum sinal de aprendizado
    assert g[4:].max().item() > 0.0       # resto: aprende normalmente


def test_ignoring_differs_from_treating_as_background():
    torch.manual_seed(1)
    x, y = torch.randn(1, 3, 8, 8, 4), torch.zeros(1, 1, 8, 8, 4, dtype=torch.long)
    y[..., 2:5, 2:5, :] = 1
    y_bg, y_ign = y.clone(), y.clone()
    y_ign[..., 5:, 5:, :] = IGNORE_INDEX
    assert MaskedDiceCELoss()(x, y_bg).item() != pytest.approx(MaskedDiceCELoss()(x, y_ign).item())


def test_all_voxels_ignored_is_finite():
    x = torch.randn(1, 3, 4, 4, 2, requires_grad=True)
    y = torch.full((1, 1, 4, 4, 2), IGNORE_INDEX)
    loss = MaskedDiceCELoss()(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert np.isfinite(x.grad.numpy()).all()
