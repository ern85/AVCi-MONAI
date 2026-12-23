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


def test_validation_reports_dice_only_on_cases_with_class():
    from avci.train import validate

    # caso 1: tem agudo (classe 1), predição perfeita; caso 2: só fundo, predição só fundo
    g1 = torch.zeros(1, 1, 4, 4, 2, dtype=torch.uint8)
    g1[..., :2, :2, :] = 1
    g2 = torch.zeros(1, 1, 4, 4, 2, dtype=torch.uint8)
    batches = [{"image": torch.zeros(1, 1, 4, 4, 2), "label": g} for g in (g1, g2)]
    logits = iter([torch.nn.functional.one_hot(g[:, 0].long(), 3).movedim(-1, 1).float() * 10 for g in (g1, g2)])
    out = validate(None, batches, lambda img, net: next(logits), torch.device("cpu"), False, ["agudo", "antigo"])
    assert out["dice_agudo"] == pytest.approx(1.0) and out["dice_agudo_presente"] == pytest.approx(1.0)
    assert out["n_agudo_presente"] == 1
    # antigo não existe em nenhum caso: conta 1.0 na métrica de seleção, mas não há valor "presente"
    assert out["dice_antigo"] == pytest.approx(1.0)
    assert np.isnan(out["dice_antigo_presente"]) and out["n_antigo_presente"] == 0


def test_selection_does_not_reward_model_that_never_predicts_a_class():
    """Reproduz o treino aisd01: com dice_todos, um modelo que nunca marca 'antigo' vencia."""
    from avci.train import validate

    def case(agudo: bool, antigo: bool):
        g = torch.zeros(1, 1, 8, 8, 2, dtype=torch.uint8)
        if agudo:
            g[..., :3, :3, :] = 1
        if antigo:
            g[..., 5:, 5:, :] = 2
        return g

    gts = [case(True, True), case(True, False), case(True, True), case(True, False)]

    def onehot(lbl):
        return torch.nn.functional.one_hot(lbl[:, 0].long(), 3).movedim(-1, 1).float() * 10

    def run(preds, metric):
        it = iter([onehot(p) for p in preds])
        batches = [{"image": torch.zeros(1, 1, 8, 8, 2), "label": g} for g in gts]
        return validate(None, batches, lambda i, n: next(it), torch.device("cpu"), False,
                        ["agudo", "antigo"], metric)["val_dice"]

    def parcial():  # agudo perfeito; antigo marcado parcialmente (Dice 0,8) em TODOS os casos
        g = case(True, False)
        g[..., 5:7, 5:, :] = 2
        return g

    nunca_antigo = [case(True, False)] * 4   # agudo perfeito, nunca marca antigo
    detecta_com_fp = [parcial()] * 4         # detecta antigo (Dice 0,8) + falsos positivos nos 2 casos sem antigo
    assert run(nunca_antigo, "dice_todos") > run(detecta_com_fp, "dice_todos")        # o problema
    assert run(detecta_com_fp, "dice_presente") > run(nunca_antigo, "dice_presente")  # a correção
