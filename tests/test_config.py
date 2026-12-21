import pytest

from avci.config import Config, ConfigError


def test_baseline_yaml_is_valid():
    cfg = Config.load("configs/baseline.yaml")
    assert cfg.preprocessing.target_spacing == [1.0, 1.0, 5.0]
    assert Config.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


@pytest.mark.parametrize(
    "raw,msg",
    [
        ({"preprocessing": {"hu_min": 100, "hu_max": 0}}, "hu_max"),
        ({"preprocessing": {"target_spacing": [1, 1]}}, "3 valores"),
        ({"model": {"name": "resnet"}}, "desconhecido"),
        ({"inference": {"probability_threshold": 1.5}}, "probability_threshold"),
        ({"train": {"learnig_rate": 0.1}}, "Chaves desconhecidas"),
        ({"treino": {}}, "Seções desconhecidas"),
        ({"data": {"foreground_labels": [0]}}, "foreground_labels"),
    ],
)
def test_invalid_configs_are_rejected(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        Config.from_dict(raw)
