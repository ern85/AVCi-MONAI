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
        ({"data": {"classes": [{"name": "a", "label_values": [1]}, {"name": "b", "label_values": [1]}]}},
         "aparece nas classes"),
        ({"data": {"classes": [{"name": "Agudo!", "label_values": [1]}]}}, "Nome de classe"),
        ({"data": {"classes": []}}, "ao menos uma"),
        ({"model": {"out_channels": 2}}, "out_channels"),
        ({"train": {"crop_class_ratios": [1, 1]}}, "crop_class_ratios"),
    ],
)
def test_invalid_configs_are_rejected(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        Config.from_dict(raw)


def test_defaults_are_acute_and_old():
    cfg = Config()
    cfg.validate()
    assert cfg.data.class_names == ["agudo", "antigo"]
    assert cfg.model.out_channels == 3
    assert cfg.train.crop_class_ratios == [1.0, 2.0, 2.0]


def test_legacy_binary_config_still_loads():
    cfg = Config.from_dict({"data": {"foreground_labels": [1, 3]}})
    assert cfg.data.class_names == ["lesao"]
    assert cfg.data.value_to_index() == {1: 1, 3: 1}
    assert cfg.model.out_channels == 2


@pytest.mark.parametrize("path", ["configs/baseline.yaml", "configs/local_cpu.yaml"])
def test_shipped_configs_are_valid(path):
    cfg = Config.load(path)
    assert cfg.data.class_names == ["agudo", "antigo"]
    assert cfg.model.out_channels == 3
