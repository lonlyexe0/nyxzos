import pytest

from nyxzos.common.config import TrainConfig
from nyxzos.train import lr_at
from nyxzos.train.schedule import phase_bounds


def test_wsd_phases_and_bounds():
    cfg = TrainConfig(total_steps=100, peak_lr=1e-3, warmup_frac=0.1, decay_frac=0.2, min_lr_frac=0.1)
    w, s = phase_bounds(cfg)
    assert (w, s) == (10, 80)
    assert lr_at(0, cfg) == pytest.approx(1e-4)
    assert lr_at(9, cfg) == pytest.approx(1e-3)
    assert all(lr_at(i, cfg) == pytest.approx(1e-3) for i in range(10, 80))
    decay = [lr_at(i, cfg) for i in range(80, 100)]
    assert all(a > b for a, b in zip(decay, decay[1:]))
    assert lr_at(99, cfg) == pytest.approx(1e-4)  # son adım tam taban
    assert lr_at(500, cfg) == pytest.approx(1e-4)
    assert all(0 < lr_at(i, cfg) <= 1e-3 for i in range(100))


def test_wsd_zero_warmup_and_zero_floor():
    cfg = TrainConfig(total_steps=50, peak_lr=2e-3, warmup_frac=0.0, decay_frac=0.2, min_lr_frac=0.0)
    assert lr_at(0, cfg) == pytest.approx(2e-3)
    assert lr_at(49, cfg) == pytest.approx(0.0)


def test_negative_step_rejected():
    with pytest.raises(ValueError):
        lr_at(-1, TrainConfig())


def test_warmup_constant_uses_explicit_warmup_then_holds_peak():
    cfg = TrainConfig(total_steps=20, peak_lr=2e-3, warmup_steps=4, lr_schedule="warmup_constant",
                      warmup_frac=0.5, decay_frac=0.9, min_lr_frac=0.01)
    assert phase_bounds(cfg) == (4, 20)
    assert [lr_at(i, cfg) for i in range(4)] == pytest.approx([0.5e-3, 1e-3, 1.5e-3, 2e-3])
    assert lr_at(4, cfg) == pytest.approx(2e-3)
    assert lr_at(19, cfg) == pytest.approx(2e-3)


def test_train_config_keeps_legacy_positional_decay_argument():
    cfg = TrainConfig(128, 8, 1, 200, 3e-4, 0.0, 0.02, 0.25)
    assert cfg.decay_frac == pytest.approx(0.25)
    assert cfg.warmup_steps is None and cfg.lr_schedule == "wsd"
