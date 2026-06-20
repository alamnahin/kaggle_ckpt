"""Tests for kaggle_ckpt. Run with: pytest -v"""
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from kaggle_ckpt import CheckpointManager, CheckpointConfig, EMA
from kaggle_ckpt.atomic_io import atomic_save, atomic_torch_load, safe_json_dump
from kaggle_ckpt.state_dict import strip_module_prefix, add_module_prefix


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


@pytest.fixture(autouse=True)
def clean_local_dir():
    local = Path("./kaggle_local")
    if local.exists():
        shutil.rmtree(local)
    yield
    if local.exists():
        shutil.rmtree(local)


def test_config_rejects_path_traversal():
    with pytest.raises(ValueError):
        CheckpointConfig("../escape")
    with pytest.raises(ValueError):
        CheckpointConfig("a/b")


def test_config_rejects_bad_mode():
    with pytest.raises(ValueError):
        CheckpointConfig("exp", mode="sideways")


def test_atomic_save_and_load(tmp_path):
    obj = {"a": 1, "b": [1, 2, 3]}
    path = tmp_path / "out.pth"
    assert atomic_save(obj, path) is True
    loaded = atomic_torch_load(path)
    assert loaded == obj
    # no leftover temp files
    assert list(tmp_path.glob("*.tmp")) == []


def test_safe_json_dump(tmp_path):
    path = tmp_path / "out.json"
    assert safe_json_dump({"x": 1.0}, path) is True
    assert path.exists()


def test_prefix_helpers():
    sd = {"layer.weight": 1}
    wrapped = add_module_prefix(sd)
    assert list(wrapped.keys()) == ["module.layer.weight"]
    unwrapped = strip_module_prefix(wrapped)
    assert unwrapped == sd


def test_ema_update_and_restore():
    model = TinyModel()
    ema = EMA(model, decay=0.9)
    original = {n: p.data.clone() for n, p in model.named_parameters()}

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)

    ema.update()
    ema.apply_shadow()
    for n, p in model.named_parameters():
        assert not torch.allclose(p.data, original[n])
    ema.restore()
    for n, p in model.named_parameters():
        assert torch.allclose(p.data, original[n] + 1.0)


def test_checkpoint_manager_save_and_load_best():
    cfg = CheckpointConfig("test_exp", monitor="val_acc", mode="max")
    ckpt = CheckpointManager(cfg)

    ckpt.save_epoch(1, {"epoch": 1, "model": {"w": 1}}, metrics={"val_acc": 0.5})
    ckpt.save_epoch(2, {"epoch": 2, "model": {"w": 2}}, metrics={"val_acc": 0.8})
    ckpt.save_epoch(3, {"epoch": 3, "model": {"w": 3}}, metrics={"val_acc": 0.3})

    best = ckpt.load_best()
    assert best["epoch"] == 2
    assert ckpt.best_epoch == 2


def test_keep_last_n_checkpoints_zero_removes_all():
    cfg = CheckpointConfig(
        "test_exp_zero",
        save_epoch_checkpoints=True,
        save_epoch_every=1,
        keep_last_n_checkpoints=0,
    )
    ckpt = CheckpointManager(cfg)
    for epoch in range(1, 4):
        ckpt.save_epoch(epoch, {"epoch": epoch}, metrics={"val_macro_f1": 0.1})

    remaining = list(ckpt.temp_dir.glob("checkpoint_epoch_*.pth"))
    assert remaining == []


def test_keep_last_n_checkpoints_retains_correct_count():
    cfg = CheckpointConfig(
        "test_exp_retain",
        save_epoch_checkpoints=True,
        save_epoch_every=1,
        keep_last_n_checkpoints=2,
    )
    ckpt = CheckpointManager(cfg)
    for epoch in range(1, 6):
        ckpt.save_epoch(epoch, {"epoch": epoch}, metrics={"val_macro_f1": 0.1})

    remaining = sorted(ckpt.temp_dir.glob("checkpoint_epoch_*.pth"))
    assert len(remaining) == 2
    assert "epoch_4" in remaining[0].name
    assert "epoch_5" in remaining[1].name


def test_copy_final_artifacts_creates_expected_files():
    cfg = CheckpointConfig("test_exp_final")
    ckpt = CheckpointManager(cfg)
    ckpt.save_epoch(1, {"epoch": 1, "model": {"w": 1}}, metrics={"val_macro_f1": 0.9})

    final_dir = ckpt.copy_final_artifacts(
        metrics={"test_acc": 0.9},
        train_log=ckpt.metrics.get_history(),
        class_names=["a", "b"],
    )
    assert (final_dir / "model" / "best_model.pth").exists()
    assert (final_dir / "metrics" / "test_results.json").exists()
    assert (final_dir / "config" / "classes.json").exists()
    assert (final_dir / "logs" / "train_log.csv").exists()
