import io
import pickle
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
train = pytest.importorskip("train", reason="requires the dion[train] extra")


def test_resume_distributed_checkpoint(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(2)).sum().backward()
    optimizer.step()
    loader = Mock()
    loader.state_dict.return_value = {"position": 24}
    manager = train.CheckpointManager(tmp_path, model, optimizer, loader, loader, "run")
    manager.step = 4
    weight = model.weight.detach().clone()
    train.dcp.save(manager._get_state_dict(), checkpoint_id=tmp_path / "checkpoint")

    monkeypatch.setattr(train.dist, "barrier", lambda: None)
    model.weight.detach().zero_()
    loader.state_dict.return_value = {"position": 0}
    manager.step = manager.wandb_id = None
    manager.load()

    torch.testing.assert_close(model.weight, weight)
    loader.load_state_dict.assert_called_with({"position": 24})
    assert (manager.step, manager.wandb_id) == (4, "run")


def test_resume_rejects_linked_shard(tmp_path):
    train.dcp.save({"step": 1}, checkpoint_id=tmp_path)
    shard = next(tmp_path.glob("*.distcp"))
    shard.symlink_to(shard.rename(tmp_path / "other"))
    with pytest.raises(ValueError, match="local checkpoint shard"):
        train._CheckpointReader(tmp_path).read_metadata()


def test_index_rejects_unrelated_python_types(tmp_path):
    (tmp_path / ".metadata").write_bytes(pickle.dumps(date.today()))
    with pytest.raises(pickle.UnpicklingError, match="Unsupported checkpoint"):
        train._CheckpointReader(tmp_path).read_metadata()


def test_non_tensor_state_is_weights_only():
    planner = train._CheckpointPlanner()
    state = {"step": 0}
    planner.set_up_planner(state)
    item = SimpleNamespace(dest_index=SimpleNamespace(fqn="step"))
    data = io.BytesIO()
    torch.save(date.today(), data)
    data.seek(0)
    with pytest.raises(pickle.UnpicklingError):
        planner.load_bytes(item, data)
    assert state["step"] == 0
