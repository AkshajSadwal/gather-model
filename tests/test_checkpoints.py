import hashlib
from unittest.mock import patch

import pytest
import torch

from common.checkpoints import load_checkpoint


def test_verified_tensor_checkpoint_and_bad_digest(tmp_path):
    file = tmp_path / "weights.pt"
    torch.save({"model_state_dict": {"weight": torch.zeros(2)}, "epoch": 2}, file)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert load_checkpoint(file, expected_sha256=digest)["model_state_dict"]["weight"].shape == (2,)
    with patch("common.checkpoints.torch.load") as mock:
        with pytest.raises(ValueError, match="SHA-256"):
            load_checkpoint(file, expected_sha256="0" * 64)
        with pytest.raises(ValueError, match="valid lowercase SHA-256"):
            load_checkpoint(file, expected_sha256="")
        mock.assert_not_called()


def test_checkpoint_format_failures_never_retry_with_pickle(tmp_path):
    file = tmp_path / "old.pt"
    file.write_bytes(b"invalid archive")
    with pytest.raises(ValueError, match="tensor checkpoint"):
        load_checkpoint(file)
    torch.save({"model_state_dict": {"weight": [1, 2]}}, file)
    with pytest.raises(ValueError, match="named tensors"):
        load_checkpoint(file)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")
