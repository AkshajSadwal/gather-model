"""Read owner-provisioned PyTorch checkpoint bundles using the tensor-only loader."""
from __future__ import annotations

import hashlib
import hmac
import pickle
import re
from pathlib import Path

import torch


def load_checkpoint(path, *, map_location="cpu", expected_sha256: str | None = None) -> dict:
    # A matching digest verifies identity against the supplied manifest, not its provenance.
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
    ):
        raise ValueError("Artifact manifest must contain a valid lowercase SHA-256 digest.")
    path = Path(path)
    with path.open("rb") as source:
        if expected_sha256 is not None:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
            if not hmac.compare_digest(actual, expected_sha256):
                raise ValueError("Checkpoint SHA-256 does not match its artifact manifest.")
            source.seek(0)
        try:
            checkpoint = torch.load(source, map_location=map_location, weights_only=True)
        except (pickle.UnpicklingError, EOFError, RuntimeError, ValueError, TypeError) as exc:
            raise ValueError("Unsupported or unreadable tensor checkpoint. Provision a trusted compatible bundle.") from exc
    state = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or not state or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError("Checkpoint must contain a nonempty model_state_dict of named tensors.")
    return checkpoint
