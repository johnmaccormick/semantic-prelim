# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Helper functions for working with transformer models."""

from __future__ import annotations

import json
from array import array
from pathlib import Path

import torch



def resolve_device(device_setting: str | None) -> str:
    """Resolve the device to use for training."""
    if device_setting is None:
        device_setting = "auto"
    normalized = device_setting.strip().lower()
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cuda" and not torch.cuda.is_available():
        print("Requested device 'cuda' is unavailable. Falling back to cpu.")
        return "cpu"
    return normalized

def resolve_data_paths(
    experiment_dir: Path,
) -> tuple[Path, Path, Path]:
    """Resolve the flat data paths for an experiment."""
    ids_bin_path = experiment_dir / "stream_ids.bin"
    meta_path = experiment_dir / "stream_ids_meta.json"
    tokenizer_json_path = experiment_dir / "tokenizer.json"
    return ids_bin_path, meta_path, tokenizer_json_path


def load_token_ids(ids_path: Path, meta_path: Path) -> torch.Tensor:
    """Load token IDs from a binary file and return them as a PyTorch tensor."""
    if not ids_path.exists():
        raise FileNotFoundError(f"Token ID file not found: {ids_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    dtype_name = metadata["dtype"]

    if dtype_name == "uint16":
        arr = array("H")
    elif dtype_name == "uint32":
        arr = array("I")
    else:
        raise ValueError(f"Unsupported dtype in metadata: {dtype_name}")

    with ids_path.open("rb") as file_obj:
        arr.frombytes(file_obj.read())

    return torch.tensor(arr, dtype=torch.long)


def find_latest_checkpoint(experiment_dir: Path) -> Path:
    """Find the latest timestamped checkpoint in an experiment directory."""
    if not experiment_dir.exists():
        raise FileNotFoundError(
            f"Experiment directory not found: {experiment_dir}."
        )
    checkpoints = sorted(experiment_dir.glob("model-*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No model checkpoint found in {experiment_dir}.")
    return checkpoints[-1]