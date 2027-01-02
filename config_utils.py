# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Utility functions for managing experiment configurations and run files."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT_DIR = PROJECT_ROOT / "data" / "default-expt"


def add_experiment_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-e", "--experiment-dir",
        type=Path,
        default=DEFAULT_EXPERIMENT_DIR,
        help=f"Experiment directory. Default: {DEFAULT_EXPERIMENT_DIR}",
    )

def add_checkpoint_argument(parser):
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Path to checkpoint file. Defaults to the latest in the experiment.",
    )


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load experiment configuration from JSON."""
    resolved_path = Path(config_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Config file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Config file is not a file: {resolved_path}")
    with resolved_path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def new_run_id() -> str:
    """Create a timestamped identifier for files belonging to a run."""
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S-%f")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def save_config_copy(config: dict[str, Any], output_path: Path) -> None:
    """Persist the exact config used for a run."""
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(config, file_obj, indent=2)
        file_obj.write("\n")


def save_metrics_report(metrics: dict[str, float], experiment_dir: Path) -> None:
    """Write core regression metrics to the experiment directory."""
    with (experiment_dir / "metrics.txt").open("w", encoding="utf-8") as file_obj:
        file_obj.write("Validation diagnostics (regression):\n")
        file_obj.write(f"MAE: {metrics['mae']:.6f}\n")
        file_obj.write(f"MSE: {metrics['mse']:.6f}\n")
        file_obj.write(f"RMSE: {metrics['rmse']:.6f}\n")
        file_obj.write(f"R^2: {metrics['r2']:.6f}\n")
        file_obj.write(f"Pearson r: {metrics['pearson_r']:.6f}\n")
