# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Run the default experiment with several seeds and summarize correctness."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from config_utils import (
    DEFAULT_EXPERIMENT_DIR,
    PROJECT_ROOT,
    load_config,
)

DEFAULT_SEEDS = [1234, 1235, 1236, 1237, 1238]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-e",
        "--experiment-dir",
        type=Path,
        default=DEFAULT_EXPERIMENT_DIR,
        help=f"Experiment directory. Default: {DEFAULT_EXPERIMENT_DIR}",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Random seeds to run. Default: 1234 1235 1236 1237 1238",
    )
    return parser.parse_args()


def set_config_seed(experiment_dir: Path, seed: int) -> None:
    config_path = experiment_dir / "config.json"
    config = load_config(config_path)
    config["seed"] = seed
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def run_pipeline(experiment_dir: Path) -> None:
    for script in ("build_token_ids.py", "train_transformer.py"):
        command = [
            sys.executable,
            str(PROJECT_ROOT / script),
            "--experiment-dir",
            str(experiment_dir),
        ]
        import subprocess

        subprocess.run(command, check=True)


def evaluate_checkpoint(experiment_dir: Path, checkpoint: Path):
    """Evaluate the given checkpoint and return a dictionary of object results."""
    import compute_correctness_prob
    from generate_text_helpers import prepare_transformer

    compute_correctness_prob.VERBOSE = False
    args = SimpleNamespace(
        experiment_dir=experiment_dir,
        checkpoint=str(checkpoint),
        device=None,
    )
    pt = prepare_transformer(args)
    return compute_correctness_prob.compute_correctness_probs(pt, args)


def average_object_probability(object_results: dict[str, dict[str, float]]) -> float:
    probabilities = [
        result["correct_probability"]
        for result in object_results.values()
    ]
    return sum(probabilities) / len(probabilities) if probabilities else 0.0


def summarize_runs(run_results: list[dict[str, object]]) -> dict[str, object]:
    """Summarize the results of multiple runs with different seeds."""
    averages = [
        float(run["average_correct_probability"]) # type: ignore
        for run in run_results
    ]

    object_names = {
        object_name
        for run in run_results
        for object_name in run["object_results"] # type: ignore
    }
    object_averages = {}
    for object_name in sorted(object_names):
        probabilities = [
            float(run["object_results"][object_name]["correct_probability"]) # type: ignore
            for run in run_results
            if object_name in run["object_results"]
        ]
        object_averages[object_name] = (
            sum(probabilities) / len(probabilities)
            if probabilities
            else 0.0
        )

    return {
        "runs": run_results,
        "average_correct_probability_across_seeds": (
            sum(averages) / len(averages) if averages else 0.0
        ),
        "object_average_correct_probabilities": object_averages,
    }


def write_results(experiment_dir: Path, summary: dict[str, object]) -> None:
    """Write the results to JSON and CSV files."""
    json_path = experiment_dir / "seed_variability_results.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    csv_path = experiment_dir / "seed_variability_results.csv"
    object_names = sorted(summary["object_average_correct_probabilities"]) # type: ignore
    fieldnames = ["seed", "average_correct_probability"] + [
        f"{object_name}_correct_probability"
        for object_name in object_names
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for run in summary["runs"]: # type: ignore
            row = {
                "seed": run["seed"],
                "average_correct_probability": run["average_correct_probability"],
            }
            for object_name in object_names:
                row[f"{object_name}_correct_probability"] = (
                    run["object_results"][object_name]["correct_probability"]
                )
            writer.writerow(row)

    print(f"Wrote seed variability JSON: {json_path}")
    print(f"Wrote seed variability CSV: {csv_path}")


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")

    seeds = list(dict.fromkeys(args.seeds))
    if not seeds:
        raise ValueError("At least one seed is required.")

    config_path = experiment_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    from transformer_helper import find_latest_checkpoint

    run_results = []
    original_config_seed = load_config(config_path).get("seed", None)
    for seed in seeds:
        print(f"\nRunning seed {seed}")
        set_config_seed(experiment_dir, seed)

        existing_checkpoints = set(experiment_dir.glob("model-*.pt"))
        run_pipeline(experiment_dir)
        new_checkpoints = set(experiment_dir.glob("model-*.pt")) - existing_checkpoints
        checkpoint = (
            max(new_checkpoints, key=lambda path: path.stat().st_mtime)
            if new_checkpoints
            else find_latest_checkpoint(experiment_dir)
        )

        object_results = evaluate_checkpoint(experiment_dir, checkpoint)
        average_correct_probability = average_object_probability(object_results)
        run_results.append({
            "seed": seed,
            "checkpoint": str(checkpoint),
            "average_correct_probability": average_correct_probability,
            "object_results": object_results,
        })
        print(
            f"Seed {seed} average correct probability: "
            f"{average_correct_probability:.6f}"
        )

    summary = summarize_runs(run_results)
    write_results(experiment_dir, summary)
    overall_average = summary["average_correct_probability_across_seeds"]
    print(
        "\nAverage correct probability across seeds: "
        f"{overall_average:.6f}"
    )
    # restore seed in config.json to original value
    if original_config_seed is not None:
        set_config_seed(experiment_dir, original_config_seed)


if __name__ == "__main__":
    main()
