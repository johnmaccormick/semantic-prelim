# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Utilities for loading item metadata CSV files."""

import csv
from pathlib import Path
from typing import Any


def parse_csv_to_item_data(
    args: Any,
    experiment_dir: str | Path,
    config: dict[str, Any],
    csv_setting: str,
) -> tuple[int, list[dict[str, str]], dict[str, list[str]], list[str]]:
    """Load items and derive the values and attributes used to generate text."""
    experiment_path = Path(experiment_dir)
    csv_path = (experiment_path / csv_setting).resolve()
    seed = getattr(args, "seed", None)
    seed = seed if seed is not None else int(config.get("seed", 1234))

    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        items = list(reader)

    if not items:
        raise ValueError(f"Item CSV has no data rows: {csv_path}")

    # Example of items list:
    # [
    #     {"object": "coin", "color": "silver", "shape": "round"},
    #     {"object": "book", "color": "blue", "shape": "rectangular"},
    #     {"object": "marble", "color": "green", "shape": "round"},
    # ]

    attribute_values = {key: set() for key in items[0]}
    for item in items:
        for key, value in item.items():
            attribute_values[key].add(value)

    # print(f"Unique values in each column:\n{attribute_values}")
    # print(f"Items read from CSV:\n{items}")

    attribute_value_lists = {
        key: sorted(values)
        for key, values in attribute_values.items()
    }

    attributes = [item for item in items[0] if item != "object"]
    print(f"Attributes available for selection: {attributes}")
    return seed, items, attribute_value_lists, attributes


def calculate_object_probabilities(correct_values: set[str], top_k_probs):
    """Sum matching top-k probability and find the smallest matching probability."""
    matching_probs = [
        prob
        for _, token_text, prob in top_k_probs
        if token_text.strip() in correct_values
    ]
    return {
        "correct_probability": sum(matching_probs),
        "minimum_correct_probability": min(matching_probs, default=0.0),
    }
