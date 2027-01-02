# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Compute the correctness probabilities for each object in the experiment."""
import argparse

import torch

from config_utils import (
    add_checkpoint_argument,
    add_experiment_argument,
    load_config,
)
from generate_text_helpers import (
    PreppedTransformer,
    get_first_token_top_probabilities,
    prepare_transformer,
)
from item_data_utils import (
    calculate_object_probabilities,
    parse_csv_to_item_data,
)
from train_transformer_helpers import build_prompt

VERBOSE = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate text from a saved tiny transformer checkpoint."
    )
    add_experiment_argument(parser)
    add_checkpoint_argument(parser)
    return parser.parse_args()


def compute_correctness_probs(pt: PreppedTransformer, args=None):
    """Compute the correctness probabilities for each object in the experiment."""
    if args is None:
        args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    config = load_config(experiment_dir / "config.json")
    csv_setting = config.get("data", {}).get("csv_path")
    if not isinstance(csv_setting, str) or not csv_setting:
        raise ValueError("Experiment config must specify data.csv_path.")
    _, items, _, _ = parse_csv_to_item_data(args, experiment_dir, config, csv_setting)

    # Example of items list:
    # [
    #     {"object": "coin", "color": "silver", "shape": "round"},
    #     {"object": "book", "color": "blue", "shape": "rectangular"},
    #     {"object": "marble", "color": "green", "shape": "round"},
    # ]

    # Make a dictionary mapping each object to a set of its attribute values
    item_attribute_values = {
        item["object"]: {v for k, v in item.items() if k != "object"} for item in items
    }
    # Example of item_attribute_values:
    # {
    #     "coin": {"silver", "round"},
    #     "book": {"blue", "rectangular"},
    #     "marble": {"green", "round"},
    # }

    top_k = 10
    object_results = {}
    for object_ in item_attribute_values:  # noqa: PLC0206
        if VERBOSE:
            print(f"Computing correctness probabilities for object: {object_}")
        prompt_text = f"The {object_} is "
        prompt, prompt_text = build_prompt(
            pt.tokenizer, pt.token_ids, -1, prompt_text, pt.device
        )
        with torch.no_grad():
            top_k_probs = get_first_token_top_probabilities(
                pt.model, pt.tokenizer, prompt, top_k=top_k
            )

        object_results[object_] = calculate_object_probabilities(
            item_attribute_values[object_],
            top_k_probs,
        )
        if VERBOSE:
            print(
                f"Correctness probability for {object_}: "
                f"{object_results[object_]['correct_probability']:.6f}"
            )
            print(
                f"Minimum correctness probability for {object_}: "
                f"{object_results[object_]['minimum_correct_probability']:.6f}"
            )

    return object_results


# For debugging
def print_ranked_token_probs(top_k_probs):
    for rank, (token_id, token_text, prob) in enumerate(top_k_probs, start=1):
        token_display = repr(token_text)
        print(
            f"{rank:2d}. id={token_id:<6d} prob={prob:.6f} ({prob * 100:6.2f}%) token={token_display}"
        )


def main():
    args = parse_args()
    pt: PreppedTransformer = prepare_transformer(args)
    object_results = compute_correctness_probs(pt, args)
    avg_correct_prob = (
        sum(result["correct_probability"] for result in object_results.values())
        / len(object_results)
        if object_results
        else 0
    )
    min_correct_prob = (
        min(result["minimum_correct_probability"] for result in object_results.values())
        if object_results
        else 0
    )

    print(f"Average correctness probability: {avg_correct_prob:.6f}")
    print(f"Minimum correctness probability: {min_correct_prob:.6f}")


if __name__ == "__main__":
    main()
