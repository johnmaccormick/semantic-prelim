import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from config_utils import add_checkpoint_argument, add_experiment_argument, new_run_id
from generate_text_helpers import (
    PreppedTransformer,
    get_first_token_top_probabilities,
    prepare_transformer,
)
from train_transformer_helpers import build_prompt, save_generated_text
from transformer_helper import find_latest_checkpoint, resolve_device
from transformer_model import TinyTransformerLM


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate text from a saved tiny transformer checkpoint."
    )
    add_experiment_argument(parser)
    add_checkpoint_argument(parser)
    return parser.parse_args()


def compute_item_error_rate(pt : PreppedTransformer):
    item = "coin"
    top_k = 10
    prompt_text = f"The {item} is "
    prompt, prompt_text = build_prompt(
        pt.tokenizer, pt.token_ids, -1, prompt_text, pt.device
    )
    with torch.no_grad():
        top_k_probs = get_first_token_top_probabilities(
            pt.model, pt.tokenizer, prompt, top_k=top_k
        )
    for rank, (token_id, token_text, prob) in enumerate(top_k_probs, start=1):
        token_display = repr(token_text)
        print(
            f"{rank:2d}. id={token_id:<6d} prob={prob:.6f} ({prob * 100:6.2f}%) token={token_display}"
        )


def main():
    args = parse_args()
    pt: PreppedTransformer = prepare_transformer(args)

    compute_item_error_rate(pt)


if __name__ == "__main__":
    main()
