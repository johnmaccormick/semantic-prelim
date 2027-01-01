"""Generate text from a saved tiny transformer checkpoint."""

from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from config_utils import add_experiment_argument, new_run_id
from generate_text_helpers import (
    DEFAULT_MAX_NEW_TOKENS,
    PreppedTransformer,
    get_first_token_top_probabilities,
    prepare_transformer,
)
from train_transformer_helpers import build_prompt, save_generated_text



def generate_text_from_prompt(args, model, tokenizer, prompt, max_new_tokens):
    """Generate text from a prompt using the given model and tokenizer."""
    with torch.no_grad():
        first_token_top10 = None
        if args.show_first_token_top10 and max_new_tokens > 0:
            first_token_top10 = get_first_token_top_probabilities(
                model, tokenizer, prompt, top_k=10
            )

        generated = model.generate(prompt, max_new_tokens=max_new_tokens)

        generated_ids = generated[0].tolist()
        if args.token_separator == "":
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
        else:
            generated_text = args.token_separator.join(
                tokenizer.decode([tid], skip_special_tokens=False)
                for tid in generated_ids
            )
    return generated_text, first_token_top10






def save_and_report_generation(
    args,
    checkpoint_path,
    device,
    tokenizer_type,
    prompt_text,
    generated_text,
    first_token_top10,
):
    """Save the generated text and report the generation results."""
    # Print summary
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Tokenizer type: {tokenizer_type}")
    print(f"Prompt (first 100 chars): {prompt_text[:100]}")
    if first_token_top10:
        print("\nTop 10 next-token probabilities for the first generated token:")
        for rank, (token_id, token_text, prob) in enumerate(first_token_top10, start=1):
            token_display = repr(token_text)
            print(
                f"{rank:2d}. id={token_id:<6d} prob={prob:.6f} ({prob * 100:6.2f}%) token={token_display}"
            )
    print("\nGenerated sample:\n")
    print(generated_text)

    # Save generated text to file
    output_path = args.experiment_dir.resolve() / f"generated_sample-{new_run_id()}.txt"
    save_generated_text(
        output_path,
        checkpoint_path,
        str(device),
        tokenizer_type,
        prompt_text,
        generated_text,
    )
    print(f"\nSaved generated sample: {output_path}")




def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate text from a saved tiny transformer checkpoint."
    )
    add_experiment_argument(parser)
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Path to checkpoint file. Defaults to the latest in the experiment.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Prompt text. If omitted, uses the first token from training stream.",
    )
    parser.add_argument(
        "-n",
        "--max-new-tokens",
        type=int,
        default=None,
        help=f"Number of new tokens to generate. Defaults to {DEFAULT_MAX_NEW_TOKENS}.",
    )
    parser.add_argument(
        "-d", "--device", default="auto", help="Device to use: auto, cpu, or cuda."
    )
    parser.add_argument(
        "-s",
        "--token-separator",
        default="",
        help="Separator to insert between each token in the output (e.g. '|'). "
        "If omitted, tokens are decoded as a single sequence.",
    )
    parser.add_argument(
        "-S",
        "--show-first-token-top10",
        action="store_true",
        help="Print the top 10 token probabilities for the first generated token.",
    )
    return parser.parse_args()




def main() -> None:
    args = parse_args()

    pt: PreppedTransformer = prepare_transformer(args)

    generated_text, first_token_top10 = generate_text_from_prompt(
        args, pt.model, pt.tokenizer, pt.prompt, pt.max_new_tokens
    )

    save_and_report_generation(
        args,
        pt.checkpoint_path,
        pt.device,
        pt.tokenizer_type,
        pt.prompt_text,
        generated_text,
        first_token_top10,
    )




if __name__ == "__main__":
    main()
