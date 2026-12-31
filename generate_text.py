"""Generate text from a saved tiny transformer checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from student_checks import IncompleteTodoError
from config_utils import add_experiment_argument, new_run_id
from transformer_helper import find_latest_checkpoint, resolve_device
from transformer_model import TinyTransformerLM
from train_transformer_helpers import build_prompt, save_generated_text


DEFAULT_MAX_NEW_TOKENS = 50


def get_first_token_top_probabilities(model, tokenizer, prompt, top_k=10):
    """Get the top probabilities for the first token in the prompt."""
    ctx_tokens = prompt[:, -model.block_size:]

    # @SOLUTION_START
    logits, _ = model(ctx_tokens)
    next_token_logits = logits[:, -1, :]
    # @SOLUTION_END
    # @STUDENT_START
    # # TODO: Replace the right hand side of the assignment statement to
    # # compute logits from ctx_tokens.
    # logits, _ = None, None
    # raise IncompleteTodoError() # delete this line when you implement the TODO above
    # # TODO: Replace the right hand side of the assignment statement to
    # # extract the logits for the next token from the logits tensor.
    # # The logits tensor has shape (batch_size, sequence_length, vocab_size),
    # # and you want to extract the logits for the last token
    # # in the sequence. The resulting next_token_logits tensor should have
    # # shape (batch_size, vocab_size).
    # next_token_logits = None
    # raise IncompleteTodoError() # delete this line when you implement the TODO above
    # @STUDENT_END

    probs = torch.softmax(next_token_logits, dim=-1)
    k = min(int(top_k), int(probs.shape[-1]))
    top_probs, top_ids = torch.topk(probs, k=k, dim=-1)

    rows = []
    for token_id, prob in zip(top_ids[0].tolist(), top_probs[0].tolist()):
        token_text = tokenizer.decode(
            [int(token_id)], skip_special_tokens=False)
        rows.append((int(token_id), token_text, float(prob)))
    return rows


def generate_text_from_prompt(args, model, tokenizer, prompt, max_new_tokens):
    """Generate text from a prompt using the given model and tokenizer."""
    with torch.no_grad():
        first_token_top10 = None
        if args.show_first_token_top10 and max_new_tokens > 0:
            first_token_top10 = get_first_token_top_probabilities(
                model, tokenizer, prompt, top_k=10)

        # @SOLUTION_START
        generated = model.generate(prompt, max_new_tokens=max_new_tokens)
        # @SOLUTION_END
        # @STUDENT_START
        # # TODO: Replace the right hand side of the assignment statement with code
        # # that will generate new tokens from the model, starting with the prompt
        # # and producing at most max_new_tokens tokens.
        # generated = []  # Replace this line
        # raise IncompleteTodoError() # delete this line when you implement the TODO above
        # @STUDENT_END

        generated_ids = generated[0].tolist()
        if args.token_separator == "":
            generated_text = tokenizer.decode(
                generated_ids, skip_special_tokens=False)
        else:
            generated_text = args.token_separator.join(
                tokenizer.decode([tid], skip_special_tokens=False)
                for tid in generated_ids
            )
    return generated_text, first_token_top10


def setup_tokenizer_and_prompt(args, device, config, checkpoint):
    """Set up the tokenizer and prompt from the checkpoint."""
    if "tokenizer_json" not in checkpoint or "token_ids" not in checkpoint:
        raise ValueError("Checkpoint does not contain its tokenizer and training token IDs.")
    tokenizer = Tokenizer.from_str(checkpoint["tokenizer_json"])
    token_ids = checkpoint["token_ids"]
    prompt_length = int(config.get("generation", {}).get("prompt_length", 1))
    prompt_text = args.prompt
    prompt, prompt_text = build_prompt(
        tokenizer, token_ids, prompt_length, prompt_text, device)

    generation_cfg = dict(config.get("generation", {}))
    max_new_tokens = int(args.max_new_tokens) if args.max_new_tokens is not None else int(
        generation_cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    return tokenizer, prompt_text, prompt, max_new_tokens


def build_and_load_model(device, checkpoint, config, vocab_size):
    """Build and load the TinyTransformer languagemodel."""
    model_cfg = dict(config.get("model", {}))
    model = TinyTransformerLM(
        vocab_size=vocab_size,
        block_size=int(model_cfg.get("block_size", 32)),
        n_layers=int(model_cfg.get("n_layers", 2)),
        n_heads=int(model_cfg.get("n_heads", 2)),
        n_embd=int(model_cfg.get("n_embd", 64)),
        mlp_multiplier=int(model_cfg.get("mlp_multiplier", 4)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def save_and_report_generation(args, checkpoint_path, device, tokenizer_type, prompt_text, generated_text, first_token_top10):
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
                f"{rank:2d}. id={token_id:<6d} prob={prob:.6f} ({prob * 100:6.2f}%) token={token_display}")
    print("\nGenerated sample:\n")
    print(generated_text)

    # Save generated text to file
    output_path = args.experiment_dir.resolve() / f"generated_sample-{new_run_id()}.txt"
    save_generated_text(output_path, checkpoint_path, str(
        device), tokenizer_type, prompt_text, generated_text)
    print(f"\nSaved generated sample: {output_path}")


def load_checkpoint_and_config(args):
    """Load the checkpoint and config from the command line arguments."""
    checkpoint_path = Path(args.checkpoint) if args.checkpoint is not None else find_latest_checkpoint(
        args.experiment_dir.resolve())
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint file not found: {checkpoint_path}")

    # Load checkpoint + config
    device = resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = dict(checkpoint.get("config", {}))
    return checkpoint_path, device, checkpoint, config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate text from a saved tiny transformer checkpoint.")
    add_experiment_argument(parser)
    parser.add_argument("-c", "--checkpoint", default=None,
                        help="Path to checkpoint file. Defaults to the latest in the experiment.")
    parser.add_argument("-p", "--prompt", default=None,
                        help="Prompt text. If omitted, uses the first token from training stream.")
    parser.add_argument("-n", "--max-new-tokens", type=int, default=None,
                        help=f"Number of new tokens to generate. Defaults to {DEFAULT_MAX_NEW_TOKENS}.")
    parser.add_argument("-d", "--device", default="auto",
                        help="Device to use: auto, cpu, or cuda.")
    parser.add_argument("-s", "--token-separator", default="",
                        help="Separator to insert between each token in the output (e.g. '|'). "
                             "If omitted, tokens are decoded as a single sequence.")
    parser.add_argument("-S", "--show-first-token-top10", action="store_true",
                        help="Print the top 10 token probabilities for the first generated token.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path, device, checkpoint, config = load_checkpoint_and_config(
        args)

    tokenizer_type = str(checkpoint["tokenizer_type"])
    vocab_size = int(checkpoint["vocab_size"])

    model = build_and_load_model(device, checkpoint, config, vocab_size)
    model.eval()

    tokenizer, prompt_text, prompt, max_new_tokens = setup_tokenizer_and_prompt(
        args, device, config, checkpoint)

    generated_text, first_token_top10 = generate_text_from_prompt(
        args, model, tokenizer, prompt, max_new_tokens)

    save_and_report_generation(
        args, checkpoint_path, device, tokenizer_type, prompt_text, generated_text, first_token_top10)


if __name__ == "__main__":
    main()
