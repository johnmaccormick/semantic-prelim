# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from train_transformer_helpers import build_prompt
from transformer_helper import find_latest_checkpoint, resolve_device
from transformer_model import TinyTransformerLM

DEFAULT_MAX_NEW_TOKENS = 50


@dataclass(frozen=True)
class PreppedTransformer:
    checkpoint_path: Path
    device: str
    tokenizer_type: str
    model: TinyTransformerLM
    tokenizer: Tokenizer
    prompt_text: str
    prompt: torch.Tensor
    max_new_tokens: int
    token_ids: torch.Tensor


def load_checkpoint_and_config(args):
    """Load the checkpoint and config from the command line arguments."""
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else find_latest_checkpoint(args.experiment_dir.resolve())
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    # Load checkpoint + config
    # guard against args not having a device attribute (e.g., when called from compute_error_rate.py)
    if not hasattr(args, "device"):
        args.device = None
    device = resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = dict(checkpoint.get("config", {}))
    return checkpoint_path, device, checkpoint, config


def prepare_transformer(args) -> PreppedTransformer:
    checkpoint_path, device, checkpoint, config = load_checkpoint_and_config(args)

    tokenizer_type = str(checkpoint["tokenizer_type"])
    vocab_size = int(checkpoint["vocab_size"])

    model = build_and_load_model(device, checkpoint, config, vocab_size)
    model.eval()

    tokenizer, prompt_text, prompt, max_new_tokens = setup_tokenizer_and_prompt(
        args, device, config, checkpoint
    )

    if "token_ids" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain its training token IDs. Cannot prepare transformer."
        )
    token_ids = checkpoint["token_ids"]

    return PreppedTransformer(
        checkpoint_path=checkpoint_path,
        device=device,
        tokenizer_type=tokenizer_type,
        model=model,
        tokenizer=tokenizer,
        prompt_text=prompt_text,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        token_ids=token_ids,
    )


def setup_tokenizer_and_prompt(args, device, config, checkpoint):
    """Set up the tokenizer and prompt from the checkpoint."""
    if "tokenizer_json" not in checkpoint or "token_ids" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain its tokenizer and training token IDs."
        )
    tokenizer = Tokenizer.from_str(checkpoint["tokenizer_json"])
    token_ids = checkpoint["token_ids"]
    prompt_length = int(config.get("generation", {}).get("prompt_length", 1))
    prompt_text = args.prompt if hasattr(args, "prompt") else None
    prompt, prompt_text = build_prompt(
        tokenizer, token_ids, prompt_length, prompt_text, device
    )

    generation_cfg = dict(config.get("generation", {}))
    max_new_tokens = (
        int(args.max_new_tokens)
        if hasattr(args, "max_new_tokens") and args.max_new_tokens is not None
        else int(generation_cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    )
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


def get_first_token_top_probabilities(model, tokenizer, prompt, top_k=10):
    """Get the top probabilities for the first token in the prompt."""
    ctx_tokens = prompt[:, -model.block_size :]

    logits, _ = model(ctx_tokens)
    next_token_logits = logits[:, -1, :]

    probs = torch.softmax(next_token_logits, dim=-1)
    k = min(int(top_k), int(probs.shape[-1]))
    top_probs, top_ids = torch.topk(probs, k=k, dim=-1)

    rows = []
    for token_id, prob in zip(top_ids[0].tolist(), top_probs[0].tolist()):
        token_text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
        rows.append((int(token_id), token_text, float(prob)))
    return rows
