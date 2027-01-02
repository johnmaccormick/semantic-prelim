# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Train a tokenizer for a continuous stream of text.

The tokenizer can be created in one of two modes: bpe or simple_words. 
"""

import argparse
import re
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from config_utils import add_experiment_argument, load_config

DEFAULT_VOCAB_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tokenizer artifacts.")
    add_experiment_argument(parser)
    parser.add_argument(
        "-v", "--target-vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help=f"Target vocabulary size for BPE tokenizer. Default: {DEFAULT_VOCAB_SIZE}",
    )
    return parser.parse_args()


def build_simple_words_tokenizer(stream_text: str) -> Tokenizer:
    """Build a simple word-level tokenizer from the given stream of text."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "\n": 2,
        " ": 3,
        ".": 4,
    }

    word_tokens = sorted({tok for tok in re.split(r"[ .\n]+", stream_text) if tok})
    for token in word_tokens:
        if token not in vocab:
            vocab[token] = len(vocab)

    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(r"( |\.|\n)"),
        behavior="isolated",
    )
    tokenizer.decoder = decoders.Fuse()
    return tokenizer


def build_bpe_tokenizer(input_path: Path, target_vocab_size: int) -> tuple[Tokenizer, int]:
    """Build a BPE tokenizer from the given input file."""
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(r"( |\.|\n)"),
        behavior="isolated",
    )
    tokenizer.decoder = decoders.Fuse()

    effective_vocab_size = target_vocab_size

    trainer = trainers.BpeTrainer(
        vocab_size=effective_vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]"],
    )
    tokenizer.train(files=[str(input_path)], trainer=trainer)
    return tokenizer, effective_vocab_size


def main() -> None:
    args = parse_args()

    output_dir = args.experiment_dir.resolve()
    config = load_config(output_dir / "config.json")
    tokenizer_type = config.get("tokenizer_type", "simple_words")
    if tokenizer_type not in ("bpe", "simple_words"):
        raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}")
    input_path = output_dir / "stream.txt"

    if not input_path.exists():
        msg = f"Input file not found: {input_path}."
        raise FileNotFoundError(msg)

    stream_text = input_path.read_text(encoding="utf-8")

    if tokenizer_type == "simple_words":
        tokenizer = build_simple_words_tokenizer(stream_text)
        tokenizer.model.save(str(output_dir))
        effective_vocab_size = tokenizer.get_vocab_size()
    else:
        tokenizer, effective_vocab_size = build_bpe_tokenizer(input_path, args.target_vocab_size)
        tokenizer.model.save(str(output_dir))

    tokenizer.save(str(output_dir / "tokenizer.json"))

    encoded = tokenizer.encode(stream_text)

    sample_report = [
        "mode: continuous_stream",
        f"tokenizer_type: {tokenizer_type}",
        f"input_chars: {len(stream_text)}",
        f"token_count: {len(encoded.ids)}",
        f"first_30_tokens: {encoded.tokens[:30]}",
        f"first_30_ids: {encoded.ids[:30]}",
    ]
    (output_dir / "sample_encoding.txt").write_text(
        "\n".join(sample_report) + "\n", encoding="utf-8"
    )

    print("Tokenizer trained.")
    print(f"Input: {input_path}")
    print(f"Tokenizer type: {tokenizer_type}")
    print(f"Configured vocab size: {effective_vocab_size}")
    print(f"Artifacts written to: {output_dir}")
    if tokenizer_type == "bpe":
        print("Files: vocab.json, merges.txt, tokenizer.json, sample_encoding.txt")
    else:
        print("Files: vocab.json, tokenizer.json, sample_encoding.txt")


if __name__ == "__main__":
    main()
