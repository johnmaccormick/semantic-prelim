# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""
Encode a continuous stream of text into token IDs.
"""

import argparse
import hashlib
import json
import struct

from tokenizers import Tokenizer

from config_utils import add_experiment_argument, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode stream text into token IDs.")
    add_experiment_argument(parser)
    return parser.parse_args()


def choose_dtype(vocab_size: int) -> tuple[str, str]:
    if vocab_size <= 65535:
        return "uint16", "<H"
    return "uint32", "<I"


def main() -> None:
    args = parse_args()
    output_dir = args.experiment_dir.resolve()
    config = load_config(output_dir / "config.json")
    tokenizer_type = config.get("tokenizer_type", "simple_words")
    input_path = output_dir / "stream.txt"
    tokenizer_path = output_dir / "tokenizer.json"
    output_bin_path = output_dir / "stream_ids.bin"
    output_meta_path = output_dir / "stream_ids_meta.json"
    sanity_report_path = output_dir / "sanity_check.txt"

    if not input_path.exists():
        raise FileNotFoundError(f"Input text file not found: {input_path}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    stream_text = input_path.read_text(encoding="utf-8")
    encoded = tokenizer.encode(stream_text)
    token_ids = encoded.ids

    vocab_size = tokenizer.get_vocab_size()
    
    dtype_name, pack_fmt = serialize_token_ids(output_bin_path, token_ids, vocab_size)

    preview_tokens = min(80, len(token_ids))
    prefix_ids = token_ids[:preview_tokens]
    decoded_prefix = tokenizer.decode(prefix_ids, skip_special_tokens=False)
    source_prefix = stream_text[: len(decoded_prefix)]
    prefix_exact_match = decoded_prefix == source_prefix
    normalized_decoded = "".join(decoded_prefix.split())
    normalized_source = "".join(source_prefix.split())
    prefix_match_ignoring_whitespace = normalized_decoded == normalized_source
    reencoded_prefix_ids = tokenizer.encode(decoded_prefix).ids
    prefix_ids_roundtrip_match = reencoded_prefix_ids == prefix_ids
    decoded_full = tokenizer.decode(token_ids, skip_special_tokens=False)
    full_stream_exact_match = decoded_full == stream_text

    metadata = {
        "input_text_path": str(input_path),
        "tokenizer_type": tokenizer_type,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "output_bin_path": str(output_bin_path),
        "token_count": len(token_ids),
        "vocab_size": vocab_size,
        "dtype": dtype_name,
        "endianness": "little",
        "bytes_per_id": struct.calcsize(pack_fmt),
        "total_bytes": len(token_ids) * struct.calcsize(pack_fmt),
        "continuous_stream_mode": True,
    }
    output_meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    sanity_report = [
        f"preview_token_count: {preview_tokens}",
        f"prefix_exact_match: {prefix_exact_match}",
        f"prefix_match_ignoring_whitespace: {prefix_match_ignoring_whitespace}",
        f"prefix_ids_roundtrip_match: {prefix_ids_roundtrip_match}",
        f"full_stream_exact_match: {full_stream_exact_match}",
        f"decoded_prefix: {decoded_prefix}",
        f"source_prefix: {source_prefix}",
    ]
    sanity_report_path.write_text("\n".join(sanity_report) + "\n", encoding="utf-8")

    print("Continuous stream encoding complete.")
    print(f"Input text file: {input_path}")
    print(f"Tokenizer type: {tokenizer_type}")
    print(f"Token count: {len(token_ids)}")
    print(f"Dtype: {dtype_name}")
    print(f"Wrote: {output_bin_path}")
    print(f"Wrote: {output_meta_path}")
    print(f"Wrote: {sanity_report_path}")

def serialize_token_ids(output_bin_path, token_ids, vocab_size):
    """Serialize token IDs to a binary file with the appropriate data type."""
    dtype_name, pack_fmt = choose_dtype(vocab_size)
    with output_bin_path.open("wb") as f:
        for token_id in token_ids:
            f.write(struct.pack(pack_fmt, token_id))
    return dtype_name,pack_fmt


if __name__ == "__main__":
    main()
