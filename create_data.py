# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Create a data stream for training.

Reads a CSV file whose first few lines might be something like:

object,shape,color,material,size
coin,circular,silver,metal,small
book,rectangular,blue,paper,medium

Generates a stream of sentences like:

The coin is circular.
The book is paper.
The coin is metal.

Optionally, the datastream may include negative statements such as:

The coin isnt rectangular.
The book isnt silver.
The coin isnt paper.

(We deliberately use "isnt" instead of "isn't" to avoid quotation mark issues.)

Regular expressions may be used to prevent sentences from being included in the stream. For example, a regex like "marble.*rectangular" would exclude any sentence that mentions a marble object and the rectangular attribute value.

The intention is that the stream of sentences will be used as a training stream
for a transformer model, after suitable tokenization.
"""

import argparse
import re

from config_utils import add_experiment_argument, load_config
from item_data_utils import parse_csv_to_item_data
from seed_utils import make_rng

# Constants
DEFAULT_OUTPUT_FILENAME = "stream.txt"
DEFAULT_STREAM_BYTE_TARGET = 1024  # 1 KiB


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a data stream for training.")
    add_experiment_argument(parser)
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=None,
        help="Random number seed. Defaults to the experiment configuration.",
    )
    parser.add_argument(
        "-N",
        "--include-negatives",
        action="store_true",
        help="Include negative statements, overriding the experiment configuration.",
    )
    parser.add_argument(
        "-n",
        "--stream-byte-target",
        type=int,
        default=None,
        help="Approximate stream size in bytes; overrides the experiment configuration.",
    )
    return parser.parse_args()


def negate_attribute_value(attribute_value_lists, attribute, attr_value, rng) -> str:
    """Negate an attribute value by randomly selecting a different value for the same attribute."""
    possible_values = attribute_value_lists[attribute]
    assert attr_value in possible_values, (
        f"Attribute value '{attr_value}' not found in possible values for attribute '{attribute}'"
    )
    assert len(possible_values) > 1, (
        f"Cannot negate attribute '{attribute}' with only one possible value"
    )
    while True:
        new_value = rng.choice(possible_values)
        if new_value != attr_value:
            return new_value




def save_sentence_stream(experiment_dir, seed, stream, stream_length):
    """Save the generated stream of sentences to a file."""
    output_path = experiment_dir / DEFAULT_OUTPUT_FILENAME
    with open(output_path, "w", newline="\n", encoding="utf-8") as f:
        f.writelines(sentence + "\n" for sentence in stream)

    print(f"Generated stream with {len(stream)} sentences and {stream_length} bytes")
    print(f"Seed: {seed}")
    print(f"Saved to {output_path}")


def exclude_sentence(num_sentences, num_excluded, sentence):
    """Print a message about excluding a sentence due to regex match, 
    and check if too many are excluded."""
    print(
        f"Excluding sentence due to regex match (excluded {num_excluded}/{num_sentences}): {sentence}"
    )
    excluded_proportion = num_excluded / num_sentences if num_sentences > 0 else 0
    if excluded_proportion > 0.9 and num_sentences > 1000:
        raise RuntimeError(
            f"Too many sentences excluded by regex patterns. "
            f"Excluded {num_excluded} out of {num_sentences} sentences "
            f"({excluded_proportion:.2%}). Consider adjusting your regex patterns."
        )


def generate_sentence(
    include_negatives, negation_phrase, items, attribute_value_lists, attributes, rng
):
    """Generate a single sentence based on the items and attributes."""
    # Pick a random item and attribute
    item = rng.choice(items)
    attribute = rng.choice(attributes)
    attr_value = item[attribute]
    negate = rng.choice([True, False]) if include_negatives else False
    if negate:
        attr_value = negate_attribute_value(
            attribute_value_lists, attribute, attr_value, rng
        )
        verb = negation_phrase
    else:
        verb = "is"

        # Create sentence: "The {object} is {attribute_value}."
    sentence = f"The {item['object']} {verb} {attr_value}."
    return sentence


def process_args_and_config():
    args = parse_args()

    experiment_dir = args.experiment_dir.resolve()

    config = load_config(experiment_dir / "config.json")
    
    csv_setting = config.get("data", {}).get("csv_path")
    if not isinstance(csv_setting, str) or not csv_setting:
        raise ValueError("Experiment config must specify data.csv_path.")
    
    configured_negatives = config.get("data", {}).get("include_negatives", False)
    if not isinstance(configured_negatives, bool):
        raise ValueError("Experiment config data.include_negatives must be a boolean.")  # noqa: TRY004
    
    include_negatives = args.include_negatives or configured_negatives
    
    stream_byte_target = (
        args.stream_byte_target
        if args.stream_byte_target is not None
        else config.get("data", {}).get(
            "stream_byte_target", DEFAULT_STREAM_BYTE_TARGET
        )
    )
    if type(stream_byte_target) is not int or stream_byte_target <= 0:
        raise ValueError("Stream byte target must be a positive integer.")
    
    exclude_regexps = config.get("data", {}).get("exclude_regexps", [])
    if not isinstance(exclude_regexps, list) or not all(
        isinstance(pattern, str) for pattern in exclude_regexps
    ):
        raise ValueError(
            "Experiment config data.exclude_regexps must be a list of strings."
        )
    try:
        exclude_patterns = [re.compile(pattern) for pattern in exclude_regexps]
    except re.error as exc:
        raise ValueError(f"Invalid regex in data.exclude_regexps: {exc}") from exc

    negation_phrase = config.get("data", {}).get("negation_phrase", "isnt")

    return (
        args,
        experiment_dir,
        config,
        csv_setting,
        include_negatives,
        stream_byte_target,
        exclude_patterns,
        negation_phrase,
    )

def main() -> None:
    (
        args,
        experiment_dir,
        config,
        csv_setting,
        include_negatives,
        stream_byte_target,
        exclude_patterns,
        negation_phrase,
    ) = process_args_and_config()

    seed, items, attribute_value_lists, attributes = parse_csv_to_item_data(
        args, experiment_dir, config, csv_setting
    )

    # Generate stream of sentences
    stream = []
    stream_length = 0
    rng = make_rng(seed)

    num_sentences = 0
    num_excluded = 0
    while stream_length < stream_byte_target:
        sentence = generate_sentence(
            include_negatives,
            negation_phrase,
            items,
            attribute_value_lists,
            attributes,
            rng,
        )
        num_sentences += 1

        should_exclude = any(pattern.search(sentence) for pattern in exclude_patterns)
        if should_exclude:
            num_excluded += 1
            exclude_sentence(num_sentences, num_excluded, sentence)
            continue

        stream.append(sentence)
        stream_length += len(sentence) + 1  # +1 for newline

    save_sentence_stream(experiment_dir, seed, stream, stream_length)


if __name__ == "__main__":
    main()
