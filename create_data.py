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

The coin isn't rectangular.
The book isn't silver.
The coin isn't paper.

The intention is that the stream of sentences will be used as a training stream
for a transformer model, after suitable tokenization.
"""

import argparse
import csv
import re

from config_utils import add_experiment_argument, load_config
from seed_utils import make_rng

# Constants
OUTPUT_FILENAME = 'stream.txt'
STREAM_BYTE_TARGET = 1024  # 1 KiB

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a data stream for training.")
    add_experiment_argument(parser)
    parser.add_argument(
        "-s", "--seed",
        type=int,
        default=None,
        help="Random number seed. Defaults to the experiment configuration.",
    )
    parser.add_argument(
        "-N", "--include-negatives",
        action="store_true",
        help="Include negative statements, overriding the experiment configuration.",
    )
    parser.add_argument(
        "-n", "--stream-byte-target",
        type=int,
        default=None,
        help="Approximate stream size in bytes; overrides the experiment configuration.",
    )
    return parser.parse_args()




def negate_attribute_value(attribute_value_lists, attribute, attr_value, rng) -> str:
    """Negate an attribute value by randomly selecting a different value for the same attribute."""
    possible_values = attribute_value_lists[attribute]
    assert attr_value in possible_values, f"Attribute value '{attr_value}' not found in possible values for attribute '{attribute}'"
    assert len(possible_values) > 1, f"Cannot negate attribute '{attribute}' with only one possible value"
    while True:
        new_value = rng.choice(possible_values)
        if new_value != attr_value:
            return new_value


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.resolve()
    config = load_config(experiment_dir / "config.json")
    csv_setting = config.get("data", {}).get("csv_path")
    if not isinstance(csv_setting, str) or not csv_setting:
        raise ValueError("Experiment config must specify data.csv_path.")
    configured_negatives = config.get("data", {}).get("include_negatives", False)
    if not isinstance(configured_negatives, bool):
        raise ValueError("Experiment config data.include_negatives must be a boolean.")
    include_negatives = args.include_negatives or configured_negatives
    stream_byte_target = (
        args.stream_byte_target
        if args.stream_byte_target is not None
        else config.get("data", {}).get("stream_byte_target", STREAM_BYTE_TARGET)
    )
    if type(stream_byte_target) is not int or stream_byte_target <= 0:
        raise ValueError("Stream byte target must be a positive integer.")
    exclude_regexps = config.get("data", {}).get("exclude_regexps", ["marble.*rectangular"])
    if not isinstance(exclude_regexps, list) or not all(isinstance(pattern, str) for pattern in exclude_regexps):
        raise ValueError("Experiment config data.exclude_regexps must be a list of strings.")
    try:
        exclude_patterns = [re.compile(pattern) for pattern in exclude_regexps]
    except re.error as exc:
        raise ValueError(f"Invalid regex in data.exclude_regexps: {exc}") from exc
    csv_path = (experiment_dir / csv_setting).resolve()
    seed = args.seed if args.seed is not None else int(config.get("seed", 1234))

    # Read the CSV file
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        items = list(reader)
        # get unique attribute values in each column
        attribute_values = {key: set() for key in items[0]}
        for item in items:
            for key, value in item.items():
                attribute_values[key].add(value)
    
    print(f"Unique values in each column:\n{attribute_values}")
    print(f"Items read from CSV:\n{items}")

    attribute_value_lists = {}
    for key, values in attribute_values.items():
        # Convert sets to lists for random selection, sort for reproducibility
        attribute_value_lists[key] = sorted(values)  

    # Attributes to randomly select from (excluding 'object')
    attributes = [item for item in items[0] if item != 'object']
    print(f"Attributes available for selection: {attributes}")

    if exclude_patterns:
        possible_sentences = (
            f"The {item['object']} {verb} {value}."
            for item in items
            for attribute in attributes
            for verb, values in (
                ("is", [item[attribute]]),
                ("isn't", (
                    [value for value in attribute_value_lists[attribute] if value != item[attribute]]
                    if include_negatives else []
                )),
            )
            for value in values
        )
        if not any(
            not any(pattern.search(sentence) for pattern in exclude_patterns)
            for sentence in possible_sentences
        ):
            raise ValueError("Exclusion patterns exclude every possible sentence.")

    # Generate stream of sentences
    stream = []
    stream_length = 0
    rng = make_rng(seed)

    while stream_length < stream_byte_target:
        # Pick a random item and attribute
        item = rng.choice(items)
        attribute = rng.choice(attributes)
        attr_value = item[attribute]
        negate = rng.choice([True, False]) if include_negatives else False
        if negate:
            attr_value = negate_attribute_value(attribute_value_lists, attribute, attr_value, rng)
            verb = "isn't"
        else:
            verb = "is" 

        # Create sentence: "The {object} is {attribute_value}."
        sentence = f"The {item['object']} {verb} {attr_value}."

        should_exclude = any(pattern.search(sentence) for pattern in exclude_patterns)
        if should_exclude:
            print(f"Excluding sentence due to regex match: {sentence}")
            continue

        stream.append(sentence)
        stream_length += len(sentence) + 1  # +1 for newline

    # Write to file
    output_path = experiment_dir / OUTPUT_FILENAME
    with open(output_path, 'w', newline='\n', encoding='utf-8') as f:
        for sentence in stream:
            f.write(sentence + '\n')

    print(f"Generated stream with {len(stream)} sentences and {stream_length} bytes")
    print(f"Seed: {seed}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
