# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
"""Create the training stream, train the tokenizer and encode the stream IDs."""

import argparse
import subprocess
import sys

from config_utils import PROJECT_ROOT, add_experiment_argument

STEPS = (
    ("create_data.py", "create the training stream"),
    ("train_tokenizer.py", "train the tokenizer"),
    ("encode_stream_ids.py", "encode the training stream"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_argument(parser)
    args = parser.parse_args()

    for script, action in STEPS:
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script), "--experiment-dir", str(args.experiment_dir)], check=False
        )
        if result.returncode != 0:
            sys.exit(f"Failed to {action} (exit code {result.returncode}).")


if __name__ == "__main__":
    main()
