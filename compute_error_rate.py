import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from config_utils import add_experiment_argument, new_run_id
from train_transformer_helpers import build_prompt, save_generated_text
from transformer_helper import find_latest_checkpoint, resolve_device
from transformer_model import TinyTransformerLM


def main():
    pass

if __name__ == "__main__":
    main()