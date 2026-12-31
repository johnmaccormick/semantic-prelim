import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tokenization.train_tokenizer import build_simple_words_tokenizer
from transformer_helper import resolve_data_paths


ROOT = Path(__file__).resolve().parents[1]


class TrainingDirectoryTests(unittest.TestCase):
    def test_custom_directories_and_defaults(self) -> None:
        encoded = Path("custom encodings")
        artifacts = Path("custom artifacts")
        default_encoded = ROOT / "tokenization" / "encoded" / "simple_words"
        default_artifacts = ROOT / "tokenization" / "artifacts" / "simple_words"

        self.assertEqual(
            resolve_data_paths("simple_words", encoded, artifacts),
            (
                encoded / "simple_words" / "stream_ids.bin",
                encoded / "simple_words" / "stream_ids_meta.json",
                artifacts / "simple_words" / "tokenizer.json",
            ),
        )
        self.assertEqual(
            resolve_data_paths("simple_words", encoded_dir=encoded)[2],
            default_artifacts / "tokenizer.json",
        )
        self.assertEqual(
            resolve_data_paths("simple_words", artifacts_dir=artifacts)[:2],
            (default_encoded / "stream_ids.bin", default_encoded / "stream_ids_meta.json"),
        )

    def test_training_uses_custom_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            root = Path(tmp_str)
            artifacts = root / "custom artifacts" / "simple_words"
            encoded = root / "custom encodings" / "simple_words"
            artifacts.mkdir(parents=True)
            encoded.mkdir(parents=True)
            stream = "The test is unique.\n" * 10
            tokenizer = build_simple_words_tokenizer(stream)
            tokenizer.save(str(artifacts / "tokenizer.json"))
            ids = tokenizer.encode(stream).ids
            (encoded / "stream_ids.bin").write_bytes(
                b"".join(struct.pack("<H", token_id) for token_id in ids)
            )
            (encoded / "stream_ids_meta.json").write_text(
                json.dumps({"dtype": "uint16", "vocab_size": tokenizer.get_vocab_size()}),
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable, str(ROOT / "train_transformer.py"),
                    "--encoded-dir", "custom encodings",
                    "--artifacts-dir", "custom artifacts",
                    "--override", "device=cpu",
                    "--override", "training.train_steps=1",
                    "--override", "training.batch_size=1",
                    "--override", "model.block_size=4",
                    "--override", "model.n_layers=1",
                    "--override", "model.n_heads=1",
                    "--override", "model.n_embd=8",
                    "--override", "generation.max_new_tokens=1",
                    "--override", "output.create_run_dir=false",
                    "--override", "output.save_model=false",
                ],
                cwd=root, capture_output=True, text=True, check=True,
            )
            self.assertIn(f"Token count: {len(ids)}", result.stdout)
            self.assertIn(f"Vocab size: {tokenizer.get_vocab_size()}", result.stdout)
            self.assertIn("step    1 | loss", result.stdout)

            missing = subprocess.run(
                [
                    sys.executable, str(ROOT / "train_transformer.py"),
                    "--encoded-dir", "missing encodings",
                    "--artifacts-dir", "custom artifacts",
                    "--override", "output.create_run_dir=false",
                ],
                cwd=root, capture_output=True, text=True,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Token ID file not found", missing.stderr)


if __name__ == "__main__":
    unittest.main()
