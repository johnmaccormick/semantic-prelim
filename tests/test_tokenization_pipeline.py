import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STREAM_PATH = ROOT / "data" / "stream.txt"
TRAIN_SCRIPT = ROOT / "tokenization" / "train_tokenizer.py"
ENCODE_SCRIPT = ROOT / "tokenization" / "encode_stream_ids.py"
GEN_SCRIPT = ROOT / "create_data.py"


def run_python(script: Path, *args: str, seed: int = 1234) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PROJECT_SEED"] = str(seed)
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TokenizationPipelineTests(unittest.TestCase):
    def test_encode_stream_with_custom_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "data").mkdir()
            (root / "tokenization").mkdir()
            (root / "data" / "stream.txt").write_text(
                "The coin is circular.\nThe book is blue.\n", encoding="utf-8"
            )
            train_script = root / "tokenization" / "train_tokenizer.py"
            encode_script = root / "tokenization" / "encode_stream_ids.py"
            shutil.copyfile(TRAIN_SCRIPT, train_script)
            shutil.copyfile(ENCODE_SCRIPT, encode_script)

            for mode in ("bpe", "simple_words"):
                with self.subTest(mode=mode):
                    artifacts_dir = Path("custom artifacts")
                    encodings_dir = Path("custom encodings")
                    if mode == "bpe":
                        artifacts_dir = root / artifacts_dir
                        encodings_dir = root / encodings_dir
                    subprocess.run(
                        [sys.executable, str(train_script), "-t", mode, "-a", str(artifacts_dir)],
                        cwd=root, capture_output=True, text=True, check=True,
                    )
                    subprocess.run(
                        [
                            sys.executable, str(encode_script), "-t", mode,
                            "--artifacts-dir", str(artifacts_dir),
                            "--output-dir", str(encodings_dir),
                        ],
                        cwd=root, capture_output=True, text=True, check=True,
                    )
                    output_dir = root / "custom encodings" / mode
                    metadata = json.loads(
                        (output_dir / "stream_ids_meta.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(
                        Path(metadata["tokenizer_path"]),
                        artifacts_dir / mode / "tokenizer.json",
                    )
                    self.assertEqual(
                        Path(metadata["output_bin_path"]),
                        encodings_dir / mode / "stream_ids.bin",
                    )
                    self.assertGreater(metadata["token_count"], 0)
                    self.assertEqual(
                        (output_dir / "stream_ids.bin").stat().st_size,
                        metadata["total_bytes"],
                    )
                    self.assertIn(
                        "full_stream_exact_match: True",
                        (output_dir / "sanity_check.txt").read_text(encoding="utf-8"),
                    )

            subprocess.run(
                [sys.executable, str(train_script)], cwd=root,
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                [sys.executable, str(encode_script)], cwd=root,
                capture_output=True, text=True, check=True,
            )
            self.assertTrue(
                (root / "tokenization" / "encoded" / "simple_words" / "stream_ids.bin").exists()
            )

            missing = subprocess.run(
                [
                    sys.executable, str(encode_script), "-a", "missing artifacts",
                    "-o", "missing output",
                ],
                cwd=root, capture_output=True, text=True,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Tokenizer file not found", missing.stderr)
            self.assertFalse((root / "missing output").exists())

    def test_generate_stream_is_reproducible_and_lf_only(self) -> None:
        run_python(GEN_SCRIPT, seed=42)
        first_hash = sha256_of(STREAM_PATH)

        run_python(GEN_SCRIPT, seed=42)
        second_hash = sha256_of(STREAM_PATH)

        self.assertEqual(first_hash, second_hash)
        data = STREAM_PATH.read_bytes()
        self.assertNotIn(b"\r", data)


    def test_train_tokenizer_bpe_and_simple_words(self) -> None:
        run_python(TRAIN_SCRIPT, "--tokenizer-type", "bpe", seed=42)
        run_python(TRAIN_SCRIPT, "--tokenizer-type", "simple_words", seed=42)

        self.assertTrue((ROOT / "tokenization" / "artifacts" / "bpe" / "tokenizer.json").exists())
        self.assertTrue((ROOT / "tokenization" / "artifacts" / "bpe" / "merges.txt").exists())
        self.assertTrue((ROOT / "tokenization" / "artifacts" / "simple_words" / "tokenizer.json").exists())


    def test_encode_stream_outputs_for_both_modes(self) -> None:
        run_python(ENCODE_SCRIPT, "--tokenizer-type", "bpe", seed=42)
        run_python(ENCODE_SCRIPT, "--tokenizer-type", "simple_words", seed=42)

        for mode in ("bpe", "simple_words"):
            output_dir = ROOT / "tokenization" / "encoded" / mode
            self.assertTrue((output_dir / "stream_ids.bin").exists())

            meta_path = output_dir / "stream_ids_meta.json"
            sanity_path = output_dir / "sanity_check.txt"

            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["tokenizer_type"], mode)
            self.assertGreater(metadata["token_count"], 0)
            self.assertGreater(metadata["total_bytes"], 0)

            sanity = sanity_path.read_text(encoding="utf-8")
            self.assertIn("full_stream_exact_match: True", sanity)


if __name__ == "__main__":
    unittest.main()
