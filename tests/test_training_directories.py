# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
import tempfile
import unittest
from pathlib import Path

import torch

from tests.test_tokenization_pipeline import make_experiment, run_script


class TrainingDirectoryTests(unittest.TestCase):
    def test_multiple_experiments_and_preserved_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            experiments = [
                make_experiment(root, "first", "items-10x4.csv"),
                make_experiment(root, "second", "items-3x2.csv", "bpe"),
            ]
            for experiment in experiments:
                for script in ("create_data.py", "train_tokenizer.py", "encode_stream_ids.py"):
                    run_script(script, "--experiment-dir", str(experiment))
                result = run_script("train_transformer.py", "--experiment-dir", str(experiment))
                self.assertIn("step    1 | loss", result.stdout)
                self.assertEqual(len(list(experiment.glob("model-*.pt"))), 1)

            first = experiments[0]
            old_checkpoint = next(first.glob("model-*.pt"))
            saved = torch.load(old_checkpoint, map_location="cpu", weights_only=True)
            self.assertIn("tokenizer_json", saved)
            self.assertGreater(len(saved["token_ids"]), 0)

            run_script("create_data.py", "--experiment-dir", str(first), "--seed", "99")
            stale = run_script("train_transformer.py", "--experiment-dir", str(first), check=False)
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn("changed since encoding", stale.stderr)
            for script in ("train_tokenizer.py", "encode_stream_ids.py", "train_transformer.py"):
                run_script(script, "--experiment-dir", str(first))
            self.assertEqual(len(list(first.glob("model-*.pt"))), 2)
            self.assertEqual(len(list(first.glob("config-*.json"))), 2)
            self.assertEqual(len(list(first.glob("loss_history-*.csv"))), 2)

            for name in ("tokenizer.json", "stream_ids.bin", "stream_ids_meta.json"):
                (first / name).unlink()
            result = run_script(
                "generate_text.py", "--experiment-dir", str(first),
                "--checkpoint", str(old_checkpoint), "--max-new-tokens", "1",
            )
            self.assertIn(str(old_checkpoint), result.stdout)
            result = run_script("generate_text.py", "--experiment-dir", str(first), "--max-new-tokens", "1")
            self.assertIn("Generated sample:", result.stdout)
            self.assertEqual(len(list(first.glob("generated_sample-*.txt"))), 2)
            self.assertFalse(any(path.is_dir() for path in first.iterdir()))

    def test_missing_experiment_resources_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "empty", "items-3x2.csv")
            result = run_script("train_transformer.py", "--experiment-dir", str(experiment), check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Token ID file not found", result.stderr)
            self.assertFalse(list(experiment.glob("model-*.pt")))


if __name__ == "__main__":
    unittest.main()
