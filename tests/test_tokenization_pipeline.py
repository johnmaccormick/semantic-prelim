# Authored by John MacCormick with assistance from GitHub Copilot. (c) 2027 MIT License.
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from run_seed_variability import (
    average_object_probability,
    set_config_seed,
    summarize_runs,
)

from item_data_utils import (
    calculate_object_probabilities,
    parse_csv_to_item_data,
)

ROOT = Path(__file__).resolve().parents[1]


def run_script(script: str, *args: str, cwd: Path = ROOT, check: bool = True):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, str(ROOT / script), *args],
        cwd=cwd, env=env, text=True, capture_output=True, check=check,
    )


def make_experiment(root: Path, name: str, csv_name: str, tokenizer_type: str = "simple_words") -> Path:
    experiment = root / name
    experiment.mkdir()
    config = json.loads((ROOT / "data" / "default-expt" / "config.json").read_text(encoding="utf-8"))
    config["experiment_name"] = name
    config["data"]["csv_path"] = str(ROOT / "item_metadata" / csv_name)
    config["tokenizer_type"] = tokenizer_type
    config["model"].update(block_size=4, n_layers=1, n_heads=1, n_embd=8)
    config["training"].update(train_steps=1, batch_size=1)
    config["generation"]["max_new_tokens"] = 1
    config["device"] = "cpu"
    (experiment / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return experiment


class TokenizationPipelineTests(unittest.TestCase):
    def test_set_config_seed_updates_experiment_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(
                Path(temp_dir),
                "experiment",
                "items-3x2.csv",
            )

            set_config_seed(experiment, 777)

            config = json.loads((experiment / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["seed"], 777)

    def test_seed_variability_summary_averages_runs_and_objects(self) -> None:
        runs = [
            {
                "seed": 1234,
                "average_correct_probability": 0.6,
                "object_results": {
                    "coin": {"correct_probability": 0.6},
                    "book": {"correct_probability": 0.8},
                },
            },
            {
                "seed": 2345,
                "average_correct_probability": 0.4,
                "object_results": {
                    "coin": {"correct_probability": 0.4},
                    "book": {"correct_probability": 0.6},
                },
            },
        ]

        self.assertEqual(
            average_object_probability(runs[0]["object_results"]),
            0.7,
        )
        summary = summarize_runs(runs)
        self.assertEqual(
            summary["average_correct_probability_across_seeds"],
            0.5,
        )
        self.assertEqual(
            summary["object_average_correct_probabilities"],
            {"book": 0.7, "coin": 0.5},
        )

    def test_calculate_object_probabilities(self) -> None:
        top_k_probs = [
            (1, "silver", 0.20),
            (2, " blue ", 0.30),
            (3, "square", 0.10),
        ]

        result = calculate_object_probabilities(
            {"silver", "circular"},
            top_k_probs,
        )

        self.assertEqual(result["correct_probability"], 0.20)
        self.assertEqual(result["minimum_correct_probability"], 0.20)

    def test_no_matching_object_probability_returns_zero_minimum(self) -> None:
        result = calculate_object_probabilities(
            {"silver", "circular"},
            [(1, "square", 0.10), (2, "red", 0.05)],
        )

        self.assertEqual(result["correct_probability"], 0.0)
        self.assertEqual(result["minimum_correct_probability"], 0.0)

    def test_parse_csv_to_item_data_is_reusable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = Path(temp_dir)
            csv_path = experiment / "items.csv"
            csv_path.write_text(
                "object,shape,color\ncoin,circular,silver\nbook,rectangular,blue\n",
                encoding="utf-8",
            )
            args = type("Args", (), {"seed": 99})()
            config = {"seed": 1234}

            seed, items, attribute_value_lists, attributes = (
                parse_csv_to_item_data(args, experiment, config, "items.csv")
            )

            self.assertEqual(seed, 99)
            self.assertEqual(items[0]["object"], "coin")
            self.assertEqual(attributes, ["shape", "color"])
            self.assertEqual(attribute_value_lists["shape"], ["circular", "rectangular"])

    def test_example_configurations_reference_existing_csvs(self) -> None:
        for name in ("default-expt", "expt1-10x4", "expt2-3x2"):
            with self.subTest(name=name):
                experiment = ROOT / "data" / name
                config = json.loads((experiment / "config.json").read_text(encoding="utf-8"))
                self.assertTrue((experiment / config["data"]["csv_path"]).is_file())

    def test_two_flat_experiments_and_tokenizer_modes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name, csv_name, mode in (
                ("expt one", "items-10x4.csv", "simple_words"),
                ("expt two", "items-3x2.csv", "bpe"),
            ):
                with self.subTest(mode=mode):
                    experiment = make_experiment(root, name, csv_name, mode)
                    for script in ("create_data.py", "train_tokenizer.py", "encode_stream_ids.py"):
                        run_script(script, "--experiment-dir", name, cwd=root)
                    stream = experiment / "stream.txt"
                    digest = hashlib.sha256(stream.read_bytes()).hexdigest()
                    run_script("create_data.py", "--experiment-dir", name, cwd=root)
                    self.assertEqual(digest, hashlib.sha256(stream.read_bytes()).hexdigest())
                    self.assertNotIn(b"\r", stream.read_bytes())
                    meta = json.loads((experiment / "stream_ids_meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta["tokenizer_type"], mode)
                    self.assertEqual((experiment / "stream_ids.bin").stat().st_size, meta["total_bytes"])
                    self.assertGreater(meta["token_count"], 0)
                    self.assertIn(
                        "full_stream_exact_match: True",
                        (experiment / "sanity_check.txt").read_text(encoding="utf-8"),
                    )
                    self.assertFalse(any(path.is_dir() for path in experiment.iterdir()))

    def test_default_experiment_is_relative_to_project_not_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            project.mkdir()
            experiment = project / "data" / "default-expt"
            experiment.mkdir(parents=True)
            for name in ("config_utils.py", "seed_utils.py", "create_data.py",
                         "train_tokenizer.py", "encode_stream_ids.py"):
                shutil.copyfile(ROOT / name, project / name)
            config = json.loads((ROOT / "data" / "default-expt" / "config.json").read_text(encoding="utf-8"))
            config["data"]["csv_path"] = str(ROOT / "item_metadata" / "items-10x4.csv")
            (experiment / "config.json").write_text(json.dumps(config), encoding="utf-8")
            for script in ("create_data.py", "train_tokenizer.py", "encode_stream_ids.py"):
                subprocess.run(
                    [sys.executable, str(project / script)],
                    cwd=root, text=True, capture_output=True, check=True,
                )
            self.assertTrue((experiment / "stream_ids.bin").exists())

    def test_missing_configured_input_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "missing.csv")
            result = run_script("create_data.py", "--experiment-dir", str(experiment), check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing.csv", result.stderr)
            self.assertFalse((experiment / "stream.txt").exists())

    def test_configured_negations_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            stream_path = experiment / "stream.txt"
            for value in (None, False, True):
                with self.subTest(value=value):
                    if value is None:
                        config["data"].pop("include_negatives", None)
                    else:
                        config["data"]["include_negatives"] = value
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    run_script("create_data.py", "--experiment-dir", str(experiment))
                    stream = stream_path.read_text(encoding="utf-8")
                    if value is True:
                        self.assertIn(" isnt ", stream)
                        self.assertIn(" is ", stream)
                    else:
                        self.assertNotIn(" isnt ", stream)

            config["data"]["include_negatives"] = False
            config_path.write_text(json.dumps(config), encoding="utf-8")
            run_script("create_data.py", "--experiment-dir", str(experiment), "-N")
            self.assertIn(" isnt ", stream_path.read_text(encoding="utf-8"))

    def test_invalid_negation_config_fails_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["data"]["include_negatives"] = "false"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = run_script("create_data.py", "--experiment-dir", str(experiment), check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("data.include_negatives must be a boolean", result.stderr)
            self.assertFalse((experiment / "stream.txt").exists())

    def test_stream_byte_target_config_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            stream_path = experiment / "stream.txt"
            for setting, arguments, target in (
                (None, (), 1024),
                (150, (), 150),
                (150, ("-n", "300"), 300),
            ):
                with self.subTest(setting=setting, arguments=arguments):
                    if setting is None:
                        config["data"].pop("stream_byte_target", None)
                    else:
                        config["data"]["stream_byte_target"] = setting
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    run_script("create_data.py", "--experiment-dir", str(experiment), *arguments)
                    lines = stream_path.read_bytes().splitlines(keepends=True)
                    length = sum(map(len, lines))
                    self.assertGreaterEqual(length, target)
                    self.assertLess(length - len(lines[-1]), target)

    def test_invalid_stream_byte_targets_fail_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            for value in (0, -1, True, 2.5, "100"):
                with self.subTest(value=value):
                    config["data"]["stream_byte_target"] = value
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    result = run_script("create_data.py", "--experiment-dir", str(experiment), check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Stream byte target must be a positive integer", result.stderr)
                    self.assertFalse((experiment / "stream.txt").exists())
            config["data"]["stream_byte_target"] = 100
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result = run_script(
                "create_data.py", "--experiment-dir", str(experiment), "-n", "0", check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Stream byte target must be a positive integer", result.stderr)
            self.assertFalse((experiment / "stream.txt").exists())

    def test_exclusion_patterns_are_configurable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["data"].update(include_negatives=True, stream_byte_target=5000)
            stream_path = experiment / "stream.txt"
            for patterns in (None, [], ["marble.*rectangular", "book.*blue"]):
                with self.subTest(patterns=patterns):
                    if patterns is not None:
                        config["data"]["exclude_regexps"] = patterns
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    run_script("create_data.py", "--experiment-dir", str(experiment))
                    stream = stream_path.read_text(encoding="utf-8")
                    if patterns == []:
                        self.assertRegex(stream, r"marble.*rectangular")
                    else:
                        self.assertNotRegex(stream, r"marble.*rectangular")
                        if patterns is not None:
                            self.assertNotRegex(stream, r"book.*blue")
                    self.assertGreaterEqual(len(stream_path.read_bytes()), 5000)

            config["data"]["exclude_regexps"] = [" is "]
            config_path.write_text(json.dumps(config), encoding="utf-8")
            run_script("create_data.py", "--experiment-dir", str(experiment))
            stream = stream_path.read_text(encoding="utf-8")
            self.assertIn(" isnt ", stream)
            self.assertNotIn(" is ", stream)

    def test_invalid_or_exhaustive_exclusions_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            experiment = make_experiment(Path(temp_dir), "experiment", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            for value, message in (
                ("marble", "must be a list of strings"),
                ([1], "must be a list of strings"),
                (["["], "Invalid regex"),
                (["^The "], "Too many sentences excluded by regex patterns"),
            ):
                with self.subTest(value=value):
                    config["data"]["exclude_regexps"] = value
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "create_data.py"), "--experiment-dir", str(experiment)],
                        check=False, cwd=ROOT, text=True, capture_output=True, timeout=10,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertFalse((experiment / "stream.txt").exists())

    def test_python_wrapper_runs_all_steps_and_stops_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            make_experiment(root, "experiment with spaces", "items-3x2.csv")
            run_script("build_token_ids.py", "--experiment-dir", "experiment with spaces", cwd=root)
            self.assertTrue((root / "experiment with spaces" / "stream_ids.bin").is_file())

            missing = run_script(
                "build_token_ids.py", "--experiment-dir", str(root / "missing"), check=False,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Failed to create the training stream", missing.stderr)
            self.assertNotIn("Tokenizer trained", missing.stdout)

            invalid = make_experiment(root, "invalid", "items-3x2.csv", "invalid")
            failure = run_script("build_token_ids.py", "--experiment-dir", str(invalid), check=False)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("Failed to train the tokenizer", failure.stderr)
            self.assertTrue((invalid / "stream.txt").is_file())
            self.assertFalse((invalid / "stream_ids.bin").exists())

    def test_python_wrapper_default_experiment_is_relative_to_project(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project = root / "project"
            project.mkdir()
            experiment = project / "data" / "default-expt"
            experiment.parent.mkdir()
            for name in ("config_utils.py", "seed_utils.py", "build_token_ids.py",
                         "create_data.py", "train_tokenizer.py", "encode_stream_ids.py"):
                shutil.copyfile(ROOT / name, project / name)
            make_experiment(experiment.parent, "default-expt", "items-3x2.csv")
            subprocess.run(
                [sys.executable, str(project / "build_token_ids.py")],
                cwd=root, text=True, capture_output=True, check=True,
            )
            self.assertTrue((experiment / "stream_ids.bin").is_file())

    @unittest.skipUnless(shutil.which("pwsh"), "PowerShell 7 is unavailable")
    def test_powershell_wrapper_uses_selected_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            experiment = make_experiment(root, "experiment with spaces", "items-3x2.csv")
            config_path = experiment / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["data"]["stream_byte_target"] = 150
            config_path.write_text(json.dumps(config), encoding="utf-8")
            env = os.environ.copy()
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
            subprocess.run(
                [
                    "pwsh", "-NoProfile", "-File", str(ROOT / "build_token_ids.ps1"),
                    "-ExperimentDir", str(experiment),
                ],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertTrue((experiment / "stream_ids.bin").is_file())
            self.assertGreaterEqual((experiment / "stream.txt").stat().st_size, 150)
            self.assertLess((experiment / "stream.txt").stat().st_size, 180)
            missing = subprocess.run(
                [
                    "pwsh", "-NoProfile", "-File", str(ROOT / "build_token_ids.ps1"),
                    "-ExperimentDir", str(root / "missing"),
                ],
                check=False, cwd=root, env=env, text=True, capture_output=True,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Failed to create the training stream", missing.stderr)
            self.assertNotIn("Tokenizer trained", missing.stdout)


if __name__ == "__main__":
    unittest.main()
