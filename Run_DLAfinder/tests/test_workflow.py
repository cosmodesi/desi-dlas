"""Submission/orchestration tests; no DESI data, NumPy or GPU required."""
import argparse
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("workflow", REPO / "Run_DLAfinder/run_workflow.py")
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config_path = self.root / "input.ini"
        self.supplied = dict(data_type="mock", release="test", spectra_root=str(self.root / "spectra"),
                             conda_env=str(self.root / "env"), run_root=str(self.root / "output"))
        self.config = self.load()

    def load(self, **overrides):
        self.config_path.write_text(workflow.dump_config(dict(self.supplied, **overrides)))
        return workflow.load_config(self.config_path)

    def test_examples_are_distinct_and_pass_real_runner_parser(self):
        # Extract the real CLI parser, avoiding its scientific imports.
        tree = ast.parse((REPO / "Run_DLAfinder/desi_DLAfinder_run.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        namespace = {"argparse": argparse}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "runner", "exec"), namespace)
        roots = set()
        with patch.dict(os.environ, {"SCRATCH": str(self.root)}):
            for path in (REPO / "Run_DLAfinder/examples").glob("*.ini"):
                # Model a collaborator filling the template with absolute paths.
                filled = re.sub(r"DIR_[A-Z0-9_]+", lambda match: str(self.root / match[0].lower()),
                                path.read_text())
                self.config_path.write_text(filled)
                config = workflow.load_config(self.config_path)
                roots.add(config["run_root"])
                args = namespace["parse_args"](workflow.common_args(config))
                self.assertEqual(args.data_type, config["data_type"])
                self.assertEqual(args.output_layout, "k/j")
                if args.data_type == "data":
                    self.assertTrue(args.qso_catalog)
                    self.assertFalse(args.use_bal)
        self.assertEqual(len(roots), 2)

    def test_unfilled_templates_stop_before_submission_or_output_creation(self):
        for path in (REPO / "Run_DLAfinder/examples").glob("*.ini"):
            with self.subTest(template=path.name), \
                 patch.object(workflow.subprocess, "run") as run, \
                 self.assertRaisesRegex(ValueError, "Replace DIR_"):
                workflow.main([str(path), "prepare", "--submit"])
            run.assert_not_called()
        for value in ("DIR_MODELS/low1/current", str(self.root / "DIR_MODELS/low1/current")):
            models = {bucket: str(self.root / bucket / "current") for bucket in workflow.TRAINING}
            models["low1"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Replace DIR_MODELS"):
                self.load(models=models)
        self.assertFalse(Path(self.config["run_root"]).exists())

    def test_preparation_scripts_require_explicit_paths(self):
        for script, input_option in (("make_sightlines_mock.py", "--spectra-root"),
                                     ("make_training_shards.py", "--sightline-root")):
            tree = ast.parse((REPO / "desidlas/training" / script).read_text())
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
            namespace = {"argparse": argparse, "cpu_count": lambda: 1, "CHUNK_SIZE": 50}
            exec(compile(ast.Module(body=[function], type_ignores=[]), script, "exec"), namespace)
            with patch("sys.argv", [script]), contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as result:
                namespace["parse_args"]()
            self.assertEqual(result.exception.code, 2)
            with patch("sys.argv", [script, input_option, str(self.root / "input"),
                                    "--out-root", str(self.root / "output")]):
                args = namespace["parse_args"]()
            self.assertEqual(args.out_root, str(self.root / "output"))

    def test_invalid_configuration_is_rejected(self):
        for overrides in ({"gpus": 0}, {"gpus": 5}, {"workers": True}, {"unknown": 1},
                          {"data_type": "data"}, {"use_bal": "invalid"},
                          {"run_root": "relative"}, {"z_min": 6},
                          {"gpu_account": "desi\n#SBATCH --exclusive"},
                          {"training": {"low1": {"steps": -1}}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.load(**overrides)
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            self.load(run_root="${UNSET_WORKFLOW_TEST_VAR}/output")

    def test_partition_covers_every_file_once(self):
        for total in (0, 1, 2, 3, 4, 5, 7, 1127, 1260):
            for gpus in range(1, 5):
                assigned = []
                for rank in range(gpus):
                    start, end = workflow.partition(total, gpus, rank)
                    assigned.extend(range(start, end))
                self.assertEqual(assigned, list(range(total)))

    def test_empty_gpu_rank_does_not_launch_runner(self):
        with patch.dict(os.environ, {"SLURM_PROCID": "3"}), patch.object(workflow, "run") as run:
            workflow.worker(self.config, 1)
        run.assert_not_called()

    def test_environment_preserves_slurm_gpu_binding(self):
        config = dict(self.config, models={name: "/models/" + name for name in workflow.TRAINING})
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2", "DESIDLAS_LOW1_MATRIX_SIZE": "1",
                                     "DESIDLAS_FORCE_CPU": "1"}):
            workflow.set_model_environment(config)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
            self.assertEqual(os.environ["DESIDLAS_LOW_SMOOTH"], "1")
            self.assertEqual(os.environ["DESIDLAS_CKPT_LOW2"], "/models/low2")
            self.assertNotIn("DESIDLAS_FORCE_CPU", os.environ)
            self.assertNotIn("DESIDLAS_LOW1_MATRIX_SIZE", os.environ)

    def test_existing_run_allows_resources_but_rejects_changed_inputs(self):
        identity = workflow.check_run_identity(self.config)
        root = Path(self.config["run_root"])
        root.mkdir()
        (root / "workflow_settings.json").write_text(json.dumps(identity))
        workflow.check_run_identity(dict(self.config, workers=4, gpu_time="02:00:00"))
        for key, value in (("spectra_root", "/different"), ("use_bal", True), ("peak_threshold", 0.3)):
            with self.assertRaises(ValueError):
                workflow.check_run_identity(dict(self.config, **{key: value}))

    def test_unregistered_nonempty_directory_is_rejected(self):
        root = Path(self.config["run_root"])
        root.mkdir()
        (root / "old-sightlines.npy").touch()
        with self.assertRaises(ValueError):
            workflow.check_run_identity(self.config)

    def test_preview_has_no_filesystem_or_submission_effect(self):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(workflow.subprocess, "run") as run:
            workflow.main([str(self.config_path), "prepare"])
        run.assert_not_called()
        self.assertFalse(Path(self.config["run_root"]).exists())

    def test_generated_scripts_have_correct_resources_and_bash_syntax(self):
        for stage in workflow.STAGES:
            bucket = "low1" if stage == "train" else None
            script = workflow.job_script(self.config, stage, bucket,
                                         self.root / "config with space.ini", self.root / "log %j.txt")
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
            gpu = stage in ("train", "predict")
            self.assertIn("--constraint=" + ("gpu" if gpu else "cpu"), script)
            self.assertEqual("#SBATCH --gpus-per-task=1" in script, gpu)
            self.assertIn("#SBATCH --ntasks=" + ("4" if stage == "predict" else "1"), script)
            self.assertIn("--execute", script)

    def test_training_commands_parse_against_actual_training_cli(self):
        tree = ast.parse((REPO / "desidlas/training/training.py").read_text())
        entry = next(n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test))
        statements = [n for n in entry.body if
                      isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "parser" for t in n.targets)
                      or isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                      and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "add_argument"]
        namespace = dict(argparse=argparse, DEFAULT_TRAINING_ITERS=1, savebatch_path="unused",
                         savemodel_path="unused", traindata_path="unused", testdata_path="unused")
        exec(compile(ast.Module(body=statements, type_ignores=[]), "training", "exec"), namespace)
        for bucket, size, channels in (("low1", 600, 4), ("low2", 600, 4), ("mid", 400, 1)):
            command = workflow.training_command(self.config, bucket)
            args = namespace["parser"].parse_args(command[2:])
            self.assertEqual((args.INPUT_SIZE, args.matrix_size), (size, channels))
            self.assertEqual(args.split, 0.2)
            self.assertNotIn("-e", command)
            self.assertTrue(args.train_dataset_filename.endswith("*_*.npy"))

    def test_submission_saves_snapshot_and_dependency(self):
        (self.root / "spectra").mkdir()
        (self.root / "env/bin").mkdir(parents=True)
        (self.root / "env/bin/python").touch()
        def fake_run(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="123456\n" if command[0] == "sbatch" else "test\n")
        with patch.object(workflow.subprocess, "run", side_effect=fake_run) as run, contextlib.redirect_stdout(io.StringIO()):
            workflow.main([str(self.config_path), "prepare", "--submit", "--after", "111"])
        self.assertIn("--dependency=afterok:111", run.call_args.args[0])
        job_dir = Path(self.config["run_root"]) / "jobs"
        snapshots = list(job_dir.glob("*.ini"))
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(workflow.load_config(snapshots[0]), self.config)
        self.assertEqual(workflow.load_config(job_dir.parent / "workflow_settings.ini"), self.config)
        self.assertFalse((job_dir.parent / "workflow_settings.json").exists())
        self.assertEqual(len(list(job_dir.glob("*.commit"))), 1)
        self.assertEqual(len(list(job_dir.glob("*.changes.patch"))), 1)

    def test_missing_model_files_stop_before_submission(self):
        config = dict(self.config, models={name: str(self.root / name) for name in workflow.TRAINING})
        with self.assertRaises(ValueError):
            workflow.check_models(config)

    def test_completion_repairs_mixed_and_fully_missing_catalogs(self):
        for existing in (0, 1, 3):
            folder = self.root / str(existing)
            folder.mkdir()
            lists = {kind: [str(folder / (kind + str(i))) for i in range(3)]
                     for kind in ("pred", "sightline", "dlacat")}
            for path in lists["pred"] + lists["dlacat"][:existing]:
                Path(path).touch()
            def repair(sightlines, predictions, catalogs):
                self.assertEqual(catalogs, lists["dlacat"][existing:])
                for path in catalogs:
                    Path(path).touch()
            stack = Mock()
            workflow.finish_catalogs(lists, folder / "all.fits", repair, stack)
            stack.assert_called_once_with(lists["dlacat"], str(folder / "all.fits"))

    def test_missing_prediction_or_failed_repair_prevents_stacking(self):
        lists = {kind: [str(self.root / kind)] for kind in ("pred", "sightline", "dlacat")}
        repair, stack = Mock(), Mock()
        with self.assertRaises(RuntimeError):
            workflow.finish_catalogs(lists, self.root / "out", repair, stack)
        repair.assert_not_called()
        Path(lists["pred"][0]).touch()
        with self.assertRaises(RuntimeError):
            workflow.finish_catalogs(lists, self.root / "out", repair, stack)
        stack.assert_not_called()

    def test_worker_failure_is_recorded_before_a_retry(self):
        root = Path(self.config["run_root"])
        (root / "jobs").mkdir(parents=True)
        (root / "logs").mkdir()
        sightline = root / "sightline.npy"
        sightline.touch()
        lists = {"sightline": [str(sightline)]}
        with patch.object(workflow, "file_lists", return_value=lists), \
             patch.object(workflow, "check_models"), \
             patch.object(workflow, "set_model_environment"), \
             patch.object(workflow, "run", side_effect=subprocess.CalledProcessError(1, "srun")):
            with self.assertRaises(subprocess.CalledProcessError):
                workflow.execute(self.config, "predict")
            self.assertTrue((root / "prediction_failed.txt").is_file())
            worker_snapshots = list((root / "jobs").glob("workers-*.ini"))
            self.assertEqual(len(worker_snapshots), 1)
            self.assertEqual(workflow.load_config(worker_snapshots[0]), self.config)
            with self.assertRaisesRegex(RuntimeError, "previous prediction reported errors"):
                workflow.execute(self.config, "predict")

    def test_catalog_warning_cannot_publish_empty_repair(self):
        catalog = self.root / "catalog.fits"
        def faulty_extract(sightline, prediction, filename):
            Path(filename).write_text("empty fallback catalog")
            print("Warning: Error analyzing sightline 1: bad prediction")
        fake_module = Mock(save_pred=faulty_extract)
        with patch.dict("sys.modules", {"desidlas.prediction.pred_sightline": fake_module}), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            workflow.repair_catalogs(["sightline"], ["prediction"], [str(catalog)])
        self.assertFalse(catalog.exists())
        self.assertFalse(Path(str(catalog) + ".tmp.fits").exists())

    def test_ini_types_comments_and_literal_path_characters(self):
        text = workflow.dump_config(self.supplied)
        text += "\n# Scientific notation and booleans\n[data_extra]\n"
        text = text.replace("\n[data_extra]\n", "\n[prediction]\npeak_threshold = 2e-1\n")
        text = text.replace("release = test", "release = test\nuse_bal = yes\nz_min = 2.2")
        text += "\n[training.low2]\nsteps = 500000\nlr = 1e-5\n"
        text += "\n[slurm]\ngpus = 2\ncpu_time = 01:02:03\n"
        text = text.replace(self.supplied["run_root"], str(self.root / "outputs 100% #test"))
        self.config_path.write_text(text)
        config = workflow.load_config(self.config_path)
        self.assertIs(config["use_bal"], True)
        self.assertEqual(config["z_min"], 2.2)
        self.assertEqual(config["peak_threshold"], 0.2)
        self.assertEqual(config["gpus"], 2)
        self.assertEqual(config["training"]["low2"], {"steps": 500000, "lr": 1e-5})
        command = workflow.training_command(config, "low2")
        self.assertEqual(command[command.index("--training-iters") + 1], "500000")
        self.assertEqual(float(command[command.index("--learning-rate") + 1]), 1e-5)
        snapshot = self.root / "snapshot.ini"
        snapshot.write_text(workflow.dump_config(config))
        self.assertEqual(workflow.load_config(snapshot), config)

    def test_ini_rejects_typos_duplicates_and_implicit_defaults(self):
        base = workflow.dump_config(self.supplied)
        bad_configs = [base + "\n[unknown]\nx = 1\n",
                       base + "\n[slurm]\ngpus = 2\ngpus = 3\n",
                       base + "\n[slurm]\ngup = 4\n",
                       base + "\n[DEFAULT]\nworkers = 64\n",
                       base + "\n[training.high]\nsteps = 1\n",
                       base.replace("data_type = mock", "data_type = mock\nuse_bal = perhaps")]
        for text in bad_configs:
            self.config_path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                workflow.load_config(self.config_path)

    def test_ini_expands_environment_without_configparser_interpolation(self):
        self.config_path.write_text(workflow.dump_config(dict(self.supplied, run_root="${DLA_TEST_ROOT}/output")))
        with patch.dict(os.environ, {"DLA_TEST_ROOT": str(self.root)}):
            self.assertEqual(workflow.load_config(self.config_path)["run_root"], self.supplied["run_root"])

    def test_ini_run_record_allows_only_resource_changes(self):
        root = Path(self.config["run_root"])
        root.mkdir()
        (root / "workflow_settings.ini").write_text(workflow.dump_config(self.config))
        workflow.check_run_identity(dict(self.config, workers=4, gpu_time="02:00:00"))
        with self.assertRaises(ValueError):
            workflow.check_run_identity(dict(self.config, release="other"))

    def test_legacy_config_can_be_read_and_resaved_as_ini(self):
        legacy = self.root / "legacy.json"
        legacy.write_text(json.dumps(self.config))
        loaded = workflow.load_config(legacy)
        self.config_path.write_text(workflow.dump_config(loaded))
        self.assertEqual(workflow.load_config(self.config_path), self.config)


if __name__ == "__main__":
    unittest.main()
