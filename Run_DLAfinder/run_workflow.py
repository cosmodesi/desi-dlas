"""Submit configured Perlmutter jobs using the existing DLA finder scripts.

Only the standard library is needed to preview or submit a job. Scientific
dependencies are loaded inside the configured Conda environment on compute nodes.
"""
import argparse
import configparser
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
STAGES = ("prepare", "predict", "shards", "train")
DEFAULTS = {
    "survey": "main", "program": "dark", "version": "",
    "z_min": 2.1, "z_max": 5.8, "use_bal": False,
    "workers": 64, "gpus": 4, "cpus_per_gpu": 4,
    "batch_size": 512, "max_windows": 16384,
    "peak_threshold": 0.2, "confidence_level": 0.5,
    "cpu_account": "desi", "gpu_account": "desi_g",
    "cpu_time": "04:00:00", "gpu_time": "04:00:00",
    "train_time": "08:00:00", "qos": "regular", "training": {},
}
TRAINING = {
    "low1": dict(steps=200000, size=600, channels=4, lr=1e-5, alpha=0.5,
                 center=20.5, offset_weight=0.1, density_weight=5.0),
    "low2": dict(steps=500000, size=600, channels=4, lr=1e-5, alpha=0.5,
                 center=20.5, offset_weight=0.1, density_weight=5.0),
    "mid": dict(steps=800000, size=400, channels=1, lr=5e-5, alpha=0.25,
                center=0.0, offset_weight=1.0, density_weight=1.0),
}
RUNTIME_KEYS = {"workers", "gpus", "cpus_per_gpu", "cpu_account", "gpu_account",
                "cpu_time", "gpu_time", "train_time", "qos"}
ERROR_MARKERS = ("ERROR", "Error preprocessing", "Failed to", "Traceback",
                 "Error analyzing sightline", "Error processing file")
INI_SECTIONS = {
    "data": ("data_type", "release", "survey", "program", "version", "z_min", "z_max", "use_bal"),
    "paths": ("spectra_root", "qso_catalog", "run_root", "conda_env"),
    "slurm": ("cpu_account", "gpu_account", "qos", "workers", "gpus", "cpus_per_gpu",
              "cpu_time", "gpu_time", "train_time"),
    "prediction": ("batch_size", "max_windows", "peak_threshold", "confidence_level"),
}


def read_ini(path):
    parser = configparser.ConfigParser(interpolation=None)
    try:
        with Path(path).open() as handle:
            parser.read_file(handle)
        if parser.defaults():
            raise ValueError("Use explicit INI sections instead of [DEFAULT]")
        supplied = {}
        for section in parser.sections():
            if section in INI_SECTIONS:
                allowed = INI_SECTIONS[section]
                target = supplied
                defaults = DEFAULTS
            elif section == "models":
                allowed = TRAINING
                target = supplied.setdefault("models", {})
                defaults = {}
            elif section.startswith("training.") and section.split(".", 1)[1] in TRAINING:
                bucket = section.split(".", 1)[1]
                allowed = ("steps", "lr")
                target = supplied.setdefault("training", {}).setdefault(bucket, {})
                defaults = TRAINING[bucket]
            else:
                raise ValueError("Unknown INI section: [" + section + "]")
            for key, value in parser[section].items():
                if key not in allowed:
                    raise ValueError("Unknown setting in [" + section + "]: " + key)
                if "\n" in value or "\r" in value:
                    raise ValueError(f"Use a single-line value for [{section}] {key}")
                try:
                    kind = type(defaults.get(key, ""))
                    if kind is bool:
                        value = parser.getboolean(section, key)
                    elif kind in (int, float):
                        value = kind(value)
                except ValueError as error:
                    raise ValueError(f"Invalid [{section}] {key}: {value}") from error
                target[key] = value
        return supplied
    except configparser.Error as error:
        raise ValueError("Invalid INI configuration: " + str(error)) from error


def dump_config(config):
    """Write editable INI snapshots, preserving literal %, # and ${VARIABLE}."""
    allowed = {key for keys in INI_SECTIONS.values() for key in keys} | {"models", "training"}
    if set(config) - allowed:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(set(config) - allowed)))
    parser = configparser.ConfigParser(interpolation=None)
    for section, keys in INI_SECTIONS.items():
        values = {key: str(config[key]).lower() if isinstance(config[key], bool) else str(config[key])
                  for key in keys if key in config}
        if values:
            parser[section] = values
    if "models" in config:
        parser["models"] = config["models"]
    for bucket, values in config.get("training", {}).items():
        parser["training." + bucket] = {key: str(value) for key, value in values.items()}
    for section in parser.sections():
        for key, value in parser[section].items():
            if "\n" in value or "\r" in value:
                raise ValueError(f"Use a single-line value for [{section}] {key}")
    output = io.StringIO()
    parser.write(output)
    return output.getvalue()


def load_config(path):
    config = copy.deepcopy(DEFAULTS)
    # Read old saved configurations so existing runs can migrate to INI.
    supplied = json.loads(Path(path).read_text()) if Path(path).suffix == ".json" else read_ini(path)
    if not isinstance(supplied, dict):
        raise ValueError("Configuration must contain named settings")
    allowed = set(DEFAULTS) | {"data_type", "release", "spectra_root",
                              "qso_catalog", "run_root", "conda_env", "models"}
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
    config.update(supplied)
    for key in ("data_type", "release", "spectra_root", "run_root", "conda_env"):
        if not config.get(key):
            raise ValueError("Missing configuration key: " + key)
    if config["data_type"] not in ("mock", "data"):
        raise ValueError("data_type must be mock or data")
    if config["data_type"] == "data" and not config.get("qso_catalog"):
        raise ValueError("Observational data require qso_catalog")
    if type(config["use_bal"]) is not bool:
        raise ValueError("use_bal must be true or false")
    for key in ("workers", "gpus", "cpus_per_gpu", "batch_size", "max_windows"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(key + " must be a positive integer")
    if config["gpus"] > 4:
        raise ValueError("This workflow supports one Perlmutter node, at most 4 GPUs")
    if not config["z_min"] < config["z_max"]:
        raise ValueError("z_min must be smaller than z_max")
    for key in ("peak_threshold", "confidence_level"):
        if not 0 <= config[key] <= 1:
            raise ValueError(key + " must be between 0 and 1")
    for key in ("cpu_time", "gpu_time", "train_time"):
        if not re.fullmatch(r"\d{1,3}:[0-5]\d:[0-5]\d", config[key]):
            raise ValueError(key + " must use HH:MM:SS")
    for key in ("cpu_account", "gpu_account", "qos"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", config[key]):
            raise ValueError("Invalid Slurm setting: " + key)

    def expand(value):
        value = os.path.expanduser(os.path.expandvars(value))
        placeholders = re.findall(r"(?:^|[/\\\\])DIR_[A-Z0-9_]+(?=$|[/\\\\])", value)
        if placeholders:
            name = placeholders[0].strip("/\\")
            raise ValueError("Replace " + name + " with your own absolute path in the configuration")
        if "$" in value:
            raise ValueError("Unresolved environment variable in path: " + value)
        if not Path(value).is_absolute():
            raise ValueError("Use an absolute path: " + value)
        return str(Path(value))

    for key in ("spectra_root", "qso_catalog", "run_root", "conda_env"):
        if config.get(key):
            config[key] = expand(config[key])
    if "models" in config:
        if set(config["models"]) != set(TRAINING):
            raise ValueError("models must specify low1, low2 and mid checkpoint prefixes")
        config["models"] = {key: expand(value) for key, value in config["models"].items()}
        if any(value.endswith(".ckpt") for value in config["models"].values()):
            raise ValueError("Model prefixes must omit .ckpt")
    if set(config["training"]) - set(TRAINING):
        raise ValueError("training keys must be low1, low2 or mid")
    for bucket, overrides in config["training"].items():
        if set(overrides) - {"steps", "lr"}:
            raise ValueError("Training overrides support steps and lr only")
        if "steps" in overrides and (type(overrides["steps"]) is not int or overrides["steps"] < 1):
            raise ValueError("Training steps must be a positive integer")
        if "lr" in overrides and not overrides["lr"] > 0:
            raise ValueError("Training lr must be positive")
    return config


def partition(total, workers, rank):
    """Return a disjoint half-open interval, including empty ranks."""
    chunk = (total + workers - 1) // workers
    start = min(rank * chunk, total)
    return start, min(start + chunk, total)


def common_args(config):
    root = Path(config["run_root"])
    args = ["--data-type", config["data_type"], "--release", config["release"],
            "--spectra-root", config["spectra_root"],
            "--sightline-root", str(root / "sightlines"),
            "--list-cache-root", str(root / "cache"),
            "--scratch-out", str(root / "catalogs"),
            "--list-cache-tag", "workflow", "--output-layout", "k/j"]
    if config["data_type"] == "data":
        args += ["--qso-catalog", config["qso_catalog"],
                 "--survey", config["survey"], "--program", config["program"],
                 "--version", config["version"],
                 "--z-min", str(config["z_min"]), "--z-max", str(config["z_max"])]
        if config["use_bal"]:
            args.append("--use-bal")
    return args


def training_command(config, bucket):
    params = dict(TRAINING[bucket], **config["training"].get(bucket, {}))
    root = Path(config["run_root"])
    output = root / "models" / bucket
    return [sys.executable, str(REPO / "desidlas/training/training.py"),
            "-r", str(root / "shards" / bucket / "*_*.npy"),
            "--split", "0.2", "--split-seed", "42",
            "-c", str(output / "current"), "-o", str(output / "metrics.csv"),
            "-t", str(params["size"]), "-m", str(params["channels"]),
            "--training-iters", str(params["steps"]), "--learning-rate", str(params["lr"]),
            "--pos-weight", "1.0", "--use-focal", "--focal-gamma", "2.0",
            "--focal-alpha", str(params["alpha"]), "--lr-decay-steps", str(params["steps"]),
            "--lr-warmup-steps", "20000", "--lr-min-ratio", "0.1", "--clip-norm", "5.0",
            "--coldensity-center", str(params["center"]),
            "--offset-loss-weight", str(params["offset_weight"]),
            "--coldensity-loss-weight", str(params["density_weight"])]


def run(command, **kwargs):
    print(shlex.join(map(str, command)), flush=True)
    subprocess.run(command, check=True, **kwargs)


def set_model_environment(config):
    # Prevent an old interactive shell from silently overriding the config.
    for key in list(os.environ):
        if key.startswith("DESIDLAS_"):
            del os.environ[key]
    for bucket, prefix in config.get("models", {}).items():
        os.environ["DESIDLAS_CKPT_" + bucket.upper()] = prefix
    os.environ["DESIDLAS_LOW_SMOOTH"] = "1"
    os.environ["DESIDLAS_PEAK_THRESH"] = str(config["peak_threshold"])
    os.environ["DESIDLAS_LEVEL"] = str(config["confidence_level"])


def check_models(config):
    if "models" not in config:
        raise ValueError("Prediction requires models.low1, models.low2 and models.mid")
    for prefix in config["models"].values():
        for suffix in (".ckpt.meta", ".ckpt.index"):
            if not Path(prefix + suffix).is_file():
                raise ValueError("Missing model file: " + prefix + suffix)
        if not list(Path(prefix).parent.glob(Path(prefix).name + ".ckpt.data-*")):
            raise ValueError("Missing checkpoint data: " + prefix)


def check_run_identity(config):
    """Allow resource changes, but never mix datasets or models in one run root."""
    root = Path(config["run_root"])
    identity = {key: value for key, value in config.items() if key not in RUNTIME_KEYS}
    records = [root / "workflow_settings.ini", root / "workflow_settings.json"]
    found = False
    for record in records:
        if not record.exists():
            continue
        found = True
        previous = load_config(record) if record.suffix == ".ini" else json.loads(record.read_text())
        previous = {key: value for key, value in previous.items() if key not in RUNTIME_KEYS}
        if previous != identity:
            raise ValueError("Input/model/settings changed: choose a new run_root")
    if not found and root.exists() and any(root.iterdir()):
        raise ValueError("run_root already contains unregistered files; choose an empty directory")
    return identity


def file_lists(config, rebuild=False):
    from Run_DLAfinder import desi_DLAfinder_run as runner
    args = runner.parse_args(common_args(config) + (["--rebuild-list"] if rebuild else []))
    patterns = runner._default_patterns(config["data_type"])
    patterns["output_layout"] = "k/j"
    lists = runner._load_or_build_lists(args, patterns)
    if len(lists["sightline"]) == 0:
        raise RuntimeError("No input files matched; check spectra_root and the QSO selection")
    return lists


def require_files(paths, description):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} {description}; first: {missing[0]}")


def finish_catalogs(lists, output, repair, stack):
    """Repair every missing per-file catalog, even after a partly completed run."""
    require_files(lists["pred"], "prediction files")
    missing = [i for i, path in enumerate(lists["dlacat"]) if not Path(path).is_file()]
    if missing:
        repair([lists["sightline"][i] for i in missing],
               [lists["pred"][i] for i in missing],
               [lists["dlacat"][i] for i in missing])
    require_files(lists["dlacat"], "catalog files")
    stack(lists["dlacat"], str(output))


def repair_catalogs(sightlines, predictions, catalogs):
    # The legacy bulk helper catches exceptions and writes empty catalogs. Here
    # a failed extraction must stop the job before the combined catalog is made.
    from desidlas.prediction.pred_sightline import save_pred
    for sightline, prediction, catalog in zip(sightlines, predictions, catalogs):
        temporary = Path(str(catalog) + ".tmp.fits")
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                save_pred(sightline, prediction, filename=str(temporary))
            if any(marker in output.getvalue() for marker in ERROR_MARKERS):
                raise RuntimeError("Catalog extraction reported an error: " + str(catalog))
            temporary.replace(catalog)
        finally:
            print(output.getvalue(), end="", flush=True)
            if temporary.exists():
                temporary.unlink()


def execute(config, stage, bucket=None):
    root = Path(config["run_root"])
    runner = REPO / "Run_DLAfinder/desi_DLAfinder_run.py"
    set_model_environment(config)
    lists = file_lists(config, rebuild=(stage == "prepare"))
    if stage == "prepare":
        if config["data_type"] == "mock":
            require_files(lists["spectra"], "spectra files")
            require_files(lists["zbest"], "redshift files")
            require_files(lists["truth"], "truth files for labelled mock preparation")
            command = [sys.executable, str(REPO / "desidlas/training/make_sightlines_mock.py"),
                       "--spectra-root", config["spectra_root"],
                       "--out-root", str(root / "sightlines"), "--workers", str(config["workers"])]
        else:
            command = [sys.executable, str(runner), *common_args(config),
                       "--generate-sightlines", "--sightlines-only", "--cpu-only",
                       "--sightline-workers", str(config["workers"])]
        run(["srun", "-n", "1", "-c", str(config["workers"]), *command])
        require_files(lists["sightline"], "prepared sightline files")
    elif stage == "shards":
        require_files(lists["sightline"], "prepared sightline files")
        if any((root / "shards").glob("**/*.npy")):
            raise RuntimeError("Shards already exist; use a new run_root for a new training preparation")
        run(["srun", "-n", "1", "-c", str(config["workers"]), sys.executable,
             str(REPO / "desidlas/training/make_training_shards.py"),
             "--sightline-root", str(root / "sightlines"), "--out-root", str(root / "shards"),
             "--workers", str(config["workers"]), "--chunk-size", "200",
             "--low-min-s2n", "0", "--low-mid-s2n", "1.5",
             "--low-pos-frac", "0.5", "--mid-pos-frac", "0.5",
             "--pos-sample-kernel-percent", "0.3", "--low-pos-sample-percent", "0.2", "--low-smooth"])
        for name in TRAINING:
            if not any((root / "shards" / name).glob("*_*.npy")):
                raise RuntimeError("No training shards produced for " + name)
    elif stage == "train":
        if len(list((root / "shards" / bucket).glob("*_*.npy"))) < 5:
            raise RuntimeError("Training needs at least five shards for its 20% validation split")
        output = root / "models" / bucket
        if output.exists() and any(output.iterdir()):
            raise RuntimeError("Training output already exists; use the manual guide to resume a checkpoint")
        output.mkdir(parents=True, exist_ok=True)
        run(["srun", "-n", "1", "-c", str(config["cpus_per_gpu"]),
             "--gpus-per-task=1", "--gpu-bind=single:1",
             "--chdir=" + str(output), *training_command(config, bucket)])
    elif stage == "predict":
        failure_record = root / "prediction_failed.txt"
        if failure_record.exists():
            raise RuntimeError("A previous prediction reported errors; inspect " + str(failure_record)
                               + " and use a new run_root after fixing the cause")
        check_models(config)
        require_files(lists["sightline"], "prepared sightline files")
        count = len(lists["sightline"])
        attempt = os.environ.get("SLURM_JOB_ID", uuid.uuid4().hex[:8])
        log_pattern = str(root / "logs" / ("prediction-" + attempt + "-task%t.log"))
        # A separate immutable config belongs to this job; workers never reread
        # the user's editable example file.
        worker_config = root / "jobs" / ("workers-" + attempt + ".ini")
        worker_config.write_text(dump_config(config))
        try:
            run(["srun", "--ntasks=" + str(config["gpus"]),
                 "--cpus-per-task=" + str(config["cpus_per_gpu"]),
                 "--gpus-per-task=1", "--gpu-bind=single:1", "--cpu-bind=cores",
                 "--output=" + log_pattern, "--error=" + log_pattern,
                 sys.executable, str(SCRIPT), str(worker_config), "predict",
                 "--worker-total", str(count)])
        except subprocess.CalledProcessError:
            failure_record.write_text("GPU job failed; inspect worker logs: " + log_pattern + "\n")
            raise
        for rank in range(config["gpus"]):
            log = Path(log_pattern.replace("%t", str(rank)))
            require_files([log], "worker logs")
            text = log.read_text(errors="replace")
            if any(marker in text for marker in ERROR_MARKERS):
                failure_record.write_text("Prediction error in " + str(log) + "\n")
                raise RuntimeError("Prediction reported an error; inspect " + str(log))
        from Run_DLAfinder.desi_DLAfinder_run import _stack_dla_catalogs
        finish_catalogs(lists, root / "dlacat.fits", repair_catalogs, _stack_dla_catalogs)
        print("Combined raw CNN catalog: " + str(root / "dlacat.fits"))


def worker(config, total):
    rank = int(os.environ["SLURM_PROCID"])
    start, end = partition(total, config["gpus"], rank)
    print(f"GPU task {rank}: files [{start}, {end})", flush=True)
    if start == end:
        return
    set_model_environment(config)
    run([sys.executable, str(REPO / "Run_DLAfinder/desi_DLAfinder_run.py"),
         *common_args(config), "--value", str(start), "--length", str(end - start),
         "--batch-size", str(config["batch_size"]), "--max-windows", str(config["max_windows"]),
         "--skip-existing-pred", "--fill-missing-dlacat"])


def job_script(config, stage, bucket, snapshot, log_path):
    gpu = stage in ("predict", "train")
    tasks = config["gpus"] if stage == "predict" else 1
    cpus = config["cpus_per_gpu"] if gpu else config["workers"]
    account = config["gpu_account"] if gpu else config["cpu_account"]
    duration = config["train_time"] if stage == "train" else config["gpu_time"] if gpu else config["cpu_time"]
    lines = ["#!/bin/bash -l", "#SBATCH --nodes=1", "#SBATCH --constraint=" + ("gpu" if gpu else "cpu"),
             "#SBATCH --account=" + account, "#SBATCH --qos=" + config["qos"],
             "#SBATCH --time=" + duration, "#SBATCH --ntasks=" + str(tasks),
             "#SBATCH --cpus-per-task=" + str(cpus),
             "#SBATCH --output=" + shlex.quote(str(log_path)), "#SBATCH --error=" + shlex.quote(str(log_path))]
    if gpu:
        lines.append("#SBATCH --gpus-per-task=1")
    command = ["python3", str(SCRIPT), str(snapshot), stage, "--execute"]
    if bucket:
        command += ["--bucket", bucket]
    lines += ["set -euo pipefail", "module load python",
              'source "$(conda info --base)/etc/profile.d/conda.sh"',
              "conda activate " + shlex.quote(config["conda_env"]),
              "export PYTHONPATH=" + shlex.quote(str(REPO)) + '${PYTHONPATH:+:$PYTHONPATH}',
              "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2",
              "ulimit -n 65535", "cd " + shlex.quote(str(REPO)), shlex.join(command)]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="INI file with data, paths, models and Slurm settings")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--bucket", choices=tuple(TRAINING))
    parser.add_argument("--submit", action="store_true", help="Submit with sbatch; otherwise preview only")
    parser.add_argument("--after", help="Wait for this successful Slurm job ID")
    parser.add_argument("--execute", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-total", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.stage in ("train", "shards") and config["data_type"] != "mock":
        parser.error("Training and shards require data_type=mock")
    if (args.stage == "train") != bool(args.bucket):
        parser.error("Supply --bucket only for the train stage")
    if args.after and not re.fullmatch(r"\d+", args.after):
        parser.error("--after must be a numeric Slurm job ID")
    sys.path.insert(0, str(REPO))
    if args.worker_total is not None:
        worker(config, args.worker_total)
        return
    if args.execute:
        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("Execution must run inside a Slurm job")
        execute(config, args.stage, args.bucket)
        return
    if args.stage == "predict" and "models" not in config:
        parser.error("Prediction requires three model prefixes in the configuration")
    check_run_identity(config)
    root = Path(config["run_root"])
    attempt = args.stage + ("-" + args.bucket if args.bucket else "") + "-" + uuid.uuid4().hex[:8]
    snapshot = root / "jobs" / (attempt + ".ini")
    script_path = root / "jobs" / (attempt + ".sh")
    text = job_script(config, args.stage, args.bucket, snapshot, root / "logs" / (attempt + "-%j.log"))
    if not args.submit:
        print(text)
        print("Preview only. Add --submit to queue this job. No files written.")
        return
    require_files([Path(config["conda_env"]) / "bin/python"], "Conda Python executables")
    if not Path(config["spectra_root"]).is_dir():
        raise ValueError("Missing spectra_root: " + config["spectra_root"])
    if config["data_type"] == "data":
        require_files([config["qso_catalog"]], "QSO catalogs")
    if args.stage == "predict":
        check_models(config)
    root.mkdir(parents=True, exist_ok=True)
    (root / "workflow_settings.ini").write_text(dump_config(config))
    for directory in ("jobs", "logs"):
        (root / directory).mkdir(exist_ok=True)
    snapshot.write_text(dump_config(config))
    script_path.write_text(text)
    for label, command in (("commit", ["git", "-C", str(REPO), "rev-parse", "HEAD"]),
                           ("changes.patch", ["git", "-C", str(REPO), "diff", "HEAD"]),
                           ("status", ["git", "-C", str(REPO), "status", "--short"])):
        result = subprocess.run(command, text=True, capture_output=True, check=True)
        (root / "jobs" / (attempt + "." + label)).write_text(result.stdout)
    command = ["sbatch", "--parsable"]
    if args.after:
        command.append("--dependency=afterok:" + args.after)
    result = subprocess.run(command + [str(script_path)], text=True, capture_output=True, check=True)
    print("Submitted job " + result.stdout.strip())
    print("Saved config and job script: " + str(snapshot.parent / attempt))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
