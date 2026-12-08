"""Run one condition of an experiment for one seed, and keep everything about the run.

    python src/run_experiment.py --config configs/baseline.yaml --seed 0

Each run gets its own folder, results/raw/<name>-seed<k>/, holding:
  config.yaml     the configuration used, copied unchanged
  metadata.json   seed, start and end times, wall-clock time, software versions, hardware, git commit, status
  progress.csv    the values the training code logs, one row per call to log(...)
  error.txt       the traceback, if the run failed

The training code is named in the configuration (entry: module:function). It is called as
function(params, seed, log), where log(name=value, ...) adds one row to progress.csv.
"""
import argparse
import csv
import datetime
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def set_seeds(seed):
    """Seed every random number generator the run might use."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + (" (with uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "not a git repository"


def versions(extra):
    found = {"python": platform.python_version()}
    for name in ["numpy", "yaml"] + list(extra):
        try:
            found[name] = importlib.import_module(name).__version__
        except Exception:
            found[name] = "not installed"
    return found


def hardware():
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class CsvLog:
    """log(episode=3, train_return=-25.0) adds a row to progress.csv. A new name adds a column."""

    def __init__(self, path):
        self.path, self.rows, self.names = path, [], []

    def __call__(self, **values):
        for name in values:
            if name not in self.names:
                self.names.append(name)
        self.rows.append(values)
        if len(self.rows) % 200 == 0:
            self.flush()

    def flush(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.names, restval="")
            writer.writeheader()
            writer.writerows(self.rows)


def main():
    parser = argparse.ArgumentParser(description="Run one condition of an experiment for one seed.")
    parser.add_argument("--config", required=True, help="a configuration file in configs/")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", default=str(ROOT / "results" / "raw"), help="where run folders go")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_id = f"{config['name']}-seed{args.seed}"
    out = Path(args.out) / run_id
    if out.exists():
        sys.exit(f"{out} already exists. Rename or remove it to run again (scripts/run_all.py does this for you).")
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    try:
        config_file = config_path.relative_to(ROOT).as_posix()
    except ValueError:
        config_file = config_path.as_posix()
    meta = {"run_id": run_id, "name": config["name"], "label": config.get("label", config["name"]), "seed": args.seed,
            "config_file": config_file, "started": now(), "git_commit": git_commit(),
            "versions": versions(config.get("record_versions", [])), "hardware": hardware(), "status": "running"}

    def save_meta():
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    save_meta()
    log = CsvLog(out / "progress.csv")
    start = time.perf_counter()
    try:
        module_name, function_name = config["entry"].split(":")
        train = getattr(importlib.import_module(module_name), function_name)
        set_seeds(args.seed)
        train(config.get("params", {}), args.seed, log)
        meta["status"] = "completed"
    except BaseException:
        meta["status"] = "failed"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        log.flush()
        meta["finished"] = now()
        meta["wall_clock_seconds"] = round(time.perf_counter() - start, 1)
        save_meta()
    print(f"{run_id}: completed in {meta['wall_clock_seconds']} s -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
