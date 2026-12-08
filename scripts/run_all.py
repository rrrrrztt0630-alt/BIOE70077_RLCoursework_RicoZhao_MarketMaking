"""Run every configuration for every seed, one process per run.

    python scripts/run_all.py --seeds 0 1 2 3 4
    python scripts/run_all.py --seeds 0 1 2 --configs configs/baseline.yaml

A run whose folder already holds a completed run is skipped, so the script can be started again after an
interruption (a Colab session ending, for example). A run that failed or did not finish is kept, renamed
<run id>-incomplete-<time>, and started again: report such runs in the paper rather than deleting them.
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Run every configuration for every seed.")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--configs", nargs="+", help="default: every .yaml file in configs/")
    args = parser.parse_args()
    configs = [Path(c) for c in args.configs] if args.configs else sorted((ROOT / "configs").glob("*.yaml"))
    raw = ROOT / "results" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    done = skipped = 0
    failed = []
    for config in configs:
        name = yaml.safe_load(config.read_text(encoding="utf-8"))["name"]
        for seed in args.seeds:
            folder = raw / f"{name}-seed{seed}"
            if folder.exists():
                meta = folder / "metadata.json"
                status = json.loads(meta.read_text(encoding="utf-8")).get("status") if meta.exists() else "unknown"
                if status == "completed":
                    skipped += 1
                    continue
                kept = folder.with_name(f"{folder.name}-incomplete-{stamp}")
                folder.rename(kept)
                print(f"kept the {status} run as {kept.name}")
            result = subprocess.run([sys.executable, str(ROOT / "src" / "run_experiment.py"), "--config", str(config), "--seed", str(seed)])
            if result.returncode == 0:
                done += 1
            else:
                failed.append(f"{name}-seed{seed}")
    print(f"\n{done} runs completed, {skipped} already done and skipped, {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
