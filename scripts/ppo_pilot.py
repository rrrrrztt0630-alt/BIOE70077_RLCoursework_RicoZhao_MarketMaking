# This script is a short pilot of PPO against the Cartea and Jaimungal agent. Run it from the repo root: python scripts/ppo_pilot.py
#
# It trains PPO for 1,000,000 steps in the market of check_env.py. It trains in 10 rounds of 100,000 steps.
# After each round it plays 1000 episodes with the PPO policy and compares the mean reward with the Cartea and Jaimungal agent.
# Both are played in markets with the same seed, so they see the same market.
# This is a pilot. It shows whether PPO starts to learn and how long training takes. It is not the final experiment.
#
# Code I took from the mbt_gym example notebook Learning_to_make_a_market_with_mbt_gym_and_Stable_Baselines_3.ipynb:
# the wrappers, VecMonitor, the PPO settings and the network size. I did not change them.
# I used mbt_gym at commit 1e1aa38 from github.com/JJJerome/mbt_gym. It has a BSD 3-Clause licence.
# I did not change the other PPO settings of stable-baselines3 either, so gamma and the learning rate keep their defaults.
# The notebook trains for 10,000,000 steps. I train for 1,000,000 steps, because this is only a pilot.
#
# Code I took from stable-baselines3: the PPO class and VecMonitor. I used version 1.6.2.
#
# Code added for this pilot: the 10 training rounds, the two evaluation functions, the checks, the printed output and the saved files.
# I took make_env and run_policy from my own scripts/check_env.py.
#
# I fix the random seeds. The training market and PPO use seed 123. The evaluation market uses seed 456.
# The market gives its random processes the seeds seed + 1, seed + 2 and so on. So the two seeds are far apart, to keep the processes apart.
# The same seeds, settings and software versions should give the same numbers.

import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# I take the market and the play function from my scripts/check_env.py. It also adds mbt_gym to the Python path.
from scripts.check_env import MBT_GYM_DIR, N_EPISODES, N_STEPS, make_env, run_policy

import gym
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent
from mbt_gym.gym.StableBaselinesTradingEnvironment import StableBaselinesTradingEnvironment
from mbt_gym.gym.wrappers import ReduceStateSizeWrapper

MBT_GYM_COMMIT = "1e1aa38"
ROOT = Path(__file__).resolve().parents[1]

# Settings of the notebook
# One round collects n_steps steps from each of the N_EPISODES episodes, so it is one whole episode for each of them.
PPO_N_STEPS = N_STEPS
PPO_BATCH_SIZE = PPO_N_STEPS * N_EPISODES // 10
PPO_N_EPOCHS = 3
NET_ARCH = [dict(pi=[256, 256], vf=[256, 256])]

# My settings for this pilot
TRAIN_SEED = 123
EVAL_SEED = 456
N_ROUNDS = 10
STEPS_PER_ROUND = PPO_N_STEPS * N_EPISODES
RUN_ID = f"ppo-pilot-seed{TRAIN_SEED}"


def evaluate_ppo(model):
    """Plays the PPO policy in a new market with the evaluation seed and returns the total reward of each episode."""
    market = make_env()
    market.seed(EVAL_SEED)
    env = ReduceStateSizeWrapper(market)

    def policy(obs):
        return model.predict(obs, deterministic=True)[0]

    return run_policy(env, policy)


def evaluate_cj():
    """Plays the Cartea and Jaimungal agent in a new market with the evaluation seed and returns the total reward of each episode."""
    market = make_env()
    market.seed(EVAL_SEED)
    agent = CarteaJaimungalMmAgent(env=market)
    return run_policy(market, agent.get_action)


def git_state(folder):
    """Returns the git commit of a folder, and says if it has uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True,
                                check=True).stdout.strip()
        changes = subprocess.run(["git", "status", "--porcelain"], cwd=folder, capture_output=True, text=True,
                                 check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "not a git repository"
    return commit + (" (with uncommitted changes)" if changes else "")


def now():
    """Returns the current time as text."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def main():
    out = ROOT / "results" / "raw" / RUN_ID
    if out.exists():
        sys.exit(f"{out} already exists. Rename or remove it to run again.")

    # One thread keeps the numbers the same from run to run.
    torch.set_num_threads(1)

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gym": gym.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
    }
    meta = {
        "run_id": RUN_ID,
        "name": "ppo-pilot",
        "label": "Pilot of PPO against the Cartea and Jaimungal agent",
        "command": sys.argv,
        "started": now(),
        "git_commit": git_state(ROOT),
        "mbt_gym_commit": git_state(MBT_GYM_DIR),
        "versions": versions,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "status": "running",
    }
    out.mkdir(parents=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    start = time.perf_counter()
    try:
        print(f"Python {versions['python']} | numpy {versions['numpy']} | gym {versions['gym']} | "
              f"stable-baselines3 {versions['stable_baselines3']} | torch {versions['torch']}")
        print(f"mbt_gym commit {meta['mbt_gym_commit']}")
        if not meta["mbt_gym_commit"].startswith(MBT_GYM_COMMIT):
            print(f"Warning: this script was written for mbt_gym at commit {MBT_GYM_COMMIT}. "
                  "This is another commit, so the numbers may differ.")

        train_market = ReduceStateSizeWrapper(make_env())
        train_env = StableBaselinesTradingEnvironment(train_market)
        train_env = VecMonitor(train_env)
        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=PPO_N_STEPS,
            batch_size=PPO_BATCH_SIZE,
            n_epochs=PPO_N_EPOCHS,
            policy_kwargs=dict(net_arch=NET_ARCH),
            seed=TRAIN_SEED,
            device="cpu",
        )

        # I read the settings back from the model, so the file shows what PPO really used.
        meta["settings"] = {
            "n_episodes": N_EPISODES,
            "n_rounds": N_ROUNDS,
            "steps_per_round": STEPS_PER_ROUND,
            "train_seed": TRAIN_SEED,
            "eval_seed": EVAL_SEED,
            "n_steps": model.n_steps,
            "batch_size": model.batch_size,
            "n_epochs": model.n_epochs,
            "net_arch": NET_ARCH,
            "gamma": model.gamma,
            "gae_lambda": model.gae_lambda,
            "learning_rate": model.learning_rate,
            "clip_range": model.clip_range(1.0),
            "ent_coef": model.ent_coef,
            "vf_coef": model.vf_coef,
            "max_grad_norm": model.max_grad_norm,
            "device": str(model.device),
        }

        print(f"PPO with n_steps {model.n_steps}, batch size {model.batch_size}, epochs {model.n_epochs}, "
              f"gamma {model.gamma}, seed {TRAIN_SEED}")
        print(f"{N_ROUNDS} rounds of {STEPS_PER_ROUND} steps. Evaluation in {N_EPISODES} episodes with seed {EVAL_SEED}.")

        cj_rewards = evaluate_cj()
        cj_mean = float(cj_rewards.mean())
        print(f"Cartea and Jaimungal agent: mean reward {cj_mean:.2f}")
        print("The gap to CJ is the PPO mean reward minus the CJ mean reward.")

        rows = []
        ppo_rewards = evaluate_ppo(model)
        ppo_mean = float(ppo_rewards.mean())
        rows.append({"round": 0, "timesteps": 0, "ppo_mean": ppo_mean, "gap_to_cj": ppo_mean - cj_mean,
                     "train_seconds": 0.0})
        print(f"round 0, timesteps 0, PPO mean reward {ppo_mean:.2f}, gap to CJ {ppo_mean - cj_mean:.2f}")

        train_seconds = 0.0
        for round_number in range(1, N_ROUNDS + 1):
            round_start = time.perf_counter()
            model.learn(total_timesteps=STEPS_PER_ROUND, reset_num_timesteps=False)
            round_seconds = time.perf_counter() - round_start
            train_seconds += round_seconds

            if model.num_timesteps != round_number * STEPS_PER_ROUND:
                raise ValueError(f"After round {round_number} the model has {model.num_timesteps} steps. "
                                 f"It should have {round_number * STEPS_PER_ROUND}.")

            ppo_rewards = evaluate_ppo(model)
            if not np.isfinite(ppo_rewards).all():
                raise ValueError(f"Round {round_number}: the PPO rewards must all be finite numbers.")
            ppo_mean = float(ppo_rewards.mean())
            row = {
                "round": round_number,
                "timesteps": model.num_timesteps,
                "ppo_mean": ppo_mean,
                "gap_to_cj": ppo_mean - cj_mean,
                "train_seconds": round(round_seconds, 1),
            }
            rows.append(row)
            meta["results"] = rows
            print(f"round {round_number}, timesteps {model.num_timesteps}, PPO mean reward {ppo_mean:.2f}, "
                  f"gap to CJ {ppo_mean - cj_mean:.2f}, training time {round_seconds:.1f} s")

        print(f"Total training time: {train_seconds:.1f} s")

        with open(out / "learning_curve.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        np.savetxt(out / "final_rewards.csv", np.column_stack([ppo_rewards, cj_rewards]), delimiter=",",
                   header="ppo,cj", comments="", fmt="%.17g")
        meta["train_seconds"] = round(train_seconds, 1)
        meta["status"] = "completed"
    except BaseException:
        meta["status"] = "failed"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        meta["finished"] = now()
        meta["wall_clock_seconds"] = round(time.perf_counter() - start, 1)
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"time: {meta['wall_clock_seconds']} s")
    print(f"saved in {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
