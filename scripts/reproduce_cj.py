# This script reproduces a test from the mbt_gym authors. Run it with: python scripts/reproduce_cj.py
#
# The test is in the notebook Test_2_-_replicate_CJP_2015_-_closed-form_solution_for_value_function.ipynb.
# It plays 1000 episodes with the Cartea and Jaimungal agent and takes the total reward of each episode.
# It also calculates the true value of the agent. This is the average total reward that the maths of
# Cartea, Jaimungal and Penalva (2015) predicts. Then it checks with a t-test that the two numbers agree.
# It does this for the base market settings of the notebook and for its three alternative sets of settings.
# It does not train anything.
#
# Code I took from mbt_gym: all the mbt_gym classes and functions I import.
# I did not change any of them. I used mbt_gym at commit 1e1aa38 from github.com/JJJerome/mbt_gym.
# It has a BSD 3-Clause licence.
#
# Code I adapted from the notebook: the four sets of market settings, the market, the total reward of an episode,
# the true value and the t-test. I changed how they are written, but not what they calculate.
#
# Code I wrote myself: the loop over the sets and seeds, the checks, the printed table and the saved files.
#
# I made two changes to the way the notebook runs the test:
# 1. I do not give max_inventory to the agent. At commit 1e1aa38 the agent does not accept it.
#    The agent reads the value from the market instead, and it is 100 in both cases.
# 2. I play each set once, in a new market. The notebook plays Base, Part I and Part II twice in the same market
#    and tests the second run. The option --notebook-rollouts does the same as the notebook.
#
# I fix the random seed of the market, as the notebook does.
# The same seed, settings and software versions give the same numbers.

import argparse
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

# mbt_gym is in the folder next to my repo: RLCoursework/mbt_gym
ROOT = Path(__file__).resolve().parents[1]
MBT_GYM_DIR = Path(__file__).resolve().parents[2] / "mbt_gym"
if not (MBT_GYM_DIR / "mbt_gym").is_dir():
    sys.exit(f"mbt_gym was not found at {MBT_GYM_DIR}. It must be cloned next to my repo, in RLCoursework/mbt_gym.")
sys.path.insert(0, str(MBT_GYM_DIR))

import gym
import scipy
import torch
from scipy import stats

from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent
from mbt_gym.gym.ModelDynamics import LimitOrderModelDynamics
from mbt_gym.gym.TradingEnvironment import TradingEnvironment
from mbt_gym.gym.helpers.generate_trajectory import generate_trajectory
from mbt_gym.rewards.RewardFunctions import CjMmCriterion
from mbt_gym.stochastic_processes.arrival_models import PoissonArrivalModel
from mbt_gym.stochastic_processes.fill_probability_models import ExponentialFillFunction
from mbt_gym.stochastic_processes.midprice_models import BrownianMotionMidpriceModel

# Settings of the notebook that are the same in all four sets
MBT_GYM_COMMIT = "1e1aa38"                           # the mbt_gym commit that I use
DEFAULT_SEED = 410                                   # random seed of the market in the notebook
N_EPISODES = 1000                                    # episodes run side by side, num_trajectories in the notebook
MAX_INVENTORY = 100                                  # inventory limit of the market and of the agent, long or short
INITIAL_INVENTORY = 0                                # every episode starts with no inventory
PER_STEP_PENALTY = 0.01                              # penalty for holding inventory at each step, called phi
TERMINAL_PENALTY = 0.001                             # penalty for inventory left at the end, called alpha
LOWER_QUANTILE = 0.1                                 # the t-test accepts a T value between the 10% and 90% quantiles
UPPER_QUANTILE = 0.9                                 # so the interval covers 80% of the T values

# The four sets of market settings of the notebook
# initial_price is the price at the start.
# terminal_time is the length of one episode.
# sigma is how much the mid price moves.
# n_steps is the number of steps in one episode.
# arrival_rate is the number of market orders per unit of time, on each side.
# fill_exponent is how fast the chance of a fill falls when the quote is far from the mid price, called kappa.
# notebook_rollouts is how many times the notebook plays the set in the same market.
PARAMETER_SETS = [
    {
        "name": "base",
        "label": "Base",
        "initial_price": 100,
        "terminal_time": 1.0,
        "sigma": 2.0,
        "n_steps": 1000,
        "arrival_rate": 140,
        "fill_exponent": 1.5,
        "notebook_rollouts": 2,
    },
    {
        "name": "part1",
        "label": "Part I",
        "initial_price": 150,
        "terminal_time": 1.0,
        "sigma": 1.0,
        "n_steps": 1000,
        "arrival_rate": 100,
        "fill_exponent": 1.0,
        "notebook_rollouts": 2,
    },
    {
        "name": "part2",
        "label": "Part II",
        "initial_price": 50,
        "terminal_time": 1.0,
        "sigma": 1.5,
        "n_steps": 2000,
        "arrival_rate": 50,
        "fill_exponent": 2.0,
        "notebook_rollouts": 2,
    },
    {
        "name": "part3",
        "label": "Part III",
        "initial_price": 50,
        "terminal_time": 2.0,
        "sigma": 1.5,
        "n_steps": 2000,
        "arrival_rate": 50,
        "fill_exponent": 2.0,
        "notebook_rollouts": 1,
    },
]


def make_env(params, seed):
    """Returns the market of the notebook for one set of settings, with N_EPISODES episodes run side by side."""
    step = params["terminal_time"] / params["n_steps"]
    midprice_model = BrownianMotionMidpriceModel(
        initial_price=params["initial_price"],
        volatility=params["sigma"],
        step_size=step,
        terminal_time=params["terminal_time"],
        num_trajectories=N_EPISODES,
    )
    arrival_model = PoissonArrivalModel(
        intensity=np.array([params["arrival_rate"], params["arrival_rate"]]),
        step_size=step,
        num_trajectories=N_EPISODES,
    )
    fill_model = ExponentialFillFunction(
        fill_exponent=params["fill_exponent"],
        step_size=step,
        num_trajectories=N_EPISODES,
    )
    dynamics = LimitOrderModelDynamics(
        midprice_model=midprice_model,
        arrival_model=arrival_model,
        fill_probability_model=fill_model,
        num_trajectories=N_EPISODES,
    )
    reward = CjMmCriterion(
        per_step_inventory_aversion=PER_STEP_PENALTY,
        terminal_inventory_aversion=TERMINAL_PENALTY,
        terminal_time=params["terminal_time"],
    )
    return TradingEnvironment(
        terminal_time=params["terminal_time"],
        n_steps=params["n_steps"],
        seed=seed,                                # fixes the random prices, orders and fills of the market
        initial_inventory=INITIAL_INVENTORY,
        model_dynamics=dynamics,
        reward_function=reward,
        max_inventory=MAX_INVENTORY,
        normalise_action_space=False,             # the actions, observations and rewards keep their real values
        normalise_observation_space=False,
        normalise_rewards=False,
        num_trajectories=N_EPISODES,
    )


def total_rewards_of(env, agent, n_rollouts):
    """Plays every episode to the end n_rollouts times and returns the total rewards of the last time."""
    for _ in range(n_rollouts):
        observations, actions, rewards = generate_trajectory(env, agent)
    return rewards.sum(axis=-1).reshape(-1)


def true_value_of(env, agent):
    """Returns the true value of the agent at the start state of the market."""
    env.reset()
    start_state = env.state[0].reshape(1, -1)
    return agent.calculate_true_value_function(start_state)[0, 0]


def t_test(total_rewards, true_value):
    """Returns the T value, the two quantiles of the interval, and whether T is inside the interval."""
    if not np.isfinite(true_value):
        raise ValueError("The true value is not a finite number.")
    n = len(total_rewards)
    sample_mean = np.mean(total_rewards)
    sample_std = np.std(total_rewards, ddof=1)
    if not sample_std > 0:
        raise ValueError("The standard deviation of the total rewards must be more than 0.")
    t_value = (sample_mean - true_value) / (sample_std / np.sqrt(n))
    lower, upper = stats.t(df=(n - 1)).ppf((LOWER_QUANTILE, UPPER_QUANTILE))
    return t_value, lower, upper, bool(lower < t_value < upper)


def run_one_set(params, seed, use_notebook_rollouts):
    """Runs the Cartea and Jaimungal agent in one market and returns its total rewards and a row for the table."""
    start = time.perf_counter()
    n_rollouts = params["notebook_rollouts"] if use_notebook_rollouts else 1
    env = make_env(params, seed)
    agent = CarteaJaimungalMmAgent(env=env)
    total_rewards = total_rewards_of(env, agent, n_rollouts)
    if total_rewards.shape != (N_EPISODES,):
        raise ValueError(f"{params['label']}: the total rewards must have shape ({N_EPISODES},).")
    if not np.isfinite(total_rewards).all():
        raise ValueError(f"{params['label']}: the total rewards must all be finite numbers.")
    true_value = true_value_of(env, agent)
    t_value, lower, upper, passed = t_test(total_rewards, true_value)
    row = {
        "seed": seed,
        "set": params["label"],
        "rollouts": n_rollouts,
        "mean": float(np.mean(total_rewards)),
        "std": float(np.std(total_rewards, ddof=1)),
        "true_value": float(true_value),
        "t_value": float(t_value),
        "lower": float(lower),
        "upper": float(upper),
        "passed": passed,
        "seconds": round(time.perf_counter() - start, 1),
    }
    return total_rewards, row


def print_row(row):
    """Prints one line of the results table."""
    result = "pass" if row["passed"] else "fail"
    print(f"{row['seed']:<6}{row['set']:<9}{row['mean']:>10.2f}{row['std']:>9.2f}{row['true_value']:>12.2f}"
          f"{row['t_value']:>8.3f}{result:>8}{row['seconds']:>8.1f}s")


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
    parser = argparse.ArgumentParser(description="Reproduce the mbt_gym test of the Cartea and Jaimungal agent.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULT_SEED], help="random seeds of the market")
    parser.add_argument("--notebook-rollouts", action="store_true",
                        help="play Base, Part I and Part II twice in the same market, as the notebook does")
    args = parser.parse_args()
    if min(args.seeds) < 1:
        sys.exit("Every seed must be 1 or more. The market code does not use the seed 0.")

    mode = "notebook" if args.notebook_rollouts else "single"
    if len(args.seeds) == 1:
        seed_text = f"seed{args.seeds[0]}"
    else:
        seed_text = f"seeds{args.seeds[0]}to{args.seeds[-1]}"
    run_id = f"reproduce-cj-{mode}-{seed_text}"
    out = ROOT / "results" / "raw" / run_id
    if out.exists():
        sys.exit(f"{out} already exists. Rename or remove it to run again.")

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gym": gym.__version__,
        "torch": torch.__version__,
    }
    meta = {
        "run_id": run_id,
        "name": "reproduce-cj",
        "label": "Reproduction of the mbt_gym test 2",
        "seeds": args.seeds,
        "rollouts": mode,
        "command": sys.argv,
        "started": now(),
        "git_commit": git_state(ROOT),
        "mbt_gym_commit": git_state(MBT_GYM_DIR),
        "versions": versions,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "settings": {
            "n_episodes": N_EPISODES,
            "max_inventory": MAX_INVENTORY,
            "initial_inventory": INITIAL_INVENTORY,
            "per_step_penalty": PER_STEP_PENALTY,
            "terminal_penalty": TERMINAL_PENALTY,
            "quantiles": [LOWER_QUANTILE, UPPER_QUANTILE],
            "parameter_sets": PARAMETER_SETS,
        },
        "status": "running",
    }
    out.mkdir(parents=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    start = time.perf_counter()
    try:
        print(f"Python {versions['python']} | numpy {versions['numpy']} | scipy {versions['scipy']} | "
              f"gym {versions['gym']} | torch {versions['torch']}")
        print(f"mbt_gym commit {meta['mbt_gym_commit']}")
        if not meta["mbt_gym_commit"].startswith(MBT_GYM_COMMIT):
            print(f"Warning: this script was written for mbt_gym at commit {MBT_GYM_COMMIT}. "
                  "This is another commit, so the numbers may differ.")
        print(f"{N_EPISODES} episodes per set, Cartea and Jaimungal agent, rollouts: {mode}")
        print(f"A set passes when T is between {LOWER_QUANTILE} and {UPPER_QUANTILE} quantiles of the t distribution.")
        print()
        print(f"{'seed':<6}{'set':<9}{'mean':>10}{'std':>9}{'true value':>12}{'T':>8}{'result':>8}{'time':>9}")

        names = []
        columns = []
        rows = []
        for seed in args.seeds:
            for params in PARAMETER_SETS:
                total_rewards, row = run_one_set(params, seed, args.notebook_rollouts)
                names.append(f"{params['name']}_seed{seed}")
                columns.append(total_rewards)
                rows.append(row)
                meta["results"] = rows
                print_row(row)

        print()
        n_passed = sum(row["passed"] for row in rows)
        print(f"{n_passed} of {len(rows)} tests passed.")
        print("Even when the simulation is right, a test fails about 1 time in 5.")
        print("So all four sets pass together only about 4 times in 10.")
        if len(args.seeds) > 1:
            for params in PARAMETER_SETS:
                set_rows = [row for row in rows if row["set"] == params["label"]]
                set_passed = sum(row["passed"] for row in set_rows)
                mean_t = np.mean([row["t_value"] for row in set_rows])
                print(f"{params['label']:<9}passed {set_passed} of {len(set_rows)}, mean T {mean_t:.3f}")

        np.savetxt(out / "total_rewards.csv", np.column_stack(columns), delimiter=",", header=",".join(names),
                   comments="", fmt="%.17g")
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