# This script tests my ten trained PPO models and the baselines in the market of the mbt_gym example notebook.
# Run it from the repo root. It has two modes.
# python -B scripts/ppo_eval.py probe --run-id probe01
# python -B scripts/ppo_eval.py test --freeze configs/ppo_eval_freeze.json --probe-report results/raw/ppo-eval/probe/probe01/checks.json
#
# The probe mode runs the checks of Plan.md before any test. It only uses the probe market and the development market.
# It never builds a test market. It also does not read the trained PPO quotes of Figure 3 or of the policy grid.
# Instead it runs the Figure 3 scoring and all the file writers on synthetic quote curves and the real CJ curve.
# At the end it writes manifest.candidate.json with the hashes of every input, and checks.json with the results.
# I commit the manifest as configs/ppo_eval_freeze.json together with Plan.md and the scripts. This is the freeze.
#
# The test mode first checks that the freeze file is committed and that every input still has its frozen hash.
# It also needs a passed probe report with the same input fingerprint. Only then it builds the ten test markets.
# Every attempt gets its own new folder, so an earlier attempt is never overwritten.
# A second attempt needs --rerun-reason. The reason and the earlier attempt are saved with it.
#
# Code I took from mbt_gym: CarteaJaimungalMmAgent and the index names. I did not change them.
# I used mbt_gym at commit 1e1aa38 from github.com/JJJerome/mbt_gym. It has a BSD 3-Clause licence.
# Code I took from stable-baselines3: the PPO class, to load the models. I used version 1.6.2.
# I take make_env, the seeds and the helpers for the markets, the hashes and the PPO actions from my own
# scripts/check_env.py and scripts/ppo_train.py, so the test uses the same code as the training.
# Code added for this evaluation: the rollout with its accounting, the checks, the CJ table, the Figure 3 scores,
# the paired gamma statistics, the freeze checks and the saved files.

import argparse
import copy
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# check_env.py and ppo_train.py are in the same folder as this script. check_env.py also adds mbt_gym to the Python path.
from check_env import (DEV_SEED, MBT_GYM_DIR, N_EPISODES, N_STEPS, N_TEST_MARKETS, PER_STEP_PENALTY, PROBE_SEED,
                       RANDOM_QUOTE_SEED_BASE, TERMINAL_PENALTY, TERMINAL_TIME, TEST_SEED_BASE, TEST_SEED_STEP,
                       TRAIN_SEEDS, check_seed_ranges, make_env, market_seeds)
from ppo_train import (GRID_INVENTORIES, MBT_GYM_COMMIT, PROBE_ACTION_SEED, ROOT, check_action_path,
                       check_action_space, check_commit, check_market, check_observation_equivalence, file_hash,
                       git_state, make_market, now, parameter_hash, policy_actions, require_finite, run_git,
                       write_csv, write_json)

import gym
import stable_baselines3
import torch
from stable_baselines3 import PPO

from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent
from mbt_gym.gym.index_names import ASK_INDEX, ASSET_PRICE_INDEX, BID_INDEX, CASH_INDEX, INVENTORY_INDEX, TIME_INDEX

# The models I test
GAMMAS = [0.99, 1.0]
TRAINED_STEPS = 10_000_000

# The seeds. The random quotes of test market i use RANDOM_QUOTE_SEED_BASE + TEST_SEED_STEP * i.
# The probe market gets the next seed of this row, so it never shares a seed with a test market.
TEST_SEEDS = [TEST_SEED_BASE + TEST_SEED_STEP * i for i in range(N_TEST_MARKETS)]
RANDOM_QUOTE_SEEDS = [RANDOM_QUOTE_SEED_BASE + TEST_SEED_STEP * i for i in range(N_TEST_MARKETS)]
PROBE_RANDOM_QUOTE_SEED = RANDOM_QUOTE_SEED_BASE + TEST_SEED_STEP * N_TEST_MARKETS

# Figure 3: the time 0.5 is the decision time with index 50, and the inventories -3 to 3
FIGURE_TIME_INDEX = 50
FIGURE_INVENTORIES = [-3, -2, -1, 0, 1, 2, 3]
NONZERO_INVENTORIES = [-3, -2, -1, 1, 2, 3]
GRID_TIMES = np.arange(N_STEPS) * (TERMINAL_TIME / N_STEPS)

# The CJ depths of the notebook agent at time 0.5, for the inventories -3, 0 and 3, as (bid, ask)
CJ_REFERENCE = {-3: (0.177187, 2.130500), 0: (1.167898, 1.167898), 3: (2.130500, 0.177187)}

# My tolerances. I fix them here before the test. All of them are absolute, with no relative part.
DEV_TOLERANCE = 1e-8
CJ_REFERENCE_TOLERANCE = 1e-6
IDENTITY_TOLERANCE = 1e-9
CACHE_DEPTH_TOLERANCE = 1e-12
CACHE_RETURN_TOLERANCE = 1e-9
UNIT_TEST_TOLERANCE = 1e-12

# The 97.5% point of the t distribution with 4 degrees of freedom. I check it against scipy when scipy is installed.
T_975_DF4 = 2.7764451051977987

OUT_ROOT = ROOT / "results" / "raw" / "ppo-eval"


# Small helpers

def sha256_text(text):
    """Returns the SHA-256 hash of a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(data):
    """Returns a dictionary as JSON text with sorted keys and no spaces, so the same data always gives the same text."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def input_fingerprint(inputs):
    """Returns the SHA-256 hash of the inputs. The inputs hold no times and no results, so a rerun gives the same hash."""
    return sha256_text(canonical_json(inputs))


def relative(path):
    """Returns a path inside the repo as text with forward slashes, such as scripts/ppo_eval.py."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def run_name(gamma, seed):
    """Returns the folder name of a training run, such as ppo-train-g0.99-seed1000."""
    return f"ppo-train-g{gamma:g}-seed{seed}"


def ppo_id(gamma, seed):
    """Returns the name of a trained model in my result files, such as ppo_g0.99_seed1000."""
    return f"ppo_g{gamma:g}_seed{seed}"


def sample_sd(values):
    """Returns the sample standard deviation with ddof=1, or None if there are fewer than two values."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    return float(values.std(ddof=1))


def pearson(first, second):
    """Returns the Pearson correlation, or None if one of the two has no variance."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.std() == 0 or second.std() == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def t_quantile():
    """Returns the 97.5% point of t with 4 degrees of freedom. scipy must agree with my constant if it is installed."""
    try:
        from scipy import stats
    except ImportError:
        return T_975_DF4, "constant"
    value = float(stats.t.ppf(0.975, 4))
    if abs(value - T_975_DF4) > UNIT_TEST_TOLERANCE:
        raise ValueError(f"scipy gives t = {value}. My constant is {T_975_DF4}.")
    return value, "scipy"


def rng_states_hash(market):
    """Returns one hash of the states of the four random generators of a market."""
    dynamics = market.model_dynamics
    states = [
        market.rng.bit_generator.state,
        dynamics.midprice_model.rng.bit_generator.state,
        dynamics.arrival_model.rng.bit_generator.state,
        dynamics.fill_probability_model.rng.bit_generator.state,
    ]
    return sha256_text(canonical_json(states))


def write_csv_gz(path, rows):
    """Writes a list of dictionaries to a gzip CSV file.
    The file name and the time inside the gzip header are left empty, so the same rows always give the same bytes."""
    with open(path, "wb") as raw_file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, mtime=0) as gzip_file:
            with io.TextIOWrapper(gzip_file, encoding="utf-8", newline="") as text_file:
                writer = csv.DictWriter(text_file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


def read_csv(path):
    """Reads a CSV file into a list of dictionaries."""
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def versions():
    """Returns the versions of the software that can change the numbers."""
    try:
        scipy_version = importlib.metadata.version("scipy")
    except importlib.metadata.PackageNotFoundError:
        scipy_version = None
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gym": gym.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
        "scipy": scipy_version,
    }


# The markets

def make_eval_market(seed, mode):
    """Returns a new market with the given seed. Every market of this script is made here.
    The probe mode may only use the probe and the development market. The test mode may only use the test markets.
    So the probe mode can never touch a test market by accident."""
    if mode == "probe" and seed not in (PROBE_SEED, DEV_SEED):
        raise ValueError(f"The probe mode asked for the market seed {seed}. It may only use {PROBE_SEED} and {DEV_SEED}.")
    if mode == "test" and seed not in TEST_SEEDS:
        raise ValueError(f"The test mode asked for the market seed {seed}. It may only use the test seeds.")
    if mode not in ("probe", "test"):
        raise ValueError(f"Unknown mode {mode}.")
    return make_market(seed)


def check_eval_seeds():
    """Registers the seed of the probe random quotes and checks that no two markets or generators share a seed."""
    blocks = check_seed_ranges([PROBE_RANDOM_QUOTE_SEED])
    taken = set()
    for seed in TRAIN_SEEDS + [DEV_SEED, PROBE_SEED] + TEST_SEEDS:
        taken.update(market_seeds(seed).values())
    quote_seeds = RANDOM_QUOTE_SEEDS + [PROBE_RANDOM_QUOTE_SEED]
    if len(set(quote_seeds)) != len(quote_seeds):
        raise ValueError("Two random-quote generators share a seed.")
    for seed in quote_seeds:
        if seed in taken or seed == PROBE_ACTION_SEED:
            raise ValueError(f"The random-quote seed {seed} is also used by a market or by the training checks.")
    return {
        "blocks": blocks,
        "test_seeds": TEST_SEEDS,
        "random_quote_seeds": RANDOM_QUOTE_SEEDS,
        "probe_seed": PROBE_SEED,
        "probe_random_quote_seed": PROBE_RANDOM_QUOTE_SEED,
        "dev_seed": DEV_SEED,
        "no_overlaps": True,
    }


def seed_schedule():
    """Returns all seeds of the evaluation. They are part of the frozen inputs."""
    return {
        "train_seeds": TRAIN_SEEDS,
        "dev_seed": DEV_SEED,
        "probe_seed": PROBE_SEED,
        "test_seeds": TEST_SEEDS,
        "random_quote_seeds": RANDOM_QUOTE_SEEDS,
        "probe_random_quote_seed": PROBE_RANDOM_QUOTE_SEED,
        "n_episodes": N_EPISODES,
        "n_steps": N_STEPS,
    }


def make_reference():
    """Builds the CJ agent and reads the action bounds. The market of make_env is only read here, never played.
    It has the settings of the notebook, which check_market compares with the plain numbers of ppo_train.py."""
    market = make_env()
    settings = check_market(market)
    low = market.action_space.low
    high = market.action_space.high
    bounds = check_action_space(low, high)
    agent = CarteaJaimungalMmAgent(env=market)
    return {"agent": agent, "low": low, "high": high, "settings": settings, "bounds": bounds,
            "step_size": market.step_size, "max_inventory": market.max_inventory}


# The CJ table. CJ needs one matrix exponential for each time, so I compute its depths once for each decision time.

def cj_state(times_value, inventories):
    """Returns a full state batch for the CJ agent: N_EPISODES rows, one time, and the given inventories first.
    CJ needs exactly N_EPISODES rows and the same time in every row. The other rows have the inventory 0."""
    state = np.zeros((N_EPISODES, 4))
    state[:, TIME_INDEX] = times_value
    state[:len(inventories), INVENTORY_INDEX] = inventories
    return state


def cj_table(agent, times, max_inventory):
    """Returns the CJ depths for every time and every inventory from -max_inventory to max_inventory.
    The result has the shape (len(times), 2 * max_inventory + 1, 2). The market never leaves this inventory range."""
    inventories = np.arange(-max_inventory, max_inventory + 1)
    if len(inventories) > N_EPISODES:
        raise ValueError("The CJ table needs more rows than the market has episodes.")
    table = np.zeros((len(times), len(inventories), 2))
    for index, value in enumerate(times):
        depths = agent.get_action(cj_state(value, inventories))
        table[index] = depths[:len(inventories)]
    return table


def rollout_times(step_size):
    """Returns the times that the market really has before each of its 100 steps.
    The market adds the step size to the time after each step, so I add it the same way. This gives the same floats."""
    times = []
    value = 0.0
    for _ in range(N_STEPS):
        times.append(value)
        value = value + step_size
    return np.array(times)


def make_cj(reference, use_table):
    """Returns the CJ quoter. With use_table it looks the depths up in the table of the rollout times."""
    times = rollout_times(reference["step_size"])
    cj = {"agent": reference["agent"], "times": times, "table": None, "max_inventory": reference["max_inventory"],
          "direct_calls": 0}
    if use_table:
        cj["table"] = cj_table(reference["agent"], times, reference["max_inventory"])
    return cj


def cj_depths(cj, obs, step):
    """Returns the raw CJ depths for a full state batch. CJ needs the full state: cash, inventory, time and mid price.
    The table is used only if the time of the market is exactly the time of the table. Otherwise I call CJ directly."""
    if obs.shape != (N_EPISODES, 4):
        raise ValueError(f"CJ got a state of shape {obs.shape}. It needs the full state of shape ({N_EPISODES}, 4).")
    if not np.all(obs[:, TIME_INDEX] == obs[0, TIME_INDEX]):
        raise ValueError("The episodes of a market do not share one time.")
    if cj["table"] is not None and obs[0, TIME_INDEX] == cj["times"][step]:
        max_inventory = cj["max_inventory"]
        indices = np.clip(max_inventory + obs[:, INVENTORY_INDEX], 0, 2 * max_inventory).astype(int)
        return cj["table"][step][indices]
    cj["direct_calls"] += 1
    return cj["agent"].get_action(obs)


def check_cj_table(cj):
    """Compares the table with direct CJ calls at every rollout time, for the inventories -105 to 105.
    The edges are included, because CJ treats inventories at or beyond the maximum in a special way."""
    inventories = np.arange(-cj["max_inventory"] - 5, cj["max_inventory"] + 6)
    largest = 0.0
    for step, value in enumerate(cj["times"]):
        state = cj_state(value, inventories)
        direct = cj["agent"].get_action(state)
        looked_up = cj_depths(cj, state, step)
        largest = max(largest, float(np.abs(direct - looked_up).max()))
    cj["direct_calls"] = 0
    if largest > CACHE_DEPTH_TOLERANCE:
        raise ValueError(f"The CJ table differs from direct CJ calls by {largest}.")
    return {"times": len(cj["times"]), "inventories": [int(inventories[0]), int(inventories[-1])],
            "max_abs_depth_difference": largest}


# The policies. Each one returns the raw action and the action that reaches the market.

def make_policies(models, untrained, cj, low, high, random_seed):
    """Returns the 19 policies in a fixed order. The random quotes get a new generator, so every market starts afresh."""
    policies = []
    for gamma in GAMMAS:
        for seed in TRAIN_SEEDS:
            policies.append({
                "policy_id": ppo_id(gamma, seed),
                "policy_type": "ppo",
                "gamma": gamma,
                "training_seed": seed,
                "clipped": True,
                "act": ppo_act(models[(gamma, seed)], low, high),
            })
    for seed in TRAIN_SEEDS:
        policies.append({
            "policy_id": f"untrained_seed{seed}",
            "policy_type": "untrained",
            "gamma": None,
            "training_seed": seed,
            "clipped": True,
            "act": ppo_act(untrained[seed], low, high),
        })
    policies.append({"policy_id": "cj_raw", "policy_type": "cj_raw", "gamma": None, "training_seed": None,
                     "clipped": False, "act": cj_act(cj, low, high, False)})
    policies.append({"policy_id": "cj_clipped", "policy_type": "cj_clipped", "gamma": None, "training_seed": None,
                     "clipped": True, "act": cj_act(cj, low, high, True)})
    policies.append({"policy_id": "fixed_1", "policy_type": "fixed", "gamma": None, "training_seed": None,
                     "clipped": True, "act": fixed_act()})
    policies.append({"policy_id": "random_uniform", "policy_type": "random", "gamma": None, "training_seed": None,
                     "clipped": True, "act": random_act(np.random.default_rng(random_seed), low, high)})
    return policies


def ppo_act(model, low, high):
    """Deterministic PPO: the mean of its Gaussian, clipped to the bounds. PPO sees only [inventory, time]."""
    def act(obs, step):
        return policy_actions(model, obs[:, [INVENTORY_INDEX, TIME_INDEX]], False, low, high)
    return act


def cj_act(cj, low, high, clipped):
    """The CJ agent. The raw version is played without clipping. The clipped version is clipped to the bounds."""
    def act(obs, step):
        raw = cj_depths(cj, obs, step)
        if clipped:
            return raw, np.clip(raw, low, high)
        return raw, raw
    return act


def fixed_act():
    """Depth 1 on both sides. It is 1 / kappa with kappa = 1."""
    def act(obs, step):
        action = np.ones((N_EPISODES, 2))
        return action, action
    return act


def random_act(rng, low, high):
    """A depth drawn uniformly between the bounds, for every episode, step and side, from its own generator."""
    def act(obs, step):
        action = rng.uniform(low, high, size=(N_EPISODES, 2))
        return action, action
    return act


# The rollout

def clip_counts(raw, low, high):
    """Counts the raw quotes below the lower bound and above the upper bound, for the bid and the ask."""
    below = (raw < low).sum(axis=0)
    above = (raw > high).sum(axis=0)
    return below, above


def clip_shares(below, above, n_decisions):
    """Each side and bound is divided by the number of decisions.
    The overall share is divided by twice the number of decisions, because each decision has two side quotes."""
    return {
        "bid_below": float(below[BID_INDEX]) / n_decisions,
        "bid_above": float(above[BID_INDEX]) / n_decisions,
        "ask_below": float(below[ASK_INDEX]) / n_decisions,
        "ask_above": float(above[ASK_INDEX]) / n_decisions,
        "overall": float(below.sum() + above.sum()) / (2 * n_decisions),
    }


def play_market(market, policy, low, high, record=False):
    """Plays the 1000 episodes of a market to the end with one policy and does the accounting of every episode.
    W = cash + inventory * mid price. The running penalty uses the inventory after each action.
    The mean absolute inventory uses the inventory before each action, as in the development runs.
    The terminal values come from the last state, because the raw market does not reset itself.
    With record, I also replay the arrival and fill draws of every step from copies of their generators.
    The copies are made before the step, so the market itself is not touched."""
    start = time.perf_counter()
    dynamics = market.model_dynamics
    obs = market.reset()
    initial_inventory = obs[:, INVENTORY_INDEX].copy()
    initial_wealth = obs[:, CASH_INDEX] + initial_inventory * obs[:, ASSET_PRICE_INDEX]
    totals = np.zeros(N_EPISODES)
    abs_inventory = np.zeros(N_EPISODES)
    squared_inventory = np.zeros(N_EPISODES)
    below = np.zeros(2, dtype=int)
    above = np.zeros(2, dtype=int)
    midprice_digest = hashlib.sha256(obs[:, ASSET_PRICE_INDEX].tobytes())
    arrival_digest = hashlib.sha256()
    fill_digest = hashlib.sha256()
    for step in range(N_STEPS):
        abs_inventory += np.abs(obs[:, INVENTORY_INDEX])
        raw, action = policy["act"](obs, step)
        if raw.shape != (N_EPISODES, 2) or action.shape != (N_EPISODES, 2):
            raise ValueError(f"{policy['policy_id']} gave an action of shape {action.shape} at step {step + 1}.")
        require_finite(f"The raw actions of {policy['policy_id']}", raw)
        require_finite(f"The actions of {policy['policy_id']}", action)
        if policy["clipped"] and not (np.all(action >= low) and np.all(action <= high)):
            raise ValueError(f"{policy['policy_id']} sent an action outside the bounds at step {step + 1}.")
        step_below, step_above = clip_counts(raw, low, high)
        below += step_below
        above += step_above
        if record:
            arrival_copy = copy.deepcopy(dynamics.arrival_model.rng)
            fill_copy = copy.deepcopy(dynamics.fill_probability_model.rng)
        obs, reward, done, info = market.step(action)
        reward = np.asarray(reward).reshape(-1)
        if reward.shape != (N_EPISODES,):
            raise ValueError(f"Step {step + 1} gave rewards of shape {reward.shape}.")
        require_finite(f"The observations at step {step + 1}", obs)
        require_finite(f"The rewards at step {step + 1}", reward)
        if not np.all(done == (step == N_STEPS - 1)):
            raise ValueError(f"After step {step + 1} the done flags are wrong. Every episode must end at step {N_STEPS}.")
        if record:
            arrival_uniforms = arrival_copy.uniform(size=(N_EPISODES, 2))
            arrivals = arrival_uniforms < dynamics.arrival_model.intensity * dynamics.arrival_model.step_size
            fill_uniforms = fill_copy.uniform(size=(N_EPISODES, 2))
            if arrival_copy.bit_generator.state != dynamics.arrival_model.rng.bit_generator.state:
                raise ValueError(f"The replayed arrival draws of step {step + 1} do not match the market.")
            if fill_copy.bit_generator.state != dynamics.fill_probability_model.rng.bit_generator.state:
                raise ValueError(f"The replayed fill draws of step {step + 1} do not match the market.")
            arrival_digest.update(arrivals.tobytes())
            fill_digest.update(fill_uniforms.tobytes())
        totals += reward
        squared_inventory += obs[:, INVENTORY_INDEX] ** 2
        midprice_digest.update(obs[:, ASSET_PRICE_INDEX].tobytes())
    if not np.allclose(obs[:, TIME_INDEX], TERMINAL_TIME):
        raise ValueError("The raw market reset itself after the last step. The time must still be the terminal time.")
    terminal_inventory = obs[:, INVENTORY_INDEX].copy()
    terminal_wealth = obs[:, CASH_INDEX] + terminal_inventory * obs[:, ASSET_PRICE_INDEX]
    pnl = terminal_wealth - initial_wealth
    running_penalty = PER_STEP_PENALTY * (TERMINAL_TIME / N_STEPS) * squared_inventory
    terminal_penalty = TERMINAL_PENALTY * terminal_inventory ** 2
    identity_gap = totals - (pnl - running_penalty - terminal_penalty)
    largest_gap = float(np.abs(identity_gap).max())
    if largest_gap > IDENTITY_TOLERANCE:
        raise ValueError(f"The reward of {policy['policy_id']} differs from PnL minus the penalties by {largest_gap}.")
    result = {
        "initial_inventory": initial_inventory,
        "reward": totals,
        "pnl": pnl,
        "running_penalty": running_penalty,
        "terminal_penalty": terminal_penalty,
        "mean_abs_inventory": abs_inventory / N_STEPS,
        "terminal_inventory": terminal_inventory,
        "identity_gap": identity_gap,
        "below": below,
        "above": above,
        "max_abs_identity_gap": largest_gap,
        "initial_inventory_sha256": hashlib.sha256(initial_inventory.tobytes()).hexdigest(),
        "midprice_sha256": midprice_digest.hexdigest(),
        "rng_states_sha256": rng_states_hash(market),
        "seconds": time.perf_counter() - start,
    }
    if record:
        result["arrivals_sha256"] = arrival_digest.hexdigest()
        result["fill_uniforms_sha256"] = fill_digest.hexdigest()
    return result


EPISODE_ARRAYS = ["initial_inventory", "reward", "pnl", "running_penalty", "terminal_penalty", "mean_abs_inventory",
                  "terminal_inventory", "identity_gap"]


def run_sweep(seed, mode, policies, low, high, record=False):
    """Plays one market with every policy. Each policy gets a new market with the same seed."""
    results = {}
    for policy in policies:
        market = make_eval_market(seed, mode)
        results[policy["policy_id"]] = play_market(market, policy, low, high, record)
    return results


def different_outputs(first, second):
    """Returns the names of the episode arrays that differ between two results of the same policy."""
    return [name for name in EPISODE_ARRAYS if not np.array_equal(first[name], second[name])]


def check_common_numbers(results, keys):
    """Every policy in one market must see the same random numbers. Returns the keys that were compared."""
    for key in keys:
        values = {result[key] for result in results.values()}
        if len(values) != 1:
            raise ValueError(f"The policies of one market differ in {key}. They must share the random numbers.")
    return keys


# Check 1: the models, their hashes and the development reproduction

def load_model(path):
    """Loads a PPO model on the CPU and puts it in evaluation mode."""
    model = PPO.load(path, device="cpu")
    model.policy.set_training_mode(False)
    return model


def curve_row(rows, timesteps, path):
    """Returns the one row of a dev_curve.csv with the given number of steps."""
    found = [row for row in rows if int(row["timesteps"]) == timesteps]
    if len(found) != 1:
        raise ValueError(f"{path} has {len(found)} rows at {timesteps} steps. It must have one.")
    return found[0]


def load_models():
    """Loads the ten final models and the ten step-0 models and checks them against their saved files.
    The step-0 models of the two gammas must have the same parameters. I then use the gamma 0.99 file for each seed."""
    models = {}
    untrained = {}
    runs = {}
    for gamma in GAMMAS:
        for seed in TRAIN_SEEDS:
            name = run_name(gamma, seed)
            folder = ROOT / "results" / "raw" / name
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            curve = read_csv(folder / "dev_curve.csv")
            final_path = folder / "model_final.zip"
            start_path = folder / "ckpt_0.zip"
            if config["status"] != "completed":
                raise ValueError(f"{name} has the status {config['status']}. It must be completed.")
            if config["args"]["seed"] != seed or config["args"]["gamma"] != gamma:
                raise ValueError(f"The config of {name} has another seed or gamma than its folder name.")
            if config["total_timesteps"] != TRAINED_STEPS or config["n_dev_episodes"] != N_EPISODES:
                raise ValueError(f"The config of {name} does not have {TRAINED_STEPS} steps and {N_EPISODES} dev episodes.")
            if config.get("model_final_sha256") is not None and config["model_final_sha256"] != file_hash(final_path):
                raise ValueError(f"The file {relative(final_path)} has another hash than its config.json.")

            model = load_model(final_path)
            final_hash = parameter_hash(model)
            if model.num_timesteps != TRAINED_STEPS or model.gamma != gamma:
                raise ValueError(f"The model {relative(final_path)} has {model.num_timesteps} steps and gamma {model.gamma}.")
            if final_hash != curve_row(curve, TRAINED_STEPS, relative(folder / "dev_curve.csv"))["parameters_sha256"]:
                raise ValueError(f"The parameters of {relative(final_path)} differ from dev_curve.csv at {TRAINED_STEPS} steps.")

            start_model = load_model(start_path)
            start_hash = parameter_hash(start_model)
            if start_model.num_timesteps != 0:
                raise ValueError(f"The model {relative(start_path)} is not a step-0 model.")
            if start_hash != curve_row(curve, 0, relative(folder / "dev_curve.csv"))["parameters_sha256"]:
                raise ValueError(f"The parameters of {relative(start_path)} differ from dev_curve.csv at step 0.")

            models[(gamma, seed)] = model
            if gamma == GAMMAS[0]:
                untrained[seed] = start_model
            runs[name] = {
                "gamma": gamma,
                "training_seed": seed,
                "model_final_parameters_sha256": final_hash,
                "ckpt_0_parameters_sha256": start_hash,
            }
    for seed in TRAIN_SEEDS:
        first = runs[run_name(GAMMAS[0], seed)]["ckpt_0_parameters_sha256"]
        second = runs[run_name(GAMMAS[1], seed)]["ckpt_0_parameters_sha256"]
        if first != second:
            raise ValueError(f"The step-0 models of the seed {seed} differ between the two gammas.")
    return models, untrained, runs


def check_dev_reproduction(models, low, high):
    """Plays each final model again in the development market and compares every episode with dev_episodes.csv.
    The start inventory must be exactly the same. The reward and the mean must be within DEV_TOLERANCE."""
    report = {}
    for gamma in GAMMAS:
        for seed in TRAIN_SEEDS:
            name = run_name(gamma, seed)
            folder = ROOT / "results" / "raw" / name
            saved = [row for row in read_csv(folder / "dev_episodes.csv") if int(row["timesteps"]) == TRAINED_STEPS]
            saved = sorted(saved, key=lambda row: int(row["episode"]))
            if [int(row["episode"]) for row in saved] != list(range(N_EPISODES)):
                raise ValueError(f"dev_episodes.csv of {name} does not have the episodes 0 to {N_EPISODES - 1}.")
            saved_mean = float(curve_row(read_csv(folder / "dev_curve.csv"), TRAINED_STEPS, name)["deterministic_mean"])
            policy = {"policy_id": ppo_id(gamma, seed), "clipped": True, "act": ppo_act(models[(gamma, seed)], low, high)}
            result = play_market(make_eval_market(DEV_SEED, "probe"), policy, low, high)

            saved_inventory = np.array([int(row["initial_inventory"]) for row in saved])
            saved_reward = np.array([float(row["deterministic_reward"]) for row in saved])
            saved_abs_inventory = np.array([float(row["deterministic_mean_abs_inventory"]) for row in saved])
            if not np.array_equal(result["initial_inventory"], saved_inventory):
                raise ValueError(f"The development start inventories of {name} differ from dev_episodes.csv.")
            reward_gap = np.abs(result["reward"] - saved_reward)
            worst = int(reward_gap.argmax())
            if reward_gap.max() > DEV_TOLERANCE:
                raise ValueError(f"The development reward of {name} differs in episode {worst} by {reward_gap.max()}.")
            mean_gap = abs(float(result["reward"].mean()) - saved_mean)
            if mean_gap > DEV_TOLERANCE:
                raise ValueError(f"The development mean of {name} differs from dev_curve.csv by {mean_gap}.")
            inventory_gap = float(np.abs(result["mean_abs_inventory"] - saved_abs_inventory).max())
            if inventory_gap > DEV_TOLERANCE:
                raise ValueError(f"The mean absolute inventory of {name} differs from dev_episodes.csv by {inventory_gap}.")
            report[name] = {
                "max_abs_reward_difference": float(reward_gap.max()),
                "episode_of_max_difference": worst,
                "abs_mean_difference": mean_gap,
                "max_abs_mean_abs_inventory_difference": inventory_gap,
                "saved_mean": saved_mean,
                "reproduced_mean": float(result["reward"].mean()),
            }
    return {"tolerance": DEV_TOLERANCE, "episodes": N_EPISODES, "runs": report}


# Check 2: the order of the observations and actions, the CJ reference and tau

def check_quote_order(low, high):
    """Bid is index 0 and ask is index 1. A bid at depth 0 fills every arriving sell order, so I buy at the mid price.
    An ask at depth 1000 never fills. After one step the inventory can only go up, and the cash must fall by the mid price."""
    report = {}
    for side in [BID_INDEX, ASK_INDEX]:
        market = make_eval_market(PROBE_SEED, "probe")
        before = market.reset().copy()
        action = np.full((N_EPISODES, 2), 1000.0)
        action[:, side] = 0.0
        after = market.step(action)[0]
        change = after[:, INVENTORY_INDEX] - before[:, INVENTORY_INDEX]
        sign = 1 if side == BID_INDEX else -1
        if np.any(sign * change < 0) or not np.any(change != 0):
            raise ValueError("The inventory moved the wrong way. Index 0 must be the bid and index 1 the ask.")
        cash_change = after[:, CASH_INDEX] - before[:, CASH_INDEX]
        if not np.allclose(cash_change, -change * before[:, ASSET_PRICE_INDEX], rtol=0, atol=1e-9):
            raise ValueError("The cash did not change by the mid price of the filled orders.")
        report["bid" if side == BID_INDEX else "ask"] = {"fills": int(np.abs(change).sum())}
    return report


def check_inputs_of_models(models, untrained, low, high):
    """PPO must see [inventory, time] and give [bid, ask]. My action path must equal model.predict.
    Only the pass result is kept. The actions themselves are not saved or printed."""
    if (INVENTORY_INDEX, TIME_INDEX, BID_INDEX, ASK_INDEX) != (1, 2, 0, 1):
        raise ValueError("The index names of mbt_gym are not inventory 1, time 2, bid 0 and ask 1.")
    all_models = list(models.values()) + list(untrained.values())
    for model in all_models:
        if model.observation_space.shape != (2,) or model.action_space.shape != (2,):
            raise ValueError("A model does not have two observations and two actions.")
        check_action_path(model, low, high)
    return {
        "observation": ["inventory", "time"],
        "action": ["bid", "ask"],
        "wrapper": check_observation_equivalence(),
        "action_path_equal_to_model_predict": len(all_models),
    }


def figure_cj(agent):
    """Returns the raw CJ bid and ask at time 0.5 for the inventories -3 to 3, from a direct call."""
    depths = agent.get_action(cj_state(GRID_TIMES[FIGURE_TIME_INDEX], FIGURE_INVENTORIES))
    return depths[:len(FIGURE_INVENTORIES), BID_INDEX], depths[:len(FIGURE_INVENTORIES), ASK_INDEX]


def compute_tau(cj_bid, cj_ask):
    """tau is half the mean absolute change of the CJ depths between neighbouring inventories: 12 changes, divided by 24."""
    changes = np.abs(np.diff(cj_bid)).sum() + np.abs(np.diff(cj_ask)).sum()
    return float(changes / 24)


def check_cj_reference(reference, grid_cj):
    """Checks the CJ depths at time 0.5 against the notebook values, checks that they are inside the bounds
    and computes tau. The grid of the figures must give the same depths at the index 50."""
    if GRID_TIMES[FIGURE_TIME_INDEX] != 0.5:
        raise ValueError(f"The time of index {FIGURE_TIME_INDEX} is {GRID_TIMES[FIGURE_TIME_INDEX]}, not 0.5.")
    cj_bid, cj_ask = figure_cj(reference["agent"])
    for inventory, (bid, ask) in CJ_REFERENCE.items():
        index = FIGURE_INVENTORIES.index(inventory)
        if abs(cj_bid[index] - bid) > CJ_REFERENCE_TOLERANCE or abs(cj_ask[index] - ask) > CJ_REFERENCE_TOLERANCE:
            raise ValueError(f"CJ at inventory {inventory} gives ({cj_bid[index]}, {cj_ask[index]}). "
                             f"The notebook value is ({bid}, {ask}).")
    low = reference["low"]
    high = reference["high"]
    inside = np.all(cj_bid > low[BID_INDEX]) and np.all(cj_bid < high[BID_INDEX])
    inside = inside and np.all(cj_ask > low[ASK_INDEX]) and np.all(cj_ask < high[ASK_INDEX])
    if not inside:
        raise ValueError("A CJ depth of Figure 3 is outside the action bounds, so raw and clipped CJ would differ.")
    if np.any(np.diff(cj_bid) == 0) or np.any(np.diff(cj_ask) == 0):
        raise ValueError("Two neighbouring CJ depths of Figure 3 are equal, so the CJ direction is not defined.")
    columns = [GRID_INVENTORIES.index(inventory) for inventory in FIGURE_INVENTORIES]
    grid_values = grid_cj[FIGURE_TIME_INDEX][columns]
    if not (np.array_equal(grid_values[:, BID_INDEX], cj_bid) and np.array_equal(grid_values[:, ASK_INDEX], cj_ask)):
        raise ValueError("The CJ grid at index 50 differs from a direct CJ call at time 0.5.")
    flat_bid = np.full(len(FIGURE_INVENTORIES), cj_bid[FIGURE_INVENTORIES.index(0)])
    flat_ask = np.full(len(FIGURE_INVENTORIES), cj_ask[FIGURE_INVENTORIES.index(0)])
    flat_mae = float(np.concatenate([np.abs(flat_bid - cj_bid), np.abs(flat_ask - cj_ask)]).mean())
    tau = compute_tau(cj_bid, cj_ask)
    return {
        "time": float(GRID_TIMES[FIGURE_TIME_INDEX]),
        "inventories": FIGURE_INVENTORIES,
        "cj_bid": cj_bid.tolist(),
        "cj_ask": cj_ask.tolist(),
        "reference": {str(key): list(value) for key, value in CJ_REFERENCE.items()},
        "tolerance": CJ_REFERENCE_TOLERANCE,
        "inside_bounds": True,
        "tau": tau,
        "flat_cj_mae": flat_mae,
        "tau_share_of_flat_cj_mae": tau / flat_mae,
    }


# The policy grid and Figure 3

def grid_observations():
    """Returns the observations of the grid: the 100 decision times, and for each time the inventories -10 to 10."""
    return np.array([[inventory, value] for value in GRID_TIMES for inventory in GRID_INVENTORIES])


def ppo_grid(model, low, high):
    """Returns the raw Gaussian mean, its standard deviation before clipping and the clipped deterministic action
    of a model on the grid. Each has the shape (100, 21, 2). The clipped action comes from the same path as the rollout."""
    obs = grid_observations()
    with torch.no_grad():
        distribution = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
        mean = distribution.distribution.mean.cpu().numpy()
        std = distribution.distribution.stddev.cpu().numpy()
    raw, clipped = policy_actions(model, obs, False, low, high)
    if not np.array_equal(raw, mean):
        raise ValueError("The deterministic action is not the mean of the Gaussian.")
    shape = (len(GRID_TIMES), len(GRID_INVENTORIES), 2)
    return {"raw_mean": mean.reshape(shape), "std": std.reshape(shape), "clipped": clipped.reshape(shape)}


def figure_quotes(clipped_grid):
    """Returns the clipped bid and ask of a grid at time 0.5 for the inventories -3 to 3, unrounded."""
    columns = [GRID_INVENTORIES.index(inventory) for inventory in FIGURE_INVENTORIES]
    values = clipped_grid[FIGURE_TIME_INDEX][columns]
    return values[:, BID_INDEX].astype(np.float64), values[:, ASK_INDEX].astype(np.float64)


def make_fixtures(cj_grid_clipped, low, high):
    """Returns synthetic quote grids that stand in for the ten trained models in the probe mode.
    They test the scoring and the writers before the freeze. None of them comes from a trained model.
    A shift moves the CJ curve up or down. A flat grid keeps the CJ depths of inventory 0 at every inventory.
    A tie grid copies the bid of inventory 0 into inventory -1, so one direction test and one neighbour step are ties."""
    kinds = {
        (0.99, 1000): ("shift", 0.05),
        (0.99, 2000): ("shift", 0.02),
        (0.99, 3000): ("shift", -0.03),
        (0.99, 4000): ("shift", 0.1),
        (0.99, 5000): ("flat", 0.0),
        (1.0, 1000): ("shift", 0.04),
        (1.0, 2000): ("shift", -0.01),
        (1.0, 3000): ("shift", 0.06),
        (1.0, 4000): ("flat", 0.0),
        (1.0, 5000): ("tie", 0.0),
    }
    zero = GRID_INVENTORIES.index(0)
    minus_one = GRID_INVENTORIES.index(-1)
    fixtures = {}
    for (gamma, seed), (kind, shift) in kinds.items():
        quotes = cj_grid_clipped.copy()
        if kind == "shift":
            quotes = quotes + shift
        if kind == "flat":
            quotes[:, :, :] = cj_grid_clipped[:, zero:zero + 1, :]
        if kind == "tie":
            quotes[:, minus_one, BID_INDEX] = cj_grid_clipped[:, zero, BID_INDEX]
        fixtures[(gamma, seed)] = {
            "kind": f"{kind} {shift:g}" if kind == "shift" else kind,
            "raw_mean": quotes,
            "std": np.ones_like(quotes),
            "clipped": np.clip(quotes, low, high),
        }
    return fixtures


def score_quotes(bid, ask, cj_bid, cj_ask, tau):
    """Scores one model at time 0.5 against CJ. bid, ask, cj_bid and cj_ask hold the inventories -3 to 3."""
    zero = FIGURE_INVENTORIES.index(0)
    q = np.array(FIGURE_INVENTORIES, dtype=float)

    # Direction: each non-zero inventory is compared with the model's own quotes at inventory 0. Equal values fail.
    score = 0
    failures = []
    for inventory in NONZERO_INVENTORIES:
        index = FIGURE_INVENTORIES.index(inventory)
        if inventory < 0:
            bid_ok = bid[index] < bid[zero]
            ask_ok = ask[index] > ask[zero]
        else:
            bid_ok = bid[index] > bid[zero]
            ask_ok = ask[index] < ask[zero]
        if not bid_ok:
            failures.append(f"{inventory} bid")
        if not ask_ok:
            failures.append(f"{inventory} ask")
        if bid_ok and ask_ok:
            score += 1

    # Magnitude: the mean of the 14 absolute differences to CJ, and the largest one with every place where it occurs
    errors = np.concatenate([np.abs(bid - cj_bid), np.abs(ask - cj_ask)])
    labels = [f"{inventory} bid" for inventory in FIGURE_INVENTORIES] + [f"{inventory} ask" for inventory in FIGURE_INVENTORIES]
    mae = float(errors.mean())
    largest = float(errors.max())
    largest_at = [labels[index] for index in range(len(labels)) if errors[index] == largest]

    # The descriptive measures
    spread_difference = float(np.mean((bid + ask) - (cj_bid + cj_ask)))
    # With an intercept and q from -3 to 3, the least-squares slope is sum(q * c) / 28, because the mean of q is 0.
    slope = float(np.sum(q * (ask - bid) / 2) / np.sum(q ** 2))
    cj_slope = float(np.sum(q * (cj_ask - cj_bid) / 2) / np.sum(q ** 2))
    same_steps = 0
    tied_steps = []
    for side, values, cj_values in [("bid", bid, cj_bid), ("ask", ask, cj_ask)]:
        for index in range(len(FIGURE_INVENTORIES) - 1):
            step = values[index + 1] - values[index]
            cj_step = cj_values[index + 1] - cj_values[index]
            if step == 0:
                tied_steps.append(f"{FIGURE_INVENTORIES[index]} to {FIGURE_INVENTORIES[index + 1]} {side}")
            elif step * cj_step > 0:
                same_steps += 1
    residuals = np.array([bid[index] - ask[len(FIGURE_INVENTORIES) - 1 - index] for index in range(len(FIGURE_INVENTORIES))])
    nonzero = [FIGURE_INVENTORIES.index(inventory) for inventory in NONZERO_INVENTORIES]
    reflection = np.abs(residuals[nonzero])
    reflection_largest = float(reflection.max())
    reflection_at = [NONZERO_INVENTORIES[index] for index in range(len(nonzero)) if reflection[index] == reflection_largest]
    skew = int(np.sum(q * (bid - ask) > 0))
    return {
        "direction_score": score,
        "direction_pass": score == len(NONZERO_INVENTORIES),
        "direction_failures": ";".join(failures),
        "mae": mae,
        "magnitude_pass": mae <= tau,
        "max_abs_error": largest,
        "max_abs_error_at": ";".join(largest_at),
        "spread_difference": spread_difference,
        "centre_slope": slope,
        "cj_centre_slope": cj_slope,
        "centre_slope_difference": slope - cj_slope,
        "steps_in_cj_direction": same_steps,
        "steps_total": 2 * (len(FIGURE_INVENTORIES) - 1),
        "tied_steps": ";".join(tied_steps),
        "zero_inventory_asymmetry": float(abs(bid[zero] - ask[zero])),
        "reflection_mae": float(reflection.mean()),
        "reflection_max": reflection_largest,
        "reflection_max_at": ";".join(str(inventory) for inventory in reflection_at),
        "skew_count": skew,
        "skew_eligible": len(NONZERO_INVENTORIES),
        "residuals": residuals,
    }


def score_figure(grids, cj_figure, tau, kinds=None):
    """Scores every model and applies my rules for each gamma: at least 4 of the 5 models must score 6 out of 6 for
    the direction, and at least 4 of the 5 must have MAE <= tau for the magnitude. The two are judged separately."""
    cj_bid = np.array(cj_figure["cj_bid"])
    cj_ask = np.array(cj_figure["cj_ask"])
    score_rows = []
    quote_rows = []
    scores = {}
    for gamma in GAMMAS:
        for seed in TRAIN_SEEDS:
            bid, ask = figure_quotes(grids[(gamma, seed)]["clipped"])
            result = score_quotes(bid, ask, cj_bid, cj_ask, tau)
            scores[(gamma, seed)] = result
            row = {"policy_id": ppo_id(gamma, seed), "gamma": gamma, "training_seed": seed}
            if kinds is not None:
                row["fixture"] = kinds[(gamma, seed)]
            row.update({key: value for key, value in result.items() if key != "residuals"})
            score_rows.append(row)
            for index, inventory in enumerate(FIGURE_INVENTORIES):
                quote = {"policy_id": ppo_id(gamma, seed), "gamma": gamma, "training_seed": seed}
                if kinds is not None:
                    quote["fixture"] = kinds[(gamma, seed)]
                quote.update({
                    "time": float(GRID_TIMES[FIGURE_TIME_INDEX]),
                    "inventory": inventory,
                    "bid": float(bid[index]),
                    "ask": float(ask[index]),
                    "cj_bid": float(cj_bid[index]),
                    "cj_ask": float(cj_ask[index]),
                    "abs_error_bid": float(abs(bid[index] - cj_bid[index])),
                    "abs_error_ask": float(abs(ask[index] - cj_ask[index])),
                    "reflection_residual": float(result["residuals"][index]),
                })
                quote_rows.append(quote)
    summary = {"tau": tau, "flat_cj_mae": cj_figure["flat_cj_mae"], "gammas": {}}
    for gamma in GAMMAS:
        chosen = [scores[(gamma, seed)] for seed in TRAIN_SEEDS]
        maes = [result["mae"] for result in chosen]
        largest = max(chosen, key=lambda result: result["max_abs_error"])
        n_direction = sum(result["direction_pass"] for result in chosen)
        n_magnitude = sum(result["magnitude_pass"] for result in chosen)
        summary["gammas"][f"{gamma:g}"] = {
            "direction_scores": [result["direction_score"] for result in chosen],
            "direction_failures": [result["direction_failures"] for result in chosen],
            "models_with_6_of_6": n_direction,
            "direction_reproduced": n_direction >= 4,
            "maes": maes,
            "mae_mean": float(np.mean(maes)),
            "mae_sd": sample_sd(maes),
            "models_with_mae_at_most_tau": n_magnitude,
            "magnitude_agrees": n_magnitude >= 4,
            "max_abs_error": largest["max_abs_error"],
            "max_abs_error_at": largest["max_abs_error_at"],
            "max_abs_error_model": ppo_id(gamma, TRAIN_SEEDS[chosen.index(largest)]),
        }
    summary["main_rule_gamma"] = f"{GAMMAS[0]:g}"
    return score_rows, quote_rows, summary, scores


def grid_rows(grids, cj_grid_raw, cj_grid_clipped, kinds=None):
    """Returns the rows of the supplementary policy grid: 10 models, 100 times and 21 inventories, so 21,000 rows."""
    rows = []
    for gamma in GAMMAS:
        for seed in TRAIN_SEEDS:
            grid = grids[(gamma, seed)]
            for time_index, value in enumerate(GRID_TIMES):
                for column, inventory in enumerate(GRID_INVENTORIES):
                    row = {"policy_id": ppo_id(gamma, seed), "gamma": gamma, "training_seed": seed}
                    if kinds is not None:
                        row["fixture"] = kinds[(gamma, seed)]
                    row.update({
                        "time_index": time_index,
                        "time": float(value),
                        "inventory": inventory,
                        "raw_mean_bid": float(grid["raw_mean"][time_index, column, BID_INDEX]),
                        "raw_mean_ask": float(grid["raw_mean"][time_index, column, ASK_INDEX]),
                        "pre_clip_std_bid": float(grid["std"][time_index, column, BID_INDEX]),
                        "pre_clip_std_ask": float(grid["std"][time_index, column, ASK_INDEX]),
                        "clipped_bid": float(grid["clipped"][time_index, column, BID_INDEX]),
                        "clipped_ask": float(grid["clipped"][time_index, column, ASK_INDEX]),
                        "cj_raw_bid": float(cj_grid_raw[time_index, column, BID_INDEX]),
                        "cj_raw_ask": float(cj_grid_raw[time_index, column, ASK_INDEX]),
                        "cj_clipped_bid": float(cj_grid_clipped[time_index, column, BID_INDEX]),
                        "cj_clipped_ask": float(cj_grid_clipped[time_index, column, ASK_INDEX]),
                    })
                    rows.append(row)
    return rows


def make_cj_grid(reference):
    """Returns the raw and the clipped CJ depths on the grid times, for the inventories -10 to 10."""
    full = cj_table(reference["agent"], GRID_TIMES, reference["max_inventory"])
    columns = [reference["max_inventory"] + inventory for inventory in GRID_INVENTORIES]
    raw = full[:, columns, :]
    return raw, np.clip(raw, reference["low"], reference["high"])


# The paired gamma comparison

def difference_stats(differences, interval):
    """Returns the summary of the 5 paired differences d_s, one per training seed.
    The interval is d_bar +/- t * sd / sqrt(5) with 4 degrees of freedom. The leave-one-out means drop one pair each."""
    differences = np.asarray(differences, dtype=float)
    n = len(differences)
    mean = float(differences.mean())
    sd = sample_sd(differences)
    leave_one_out = [(differences.sum() - value) / (n - 1) for value in differences]
    stats = {
        "differences": differences.tolist(),
        "mean": mean,
        "median": float(np.median(differences)),
        "sd": sd,
        "leave_one_out_means": [float(value) for value in leave_one_out],
        "leave_one_out_range": [float(min(leave_one_out)), float(max(leave_one_out))],
    }
    if interval:
        t_value, t_source = t_quantile()
        half = t_value * sd / math.sqrt(n)
        stats["t_975_df4"] = t_value
        stats["t_source"] = t_source
        stats["interval_95"] = [mean - half, mean + half]
        stats["zero_sd"] = sd == 0
    return stats


def paired_rewards(first, second):
    """first and second are the mean rewards of gamma 1 and gamma 0.99 with the shape (5 seeds, markets).
    d_s is the mean over the markets of the paired difference. The test-batch error is kept apart:
    for each market I average the 5 paired differences, then take sd / sqrt(markets). One market gives None."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    cells = first - second
    stats = difference_stats(cells.mean(axis=1), True)
    stats["correlation_of_seed_means"] = pearson(first.mean(axis=1), second.mean(axis=1))
    batch_means = cells.mean(axis=0)
    stats["batch_means"] = batch_means.tolist()
    batch_sd = sample_sd(batch_means)
    stats["batch_se"] = None if batch_sd is None else batch_sd / math.sqrt(len(batch_means))
    return stats


def seed_summary(values):
    """Returns the mean, sd, minimum and maximum of the 5 seed values of one gamma."""
    return {
        "values": [float(value) for value in values],
        "mean": float(np.mean(values)),
        "sd": sample_sd(values),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def compare_gammas(batch_means, scores):
    """Builds the paired tables of the reward, the MAE and the direction score. batch_means maps
    (policy_id, market) to the mean reward. scores holds the Figure 3 results of each (gamma, seed)."""
    markets = sorted({market for (_, market) in batch_means})
    first = np.array([[batch_means[(ppo_id(GAMMAS[1], seed), market)] for market in markets] for seed in TRAIN_SEEDS])
    second = np.array([[batch_means[(ppo_id(GAMMAS[0], seed), market)] for market in markets] for seed in TRAIN_SEEDS])
    mae_first = [scores[(GAMMAS[1], seed)]["mae"] for seed in TRAIN_SEEDS]
    mae_second = [scores[(GAMMAS[0], seed)]["mae"] for seed in TRAIN_SEEDS]
    direction_first = [scores[(GAMMAS[1], seed)]["direction_score"] for seed in TRAIN_SEEDS]
    direction_second = [scores[(GAMMAS[0], seed)]["direction_score"] for seed in TRAIN_SEEDS]
    mae = difference_stats(np.array(mae_first) - np.array(mae_second), True)
    mae["correlation_of_seed_values"] = pearson(mae_first, mae_second)
    direction = difference_stats(np.array(direction_first) - np.array(direction_second), False)
    comparison = {
        "difference": f"gamma {GAMMAS[1]:g} minus gamma {GAMMAS[0]:g}",
        "markets": markets,
        "reward": paired_rewards(first, second),
        "mae": mae,
        "direction_score": direction,
        "seed_summary": {
            f"{GAMMAS[1]:g}": seed_summary(first.mean(axis=1)),
            f"{GAMMAS[0]:g}": seed_summary(second.mean(axis=1)),
        },
    }
    pair_rows = []
    for index, seed in enumerate(TRAIN_SEEDS):
        pair_rows.append({
            "training_seed": seed,
            "reward_gamma_1": float(first[index].mean()),
            "reward_gamma_0.99": float(second[index].mean()),
            "reward_difference": float((first[index] - second[index]).mean()),
            "mae_gamma_1": mae_first[index],
            "mae_gamma_0.99": mae_second[index],
            "mae_difference": mae_first[index] - mae_second[index],
            "direction_gamma_1": direction_first[index],
            "direction_gamma_0.99": direction_second[index],
            "direction_difference": direction_first[index] - direction_second[index],
        })
    cell_rows = []
    for index, seed in enumerate(TRAIN_SEEDS):
        for column, market in enumerate(markets):
            cell_rows.append({
                "training_seed": seed,
                "market_seed": market,
                "reward_gamma_1": float(first[index, column]),
                "reward_gamma_0.99": float(second[index, column]),
                "difference": float(first[index, column] - second[index, column]),
            })
    return comparison, pair_rows, cell_rows


# Unit tests with numbers I can work out by hand

def test_clip_shares(low, high):
    """One bid below the bound out of 10 decisions gives a bid share of 0.1 and an overall share of 1 / 20 = 0.05."""
    raw = np.ones((10, 2))
    raw[3, BID_INDEX] = -0.5
    below, above = clip_counts(raw, low, high)
    shares = clip_shares(below, above, 10)
    expected = {"bid_below": 0.1, "bid_above": 0.0, "ask_below": 0.0, "ask_above": 0.0, "overall": 0.05}
    for key, value in expected.items():
        if abs(shares[key] - value) > UNIT_TEST_TOLERANCE:
            raise ValueError(f"The clipping share {key} is {shares[key]}. It must be {value}.")
    return {"decisions": 10, "shares": shares}


def test_figure_scoring():
    """A PPO curve with half the CJ slope. CJ: bid = 1 + 0.25q, ask = 1 - 0.25q. PPO: bid = 1 + 0.125q, ask = 1 - 0.125q.
    These numbers are exact in binary, so ties stay ties. Then tau = 12 * 0.25 / 24 = 0.125,
    MAE = 2 * 0.125 * 12 / 14 = 3 / 14, the centre slopes are -0.125 and -0.25,
    all 12 steps go the CJ way, the quotes are mirror images, and all 6 non-zero inventories have q * (bid - ask) > 0."""
    q = np.array(FIGURE_INVENTORIES, dtype=float)
    cj_bid = 1 + 0.25 * q
    cj_ask = 1 - 0.25 * q
    tau = compute_tau(cj_bid, cj_ask)
    result = score_quotes(1 + 0.125 * q, 1 - 0.125 * q, cj_bid, cj_ask, tau)
    expected = {
        "mae": 3 / 14,
        "spread_difference": 0.0,
        "centre_slope": -0.125,
        "cj_centre_slope": -0.25,
        "centre_slope_difference": 0.125,
        "zero_inventory_asymmetry": 0.0,
        "reflection_mae": 0.0,
    }
    if abs(tau - 0.125) > UNIT_TEST_TOLERANCE:
        raise ValueError(f"tau is {tau}. It must be 0.125.")
    for key, value in expected.items():
        if abs(result[key] - value) > UNIT_TEST_TOLERANCE:
            raise ValueError(f"The Figure 3 measure {key} is {result[key]}. It must be {value}.")
    if result["direction_score"] != 6 or result["steps_in_cj_direction"] != 12 or result["skew_count"] != 6:
        raise ValueError("The direction score, the CJ steps or the skew count of the hand test are wrong.")
    if result["magnitude_pass"]:
        raise ValueError("The hand test has MAE above tau, so the magnitude must fail.")
    if result["max_abs_error_at"] != "-3 bid;3 bid;-3 ask;3 ask":
        raise ValueError(f"The largest errors are at {result['max_abs_error_at']}. They must be at q = -3 and 3 on both sides.")
    return {"tau": tau, "mae": result["mae"], "direction_score": result["direction_score"]}


def test_fixture_scores(scores, summary, cj_figure):
    """The probe fixtures must give the scores that I built into them."""
    tau = summary["tau"]
    for (gamma, seed), result in scores.items():
        if result["mae"] > tau and result["magnitude_pass"]:
            raise ValueError("A fixture passed the magnitude rule with MAE above tau.")
    shift = scores[(0.99, 1000)]
    if shift["direction_score"] != 6 or abs(shift["mae"] - 0.05) > UNIT_TEST_TOLERANCE or not shift["magnitude_pass"]:
        raise ValueError("The shift fixture must score 6 out of 6 with MAE 0.05.")
    flat = scores[(0.99, 5000)]
    if flat["direction_score"] != 0 or abs(flat["mae"] - cj_figure["flat_cj_mae"]) > UNIT_TEST_TOLERANCE:
        raise ValueError("The flat fixture must score 0 and have the MAE of flat CJ.")
    if flat["steps_in_cj_direction"] != 0 or len(flat["tied_steps"].split(";")) != 12:
        raise ValueError("The flat fixture must have 12 tied steps and none in the CJ direction.")
    tie = scores[(1.0, 5000)]
    if tie["direction_score"] != 5 or tie["direction_failures"] != "-1 bid":
        raise ValueError("The tie fixture must fail only at inventory -1 on the bid side.")
    if tie["steps_in_cj_direction"] != 11 or tie["tied_steps"] != "-1 to 0 bid":
        raise ValueError("The tie fixture must have 11 steps in the CJ direction and the tie -1 to 0 on the bid side.")
    first = summary["gammas"]["0.99"]
    second = summary["gammas"]["1"]
    if not (first["direction_reproduced"] and first["magnitude_agrees"]):
        raise ValueError("The gamma 0.99 fixtures have 4 of 5 passing models, so both rules must pass.")
    if second["direction_reproduced"] or not second["magnitude_agrees"]:
        raise ValueError("The gamma 1 fixtures must fail the direction rule and pass the magnitude rule.")
    return {"gamma_0.99": "both rules pass", "gamma_1": "direction fails, magnitude passes"}


def test_paired_stats():
    """A synthetic 5 x 10 table. The difference of seed s in market k is a_s + b_k with a = 1, 2, 3, 4, 5 and
    b_k = 0.1 * (k - 4.5), so the b part averages to 0. Gamma 0.99 earns 10 * s in every market.
    Then d = 1 to 5, the mean and the median are 3, sd = sqrt(2.5), the leave-one-out means go from 2.5 to 3.5,
    the batch means are 3 + b_k with sd 0.1 * sqrt(55 / 6), and the seed means are on a straight line, so r = 1."""
    seeds = np.arange(5)
    markets = np.arange(10)
    second = np.repeat((10.0 * seeds)[:, None], 10, axis=1)
    cells = (seeds + 1.0)[:, None] + 0.1 * (markets - 4.5)[None, :]
    stats = paired_rewards(second + cells, second)
    t_value = stats["t_975_df4"]
    expected = {
        "mean": 3.0,
        "median": 3.0,
        "sd": math.sqrt(2.5),
        "interval_low": 3.0 - t_value * math.sqrt(2.5) / math.sqrt(5),
        "interval_high": 3.0 + t_value * math.sqrt(2.5) / math.sqrt(5),
        "leave_one_out_low": 2.5,
        "leave_one_out_high": 3.5,
        "batch_se": 0.1 * math.sqrt(55 / 6) / math.sqrt(10),
        "correlation": 1.0,
    }
    found = {
        "mean": stats["mean"],
        "median": stats["median"],
        "sd": stats["sd"],
        "interval_low": stats["interval_95"][0],
        "interval_high": stats["interval_95"][1],
        "leave_one_out_low": stats["leave_one_out_range"][0],
        "leave_one_out_high": stats["leave_one_out_range"][1],
        "batch_se": stats["batch_se"],
        "correlation": stats["correlation_of_seed_means"],
    }
    for key, value in expected.items():
        if abs(found[key] - value) > UNIT_TEST_TOLERANCE:
            raise ValueError(f"The paired statistic {key} is {found[key]}. It must be {value}.")
    flat = paired_rewards(np.zeros((5, 10)) + cells, np.zeros((5, 10)))
    if flat["correlation_of_seed_means"] is not None:
        raise ValueError("A gamma with no variance across seeds must give the correlation None.")
    single = paired_rewards(second[:, :1] + cells[:, :1], second[:, :1])
    if single["batch_se"] is not None:
        raise ValueError("One market must give the batch error None.")
    return {"expected": expected, "found": found, "zero_variance_correlation": None, "single_market_batch_se": None}


def test_gzip(folder):
    """The same rows must give the same gzip bytes, and the gzip header must hold no time."""
    rows = [{"a": 1, "b": 0.1}, {"a": 2, "b": None}]
    first = folder / "gzip_test_1.csv.gz"
    second = folder / "gzip_test_2.csv.gz"
    write_csv_gz(first, rows)
    time.sleep(1.1)
    write_csv_gz(second, rows)
    same = first.read_bytes() == second.read_bytes()
    header_time = first.read_bytes()[4:8]
    first.unlink()
    second.unlink()
    if not same or header_time != bytes(4):
        raise ValueError("The gzip files are not byte for byte the same.")
    return {"same_bytes": True, "header_time_zero": True}


# The tables of the results

def episode_rows(policies, market_seed, results):
    """Returns one row per episode. gamma is empty for policies without a gamma.
    The untrained models keep their training seed. CJ, fixed and random quotes have no training seed."""
    rows = []
    for policy in policies:
        result = results[policy["policy_id"]]
        for episode in range(N_EPISODES):
            rows.append({
                "policy_id": policy["policy_id"],
                "policy_type": policy["policy_type"],
                "gamma": policy["gamma"],
                "training_seed": policy["training_seed"],
                "market_seed": market_seed,
                "episode": episode,
                "initial_inventory": int(result["initial_inventory"][episode]),
                "reward": float(result["reward"][episode]),
                "pnl": float(result["pnl"][episode]),
                "running_penalty": float(result["running_penalty"][episode]),
                "terminal_penalty": float(result["terminal_penalty"][episode]),
                "mean_abs_inventory": float(result["mean_abs_inventory"][episode]),
                "terminal_inventory": int(result["terminal_inventory"][episode]),
                "reward_identity_gap": float(result["identity_gap"][episode]),
            })
    return rows


def batch_row(policy, market_seed, result):
    """Returns the summary of one policy in one market."""
    shares = clip_shares(result["below"], result["above"], N_EPISODES * N_STEPS)
    row = {
        "policy_id": policy["policy_id"],
        "policy_type": policy["policy_type"],
        "gamma": policy["gamma"],
        "training_seed": policy["training_seed"],
        "market_seed": market_seed,
        "episodes": N_EPISODES,
        "mean_reward": float(result["reward"].mean()),
        "sd_reward": float(result["reward"].std(ddof=1)),
        "mean_pnl": float(result["pnl"].mean()),
        "mean_running_penalty": float(result["running_penalty"].mean()),
        "mean_terminal_penalty": float(result["terminal_penalty"].mean()),
        "mean_abs_inventory": float(result["mean_abs_inventory"].mean()),
        "mean_abs_terminal_inventory": float(np.abs(result["terminal_inventory"]).mean()),
        "executes_clipped_action": policy["clipped"],
        "count_bid_below": int(result["below"][BID_INDEX]),
        "count_bid_above": int(result["above"][BID_INDEX]),
        "count_ask_below": int(result["below"][ASK_INDEX]),
        "count_ask_above": int(result["above"][ASK_INDEX]),
    }
    for key, value in shares.items():
        row[f"share_{key}"] = value
    row["max_abs_identity_gap"] = result["max_abs_identity_gap"]
    row["rng_states_sha256"] = result["rng_states_sha256"]
    row["seconds"] = round(result["seconds"], 3)
    return row


def policy_rows(policies, batch_rows):
    """Returns the summary of each policy over all its markets, with its gap to clipped CJ and the baselines it beats.
    All markets have the same number of episodes, so the mean of the market means is the mean over all episodes."""
    means = {}
    for policy in policies:
        own = [row for row in batch_rows if row["policy_id"] == policy["policy_id"]]
        means[policy["policy_id"]] = float(np.mean([row["mean_reward"] for row in own]))
    rows = []
    for policy in policies:
        own = [row for row in batch_rows if row["policy_id"] == policy["policy_id"]]
        decisions = N_EPISODES * N_STEPS * len(own)
        below = np.array([sum(row["count_bid_below"] for row in own), sum(row["count_ask_below"] for row in own)])
        above = np.array([sum(row["count_bid_above"] for row in own), sum(row["count_ask_above"] for row in own)])
        mean = means[policy["policy_id"]]
        row = {
            "policy_id": policy["policy_id"],
            "policy_type": policy["policy_type"],
            "gamma": policy["gamma"],
            "training_seed": policy["training_seed"],
            "markets": len(own),
            "mean_reward": mean,
            "sd_of_market_means": sample_sd([one["mean_reward"] for one in own]),
            "gap_to_cj_clipped": mean - means["cj_clipped"],
            "beats_untrained": None,
            "beats_random_uniform": mean > means["random_uniform"],
            "beats_fixed_1": mean > means["fixed_1"],
            "mean_pnl": float(np.mean([one["mean_pnl"] for one in own])),
            "mean_running_penalty": float(np.mean([one["mean_running_penalty"] for one in own])),
            "mean_terminal_penalty": float(np.mean([one["mean_terminal_penalty"] for one in own])),
            "mean_abs_inventory": float(np.mean([one["mean_abs_inventory"] for one in own])),
            "mean_abs_terminal_inventory": float(np.mean([one["mean_abs_terminal_inventory"] for one in own])),
        }
        if policy["policy_type"] == "ppo":
            row["beats_untrained"] = mean > means[f"untrained_seed{policy['training_seed']}"]
        for key, value in clip_shares(below, above, decisions).items():
            row[f"share_{key}"] = value
        rows.append(row)
    return rows


def check_keys(rows, policies, market_seeds_used):
    """Check 7: the keys (policy, market seed, episode) must be unique and cover every planned combination.
    Each policy must also keep one gamma and one training seed."""
    keys = [(row["policy_id"], row["market_seed"], row["episode"]) for row in rows]
    expected = {(policy["policy_id"], seed, episode) for policy in policies for seed in market_seeds_used
                for episode in range(N_EPISODES)}
    if len(keys) != len(set(keys)):
        raise ValueError("Two episode rows have the same key.")
    if set(keys) != expected:
        raise ValueError("The episode rows do not cover every policy, market and episode.")
    labels = {}
    for row in rows:
        label = (row["policy_type"], row["gamma"], row["training_seed"])
        if labels.setdefault(row["policy_id"], label) != label:
            raise ValueError(f"The policy {row['policy_id']} has more than one gamma or training seed.")
    return {"rows": len(keys), "policies": len(policies), "markets": len(market_seeds_used), "unique": True,
            "complete": True}


def write_results(out, policies, episodes, batches, figure, comparison, grid):
    """Writes the result files. The probe and the test write the same files with the same columns."""
    write_csv_gz(out / "episodes.csv.gz", episodes)
    write_csv(out / "batch_summary.csv", batches)
    write_csv(out / "policy_summary.csv", policy_rows(policies, batches))
    write_csv(out / "figure3_scores.csv", figure["scores"])
    write_csv(out / "quotes_figure3.csv", figure["quotes"])
    write_json(out / "figure3_summary.json", figure["summary"])
    write_json(out / "gamma_comparison.json", comparison["stats"])
    write_csv(out / "gamma_pairs.csv", comparison["pairs"])
    write_csv(out / "gamma_cells.csv", comparison["cells"])
    write_csv_gz(out / "policy_grid.csv.gz", grid)


def output_hashes(out):
    """Returns the SHA-256 hash of every file in the output folder, except metadata.json, which holds these hashes."""
    return {path.name: file_hash(path) for path in sorted(out.iterdir()) if path.is_file() and path.name != "metadata.json"}


# The frozen inputs

def collect_inputs(runs, torch_threads):
    """Returns everything that the test depends on: the hashes of the plan, the scripts and the model files,
    the parameter hashes, mbt_gym, the seeds, the software versions and the settings. It holds no times."""
    files = {}
    for path in [ROOT / "Plan.md", ROOT / "scripts" / "check_env.py", ROOT / "scripts" / "ppo_train.py",
                 Path(__file__).resolve()]:
        files[relative(path)] = file_hash(path)
    run_inputs = {}
    for name, run in runs.items():
        folder = ROOT / "results" / "raw" / name
        entry = dict(run)
        for file_name in ["model_final.zip", "ckpt_0.zip", "dev_curve.csv", "dev_episodes.csv", "config.json"]:
            entry[relative(folder / file_name)] = file_hash(folder / file_name)
        run_inputs[name] = entry
    mbt_gym = git_state(MBT_GYM_DIR)
    check_commit(mbt_gym["commit"])
    return {
        "files": files,
        "runs": run_inputs,
        "untrained_source": "ckpt_0.zip of ppo-train-g0.99-seed<s>",
        "mbt_gym": {"commit": mbt_gym["commit"], "dirty": mbt_gym["dirty"], "diff_sha256": sha256_text(mbt_gym["diff"])},
        "seeds": seed_schedule(),
        "versions": versions(),
        "settings": {
            "torch_threads": torch_threads,
            "trained_steps": TRAINED_STEPS,
            "gammas": GAMMAS,
            "figure_time_index": FIGURE_TIME_INDEX,
            "figure_inventories": FIGURE_INVENTORIES,
            "grid_inventories": GRID_INVENTORIES,
            "tolerances": {
                "dev": DEV_TOLERANCE,
                "cj_reference": CJ_REFERENCE_TOLERANCE,
                "reward_identity": IDENTITY_TOLERANCE,
                "cj_table_depth": CACHE_DEPTH_TOLERANCE,
                "cj_table_return": CACHE_RETURN_TOLERANCE,
            },
        },
    }


def flatten(data, prefix=""):
    """Returns a nested dictionary as one level, with keys such as runs/ppo-train-g1-seed1000/ckpt_0.zip."""
    flat = {}
    for key, value in data.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten(value, name))
        else:
            flat[name] = value
    return flat


def verify_freeze(freeze_path, probe_report_path, inputs):
    """The test may only start if the freeze file is committed, every input still has its frozen hash,
    and a passed probe report has the same input fingerprint. Changes to other files do not matter."""
    freeze = Path(freeze_path).resolve()
    if not freeze.is_file():
        raise ValueError(f"The freeze file {freeze_path} does not exist.")
    name = relative(freeze)
    try:
        run_git(ROOT, "ls-files", "--error-unmatch", name)
    except subprocess.CalledProcessError:
        raise ValueError(f"The freeze file {name} is not tracked by git. Commit it first.")
    if run_git(ROOT, "diff", "HEAD", "--", name):
        raise ValueError(f"The freeze file {name} differs from the last commit. Commit it first.")
    manifest = json.loads(freeze.read_text(encoding="utf-8"))
    if input_fingerprint(manifest["inputs"]) != manifest["input_fingerprint"]:
        raise ValueError("The freeze file was edited by hand: its fingerprint does not match its inputs.")
    fingerprint = input_fingerprint(inputs)
    if fingerprint != manifest["input_fingerprint"]:
        frozen = flatten(manifest["inputs"])
        current = flatten(inputs)
        changed = sorted(key for key in set(frozen) | set(current) if frozen.get(key) != current.get(key))
        raise ValueError(f"These inputs changed since the freeze: {changed}")
    report = json.loads(Path(probe_report_path).read_text(encoding="utf-8"))
    if report.get("all_passed") is not True:
        raise ValueError("The probe report did not pass.")
    if report.get("input_fingerprint") != fingerprint:
        raise ValueError("The probe report was made with other inputs. Run the probe again on the frozen inputs.")
    return {
        "freeze_file": name,
        "freeze_file_sha256": file_hash(freeze),
        "probe_report": relative(probe_report_path),
        "probe_report_sha256": file_hash(probe_report_path),
        "input_fingerprint": fingerprint,
        "tracked_and_committed": True,
        "inputs_match": True,
        "probe_passed": True,
    }


def make_attempt_folder(study, rerun_reason, fingerprint):
    """Creates the next attempt folder. The first attempt needs no reason. A later attempt needs --rerun-reason.
    The folder is created exclusively, so an earlier attempt is never overwritten, not even one that stopped early."""
    study.mkdir(parents=True, exist_ok=True)
    earlier = sorted(path for path in study.glob("attempt-*") if path.is_dir())
    if earlier and not rerun_reason:
        raise ValueError(f"{relative(earlier[-1])} already exists. A rerun needs --rerun-reason with the technical reason.")
    if rerun_reason and not earlier:
        raise ValueError("There is no earlier attempt, so --rerun-reason is not allowed.")
    number = 1
    if earlier:
        number = max(int(path.name.split("-")[1]) for path in earlier) + 1
    folder = study / f"attempt-{number:03d}"
    folder.mkdir(exist_ok=False)
    rerun = None
    if earlier:
        prior = earlier[-1]
        prior_fingerprint = None
        if (prior / "metadata.json").is_file():
            prior_fingerprint = json.loads((prior / "metadata.json").read_text(encoding="utf-8")).get("input_fingerprint")
        rerun = {"prior_attempt": prior.name, "rerun_reason": rerun_reason, "prior_fingerprint": prior_fingerprint,
                 "current_fingerprint": fingerprint}
    return folder, rerun


# The two modes

def base_metadata(mode, args, out):
    """Returns the metadata that both modes save first."""
    repo = git_state(ROOT)
    return {
        "mode": mode,
        "status": "started",
        "folder": relative(out),
        "command": sys.argv,
        "args": vars(args),
        "started": now(),
        "executing_commit": repo["commit"],
        "repo_dirty": repo["dirty"],
        "repo_untracked_files": repo["untracked"],
        "versions": versions(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "policies": 19,
        "episodes_per_market": N_EPISODES,
    }


def finish(out, metadata, checks, start, error):
    """Saves the final status in metadata.json, and the error in error.txt if the run failed."""
    if error is None:
        metadata["status"] = "completed"
    else:
        metadata["status"] = "failed"
        (out / "error.txt").write_text(error, encoding="utf-8")
        checks["all_passed"] = False
        write_json(out / "checks.json", checks)
    metadata["finished"] = now()
    metadata["wall_clock_seconds"] = round(time.perf_counter() - start, 1)
    metadata["output_sha256"] = output_hashes(out)
    write_json(out / "metadata.json", metadata)


def run_probe(args):
    """Runs the checks before the test on the probe and the development market, with every output file."""
    out = OUT_ROOT / "probe" / args.run_id
    if out.exists():
        sys.exit(f"{relative(out)} already exists. Choose another --run-id.")
    out.mkdir(parents=True)
    start = time.perf_counter()
    metadata = base_metadata("probe", args, out)
    metadata["fixture_derived"] = True
    metadata["note"] = ("The Figure 3 tables, the policy grid and the MAE and direction parts of the gamma comparison "
                        "come from synthetic fixtures. The rewards come from the probe market only.")
    write_json(out / "metadata.json", metadata)
    checks = {"mode": "probe", "all_passed": False}
    error = None
    try:
        print(f"Python {metadata['versions']['python']} | torch {metadata['versions']['torch']} | "
              f"stable-baselines3 {metadata['versions']['stable_baselines3']}")
        checks["seeds"] = check_eval_seeds()
        reference = make_reference()
        low = reference["low"]
        high = reference["high"]
        checks["market"] = {"settings": reference["settings"], "bounds": reference["bounds"]}

        one_time = time.perf_counter()
        models, untrained, runs = load_models()
        checks["check_1_models"] = {"runs": runs, "step_0_parity": True, "untrained_source_gamma": GAMMAS[0]}
        load_seconds = time.perf_counter() - one_time
        print("Check 1 passed: the 20 model files load and match their saved parameter hashes.")
        checks["check_1_dev_reproduction"] = check_dev_reproduction(models, low, high)
        print(f"Check 1 passed: the 10 final models reproduce dev_episodes.csv within {DEV_TOLERANCE}.")

        table_start = time.perf_counter()
        cj_direct = make_cj(reference, False)
        cj = make_cj(reference, True)
        cj_grid_raw, cj_grid_clipped = make_cj_grid(reference)
        table_seconds = time.perf_counter() - table_start
        cj_figure = check_cj_reference(reference, cj_grid_raw)
        checks["check_2_order_and_cj"] = {
            "models": check_inputs_of_models(models, untrained, low, high),
            "quote_order": check_quote_order(low, high),
            "cj_full_state": True,
            "cj_reference": cj_figure,
        }
        print(f"Check 2 passed: tau = {cj_figure['tau']:.8f}")
        checks["cj_table"] = check_cj_table(cj)

        # The CJ table must give the same depths and returns as direct CJ calls in a real rollout.
        largest_depth = 0.0
        for step_policy in ["cj_raw", "cj_clipped"]:
            direct = make_policies(models, untrained, cj_direct, low, high, PROBE_RANDOM_QUOTE_SEED)
            cached = make_policies(models, untrained, cj, low, high, PROBE_RANDOM_QUOTE_SEED)
            direct_policy = [policy for policy in direct if policy["policy_id"] == step_policy][0]
            cached_policy = [policy for policy in cached if policy["policy_id"] == step_policy][0]
            direct_result = play_market(make_eval_market(PROBE_SEED, "probe"), direct_policy, low, high)
            cached_result = play_market(make_eval_market(PROBE_SEED, "probe"), cached_policy, low, high)
            return_gap = float(np.abs(direct_result["reward"] - cached_result["reward"]).max())
            if return_gap > CACHE_RETURN_TOLERANCE:
                raise ValueError(f"The CJ table changes the returns of {step_policy} by {return_gap}.")
            checks["cj_table"][f"{step_policy}_max_abs_return_difference"] = return_gap
        if cj["direct_calls"] != 0:
            raise ValueError("The CJ table missed a rollout time, so the rollout times are not the table times.")
        checks["cj_table"]["direct_calls_in_rollouts"] = cj["direct_calls"]
        print("Check passed: the CJ table gives the same depths and returns as direct CJ calls.")

        # Check 5: the forward sweep is timed and saved. The reversed sweep and the recorded sweep must agree with it.
        sweep_start = time.perf_counter()
        policies = make_policies(models, untrained, cj, low, high, PROBE_RANDOM_QUOTE_SEED)
        forward = run_sweep(PROBE_SEED, "probe", policies, low, high)
        sweep_seconds = time.perf_counter() - sweep_start
        reversed_policies = list(reversed(make_policies(models, untrained, cj, low, high, PROBE_RANDOM_QUOTE_SEED)))
        backward = run_sweep(PROBE_SEED, "probe", reversed_policies, low, high)
        recorded_policies = make_policies(models, untrained, cj, low, high, PROBE_RANDOM_QUOTE_SEED)
        recorded = run_sweep(PROBE_SEED, "probe", recorded_policies, low, high, record=True)
        for policy_id in forward:
            if different_outputs(forward[policy_id], backward[policy_id]):
                raise ValueError(f"{policy_id} gives other results when the policies run in reversed order.")
            if different_outputs(forward[policy_id], recorded[policy_id]):
                raise ValueError(f"{policy_id} gives other results when its random draws are recorded.")
        keys = ["initial_inventory_sha256", "midprice_sha256", "arrivals_sha256", "fill_uniforms_sha256",
                "rng_states_sha256"]
        check_common_numbers(recorded, keys)
        fixed = [policy for policy in make_policies(models, untrained, cj, low, high, PROBE_RANDOM_QUOTE_SEED)
                 if policy["policy_id"] == "fixed_1"][0]
        dev_market = play_market(make_eval_market(DEV_SEED, "probe"), fixed, low, high, record=True)
        same_as_dev = [key for key in keys if dev_market[key] == recorded["fixed_1"][key]]
        if same_as_dev:
            raise ValueError(f"The development market and the probe market are the same in {same_as_dev}.")
        checks["check_5_common_numbers"] = {
            "policies": len(recorded),
            "identical_across_policies": keys,
            "fill_and_arrival_draws_replayed_from_copies": True,
            "reversed_order_identical": True,
            "recording_changes_nothing": True,
            "dev_market_differs_in": keys,
        }
        print("Check 5 passed: every policy sees the same random numbers, and reruns give the same results.")

        # Checks 3 and 4 ran inside every rollout. I save what they found.
        nonzero_start = int(np.sum(forward["fixed_1"]["initial_inventory"] != 0))
        checks["check_3_reward_identity"] = {
            "tolerance": IDENTITY_TOLERANCE,
            "max_abs_gap": max(result["max_abs_identity_gap"] for result in forward.values()),
            "episodes_with_nonzero_start_inventory": nonzero_start,
        }
        if nonzero_start == 0:
            raise ValueError("No probe episode starts with a non-zero inventory, so the identity is not fully tested.")
        checks["check_4_episodes"] = {"steps": N_STEPS, "done_flags_right": True, "finite": True,
                                      "clipped_policies_inside_bounds": True}
        checks["check_6_clipping"] = test_clip_shares(low, high)

        # The Figure 3 scoring and the writers run on synthetic fixtures. No trained model is read on the grid.
        checks["figure_scoring_hand_test"] = test_figure_scoring()
        fixtures = make_fixtures(cj_grid_clipped, low, high)
        kinds = {key: value["kind"] for key, value in fixtures.items()}
        score_rows, quote_rows, summary, scores = score_figure(fixtures, cj_figure, cj_figure["tau"], kinds)
        summary["fixture_derived"] = True
        summary["cj_reference"] = cj_figure
        checks["figure_fixture_test"] = test_fixture_scores(scores, summary, cj_figure)
        checks["paired_stats_test"] = test_paired_stats()
        checks["gzip_test"] = test_gzip(out)

        grid_start = time.perf_counter()
        ppo_grid(untrained[TRAIN_SEEDS[0]], low, high)
        grid_seconds = time.perf_counter() - grid_start

        episodes = episode_rows(policies, PROBE_SEED, forward)
        checks["check_7_keys"] = check_keys(episodes, policies, [PROBE_SEED])
        batches = [batch_row(policy, PROBE_SEED, forward[policy["policy_id"]]) for policy in policies]
        batch_means = {(row["policy_id"], PROBE_SEED): row["mean_reward"] for row in batches}
        stats, pairs, cells = compare_gammas(batch_means, scores)
        stats["fixture_derived_parts"] = ["mae", "direction_score"]
        figure = {"scores": score_rows, "quotes": quote_rows, "summary": summary}
        comparison = {"stats": stats, "pairs": pairs, "cells": cells}
        grid = grid_rows(fixtures, cj_grid_raw, cj_grid_clipped, kinds)
        write_results(out, policies, episodes, batches, figure, comparison, grid)
        print(f"Check 7 passed: {len(episodes)} unique episode rows, and every output file was written.")

        metadata["timing"] = {
            "one_sweep_of_19_policies_seconds": round(sweep_seconds, 2),
            "model_loading_seconds": round(load_seconds, 2),
            "cj_tables_seconds": round(table_seconds, 2),
            "one_policy_grid_seconds": round(grid_seconds, 2),
            "estimated_test_seconds": round(N_TEST_MARKETS * sweep_seconds + load_seconds + table_seconds
                                            + 10 * grid_seconds, 1),
        }
        inputs = collect_inputs(runs, args.torch_threads)
        fingerprint = input_fingerprint(inputs)
        manifest = {"input_fingerprint": fingerprint, "inputs": inputs}
        write_json(out / "manifest.candidate.json", manifest)
        metadata["input_fingerprint"] = fingerprint
        checks["input_fingerprint"] = fingerprint
        checks["timing"] = metadata["timing"]
        checks["all_passed"] = True
        write_json(out / "checks.json", checks)
        print(f"All checks passed. Estimated test time: {metadata['timing']['estimated_test_seconds']} s")
        print(f"Next: copy {relative(out / 'manifest.candidate.json')} to configs/ppo_eval_freeze.json and commit it.")
    except BaseException:
        error = traceback.format_exc()
        raise
    finally:
        finish(out, metadata, checks, start, error)
    print(f"saved in {relative(out)}")


def run_test(args):
    """Runs the frozen test on the ten test markets. It checks the freeze before it builds the first test market."""
    start = time.perf_counter()
    models, untrained, runs = load_models()
    inputs = collect_inputs(runs, args.torch_threads)
    freeze = verify_freeze(args.freeze, args.probe_report, inputs)
    print("The freeze is valid: the inputs match the committed manifest and the passed probe report.")
    out, rerun = make_attempt_folder(OUT_ROOT / "test" / args.study_id, args.rerun_reason, freeze["input_fingerprint"])
    metadata = base_metadata("test", args, out)
    metadata["fixture_derived"] = False
    metadata["input_fingerprint"] = freeze["input_fingerprint"]
    metadata["freeze"] = freeze
    metadata["rerun"] = rerun
    # The status is saved before the first test market is built, so an attempt that stops early is still on record.
    write_json(out / "metadata.json", metadata)
    checks = {"mode": "test", "all_passed": False, "freeze": freeze, "check_1_models": {"runs": runs}}
    error = None
    try:
        reference = make_reference()
        low = reference["low"]
        high = reference["high"]
        cj = make_cj(reference, True)
        checks["cj_table"] = check_cj_table(cj)
        cj_grid_raw, cj_grid_clipped = make_cj_grid(reference)
        cj_figure = check_cj_reference(reference, cj_grid_raw)
        checks["check_2_cj_reference"] = cj_figure

        episodes = []
        batches = []
        policies = None
        largest_gap = 0.0
        for index, seed in enumerate(TEST_SEEDS):
            market_start = time.perf_counter()
            policies = make_policies(models, untrained, cj, low, high, RANDOM_QUOTE_SEEDS[index])
            results = run_sweep(seed, "test", policies, low, high)
            check_common_numbers(results, ["initial_inventory_sha256", "midprice_sha256", "rng_states_sha256"])
            episodes += episode_rows(policies, seed, results)
            batches += [batch_row(policy, seed, results[policy["policy_id"]]) for policy in policies]
            largest_gap = max([largest_gap] + [result["max_abs_identity_gap"] for result in results.values()])
            print(f"test market {index} (seed {seed}) done in {time.perf_counter() - market_start:.1f} s")
        checks["check_3_reward_identity"] = {"tolerance": IDENTITY_TOLERANCE, "max_abs_gap": largest_gap}
        checks["check_4_episodes"] = {"steps": N_STEPS, "done_flags_right": True, "finite": True,
                                      "clipped_policies_inside_bounds": True}
        checks["check_5_common_numbers"] = {"identical_in_every_market": ["initial_inventory_sha256", "midprice_sha256",
                                                                          "rng_states_sha256"]}
        checks["check_7_keys"] = check_keys(episodes, policies, TEST_SEEDS)
        checks["cj_table"]["direct_calls_in_rollouts"] = cj["direct_calls"]

        grids = {key: ppo_grid(model, low, high) for key, model in models.items()}
        score_rows, quote_rows, summary, scores = score_figure(grids, cj_figure, cj_figure["tau"])
        summary["fixture_derived"] = False
        summary["cj_reference"] = cj_figure
        batch_means = {(row["policy_id"], row["market_seed"]): row["mean_reward"] for row in batches}
        stats, pairs, cells = compare_gammas(batch_means, scores)
        figure = {"scores": score_rows, "quotes": quote_rows, "summary": summary}
        comparison = {"stats": stats, "pairs": pairs, "cells": cells}
        grid = grid_rows(grids, cj_grid_raw, cj_grid_clipped)
        write_results(out, policies, episodes, batches, figure, comparison, grid)
        checks["all_passed"] = True
        write_json(out / "checks.json", checks)
        for gamma in GAMMAS:
            result = summary["gammas"][f"{gamma:g}"]
            print(f"gamma {gamma:g}: direction scores {result['direction_scores']}, "
                  f"{result['models_with_mae_at_most_tau']} of 5 models with MAE <= tau")
        interval = stats["reward"]["interval_95"]
        print(f"reward, gamma 1 minus gamma 0.99: mean {stats['reward']['mean']:.4f}, "
              f"95% interval [{interval[0]:.4f}, {interval[1]:.4f}]")
    except BaseException:
        error = traceback.format_exc()
        raise
    finally:
        finish(out, metadata, checks, start, error)
    print(f"saved in {relative(out)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Test the trained PPO models and the baselines.")
    modes = parser.add_subparsers(dest="mode", required=True)
    probe = modes.add_parser("probe", help="the checks before the test, on the probe and development markets only")
    probe.add_argument("--run-id", default="probe01", help="name of the folder in results/raw/ppo-eval/probe")
    probe.add_argument("--torch-threads", type=int, default=1, help="threads of torch. One keeps the numbers the same")
    test = modes.add_parser("test", help="the frozen test on the ten test markets")
    test.add_argument("--freeze", required=True, help="the committed manifest, configs/ppo_eval_freeze.json")
    test.add_argument("--probe-report", required=True, help="checks.json of a passed probe run")
    test.add_argument("--study-id", default="main", help="name of the folder in results/raw/ppo-eval/test")
    test.add_argument("--rerun-reason", help="the technical reason for a new attempt. Needed after the first attempt")
    test.add_argument("--torch-threads", type=int, default=1, help="threads of torch. It must match the probe")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.torch_threads <= 0:
        raise ValueError("--torch-threads must be positive.")
    torch.set_num_threads(args.torch_threads)
    if args.mode == "probe":
        run_probe(args)
    else:
        run_test(args)


if __name__ == "__main__":
    main()
