# This script trains PPO in the market of the mbt_gym example notebook. Run it from the repo root:
# python -B scripts/ppo_train.py --seed 1000
#
# It only trains. It does not test PPO and it does not compare it with other agents. A later script does that.
# By default it trains for 10,000,000 steps, as in the notebook, in chunks of 1,000,000 steps.
# After each chunk it saves a checkpoint and plays 1000 episodes in a separate development market.
# This gives a learning curve. Step 0 (the untrained model) is saved and evaluated too.
# Before the training it runs checks. If one fails, the script stops with a message that says what is wrong.
#
# Code I took from the mbt_gym example notebook Learning_to_make_a_market_with_mbt_gym_and_Stable_Baselines_3.ipynb:
# the wrappers, VecMonitor, the PPO settings and the network size. I did not change them.
# I used mbt_gym at commit 1e1aa38 from github.com/JJJerome/mbt_gym. It has a BSD 3-Clause licence.
# The notebook keeps the other PPO settings of stable-baselines3 at their defaults. I do the same.
# Only gamma can be changed, with --gamma, for a later test. Its default is the stable-baselines3 default, 0.99.
#
# Code I took from stable-baselines3: the PPO class, VecMonitor and the logger. I used version 1.6.2.
#
# Code I wrote myself: the training chunks, the development evaluation, the checks, the saved files and the printed output.
# I took make_env and the seed ranges from my own scripts/check_env.py. The metadata functions come from my scripts/ppo_pilot.py.
#
# Seeds: the training market and PPO use the seed from --seed. I use 1000, 2000, 3000, 4000 and 5000.
# PPO(seed=...) calls env.seed(seed) on the training environment, so it replaces the seed of the market.
# The development market uses DEV_SEED and is a new market object each time.
# So the evaluation never uses the random numbers of the training market.
# The files progress.csv and dev_curve.csv are written like this:
# stable-baselines3 1.6.2 writes one row of progress.csv per rollout, before it trains on that rollout.
# So the train/ values of an update appear in the next row. The first row has none.
# After each chunk I write one more row. It holds only the train/ values of the last update and time/total_timesteps.

import argparse
import copy
import csv
import datetime
import hashlib
import importlib.metadata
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

# check_env.py is in the same folder as this script. It also adds mbt_gym to the Python path.
from check_env import (DEV_SEED, MBT_GYM_DIR, N_EPISODES, N_STEPS, PROBE_SEED, TEST_SEED_BASE, TEST_SEED_STEP,
                       TERMINAL_TIME, TRAIN_SEEDS, check_seed_ranges, make_env, market_seeds)

import gym
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecMonitor

from mbt_gym.gym.StableBaselinesTradingEnvironment import StableBaselinesTradingEnvironment
from mbt_gym.gym.index_names import INVENTORY_INDEX, TIME_INDEX
from mbt_gym.gym.wrappers import ReduceStateSizeWrapper

MBT_GYM_COMMIT = "1e1aa38"
ROOT = Path(__file__).resolve().parents[1]

# The settings of the notebook, written here as plain numbers. check_market compares the market with them.
MAX_INVENTORY = 100
NOTEBOOK_MARKET = {
    "terminal_time": 1.0,
    "n_steps": 100,
    "num_trajectories": 1000,
    "max_inventory": MAX_INVENTORY,
    "initial_inventory": (-4, 5),
    "volatility": 0.1,
    "arrival_rate": [10.0, 10.0],
    "fill_exponent": 1.0,
    "per_step_penalty": 0.5,
    "terminal_penalty": 0.001,
    "inventory_exponent": 2.0,
    "normalise_action_space": False,
    "normalise_observation_space": False,
    "normalise_rewards": False,
}
NOTEBOOK_CLASSES = {
    "market": "TradingEnvironment",
    "dynamics": "LimitOrderModelDynamics",
    "midprice_model": "BrownianMotionMidpriceModel",
    "arrival_model": "PoissonArrivalModel",
    "fill_probability_model": "ExponentialFillFunction",
    "reward_function": "CjMmCriterion",
}
PPO_N_STEPS = 100
PPO_BATCH_SIZE = 10_000
PPO_N_EPOCHS = 3
NET_ARCH = [dict(pi=[256, 256], vf=[256, 256])]
MAX_DEPTH = 4.605

# One rollout is 100 steps in each of the 1000 episodes. PPO updates once after every rollout.
STEPS_PER_ROLLOUT = PPO_N_STEPS * N_EPISODES

# My settings
DEFAULT_GAMMA = 0.99
DEFAULT_TOTAL_STEPS = 10_000_000
DEFAULT_EVAL_EVERY = 1_000_000
QUICK_TOTAL_STEPS = 200_000
QUICK_EVAL_EVERY = 100_000
QUICK_N_DEV = 100
GRID_INVENTORIES = list(range(-10, 11))
PROBE_ACTION_SEED = 0


def make_market(seed):
    """Returns a new market of check_env.py with the given seed."""
    market = make_env()
    # make_env always uses the seed 123, so I set the seed again here.
    market.seed(seed)
    return market


def wrap_market(market):
    """Wraps a market like the notebook does, so that PPO sees only the inventory and the time."""
    return VecMonitor(StableBaselinesTradingEnvironment(ReduceStateSizeWrapper(market)))


def make_model(env, gamma, seed):
    """Returns PPO with the settings of the notebook. The other settings are the defaults of stable-baselines3."""
    return PPO(
        "MlpPolicy",
        env,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        gamma=gamma,
        policy_kwargs=dict(net_arch=NET_ARCH),
        seed=seed,
        device="cpu",
    )


def run_git(folder, *arguments):
    """Runs a git command in a folder and returns its output."""
    return subprocess.run(["git", *arguments], cwd=folder, capture_output=True, text=True, check=True).stdout


def git_state(folder):
    """Returns the commit of a folder, its changes to tracked files as a diff, and its untracked files.
    I do not count new files in results/raw, because the runs of my scripts are saved there."""
    try:
        commit = run_git(folder, "rev-parse", "HEAD").strip()
        diff = run_git(folder, "diff", "HEAD")
        others = run_git(folder, "ls-files", "--others", "--exclude-standard").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "diff": "", "untracked": []}
    untracked = [name for name in others if not name.startswith("results/raw/")]
    return {"commit": commit, "dirty": bool(diff), "diff": diff, "untracked": untracked}


def now():
    """Returns the current time as text."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def file_hash(path):
    """Returns the SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_hash(model):
    """Returns the SHA-256 hash of all network parameters, so two models can be compared exactly."""
    digest = hashlib.sha256()
    for name, tensor in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def write_csv(path, rows):
    """Writes a list of dictionaries to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    """Writes a dictionary to a JSON file."""
    Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def require_finite(name, array):
    """Stops the script if an array has a NaN or an infinite value."""
    if not np.isfinite(np.asarray(array)).all():
        raise ValueError(f"{name} has a NaN or an infinite value.")


def require_same(name, first, second):
    """Stops the script if two arrays differ in value, shape or type."""
    first = np.asarray(first)
    second = np.asarray(second)
    if first.dtype != second.dtype:
        raise ValueError(f"{name} has the types {first.dtype} and {second.dtype}. They must be the same.")
    if not np.array_equal(first, second):
        raise ValueError(f"{name} differs.")


def check_commit(commit):
    """Stops if mbt_gym is not at the commit that this script was written for."""
    if commit is None or not commit.startswith(MBT_GYM_COMMIT):
        raise ValueError(f"mbt_gym is at the commit {commit}. This script needs the commit {MBT_GYM_COMMIT}. "
                         "Another commit may have another market.")


def check_settings(args):
    """Checks the arguments and returns the total steps, the steps between evaluations and the number of dev episodes."""
    total = args.total_timesteps
    if total is None:
        total = QUICK_TOTAL_STEPS if args.quick else DEFAULT_TOTAL_STEPS
    eval_every = args.eval_every
    if eval_every is None:
        eval_every = QUICK_EVAL_EVERY if args.quick else DEFAULT_EVAL_EVERY
    if total <= 0:
        raise ValueError("--total-timesteps must be positive.")
    if eval_every <= 0 or eval_every % STEPS_PER_ROLLOUT != 0:
        raise ValueError(f"--eval-every must be a positive multiple of {STEPS_PER_ROLLOUT}, "
                         f"one rollout of {PPO_N_STEPS} steps in {N_EPISODES} episodes.")
    if total % eval_every != 0:
        raise ValueError("--total-timesteps must be a multiple of --eval-every.")
    if not 0 < args.gamma <= 1:
        raise ValueError("--gamma must be above 0 and at most 1.")
    if args.seed <= 0:
        raise ValueError("--seed must be positive, because the market ignores the seed 0.")
    if args.torch_threads <= 0:
        raise ValueError("--torch-threads must be positive.")
    n_dev = QUICK_N_DEV if args.quick else N_EPISODES
    return total, eval_every, n_dev


def check_action_space(low, high):
    """The action is a bid depth and an ask depth, each from 0 to 4.605."""
    if low.shape != (2,) or not np.array_equal(low, [0.0, 0.0]):
        raise ValueError(f"The lower action bounds are {low.tolist()}. They must be [0.0, 0.0].")
    if high.shape != (2,) or not np.allclose(high, [MAX_DEPTH, MAX_DEPTH], atol=1e-3):
        raise ValueError(f"The upper action bounds are {high.tolist()}. They must be about [{MAX_DEPTH}, {MAX_DEPTH}].")
    return {"low": low.tolist(), "high": high.tolist()}


def check_market(market):
    """Reads the market settings back from the market object and compares them with the notebook values above."""
    dynamics = market.model_dynamics
    found = {
        "terminal_time": market.terminal_time,
        "n_steps": market.n_steps,
        "num_trajectories": market.num_trajectories,
        "max_inventory": market.max_inventory,
        "initial_inventory": market.initial_inventory,
        "volatility": dynamics.midprice_model.volatility,
        "arrival_rate": dynamics.arrival_model.intensity.tolist(),
        "fill_exponent": dynamics.fill_probability_model.fill_exponent,
        "per_step_penalty": market.reward_function.per_step_inventory_aversion,
        "terminal_penalty": market.reward_function.terminal_inventory_aversion,
        "inventory_exponent": market.reward_function.inventory_exponent,
        "normalise_action_space": market.normalise_action_space_,
        "normalise_observation_space": market.normalise_observation_space_,
        "normalise_rewards": market.normalise_rewards_,
    }
    for key, value in NOTEBOOK_MARKET.items():
        if found[key] != value:
            raise ValueError(f"Market setting {key} is {found[key]}. The notebook value is {value}.")
    classes = {
        "market": type(market).__name__,
        "dynamics": type(dynamics).__name__,
        "midprice_model": type(dynamics.midprice_model).__name__,
        "arrival_model": type(dynamics.arrival_model).__name__,
        "fill_probability_model": type(dynamics.fill_probability_model).__name__,
        "reward_function": type(market.reward_function).__name__,
    }
    for key, value in NOTEBOOK_CLASSES.items():
        if classes[key] != value:
            raise ValueError(f"The class of {key} is {classes[key]}. The notebook uses {value}.")
    # The constants of check_env.py must agree with the notebook values, because the loops use them.
    if (N_STEPS, N_EPISODES, TERMINAL_TIME) != (NOTEBOOK_MARKET["n_steps"], NOTEBOOK_MARKET["num_trajectories"],
                                                NOTEBOOK_MARKET["terminal_time"]):
        raise ValueError("The constants N_STEPS, N_EPISODES or TERMINAL_TIME of check_env.py are not the notebook values.")
    return {"settings": found, "classes": classes}


def play_five_steps(market):
    """Resets a market and plays 5 steps with a fixed action. Returns the first and the last state of all episodes.
    A state has the cash, inventory, time and mid price, so it shows the fills and the mid price path too."""
    first = market.reset().copy()
    action = np.ones((N_EPISODES, 2))
    for _ in range(5):
        last = market.step(action)[0]
    return {"first_state": first, "state_after_five_steps": last.copy()}


def first_draws(market):
    """Returns the first random numbers of each random generator of a new market. It works on copies, so it uses up nothing."""
    dynamics = market.model_dynamics
    return {
        "initial_inventory": copy.deepcopy(market.rng).integers(*NOTEBOOK_MARKET["initial_inventory"], size=N_EPISODES),
        "midprice_noise": copy.deepcopy(dynamics.midprice_model.rng).normal(size=(N_EPISODES, 1)),
        "arrivals": copy.deepcopy(dynamics.arrival_model).get_arrivals(),
        "fills": copy.deepcopy(dynamics.fill_probability_model).get_fills(np.ones((N_EPISODES, 2))),
    }


def market_signature(market):
    """Returns everything that depends on the random numbers of a new market."""
    signature = first_draws(market)
    signature.update(play_five_steps(market))
    return signature


def compare_signatures(first, second):
    """Returns the names of the random parts that are identical in two signatures."""
    return [name for name in first if np.array_equal(first[name], second[name])]


def check_seeds():
    """A seed must fix everything random in the market, and different seeds must give different markets.
    The mbt_gym market only uses its own generators, so the global generators of numpy and random must not matter."""
    seeds = [TRAIN_SEEDS[0], TRAIN_SEEDS[1], DEV_SEED]
    first = {seed: market_signature(make_market(seed)) for seed in seeds}
    again = {seed: market_signature(make_market(seed)) for seed in seeds}
    for seed in seeds:
        different = [name for name in first[seed] if not np.array_equal(first[seed][name], again[seed][name])]
        if different:
            raise ValueError(f"Two markets with the seed {seed} differ in {different}.")
    for index, seed in enumerate(seeds):
        for other in seeds[index + 1:]:
            same = compare_signatures(first[seed], first[other])
            if same:
                raise ValueError(f"The markets with the seeds {seed} and {other} are the same in {same}.")
    np.random.seed(1)
    random.seed(1)
    one = market_signature(make_market(seeds[0]))
    np.random.seed(2)
    random.seed(2)
    two = market_signature(make_market(seeds[0]))
    different = [name for name in one if not np.array_equal(one[name], two[name])]
    if different:
        raise ValueError(f"The global random generators changed the seeded market in {different}.")
    return {
        "seeds_compared": seeds,
        "same_seed_gives_identical_market": True,
        "different_seeds_give_different_markets": True,
        "global_numpy_and_random_generators_do_not_matter": True,
        "parts_compared": list(one.keys()),
    }


def check_training_market(market, seed):
    """After PPO(seed=...) is created, every generator of the market must be a fresh generator of the right sub-seed.
    So nothing has drawn a number yet, and the seed of PPO has replaced the seed the market was made with."""
    expected = market_seeds(seed)
    used = {name: process.seed_ for name, process in market.stochastic_processes.items()}
    for name, value in used.items():
        if value != expected[name]:
            raise ValueError(f"The process {name} uses the seed {value}. It should use {expected[name]}.")
    if market.rng.bit_generator.state != np.random.default_rng(expected["initial_inventory"]).bit_generator.state:
        raise ValueError("The generator of the start inventories is not a fresh generator with the training seed.")
    for name, process in market.stochastic_processes.items():
        if process.rng.bit_generator.state != np.random.default_rng(expected[name]).bit_generator.state:
            raise ValueError(f"The generator of {name} is not a fresh generator with the seed {expected[name]}.")
    return {"expected": expected, "seed_attributes_of_the_processes": used, "generators_are_fresh": True}


def check_seeds_after_ppo(gamma, seed):
    """Runs the same-seed and different-seed check on markets wrapped like the training market, after PPO is created.
    The markets are made with the probe seed on purpose. PPO(seed=...) calls env.seed(seed) on the environment.
    The wrapper of mbt_gym passes this call to TradingEnvironment.seed. So the market must end up with the seed of PPO."""
    other = TRAIN_SEEDS[1] if seed != TRAIN_SEEDS[1] else TRAIN_SEEDS[0]
    signatures = {}
    sub_seeds = {}
    for label, ppo_seed in [("first", seed), ("second", seed), ("other", other)]:
        market = make_market(PROBE_SEED)
        model = make_model(wrap_market(market), gamma, ppo_seed)
        sub_seeds[label] = check_training_market(market, ppo_seed)
        signatures[label] = market_signature(copy.deepcopy(market))
        del model
    different = [name for name in signatures["first"] if not np.array_equal(signatures["first"][name], signatures["second"][name])]
    if different:
        raise ValueError(f"Two wrapped markets with the PPO seed {seed} differ in {different}.")
    same = compare_signatures(signatures["first"], signatures["other"])
    if same:
        raise ValueError(f"The wrapped markets with the PPO seeds {seed} and {other} are the same in {same}.")
    return {
        "markets_made_with_seed": PROBE_SEED,
        "ppo_seeds": {"first": seed, "second": seed, "other": other},
        "sub_seeds_after_ppo": sub_seeds,
        "same_seed_gives_identical_market": True,
        "different_seeds_give_different_markets": True,
    }


def check_reset_observation(obs, label):
    """After a reset PPO must see the time 0 and a whole inventory from -4 to 4. The inventory comes first."""
    if obs.shape != (N_EPISODES, 2):
        raise ValueError(f"{label} has the shape {obs.shape}. It must be ({N_EPISODES}, 2).")
    if not np.all(obs[:, 1] == 0.0):
        raise ValueError(f"{label} is not a reset. The second value, the time, must be 0.")
    low, high = NOTEBOOK_MARKET["initial_inventory"]
    inventory = obs[:, 0]
    if not (np.all(inventory == np.round(inventory)) and inventory.min() >= low and inventory.max() < high):
        raise ValueError(f"{label} is not a reset. The first value, the inventory, must be a whole number from -4 to 4.")


def check_terminal():
    """Plays one episode in an environment wrapped like the training environment and looks at its end.
    The episode must end with done at step 100 and not before, without the flag TimeLimit.truncated.
    stable-baselines3 treats a done without this flag as a true end, so it adds no value after the last step.
    This is right here, because the time is part of the observation and the episode really ends at time T.
    The wrapper must then return a reset observation, as stable-baselines3 expects."""
    env = wrap_market(make_market(PROBE_SEED))
    env.reset()
    action = np.ones((N_EPISODES, 2), dtype=np.float32)
    for step in range(1, N_STEPS + 1):
        obs, reward, done, info = env.step(action)
        if not np.all(done == (step == N_STEPS)):
            raise ValueError(f"The done flags are wrong at step {step}. The episode must end at step {N_STEPS}.")
        if any(one.get("TimeLimit.truncated", False) for one in info):
            raise ValueError(f"The flag TimeLimit.truncated is set at step {step}. The end must be a true end.")
    if not all("terminal_observation" in one for one in info):
        raise ValueError("The last step has no terminal_observation in its infos.")
    check_reset_observation(obs, "The observation after step 100")
    return {"done_at_step": N_STEPS, "time_limit_truncated_flag": False, "observation_after_last_step_is_a_reset": True}


def check_observation_equivalence():
    """Two markets with the same seed get the same actions for a whole episode.
    One is wrapped like the training environment and one is not. The wrapped observations, rewards and done flags
    must be exactly the raw ones: the inventory and time columns, with the same values and types."""
    columns = [INVENTORY_INDEX, TIME_INDEX]
    raw = make_market(PROBE_SEED)
    wrapped = wrap_market(make_market(PROBE_SEED))
    rng = np.random.default_rng(PROBE_ACTION_SEED)
    raw_obs = raw.reset()
    wrapped_obs = wrapped.reset()
    check_reset_observation(wrapped_obs, "The first wrapped observation")
    require_same("The first wrapped observation", wrapped_obs, raw_obs[:, columns])
    for step in range(1, N_STEPS + 1):
        action = rng.uniform(0, 2, size=(N_EPISODES, 2)).astype(np.float32)
        raw_obs, raw_reward, raw_done, raw_info = raw.step(action)
        wrapped_obs, wrapped_reward, wrapped_done, wrapped_info = wrapped.step(action)
        require_same(f"The rewards at step {step}", wrapped_reward, raw_reward)
        require_same(f"The done flags at step {step}", wrapped_done, raw_done)
        if step < N_STEPS:
            require_same(f"The observations at step {step}", wrapped_obs, raw_obs[:, columns])
    # At the last step the wrapper resets the market. The raw market does not, so I reset it myself.
    terminal = np.array([one["terminal_observation"] for one in wrapped_info])
    require_same("The terminal observations", terminal, raw_obs[:, columns])
    require_same("The observations after the reset", wrapped_obs, raw.reset()[:, columns])
    return {"steps": N_STEPS, "columns": ["inventory", "time"], "indices_in_full_state": columns,
            "observations_rewards_and_dones_identical": True, "dtypes": {"observation": str(wrapped_obs.dtype),
                                                                         "reward": str(wrapped_reward.dtype),
                                                                         "done": str(wrapped_done.dtype)}}


def describe_network(network):
    """Returns the layers of a network as short text, such as Linear(2,256)."""
    layers = []
    for layer in network:
        if isinstance(layer, torch.nn.Linear):
            layers.append(f"Linear({layer.in_features},{layer.out_features})")
        else:
            layers.append(type(layer).__name__)
    return layers


def check_architecture(model):
    """The actor and the critic must be two layers of 256 with Tanh. I also record the number of parameters."""
    expected = ["Linear(2,256)", "Tanh", "Linear(256,256)", "Tanh"]
    actor = describe_network(model.policy.mlp_extractor.policy_net)
    critic = describe_network(model.policy.mlp_extractor.value_net)
    if actor != expected:
        raise ValueError(f"The actor layers are {actor}. They must be {expected}.")
    if critic != expected:
        raise ValueError(f"The critic layers are {critic}. They must be {expected}.")
    action_layer = describe_network([model.policy.action_net])
    value_layer = describe_network([model.policy.value_net])
    if action_layer != ["Linear(256,2)"] or value_layer != ["Linear(256,1)"]:
        raise ValueError(f"The output layers are {action_layer} and {value_layer}.")
    if model.policy.net_arch != NET_ARCH:
        raise ValueError(f"The model has net_arch {model.policy.net_arch}. It must be {NET_ARCH}.")
    if model.policy.log_std_init != 0.0:
        raise ValueError(f"The model has log_std_init {model.policy.log_std_init}. The notebook keeps the default 0.")
    parameters = {name: int(parameter.numel()) for name, parameter in model.policy.named_parameters()}
    return {
        "actor": actor + action_layer,
        "critic": critic + value_layer,
        "n_parameters": sum(parameters.values()),
        "parameters": parameters,
    }


def policy_actions(model, ppo_obs, stochastic, low, high):
    """Returns the raw action of PPO and the clipped action that reaches the market.
    The raw action is a sample from the Gaussian of PPO, or its mean if stochastic is False.
    I clip the raw action to the bounds, as stable-baselines3 does."""
    with torch.no_grad():
        distribution = model.policy.get_distribution(model.policy.obs_to_tensor(ppo_obs)[0])
        raw = distribution.get_actions(deterministic=not stochastic).cpu().numpy()
    require_finite("The raw PPO actions", raw)
    return raw, np.clip(raw, low, high)


def check_action_path(model, low, high):
    """My deterministic action (raw mean, then clip) must equal model.predict on the whole grid of the reload check."""
    grid = reload_grid()
    model.policy.set_training_mode(False)
    mine = policy_actions(model, grid, False, low, high)[1]
    if not np.array_equal(mine, model.predict(grid, deterministic=True)[0]):
        raise ValueError("The deterministic actions of the development evaluation differ from model.predict.")
    return {"grid_points": len(grid), "equal_to_model_predict": True}


def check_rollout(model):
    """Checks the last rollout of the training and the parameters for NaN and infinite values."""
    buffer = model.rollout_buffer
    for name in ["observations", "actions", "rewards", "values", "log_probs", "advantages", "returns"]:
        require_finite(f"The training {name}", getattr(buffer, name))
    for name, parameter in model.policy.named_parameters():
        require_finite(f"The parameter {name}", parameter.detach().cpu().numpy())


def share_columns(prefix, below, above):
    """Returns the columns for the shares of actions below 0 and above the upper bound, for the bid and the ask."""
    return {
        f"{prefix}_bid_below_0": below[0],
        f"{prefix}_bid_above_max": above[0],
        f"{prefix}_ask_below_0": below[1],
        f"{prefix}_ask_above_max": above[1],
    }


def last_rollout_shares(model, low, high):
    """Returns the shares of raw actions below 0 and above the upper bound in the last training rollout.
    The rollout buffer keeps the sampled actions before the clipping. Before the first rollout there are none.
    These shares are not the clip_fraction of stable-baselines3, which is about the PPO ratio."""
    if model.num_timesteps == 0:
        return share_columns("last_rollout", [None, None], [None, None])
    actions = model.rollout_buffer.actions.reshape(-1, 2)
    below = [float((actions[:, side] < low[side]).mean()) for side in range(2)]
    above = [float((actions[:, side] > high[side]).mean()) for side in range(2)]
    return share_columns("last_rollout", below, above)


def play_dev(model, stochastic, n_dev, low, high):
    """Plays the episodes of the development market with PPO. Only the first n_dev episodes are used for the numbers.
    Stochastic PPO samples the action from its Gaussian, as in training. Deterministic PPO takes the mean.
    I count how many raw actions are below 0 or above the upper bound, for the bid and the ask separately.
    For deterministic PPO the raw action is the mean. stable-baselines3 clips the raw actions before the market.
    The raw market does not reset itself after the last step. The wrapper of mbt_gym does, so I check it here.
    The mean absolute inventory uses the states before each action, which are the steps 0 to 99."""
    market = make_market(DEV_SEED)
    obs = market.reset()
    initial_inventory = obs[:, INVENTORY_INDEX].copy()
    totals = np.zeros(N_EPISODES)
    abs_inventory = np.zeros(N_EPISODES)
    below = np.zeros(2)
    above = np.zeros(2)
    model.policy.set_training_mode(False)
    for step in range(N_STEPS):
        abs_inventory += np.abs(obs[:, INVENTORY_INDEX])
        raw, action = policy_actions(model, obs[:, [INVENTORY_INDEX, TIME_INDEX]], stochastic, low, high)
        below += (raw[:n_dev] < low).sum(axis=0)
        above += (raw[:n_dev] > high).sum(axis=0)
        obs, reward, done, info = market.step(action)
        reward = np.asarray(reward).reshape(-1)
        require_finite("The development rewards", reward)
        if not np.all(done == (step == N_STEPS - 1)):
            raise ValueError(f"After step {step + 1} the done flags are wrong. Every episode must end at step {N_STEPS}.")
        totals += reward
    if not np.allclose(obs[:, TIME_INDEX], TERMINAL_TIME):
        raise ValueError("The raw market reset itself after the last step. The time must still be the terminal time.")
    n_actions = n_dev * N_STEPS
    return {
        "reward": totals[:n_dev],
        "mean_abs_inventory": abs_inventory[:n_dev] / N_STEPS,
        "initial_inventory": initial_inventory[:n_dev],
        "below": below / n_actions,
        "above": above / n_actions,
    }


def evaluate_dev(model, n_dev, low, high, train_seconds):
    """Plays the development market with deterministic and with stochastic PPO.
    Returns one row of the learning curve and one row for each episode.
    The columns that start with last_rollout are about the last training rollout.
    The policy std is the standard deviation of the Gaussian that PPO samples its actions from."""
    start = time.perf_counter()
    last_rollout = last_rollout_shares(model, low, high)
    std = torch.exp(model.policy.log_std).detach().cpu().numpy()
    deterministic = play_dev(model, False, n_dev, low, high)
    # Sampling uses the random numbers of torch. I keep the state of all generators and put it back afterwards.
    saved = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    torch.manual_seed(DEV_SEED)
    stochastic = play_dev(model, True, n_dev, low, high)
    torch.set_rng_state(saved[0])
    np.random.set_state(saved[1])
    random.setstate(saved[2])
    row = {
        "timesteps": model.num_timesteps,
        "n_updates": model._n_updates,
        "n_dev_episodes": n_dev,
        "deterministic_mean": float(deterministic["reward"].mean()),
        "deterministic_std": float(deterministic["reward"].std(ddof=1)),
        "stochastic_mean": float(stochastic["reward"].mean()),
        "stochastic_std": float(stochastic["reward"].std(ddof=1)),
        "deterministic_mean_abs_inventory": float(deterministic["mean_abs_inventory"].mean()),
        "stochastic_mean_abs_inventory": float(stochastic["mean_abs_inventory"].mean()),
    }
    row.update(share_columns("dev_deterministic_raw", deterministic["below"], deterministic["above"]))
    row.update(share_columns("dev_stochastic", stochastic["below"], stochastic["above"]))
    row.update(last_rollout)
    row.update({
        "policy_std_bid": float(std[0]),
        "policy_std_ask": float(std[1]),
        "parameters_sha256": parameter_hash(model),
        "train_seconds": round(train_seconds, 1),
        "eval_seconds": round(time.perf_counter() - start, 1),
    })
    episodes = []
    for episode in range(n_dev):
        episodes.append({
            "timesteps": model.num_timesteps,
            "episode": episode,
            "initial_inventory": int(deterministic["initial_inventory"][episode]),
            "deterministic_reward": float(deterministic["reward"][episode]),
            "stochastic_reward": float(stochastic["reward"][episode]),
            "deterministic_mean_abs_inventory": float(deterministic["mean_abs_inventory"][episode]),
            "stochastic_mean_abs_inventory": float(stochastic["mean_abs_inventory"][episode]),
        })
    return row, episodes


def reload_grid():
    """Returns the observations of the grid for the reload check: the inventories -10 to 10 and all 100 times."""
    times = np.arange(N_STEPS) * (TERMINAL_TIME / N_STEPS)
    return np.array([[inventory, t] for inventory in GRID_INVENTORIES for t in times])


def check_reload(model, path):
    """Saves the model, loads it again and compares the deterministic actions on the grid and the parameters."""
    model.save(path)
    loaded = PPO.load(path, device="cpu")
    grid = reload_grid()
    before = model.predict(grid, deterministic=True)[0]
    after = loaded.predict(grid, deterministic=True)[0]
    max_difference = float(np.abs(before.astype(np.float64) - after.astype(np.float64)).max())
    if not np.array_equal(before, after):
        raise ValueError(f"The loaded model gives different actions on the grid. The largest difference is {max_difference}.")
    if parameter_hash(loaded) != parameter_hash(model):
        raise ValueError("The loaded model has different parameters.")
    return {
        "grid_points": len(grid),
        "actions_equal": True,
        "max_abs_difference": max_difference,
        "grid_actions_sha256": hashlib.sha256(before.tobytes()).hexdigest(),
        "model_sha256": file_hash(path),
        "parameters_sha256": parameter_hash(model),
        "loaded_parameters_sha256": parameter_hash(loaded),
    }


def read_hyperparameters(model):
    """Reads the settings back from the model, so the file shows what PPO really used, defaults included."""
    return {
        "policy": type(model.policy).__name__,
        "net_arch": model.policy.net_arch,
        "log_std_init": model.policy.log_std_init,
        "policy_kwargs": model.policy_kwargs,
        "activation_fn": model.policy.activation_fn.__name__,
        "ortho_init": model.policy.ortho_init,
        "optimizer": model.policy.optimizer_class.__name__,
        "optimizer_kwargs": model.policy.optimizer_kwargs,
        "n_steps": model.n_steps,
        "batch_size": model.batch_size,
        "n_epochs": model.n_epochs,
        "gamma": model.gamma,
        "gae_lambda": model.gae_lambda,
        "learning_rate": model.learning_rate,
        "clip_range": model.clip_range(1.0),
        "clip_range_vf": model.clip_range_vf,
        "normalize_advantage": model.normalize_advantage,
        "ent_coef": model.ent_coef,
        "vf_coef": model.vf_coef,
        "max_grad_norm": model.max_grad_norm,
        "use_sde": model.use_sde,
        "target_kl": model.target_kl,
        "device": str(model.device),
        "seed": model.seed,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO in the market of the mbt_gym notebook.")
    parser.add_argument("--seed", type=int, required=True,
                        help="training seed. I use 1000, 2000, 3000, 4000 and 5000")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="discount factor of PPO")
    parser.add_argument("--total-timesteps", type=int, help="training steps. Default 10,000,000, with --quick 200,000")
    parser.add_argument("--eval-every", type=int,
                        help="steps between two development evaluations, a multiple of 100,000. "
                             "Default 1,000,000, with --quick 100,000")
    parser.add_argument("--quick", action="store_true", help="short test run with 100 development episodes")
    parser.add_argument("--torch-threads", type=int, default=1, help="threads of torch. One keeps the numbers the same")
    parser.add_argument("--name", help="name of the folder in results/raw. The default is ppo-train-g<gamma>-seed<seed>")
    return parser.parse_args()


def main():
    args = parse_args()
    total, eval_every, n_dev = check_settings(args)
    seed_blocks = check_seed_ranges([args.seed])
    repo = git_state(ROOT)
    mbt_gym = git_state(MBT_GYM_DIR)
    check_commit(mbt_gym["commit"])

    name = args.name or f"ppo-train-g{args.gamma:g}-seed{args.seed}" + ("-quick" if args.quick else "")
    out = ROOT / "results" / "raw" / name
    if out.exists():
        sys.exit(f"{out} already exists. Rename or remove it to run again.")

    # The model files are large, so git should not track them.
    gitignore = ROOT / ".gitignore"
    if not gitignore.exists() or "*.zip" not in gitignore.read_text(encoding="utf-8").split():
        print("Warning: .gitignore has no *.zip line, so git may track the model files.")
    if repo["dirty"] or repo["untracked"]:
        print("Warning: the repo has uncommitted changes. I save them in git_diff.patch. Commit before a real run.")

    torch.set_num_threads(args.torch_threads)
    out.mkdir(parents=True)
    if repo["diff"]:
        (out / "git_diff.patch").write_text(repo["diff"], encoding="utf-8")
    if mbt_gym["diff"]:
        (out / "mbt_gym_git_diff.patch").write_text(mbt_gym["diff"], encoding="utf-8")

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gym": gym.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
    }
    # This lists the installed packages in the format of pip freeze.
    packages = sorted(f"{package.metadata['Name']}=={package.version}" for package in importlib.metadata.distributions())
    (out / "versions.txt").write_text(f"Python {sys.version}\n\n" + "\n".join(packages) + "\n", encoding="utf-8")

    config = {
        "run": name,
        "command": sys.argv,
        "args": vars(args),
        "total_timesteps": total,
        "eval_every": eval_every,
        "n_dev_episodes": n_dev,
        "seeds": {
            "train": args.seed,
            "train_sub_seeds": market_seeds(args.seed),
            "dev": DEV_SEED,
            "dev_sub_seeds": market_seeds(DEV_SEED),
            "probe": PROBE_SEED,
            "test_base": TEST_SEED_BASE,
            "test_step": TEST_SEED_STEP,
            "blocks": seed_blocks,
        },
        "started": now(),
        "git_commit": repo["commit"],
        "git_dirty": repo["dirty"],
        "git_untracked_files": repo["untracked"],
        "mbt_gym_commit": mbt_gym["commit"],
        "mbt_gym_dirty": mbt_gym["dirty"],
        "versions": versions,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "status": "running",
    }
    write_json(out / "config.json", config)

    start = time.perf_counter()
    checks = {}
    try:
        print(f"Python {versions['python']} | numpy {versions['numpy']} | gym {versions['gym']} | "
              f"stable-baselines3 {versions['stable_baselines3']} | torch {versions['torch']}")
        print(f"mbt_gym commit {mbt_gym['commit']}")
        if args.seed not in TRAIN_SEEDS:
            print(f"Note: the seed {args.seed} is not one of my training seeds {TRAIN_SEEDS}.")

        # The checks that need no model. Each one raises an error with a clear message if it fails.
        checks["seed_blocks"] = seed_blocks
        checks["seeds"] = check_seeds()
        checks["observation_equivalence"] = check_observation_equivalence()
        checks["terminal"] = check_terminal()
        checks["seeds_after_ppo"] = check_seeds_after_ppo(args.gamma, args.seed)
        write_json(out / "checks.json", checks)
        print("Checks passed: seeds, observations, end of the episode.")

        # The training market, as in the notebook. PPO sees only the inventory and the time.
        train_market = make_market(args.seed)
        train_env = wrap_market(train_market)
        low = train_env.action_space.low
        high = train_env.action_space.high
        checks["market"] = check_market(train_market)
        checks["action_space"] = check_action_space(low, high)

        model = make_model(train_env, args.gamma, args.seed)
        # The seed of PPO has replaced the seed of the market, so I read the sub-seeds back from the market.
        checks["training_market_seeds"] = check_training_market(train_market, args.seed)
        config["seeds"]["train_sub_seeds_read_back"] = checks["training_market_seeds"]["seed_attributes_of_the_processes"]
        checks["architecture"] = check_architecture(model)
        checks["action_path"] = check_action_path(model, low, high)
        config["ppo"] = read_hyperparameters(model)
        write_json(out / "checks.json", checks)
        write_json(out / "config.json", config)
        # The logger prints to the screen and writes the training values of stable-baselines3 to progress.csv.
        model.set_logger(configure(str(out), ["stdout", "csv"]))
        print(f"PPO with n_steps {model.n_steps}, batch size {model.batch_size}, epochs {model.n_epochs}, "
              f"gamma {model.gamma}, seed {args.seed}, {checks['architecture']['n_parameters']} parameters")
        print(f"{total} steps, development evaluation every {eval_every} steps with {n_dev} episodes")

        curve = []
        episodes = []
        model.save(out / "ckpt_0.zip")
        row, rows = evaluate_dev(model, n_dev, low, high, 0.0)
        curve.append(row)
        episodes += rows
        write_csv(out / "dev_curve.csv", curve)
        write_csv(out / "dev_episodes.csv", episodes)
        print(f"step 0: deterministic mean reward {row['deterministic_mean']:.2f}, "
              f"stochastic mean reward {row['stochastic_mean']:.2f}")

        for chunk in range(1, total // eval_every + 1):
            chunk_start = time.perf_counter()
            model.learn(total_timesteps=eval_every, reset_num_timesteps=False)
            # learn() writes the log before its last update, so I write it again to keep the values of the last update.
            model.logger.record("time/total_timesteps", model.num_timesteps)
            model.logger.dump(step=model.num_timesteps)
            train_seconds = time.perf_counter() - chunk_start

            expected_steps = chunk * eval_every
            expected_updates = expected_steps // STEPS_PER_ROLLOUT * PPO_N_EPOCHS
            if model.num_timesteps != expected_steps:
                raise ValueError(f"The model has {model.num_timesteps} steps. It should have {expected_steps}.")
            if model._n_updates != expected_updates:
                raise ValueError(f"The model made {model._n_updates} updates. It should have made {expected_updates}.")
            check_rollout(model)

            model.save(out / f"ckpt_{model.num_timesteps}.zip")
            row, rows = evaluate_dev(model, n_dev, low, high, train_seconds)
            curve.append(row)
            episodes += rows
            write_csv(out / "dev_curve.csv", curve)
            write_csv(out / "dev_episodes.csv", episodes)
            print(f"step {model.num_timesteps}: deterministic mean reward {row['deterministic_mean']:.2f}, "
                  f"stochastic mean reward {row['stochastic_mean']:.2f}, "
                  f"train {row['train_seconds']} s, evaluation {row['eval_seconds']} s")

        if model.num_timesteps != total:
            raise ValueError(f"The final model has {model.num_timesteps} steps. It should have {total}.")
        checks["final_timesteps"] = model.num_timesteps
        checks["final_n_updates"] = model._n_updates
        checks["final_action_path"] = check_action_path(model, low, high)
        checks["reload"] = check_reload(model, out / "model_final.zip")
        config["model_final_sha256"] = checks["reload"]["model_sha256"]
        print(f"Check passed: the loaded model gives the same actions on {checks['reload']['grid_points']} grid points.")
        write_json(out / "checks.json", checks)
        config["status"] = "completed"
    except BaseException:
        config["status"] = "failed"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(out / "checks.json", checks)
        raise
    finally:
        config["finished"] = now()
        config["wall_clock_seconds"] = round(time.perf_counter() - start, 1)
        write_json(out / "config.json", config)

    print(f"time: {config['wall_clock_seconds']} s")
    print(f"saved in {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
