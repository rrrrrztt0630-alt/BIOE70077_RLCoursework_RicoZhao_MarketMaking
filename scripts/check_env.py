# This script checks that my environment works. Run it before any training: python scripts/check_env.py
#
# It builds the market from the mbt_gym example notebook. Then it plays 1000 episodes with random quotes
# and 1000 episodes with the Cartea and Jaimungal agent, and compares their mean rewards.
# It also checks every step for wrong shapes, NaN values and wrong episode ends. It does not train anything.
#
# Code I took from mbt_gym: all the mbt_gym classes I import, and the market settings of the example notebook.
# I did not change any of them. I used mbt_gym at commit 1e1aa38 from github.com/JJJerome/mbt_gym.
# It has a BSD 3-Clause licence.
#
# Code I wrote myself: random_quotes, run_policy, the checks, the seed ranges and the printed output.
#
# I fixed the random seed of the market and of the random quotes, so every run gives the same numbers.

import sys
import time
from pathlib import Path

import numpy as np

# mbt_gym is in the folder next to my repo: RLCoursework/mbt_gym
MBT_GYM_DIR = Path(__file__).resolve().parents[2] / "mbt_gym"
if not (MBT_GYM_DIR / "mbt_gym").is_dir():
    sys.exit(f"mbt_gym was not found at {MBT_GYM_DIR}. It must be cloned next to my repo, in RLCoursework/mbt_gym.")
sys.path.insert(0, str(MBT_GYM_DIR))

# gym, stable-baselines3 and torch are imported here only to check that they load. Training needs them later.
import gym
import stable_baselines3
import torch

from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent
from mbt_gym.gym.ModelDynamics import LimitOrderModelDynamics
from mbt_gym.gym.TradingEnvironment import TradingEnvironment
from mbt_gym.rewards.RewardFunctions import CjMmCriterion
from mbt_gym.stochastic_processes.arrival_models import PoissonArrivalModel
from mbt_gym.stochastic_processes.fill_probability_models import ExponentialFillFunction
from mbt_gym.stochastic_processes.midprice_models import BrownianMotionMidpriceModel

# The market settings of the mbt_gym example notebook
TERMINAL_TIME = 1.0                                  # length of one episode
ARRIVAL_RATE = 10.0                                  # market orders per unit of time, on each side
N_STEPS = int(10 * TERMINAL_TIME * ARRIVAL_RATE)     # 100 steps in one episode
VOLATILITY = 0.1                                     # how much the mid price moves, called sigma in the notebook
PER_STEP_PENALTY = 0.5                               # penalty for holding inventory at each step, called phi
TERMINAL_PENALTY = 0.001                             # penalty for inventory left at the end, called alpha

# My settings for this check
N_EPISODES = 1000                                    # episodes run side by side for each policy
SEED = 123                                           # random seed, so every run gives the same numbers

# All seeds of my scripts are here, so the ranges can never overlap by accident.
# A market with the seed s gives its random generators the seeds s, s + 1, s + 2 and s + 3.
# This is the rule of TradingEnvironment.seed in mbt_gym. The first seed draws the start inventories.
# The other three go to the mid price, the market order arrivals and the fills, in this order.
TRAIN_SEEDS = [1000, 2000, 3000, 4000, 5000]  # training seeds of the main experiment
DEV_SEED = 10_000_000  # development market, for the learning curves
TEST_SEED_BASE = 30_000_000  # test market number i uses TEST_SEED_BASE + TEST_SEED_STEP * i
TEST_SEED_STEP = 10_000
N_TEST_MARKETS = 10
PROBE_SEED = 40_000_000  # markets that only check the code
RANDOM_QUOTE_SEED_BASE = 50_000_000  # the random quotes in test market i use RANDOM_QUOTE_SEED_BASE + TEST_SEED_STEP * i


def market_seeds(seed):
    """Returns the seeds that a market with this seed gives to its random generators."""
    return {
        "initial_inventory": seed,
        "midprice_model": seed + 1,
        "arrival_model": seed + 2,
        "fill_probability_model": seed + 3,
    }


def check_seed_ranges(extra_seeds=()):
    """Stops if two markets would share a seed. It looks at every seed that the markets really use, not only the first."""
    blocks = {f"train {seed}": seed for seed in sorted(set(TRAIN_SEEDS) | set(extra_seeds))}
    blocks["dev"] = DEV_SEED
    for i in range(N_TEST_MARKETS):
        blocks[f"test {i}"] = TEST_SEED_BASE + TEST_SEED_STEP * i
    blocks["probe"] = PROBE_SEED
    used = {}
    for block, seed in blocks.items():
        for purpose, value in market_seeds(seed).items():
            if value in used:
                raise ValueError(f"The seed {value} is used twice: by {used[value]} and by {block} {purpose}.")
            used[value] = f"{block} {purpose}"
    for i in range(N_TEST_MARKETS):
        value = RANDOM_QUOTE_SEED_BASE + TEST_SEED_STEP * i
        if value in used:
            raise ValueError(f"The seed {value} is used twice: by {used[value]} and by random quotes {i}.")
        used[value] = f"random quotes {i}"
    return blocks


def make_env():
    """Returns the market of the notebook, with N_EPISODES episodes run side by side."""
    step = TERMINAL_TIME / N_STEPS
    midprice_model = BrownianMotionMidpriceModel(volatility=VOLATILITY, step_size=step, num_trajectories=N_EPISODES)
    arrival_model = PoissonArrivalModel(intensity=np.array([ARRIVAL_RATE, ARRIVAL_RATE]), step_size=step,
                                        num_trajectories=N_EPISODES)
    fill_model = ExponentialFillFunction(fill_exponent=1, step_size=step, num_trajectories=N_EPISODES)
    dynamics = LimitOrderModelDynamics(midprice_model=midprice_model, arrival_model=arrival_model,
                                       fill_probability_model=fill_model, num_trajectories=N_EPISODES)
    reward = CjMmCriterion(per_step_inventory_aversion=PER_STEP_PENALTY, terminal_inventory_aversion=TERMINAL_PENALTY)
    return TradingEnvironment(
        terminal_time=TERMINAL_TIME,
        n_steps=N_STEPS,
        initial_inventory=(-4, 5),                # each episode starts with a random inventory from -4 to 4
        model_dynamics=dynamics,
        max_inventory=N_STEPS,
        reward_function=reward,
        normalise_action_space=False,             # the actions, observations and rewards keep their real values
        normalise_observation_space=False,
        normalise_rewards=False,
        num_trajectories=N_EPISODES,
        seed=SEED,                                # fixes the random prices, orders and fills of the market
    )


def random_quotes(obs, rng):
    """Returns a random bid depth and ask depth from 0 to 2 for each episode."""
    return rng.uniform(0, 2, size=(N_EPISODES, 2))


def run_policy(env, policy):
    """Plays every episode to the end and returns the total reward of each episode."""
    obs = env.reset()
    totals = np.zeros(N_EPISODES)
    for t in range(N_STEPS):
        action = policy(obs)
        if action.shape != (N_EPISODES, 2):
            raise ValueError(f"The policy gave an action of shape {action.shape}. It must be ({N_EPISODES}, 2), "
                             "one bid depth and one ask depth for each episode.")

        obs, reward, done, info = env.step(action)
        reward = np.asarray(reward).reshape(-1)
        if reward.shape != (N_EPISODES,):
            raise ValueError(f"Step {t + 1} gave rewards of shape {reward.shape}. It must give one reward per episode.")
        if not (np.isfinite(obs).all() and np.isfinite(reward).all()):
            raise ValueError(f"Step {t + 1} gave a NaN or inf value in the observations or the rewards.")
        if not np.all(done == (t == N_STEPS - 1)):
            raise ValueError(f"After step {t + 1} the done flags are wrong. Every episode must end at step {N_STEPS}.")

        totals += reward                       # add this step's reward to each episode
    return totals


if __name__ == "__main__":
    start = time.time()
    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | gym {gym.__version__} | "
          f"stable-baselines3 {stable_baselines3.__version__} | torch {torch.__version__}")

    # Policy 1: random quotes. They use their own random generator.
    env = make_env()
    rng = np.random.default_rng([SEED, 1])
    random_rewards = run_policy(env, lambda obs: random_quotes(obs, rng))

    # Policy 2: the Cartea and Jaimungal agent. It runs in a new market with the same seed, so both policies see the same market.
    env = make_env()
    cj_agent = CarteaJaimungalMmAgent(env=env)
    cj_rewards = run_policy(env, cj_agent.get_action)

    print(f"{N_EPISODES} episodes per policy, seed {SEED}")
    print(f"random quotes:        mean reward {random_rewards.mean():.2f}")
    print(f"Cartea and Jaimungal agent:    mean reward {cj_rewards.mean():.2f}")
    print(f"Check passed: every step gave valid shapes and values, and every episode ended at step {N_STEPS}.")
    if cj_rewards.mean() > random_rewards.mean():
        print("Check passed: the Cartea and Jaimungal agent earns more than random quotes, as it should.")
    else:
        print("Check failed: the Cartea and Jaimungal agent should earn more than random quotes. Check the market settings.")
    print(f"time: {time.time() - start:.1f} s")