# This script solves the market of the mbt_gym example notebook with dynamic programming, and gives the
# yardstick for my PPO results. The solution is the discrete-time reference solution for this market when the cash
# clip is inactive. Run it from the repo root:
#   python -B scripts/dp_reference.py --ppo-models require
# Without the saved model files, the PPO results can be recomputed from the saved full policy tables:
#   python -B scripts/dp_reference.py --ppo-models tables
#
# What it does:
# 1. It builds the exact one-step law of the market from the mbt_gym source code (see the notes below).
# 2. It solves the Bellman equation backwards in time for gamma = 1 (the objective that the test scores) and for
#    gamma = 0.99. The two depths of each state are optimised exactly. A certificate shows that the optimum of the two
#    depths together is unique, and the two inventory bounds are solved as one-depth problems.
# 3. It evaluates policies exactly with the Markov chain of the inventory, so there is no Monte Carlo noise: the DP
#    policies, CJ clipped, CJ raw, fixed depth 1, random depths and the ten trained PPO policies. Every policy gets
#    both J_1 (undiscounted) and J_0.99 (discounted). The PPO policies are queried on all 201 inventories and 100
#    times from the saved models when they are found, and otherwise taken from the saved policy grid.
# 4. It splits the loss of every policy against the DP into the states where it is made (performance difference
#    lemma) and evaluates the 100 frozen-time slices of the DP policy (the static benchmark). The smallest gap of
#    these 100 slices is an upper bound on the minimum unavoidable loss of any time-invariant inventory policy.
# 5. It checks the exact numbers against the 10,000 test episodes of ppo_eval.py (attempt-001) and against the real
#    mbt_gym market itself (settings, one step, bounds, full episodes, PnL and penalties, cash clipping).
# 6. It compares the quotes of DP, CJ and PPO at t = 0.5 for the inventories -3 to 3 (Figure 3).
#
# The market, as I read it from mbt_gym at commit 1e1aa38 (TradingEnvironment, LimitOrderModelDynamics,
# PoissonArrivalModel, ExponentialFillFunction, CjMmCriterion):
# - One step is dt = 0.01 and an episode has 100 steps. The agent picks a bid depth and an ask depth in [0, 4.605].
# - The bid and the ask each get an arrival with probability lambda * dt = 0.1, drawn with their own uniform number.
#   Each arrival is filled with probability exp(-kappa * depth), drawn with another uniform number. A depth below 0
#   (raw CJ) gives a probability above 1, so the fill is certain. The four draws are independent, so the bid and the
#   ask can both fill in the same step. The inventory then changes by +1 (bid) and -1 (ask), net 0 if both fill.
# - A fill earns its depth on top of the mid price. The mid price moves by an independent Brownian step with mean 0,
#   so it adds nothing to the expected reward.
# - At the inventory bound +-100 the fill that would leave the range is removed before the state is updated.
# - The reward of a step is: change in cash + inventory * mid price, minus phi * dt * q_next^2, minus
#   alpha * (q_next^2 - q^2 + (dt / T) * q_start^2). Over the episode the alpha terms add up to alpha * q_end^2.
# - Each episode starts with an inventory drawn uniformly from -4, -3, ..., 4.
#
# The part -alpha * (dt / T) * q_start^2 of every step depends only on the start inventory, so it never changes the
# best quotes. The Bellman recursion leaves it out. When I report J_gamma I add it back: the discounted sum over the
# 100 steps is -alpha * q_start^2 * (dt / T) * sum_k gamma^k, which is -alpha * q_start^2 for gamma = 1.
#
# The market clips the cash at +-X_max with X_max = n_steps * max_stock_price = 10,040 and the inventory at +-100.
# The DP solution and the exact evaluation assume that the cash never reaches X_max. They are exact when the cash
# clip is inactive. The market check below counts the clipping events.
#
# Code taken from mbt_gym: the formula of CarteaJaimungalMmAgent. I wrote it again here and compare it with the
# original when mbt_gym is found. I used mbt_gym at commit 1e1aa38 from github.com/JJJerome/mbt_gym (BSD 3-Clause).
# Code taken from stable-baselines3: the PPO class, to load the models (version 1.6.2).
# Code added for this reference: the Bellman solver, the exact policy evaluation, the checks and the saved files.

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import stats
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]

# The market of the notebook (the same numbers as scripts/check_env.py)
TERMINAL_TIME = 1.0
N_STEPS = 100
DT = TERMINAL_TIME / N_STEPS
ARRIVAL_RATE = 10.0                                 # lambda, on each side
FILL_EXPONENT = 1.0                                 # kappa
VOLATILITY = 0.1
PER_STEP_PENALTY = 0.5                              # phi
TERMINAL_PENALTY = 0.001                            # alpha
MAX_INVENTORY = 100                                 # the market is made with max_inventory = N_STEPS
START_INVENTORIES = list(range(-4, 5))              # integers(-4, 5): the start inventory is uniform on these 9 values
ARRIVAL_PROB = ARRIVAL_RATE * DT                    # the market compares a uniform number with intensity * step_size
DEPTH_MAX = float(np.float32(-np.log(0.01) / FILL_EXPONENT))   # the action bound, stored as float32 by gym
LARGE_DEPTH = 10_000                                # CJ adds this at the inventory bound
MBT_GYM_COMMIT = "1e1aa38"

INVENTORIES = np.arange(-MAX_INVENTORY, MAX_INVENTORY + 1)
N_STATES = len(INVENTORIES)
GAMMAS = [1.0, 0.99]
GRID_LIMIT = 10                                     # the policy grid of ppo_eval.py covers the inventories -10 to 10
GRID_INVENTORIES = list(range(-GRID_LIMIT, GRID_LIMIT + 1))
GRID_TIMES = np.arange(N_STEPS) * (TERMINAL_TIME / N_STEPS)   # the times of ppo_eval.py, which asks PPO with these
FIGURE_STEP = 50                                    # t = 0.5
FIGURE_INVENTORIES = [-3, -2, -1, 0, 1, 2, 3]
TRAIN_SEEDS = [1000, 2000, 3000, 4000, 5000]
PPO_TRAINED_STEPS = 10_000_000

# The markets of the held-out test have the seeds 30,000,000 to 30,090,000. The checks of this script use other seeds.
TEST_SEED_RANGE = (30_000_000, 30_090_000)
CHECK_SEED_BASE = 70_000_000
CHECK_SEED_STEP = 10_000

# The buckets of the regret decomposition
INVENTORY_BUCKETS = ["q=0", "|q|=1-3", "|q|=4-10", "|q|>=11"]
TIME_BUCKETS = [("t in [0,0.5)", 0, 50), ("t in [0.5,0.8)", 50, 80), ("t in [0.8,0.99]", 80, 100)]

# Tolerances, all absolute
SYMMETRY_TOLERANCE = 1e-9
FIXED_POINT_TOLERANCE = 1e-13
CJ_TOLERANCE = 1e-8
IDENTITY_TOLERANCE = 1e-9
REGRET_TOLERANCE = 1e-11
MODEL_WINDOW_TOLERANCE = 0.0


def decision_times():
    """Returns the 100 decision times. The market adds the step size after each step, so I add it the same way."""
    times = []
    value = 0.0
    for _ in range(N_STEPS):
        times.append(value)
        value = value + DT
    return np.array(times)


def file_sha256(path):
    """Returns the SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# The one-step law of the market

def fill_probability(depth, side):
    """Returns the probability that this side fills in one step. The side is 'bid' or 'ask'.
    The depth can be an array of shape (states,) or (steps, states). The bid cannot fill at the top inventory
    and the ask cannot fill at the bottom inventory."""
    with np.errstate(over="ignore"):
        probability = ARRIVAL_PROB * np.minimum(1.0, np.exp(-FILL_EXPONENT * depth))
    blocked = INVENTORIES >= MAX_INVENTORY if side == "bid" else INVENTORIES <= -MAX_INVENTORY
    return np.where(blocked, 0.0, probability)


def outcome_values(next_value, gamma):
    """Returns the 4 values c(fb, fa) of the outcomes (0, 0), (1, 0), (0, 1) and (1, 1) for every inventory q.
    c = -phi dt q'^2 - alpha (q'^2 - q^2) + gamma V(q'), where q' = q + fb - fa. Out-of-range outcomes get an
    arbitrary value, because their probability is 0."""
    q = INVENTORIES.astype(float)
    padded_q = np.arange(-MAX_INVENTORY - 1, MAX_INVENTORY + 2).astype(float)
    padded_v = np.concatenate(([0.0], next_value, [0.0]))
    base = -PER_STEP_PENALTY * DT * padded_q ** 2 + gamma * padded_v

    def at(shift):
        index = np.arange(N_STATES) + 1 + shift
        return base[index] - TERMINAL_PENALTY * (padded_q[index] ** 2 - q ** 2)

    return np.stack([at(0), at(1), at(-1), at(0)])


def q_value(c, bid, ask):
    """Returns the expected reward of the step plus the discounted value afterwards, for the given depths."""
    pb = fill_probability(bid, "bid")
    pa = fill_probability(ask, "ask")
    return ((1 - pb) * (1 - pa) * c[0] + pb * (1 - pa) * (bid + c[1])
            + (1 - pb) * pa * (ask + c[2]) + pb * pa * (bid + ask + c[3]))


def best_responses(c):
    """Returns the best bid and ask depth of every inventory, and the size of the last change of the iteration.
    Write F(q') = gamma V(q') - (phi dt + alpha) q'^2 and K = 2 F(q) - F(q+1) - F(q-1). For a fixed ask, the part of
    Q that depends on the bid is pb * (bid + Db) with pb = lambda dt exp(-kappa bid) and Db = F(q+1) - F(q) + pa K.
    This function of the bid has one peak, at 1 / kappa - Db, so the best bid is that point clipped to
    [0, DEPTH_MAX]. The ask works the same way with pb K. The slope of each best reply with respect to the other
    depth is at most rho = lambda dt kappa |K| (the factor gamma is already inside F). If rho < 1 at every state, the
    two maps are contractions, the fixed point is unique, and it is the global optimum of the two depths together."""
    bid = np.full(N_STATES, 1 / FILL_EXPONENT)
    ask = bid.copy()
    change = np.inf
    for _ in range(500):
        pa = fill_probability(ask, "ask")
        new_bid = np.clip(1 / FILL_EXPONENT - ((1 - pa) * (c[1] - c[0]) + pa * (c[3] - c[2])), 0.0, DEPTH_MAX)
        pb = fill_probability(new_bid, "bid")
        new_ask = np.clip(1 / FILL_EXPONENT - ((1 - pb) * (c[2] - c[0]) + pb * (c[3] - c[1])), 0.0, DEPTH_MAX)
        change = max(np.abs(new_bid - bid).max(), np.abs(new_ask - ask).max())
        bid, ask = new_bid, new_ask
        if change < 1e-16:
            break
    return bid, ask, change


def boundary_depths(c):
    """Solves the two inventory bounds directly, as problems with one depth.
    At q = +100 the bid cannot fill, so Q = (1 - pa) c00 + pa (ask + c01) and the best ask is 1/kappa - (c01 - c00),
    clipped. At q = -100 the ask cannot fill and the best bid is 1/kappa - (c10 - c00), clipped.
    Returns the best ask at the top bound and the best bid at the bottom bound."""
    top_ask = float(np.clip(1 / FILL_EXPONENT - (c[2][-1] - c[0][-1]), 0.0, DEPTH_MAX))
    bottom_bid = float(np.clip(1 / FILL_EXPONENT - (c[1][0] - c[0][0]), 0.0, DEPTH_MAX))
    return top_ask, bottom_bid


def contraction_factors(next_value, gamma):
    """Returns rho = lambda dt kappa |K| at the inventories -99 to 99, with K = 2F(q) - F(q+1) - F(q-1) and
    F(q') = gamma V(q') - (phi dt + alpha) q'^2. The factor lambda dt is the largest fill probability (0.1). It is not
    multiplied by gamma, because gamma is already inside F."""
    q = INVENTORIES.astype(float)
    f = gamma * next_value - (PER_STEP_PENALTY * DT + TERMINAL_PENALTY) * q ** 2
    k_value = 2 * f[1:-1] - f[2:] - f[:-2]
    return ARRIVAL_PROB * FILL_EXPONENT * np.abs(k_value)


def solve_dp(gamma):
    """Backward induction. Returns the values (steps + 1, states), the best depths (steps, states), the saved
    outcome values for the checks and the contraction factors. V[k, q] is the best expected discounted reward from
    step k on, without the constant part of the reward that depends only on the start inventory."""
    values = np.zeros((N_STEPS + 1, N_STATES))
    bid = np.zeros((N_STEPS, N_STATES))
    ask = np.zeros((N_STEPS, N_STATES))
    outcomes = np.zeros((N_STEPS, 4, N_STATES))
    rho = np.zeros((N_STEPS, N_STATES - 2))
    last_change = 0.0
    boundary_gap = 0.0
    for k in reversed(range(N_STEPS)):
        c = outcome_values(values[k + 1], gamma)
        outcomes[k] = c
        rho[k] = contraction_factors(values[k + 1], gamma)
        best_bid, best_ask, change = best_responses(c)
        last_change = max(last_change, change)
        top_ask, bottom_bid = boundary_depths(c)
        boundary_gap = max(boundary_gap, abs(best_ask[-1] - top_ask), abs(best_bid[0] - bottom_bid))
        best_ask[-1] = top_ask
        best_bid[0] = bottom_bid
        values[k] = q_value(c, best_bid, best_ask)
        # A blocked side never fills, so its depth does not matter. I show it as the largest depth.
        bid[k] = np.where(INVENTORIES >= MAX_INVENTORY, DEPTH_MAX, best_bid)
        ask[k] = np.where(INVENTORIES <= -MAX_INVENTORY, DEPTH_MAX, best_ask)
    step, column = np.unravel_index(int(np.argmax(rho)), rho.shape)
    max_rho = {"value": float(rho[step, column]), "time_index": int(step), "time": float(step * DT),
               "inventory": int(INVENTORIES[column + 1])}
    if max_rho["value"] >= 1.0:
        raise ValueError(f"The contraction factor rho = {max_rho['value']} is not below 1 at {max_rho} for gamma {gamma:g}. "
                         "The best-reply iteration is not certified to find the global optimum.")
    return {"gamma": gamma, "values": values, "bid": bid, "ask": ask, "outcomes": outcomes,
            "last_iteration_change": float(last_change), "max_rho": max_rho, "rho": rho,
            "boundary_generic_vs_explicit_gap": float(boundary_gap)}


def start_constant(start_inventory, gamma):
    """Returns the part of the reward that depends only on the start inventory: -alpha * (dt / T) * q0^2 each step,
    discounted. Over the 100 steps it is -alpha * q0^2 * (dt / T) * sum_k gamma^k."""
    discount_sum = sum(gamma ** k for k in range(N_STEPS))
    return -TERMINAL_PENALTY * (DT / TERMINAL_TIME) * np.asarray(start_inventory, dtype=float) ** 2 * discount_sum


# Exact evaluation of a policy

def quote_policy(bid, ask):
    """Turns depths of shape (steps, states) into what the evaluation needs: the fill probabilities and the
    expected cash earned by each side."""
    pb = fill_probability(bid, "bid")
    pa = fill_probability(ask, "ask")
    return {"pb": pb, "pa": pa, "cash_bid": pb * bid, "cash_ask": pa * ask, "bid": bid, "ask": ask}


def random_policy(low, high):
    """Depths drawn uniformly from [low, high] on each side and every step, independently of everything else.
    The fill probability is lambda dt * E[exp(-kappa d)] and the expected cash is lambda dt * E[d exp(-kappa d)]."""
    kappa = FILL_EXPONENT
    m0 = (math.exp(-kappa * low) - math.exp(-kappa * high)) / (kappa * (high - low))
    m1 = ((low + 1 / kappa) * math.exp(-kappa * low) - (high + 1 / kappa) * math.exp(-kappa * high)) / (high - low)
    shape = (N_STEPS, N_STATES)
    pb = np.where(INVENTORIES >= MAX_INVENTORY, 0.0, ARRIVAL_PROB * m0) * np.ones(shape)
    pa = np.where(INVENTORIES <= -MAX_INVENTORY, 0.0, ARRIVAL_PROB * m0) * np.ones(shape)
    cash_bid = np.where(INVENTORIES >= MAX_INVENTORY, 0.0, ARRIVAL_PROB * m1) * np.ones(shape)
    cash_ask = np.where(INVENTORIES <= -MAX_INVENTORY, 0.0, ARRIVAL_PROB * m1) * np.ones(shape)
    return {"pb": pb, "pa": pa, "cash_bid": cash_bid, "cash_ask": cash_ask, "bid": None, "ask": None}


def evaluate(policy, gamma):
    """Returns W0[q0], the exact expected discounted reward from step 0 for every start inventory, without the part
    that depends only on q0. It is the same recursion as the DP, but it follows the given policy."""
    value = np.zeros(N_STATES)
    for k in reversed(range(N_STEPS)):
        c = outcome_values(value, gamma)
        pb = policy["pb"][k]
        pa = policy["pa"][k]
        value = (policy["cash_bid"][k] + policy["cash_ask"][k] + (1 - pb) * (1 - pa) * c[0] + pb * (1 - pa) * c[1]
                 + (1 - pb) * pa * c[2] + pb * pa * c[3])
    return value


def propagate(distribution, pb, pa):
    """Moves the distribution of the inventory one step forward."""
    new = distribution * ((1 - pb) * (1 - pa) + pb * pa)
    new[1:] += (distribution * pb * (1 - pa))[:-1]
    new[:-1] += (distribution * (1 - pb) * pa)[1:]
    return new


def forward_statistics(policy, start_distribution):
    """Follows the distribution of the inventory forward and returns the exact expected PnL, penalties and inventory
    measures of the undiscounted episode. These are the quantities that ppo_eval.py measures, so I can compare them.
    It also returns the occupancy of the inventories with |q| >= 11 at the 100 decision states, and the probability
    to reach such an inventory at least once (the chain is stopped when it enters this set)."""
    q = INVENTORIES.astype(float)
    p = start_distribution.copy()
    pnl = running = abs_inventory = occupancy_sum = occupancy_max = 0.0
    far = np.abs(INVENTORIES) > GRID_LIMIT
    for k in range(N_STEPS):
        abs_inventory += float((p * np.abs(q)).sum())
        occupancy = float(p[far].sum())
        occupancy_sum += occupancy
        occupancy_max = max(occupancy_max, occupancy)
        pnl += float((p * (policy["cash_bid"][k] + policy["cash_ask"][k])).sum())
        p = propagate(p, policy["pb"][k], policy["pa"][k])
        running += PER_STEP_PENALTY * DT * float((p * q ** 2).sum())
    terminal = TERMINAL_PENALTY * float((p * q ** 2).sum())
    stopped = start_distribution.copy()
    reached = 0.0
    for k in range(N_STEPS):
        stopped = propagate(stopped, policy["pb"][k], policy["pa"][k])
        reached += float(stopped[far].sum())
        stopped = np.where(far, 0.0, stopped)
    return {"pnl": pnl, "running_penalty": running, "terminal_penalty": terminal, "reward": pnl - running - terminal,
            "mean_abs_inventory": abs_inventory / N_STEPS, "mean_abs_terminal_inventory": float((p * np.abs(q)).sum()),
            "mass_total": float(p.sum()), "expected_steps_abs_q_ge_11": occupancy_sum,
            "occupancy_mean_abs_q_ge_11": occupancy_sum / N_STEPS, "occupancy_max_abs_q_ge_11": occupancy_max,
            "probability_ever_abs_q_ge_11": reached}


def uniform_start():
    """The start distribution of the market: 1/9 on each of the inventories -4 to 4."""
    p = np.zeros(N_STATES)
    for inventory in START_INVENTORIES:
        p[MAX_INVENTORY + inventory] = 1 / len(START_INVENTORIES)
    return p


def start_from_counts(counts):
    """The start distribution of the 10,000 test episodes, from the number of episodes of each start inventory."""
    p = np.zeros(N_STATES)
    total = sum(counts.values())
    for inventory, number in counts.items():
        p[MAX_INVENTORY + inventory] = number / total
    return p


def point_start(inventory):
    """The start distribution with all probability on one inventory."""
    p = np.zeros(N_STATES)
    p[MAX_INVENTORY + inventory] = 1.0
    return p


def total_by_start(policy, gamma):
    """Returns J_gamma for every start inventory q0 (length N_STATES): the exact expected discounted total reward,
    with the part -alpha * q0^2 * (dt / T) * sum_k gamma^k added back."""
    return evaluate(policy, gamma) + start_constant(INVENTORIES, gamma)


# The decomposition of the loss against the DP (performance difference lemma)

def inventory_bucket_of_states():
    """Returns the index in INVENTORY_BUCKETS of each of the 201 inventories."""
    size = np.abs(INVENTORIES)
    return np.select([size == 0, size <= 3, size <= GRID_LIMIT], [0, 1, 2], default=3)


def time_bucket_of_steps():
    """Returns the index in TIME_BUCKETS of each of the 100 decision steps."""
    index = np.zeros(N_STEPS, dtype=int)
    for number, (_, first, last) in enumerate(TIME_BUCKETS):
        index[first:last] = number
    return index


def regret_decomposition(bid, ask, solution):
    """Splits V*(0, q0) - V^pi(0, q0) into the states where the loss is made.
    loss(q0) = sum_k gamma^k sum_q d_k(q | q0) [V*_k(q) - Q*_k(q, pi_k(q))], where d_k is the distribution of the
    inventory at step k when pi is played from q0, and Q* is the value of playing pi's quotes now and the optimal
    quotes afterwards. The part of the reward that depends only on q0 is the same for V* and V^pi, so it cancels.
    Returns the loss for every start inventory, the largest violation of the identity, and the buckets of the
    loss and of the occupancy under the uniform start."""
    gamma = solution["gamma"]
    policy = quote_policy(bid, ask)
    start_index = [MAX_INVENTORY + inventory for inventory in START_INVENTORIES]
    p = np.zeros((len(START_INVENTORIES), N_STATES))
    p[np.arange(len(START_INVENTORIES)), start_index] = 1.0
    inventory_bucket = inventory_bucket_of_states()
    time_bucket = time_bucket_of_steps()
    loss = np.zeros(len(START_INVENTORIES))
    contribution = np.zeros((len(INVENTORY_BUCKETS), len(TIME_BUCKETS)))
    steps = np.zeros_like(contribution)
    for k in range(N_STEPS):
        gap = solution["values"][k] - q_value(solution["outcomes"][k], bid[k], ask[k])
        weight = gamma ** k
        loss += weight * (p * gap).sum(axis=1)
        uniform = p.mean(axis=0)
        for number in range(len(INVENTORY_BUCKETS)):
            inside = inventory_bucket == number
            contribution[number, time_bucket[k]] += weight * float((uniform[inside] * gap[inside]).sum())
            steps[number, time_bucket[k]] += float(uniform[inside].sum())
        p = np.array([propagate(row, policy["pb"][k], policy["pa"][k]) for row in p])
    exact = solution["values"][0][start_index] - evaluate(policy, gamma)[start_index]
    return {"loss_by_start": loss, "exact_loss_by_start": exact, "identity_error_by_start": np.abs(loss - exact),
            "contribution": contribution, "expected_steps": steps}


def static_dp_curve(solution, uniform):
    """Plays the gamma = 1 DP quotes of one fixed time at every step of the episode, for each of the 100 times.
    Returns J_1 of each frozen policy."""
    values = []
    for frozen in range(N_STEPS):
        bid = np.tile(solution["bid"][frozen], (N_STEPS, 1))
        ask = np.tile(solution["ask"][frozen], (N_STEPS, 1))
        values.append(float(uniform @ total_by_start(quote_policy(bid, ask), 1.0)))
    return np.array(values)


# The closed form of Cartea and Jaimungal, as in CarteaJaimungalMmAgent

def cj_quotes(times):
    """Returns the raw CJ depths of shape (len(times), N_STATES, 2) for the inventories -100 to 100.
    mbt_gym indexes h by max_inventory + q. The matrix is built for q = max_inventory - i, but h is symmetric in q,
    so both conventions give the same numbers. I keep the indexing of mbt_gym."""
    size = 2 * MAX_INVENTORY + 1
    a_matrix = np.zeros((size, size))
    z_vector = np.zeros(size)
    for i in range(size):
        inventory = MAX_INVENTORY - i
        a_matrix[i, i] = -PER_STEP_PENALTY * FILL_EXPONENT * inventory ** 2
        z_vector[i] = math.exp(-TERMINAL_PENALTY * FILL_EXPONENT * inventory ** 2)
        if i + 1 < size:
            a_matrix[i, i + 1] = ARRIVAL_RATE * math.exp(-1)
        if i > 0:
            a_matrix[i, i - 1] = ARRIVAL_RATE * math.exp(-1)
    index = np.arange(size)
    plus = np.clip(index + 1, 0, size - 1)
    minus = np.clip(index - 1, 0, size - 1)
    quotes = np.zeros((len(times), size, 2))
    for k, time_value in enumerate(times):
        h = np.log(expm(a_matrix * (TERMINAL_TIME - time_value)) @ z_vector) / FILL_EXPONENT
        quotes[k, :, 0] = 1 / FILL_EXPONENT - h[plus] + h[index] + LARGE_DEPTH * (h[plus] == h[index])
        quotes[k, :, 1] = 1 / FILL_EXPONENT - h[minus] + h[index] + LARGE_DEPTH * (h[minus] == h[index])
    return quotes


# Reading the saved test of the PPO models

def read_csv_rows(path):
    """Returns the rows of a csv or csv.gz file as dictionaries of text."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def ppo_id(gamma, seed):
    """Returns the name of a trained model in the result files, such as ppo_g0.99_seed1000."""
    return f"ppo_g{gamma:g}_seed{seed}"


def run_name(gamma, seed):
    """Returns the folder name of a training run, such as ppo-train-g0.99-seed1000."""
    return f"ppo-train-g{gamma:g}-seed{seed}"


def read_policy_grid(path):
    """Returns the PPO and CJ depths of policy_grid.csv.gz as arrays (steps, 21 inventories, 2)."""
    ppo = {}
    cj_raw = np.zeros((N_STEPS, 2 * GRID_LIMIT + 1, 2))
    cj_clipped = np.zeros_like(cj_raw)
    for row in read_csv_rows(path):
        k = int(row["time_index"])
        j = int(row["inventory"]) + GRID_LIMIT
        table = ppo.setdefault(row["policy_id"], np.full((N_STEPS, 2 * GRID_LIMIT + 1, 2), np.nan))
        table[k, j] = [float(row["clipped_bid"]), float(row["clipped_ask"])]
        cj_raw[k, j] = [float(row["cj_raw_bid"]), float(row["cj_raw_ask"])]
        cj_clipped[k, j] = [float(row["cj_clipped_bid"]), float(row["cj_clipped_ask"])]
    for policy_id, table in ppo.items():
        if np.isnan(table).any():
            raise ValueError(f"The policy grid of {policy_id} is incomplete.")
    return ppo, cj_raw, cj_clipped


def extend_grid(table):
    """Extends a grid over -10 to 10 to -100 to 100 by repeating the quotes at -10 and 10. This is only used when the
    saved models are not found: the saved grid does not tell what a PPO model quotes outside -10 to 10."""
    low = np.repeat(table[:, :1, :], MAX_INVENTORY - GRID_LIMIT, axis=1)
    high = np.repeat(table[:, -1:, :], MAX_INVENTORY - GRID_LIMIT, axis=1)
    return np.concatenate([low, table, high], axis=1)


def read_test_cells(attempt_dir):
    """Returns {policy_id: {start inventory: (episodes, mean reward, sd of reward)}} of the 10,000 test episodes.
    It reads episodes.csv.gz, or the summary episodes_by_initial_inventory.csv with the same numbers."""
    episodes = attempt_dir / "episodes.csv.gz"
    summary = attempt_dir / "episodes_by_initial_inventory.csv"
    cells = {}
    if episodes.exists():
        sums = {}
        for row in read_csv_rows(episodes):
            key = (row["policy_id"], int(float(row["initial_inventory"])))
            reward = float(row["reward"])
            n, total, square = sums.get(key, (0, 0.0, 0.0))
            sums[key] = (n + 1, total + reward, square + reward * reward)
        for (policy_id, inventory), (n, total, square) in sums.items():
            mean = total / n
            variance = max(square - n * mean * mean, 0.0) / (n - 1)
            cells.setdefault(policy_id, {})[inventory] = (n, mean, math.sqrt(variance))
        return cells, "episodes.csv.gz"
    if summary.exists():
        for row in read_csv_rows(summary):
            cells.setdefault(row["policy_id"], {})[int(row["initial_inventory"])] = (
                int(row["n"]), float(row["mean_reward"]), float(row["sd_reward"]))
        return cells, "episodes_by_initial_inventory.csv"
    return None, None


def compare_with_sample(exact_by_start, sample_cells):
    """Compares exact expected values with a sample of episodes. The exact value is taken with the start
    inventories that the sample really had, so the start-inventory noise is not part of the difference.
    The standard error is the stratified one: sqrt(sum_q (n_q / n)^2 sd_q^2 / n_q)."""
    total_n = sum(cell[0] for cell in sample_cells.values())
    exact = sample_mean = variance = chi_square = 0.0
    cell_rows = []
    for inventory in sorted(sample_cells):
        n, mean, sd = sample_cells[inventory]
        weight = n / total_n
        value = float(exact_by_start[MAX_INVENTORY + inventory])
        exact += weight * value
        sample_mean += weight * mean
        variance += weight ** 2 * sd ** 2 / n
        z = (mean - value) / (sd / math.sqrt(n))
        chi_square += z * z
        cell_rows.append({"start_inventory": inventory, "episodes": n, "exact": value, "sample_mean": mean,
                          "sample_sd": sd, "z": z})
    se = math.sqrt(variance)
    return {"episodes": total_n, "exact_with_test_starts": exact, "sample_mean": sample_mean,
            "difference": sample_mean - exact, "standard_error": se, "z": (sample_mean - exact) / se,
            "chi_square": chi_square, "chi_square_df": len(sample_cells),
            "chi_square_p": float(stats.chi2.sf(chi_square, len(sample_cells))),
            "max_abs_cell_z": max(abs(row["z"]) for row in cell_rows)}, cell_rows


def verify_attempt_files(attempt_dir, freeze_path):
    """Compares the SHA-256 hash of every output file of attempt-001 that is present with the hash in its metadata.json.
    A file that is listed but not present is only reported. A different hash stops the script."""
    metadata_path = attempt_dir / "metadata.json"
    if not metadata_path.exists():
        return {"metadata_found": False}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    files = {}
    for name, digest in metadata["output_sha256"].items():
        path = attempt_dir / name
        if not path.exists():
            files[name] = "not present"
        elif file_sha256(path) != digest:
            raise ValueError(f"{path} has another SHA-256 hash than the one in metadata.json of attempt-001.")
        else:
            files[name] = "match"
    result = {"metadata_found": True, "input_fingerprint": metadata.get("input_fingerprint"),
              "executing_commit": metadata.get("executing_commit"), "files": files}
    if freeze_path.exists() and metadata.get("freeze", {}).get("freeze_file_sha256"):
        if file_sha256(freeze_path) != metadata["freeze"]["freeze_file_sha256"]:
            raise ValueError("The freeze file has another SHA-256 hash than the one in metadata.json of attempt-001.")
        result["freeze_file"] = "match"
    return result


# The saved PPO models

def parameter_hash(model):
    """Returns the SHA-256 hash of all network parameters, as ppo_train.py computes it."""
    digest = hashlib.sha256()
    for name, tensor in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


TABLES_SHA_KEY = "ppo_full_policy_tables_sha256"


def read_committed_policy_tables(tables_path, summary_path, expected_sha256, summary_given, attempt_grids):
    """Reads the full policy tables of the ten PPO models from a saved .npz file, without the model files.
    Returns (tables, report). It stops if the file differs from what the script saves: the SHA-256 hash recorded in
    the summary next to it (or given with --tables-sha256), the names and order of the arrays, the inventory and
    time axes, the shape and type of every table, finite values, and depths inside [0, DEPTH_MAX]. When the saved
    policy grid of attempt-001 is found, the quotes on -10 to 10 must equal it bit for bit."""
    if not tables_path.exists():
        raise ValueError(f"The policy table file {tables_path} was not found.")
    digest = file_sha256(tables_path)
    recorded = None
    recorded_from = None
    if summary_path.exists():
        recorded = json.loads(summary_path.read_text(encoding="utf-8")).get(TABLES_SHA_KEY)
        recorded_from = str(summary_path)
    elif summary_given:
        raise ValueError(f"The reference summary {summary_path} was not found.")
    if expected_sha256 is not None:
        if recorded is not None and recorded.lower() != expected_sha256.lower():
            raise ValueError(f"--tables-sha256 and {summary_path} give different SHA-256 hashes.")
        recorded = expected_sha256
        recorded_from = "--tables-sha256"
    if recorded is not None and digest != recorded.lower():
        raise ValueError(f"{tables_path} has the SHA-256 hash {digest}, but {recorded_from} records {recorded}.")

    names = [ppo_id(g, s) for g in (0.99, 1.0) for s in TRAIN_SEEDS]
    expected_keys = ["inventories", "times"] + names
    tables = {}
    try:
        archive = np.load(tables_path, allow_pickle=False)
    except Exception as error:
        raise ValueError(f"{tables_path} could not be read as an .npz file ({error}).")
    with archive as data:
        if list(data.files) != expected_keys:
            raise ValueError(f"{tables_path} holds the arrays {list(data.files)}, not {expected_keys}.")
        if data["inventories"].shape != INVENTORIES.shape or not np.array_equal(data["inventories"], INVENTORIES):
            raise ValueError(f"The inventory axis of {tables_path} is not -100 to 100.")
        if data["times"].shape != GRID_TIMES.shape or not np.array_equal(data["times"], GRID_TIMES):
            raise ValueError(f"The time axis of {tables_path} is not the 100 times 0.00 to 0.99.")
        for name in names:
            table = data[name]
            if table.shape != (N_STEPS, N_STATES, 2):
                raise ValueError(f"The table of {name} has shape {table.shape}, not {(N_STEPS, N_STATES, 2)}.")
            if table.dtype != np.float32:
                raise ValueError(f"The table of {name} has type {table.dtype}, not float32.")
            if not np.isfinite(table).all():
                raise ValueError(f"The table of {name} has values that are not finite.")
            if table.min() < 0.0 or table.max() > DEPTH_MAX:
                raise ValueError(f"The table of {name} has depths outside [0, {DEPTH_MAX}].")
            tables[name] = table.astype(np.float64)
    window_mask = np.abs(INVENTORIES) <= GRID_LIMIT
    if attempt_grids:
        for name in names:
            if name in attempt_grids and not np.array_equal(tables[name][:, window_mask, :], attempt_grids[name]):
                raise ValueError(f"The quotes of {name} on -10 to 10 in {tables_path} differ from the saved policy grid "
                                 "of attempt-001.")
        window_check = "identical to the saved policy grid of attempt-001"
    else:
        window_check = "not checked, because the saved policy grid of attempt-001 was not found"
    if recorded is None:
        hash_check = "no recorded SHA-256 hash was found, so the hash was only computed"
    else:
        hash_check = f"match with {recorded_from}"
    report = {"tables_file": str(tables_path), "tables_sha256": digest, "sha256_check": hash_check,
              "policies": names, "shape_of_each_table": [N_STEPS, N_STATES, 2], "dtype": "float32",
              "all_values_finite": True, "depth_bounds": [0.0, DEPTH_MAX],
              "inventory_axis": [-MAX_INVENTORY, MAX_INVENTORY], "time_axis": [float(GRID_TIMES[0]), float(GRID_TIMES[-1])],
              "grid_minus_10_to_10": window_check}
    return tables, report


def query_ppo_models(repo_root, freeze_path, attempt_grids):
    """Loads the ten final PPO models and asks each of them for its deterministic quotes at all 201 inventories and
    100 times. Returns (tables, report), or (None, reason) when the models, torch or stable-baselines3 are missing.
    The path is the one of ppo_eval.py: the observation is [inventory, time], the action is the mean of the Gaussian,
    clipped in float32 to [0, 4.605]. The times are the grid times of ppo_eval.py, as float64 numbers that the
    network turns into float32. The grid -10 to 10 is asked in the same batch layout as ppo_eval.py and must equal
    the saved policy grid bit for bit. The other inventories are asked in a second batch."""
    try:
        import torch
        from stable_baselines3 import PPO
    except ImportError as error:
        return None, f"torch or stable-baselines3 could not be imported ({error})"
    if not freeze_path.exists():
        return None, f"the freeze file {freeze_path} was not found"
    runs = json.loads(freeze_path.read_text(encoding="utf-8"))["inputs"]["runs"]
    missing = [run_name(g, s) for g in (0.99, 1.0) for s in TRAIN_SEEDS
               if not (repo_root / "results" / "raw" / run_name(g, s) / "model_final.zip").exists()]
    if missing:
        return None, f"model_final.zip was not found for {len(missing)} of the 10 runs, for example {missing[0]}"
    torch.set_num_threads(1)
    low = np.zeros(2, dtype=np.float32)
    high = np.full(2, DEPTH_MAX, dtype=np.float32)
    window_obs = np.array([[inventory, value] for value in GRID_TIMES for inventory in GRID_INVENTORIES])
    far_inventories = [int(i) for i in INVENTORIES if abs(i) > GRID_LIMIT]
    far_obs = np.array([[inventory, value] for value in GRID_TIMES for inventory in far_inventories])
    window_mask = np.abs(INVENTORIES) <= GRID_LIMIT
    time_difference = float(np.abs(GRID_TIMES - decision_times()).max())
    if not np.array_equal(GRID_TIMES.astype(np.float32), decision_times().astype(np.float32)):
        raise ValueError("The grid times and the times of the market differ as float32 numbers.")
    tables = {}
    report = {"time_difference_grid_vs_market_float64": time_difference, "models": {}}

    def deterministic_action(model, obs):
        with torch.no_grad():
            distribution = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
            raw = distribution.get_actions(deterministic=True).cpu().numpy()
        return np.clip(raw, low, high)

    for gamma in (0.99, 1.0):
        for seed in TRAIN_SEEDS:
            name = run_name(gamma, seed)
            entry = runs[name]
            path = repo_root / "results" / "raw" / name / "model_final.zip"
            file_digest = file_sha256(path)
            if file_digest != entry[f"results/raw/{name}/model_final.zip"]:
                raise ValueError(f"{path} has another SHA-256 hash than configs/ppo_eval_freeze.json.")
            model = PPO.load(path, device="cpu")
            model.policy.set_training_mode(False)
            if parameter_hash(model) != entry["model_final_parameters_sha256"]:
                raise ValueError(f"The parameters of {path} differ from configs/ppo_eval_freeze.json.")
            if model.gamma != gamma or model.num_timesteps != PPO_TRAINED_STEPS:
                raise ValueError(f"{path} has gamma {model.gamma} and {model.num_timesteps} steps.")
            window = deterministic_action(model, window_obs)
            if not np.array_equal(window, model.predict(window_obs, deterministic=True)[0]):
                raise ValueError(f"The deterministic action of {name} differs from model.predict.")
            far = deterministic_action(model, far_obs)
            table = np.zeros((N_STEPS, N_STATES, 2))
            table[:, window_mask, :] = window.reshape(N_STEPS, len(GRID_INVENTORIES), 2).astype(np.float64)
            table[:, ~window_mask, :] = far.reshape(N_STEPS, len(far_inventories), 2).astype(np.float64)
            entry_report = {"file_sha256": file_digest, "parameters_sha256_matches_freeze": True,
                            "equals_model_predict_on_grid": True}
            saved = attempt_grids.get(ppo_id(gamma, seed)) if attempt_grids else None
            if saved is not None:
                equal = bool(np.array_equal(table[:, window_mask, :], saved))
                entry_report["window_equals_attempt_001_policy_grid"] = equal
                entry_report["window_max_abs_difference"] = float(np.abs(table[:, window_mask, :] - saved).max())
                if not equal and MODEL_WINDOW_TOLERANCE == 0.0:
                    raise ValueError(f"The quotes of {name} on -10 to 10 differ from the saved policy grid of attempt-001.")
            tables[ppo_id(gamma, seed)] = table
            report["models"][ppo_id(gamma, seed)] = entry_report
    return tables, report


# Checks of the solution

def check_symmetry(solution):
    """V(t, q) = V(t, -q) and bid(t, q) = ask(t, -q), because the market and the start inventory are symmetric."""
    values = solution["values"][:N_STEPS]
    inside = np.abs(INVENTORIES) < MAX_INVENTORY
    value_gap = float(np.abs(values - values[:, ::-1]).max())
    depth_gap = float(np.abs(solution["bid"][:, inside] - solution["ask"][:, inside][:, ::-1]).max())
    return {"max_abs_value_asymmetry": value_gap, "max_abs_bid_vs_mirrored_ask": depth_gap}


def check_optimality(solution, n_samples=400, grid_points=801, seed=0):
    """Checks the depths of the inventories -99 to 99 in three ways besides the contraction certificate: the best-reply
    iteration has converged, the first-order conditions hold (KKT), and no point of a fine grid over [0, DEPTH_MAX]^2
    beats the solution."""
    rng = np.random.default_rng(seed)
    inside = np.abs(INVENTORIES) < MAX_INVENTORY
    worst_kkt = 0.0
    worst_where = None
    for k in range(N_STEPS):
        c = solution["outcomes"][k]
        bid = solution["bid"][k]
        ask = solution["ask"][k]
        pb = fill_probability(bid, "bid")
        pa = fill_probability(ask, "ask")
        slope_bid = pb * (1 - FILL_EXPONENT * (bid + (1 - pa) * (c[1] - c[0]) + pa * (c[3] - c[2])))
        slope_ask = pa * (1 - FILL_EXPONENT * (ask + (1 - pb) * (c[2] - c[0]) + pb * (c[3] - c[1])))
        for slope, depth in [(slope_bid, bid), (slope_ask, ask)]:
            violation = np.where(depth <= 0.0, np.maximum(slope, 0.0),
                                 np.where(depth >= DEPTH_MAX, np.maximum(-slope, 0.0), np.abs(slope)))
            violation = np.where(inside, violation, 0.0)
            if violation.max() > worst_kkt:
                worst_kkt = float(violation.max())
                worst_where = {"time_index": k, "inventory": int(INVENTORIES[int(np.argmax(violation))])}
    axis = np.linspace(0.0, DEPTH_MAX, grid_points)
    grid_bid, grid_ask = np.meshgrid(axis, axis, indexing="ij")
    margins = []
    for _ in range(n_samples):
        k = int(rng.integers(0, N_STEPS))
        i = int(rng.integers(MAX_INVENTORY - 25, MAX_INVENTORY + 26))
        c = solution["outcomes"][k][:, i]
        pb = ARRIVAL_PROB * np.exp(-FILL_EXPONENT * grid_bid)
        pa = ARRIVAL_PROB * np.exp(-FILL_EXPONENT * grid_ask)
        grid_value = ((1 - pb) * (1 - pa) * c[0] + pb * (1 - pa) * (grid_bid + c[1])
                      + (1 - pb) * pa * (grid_ask + c[2]) + pb * pa * (grid_bid + grid_ask + c[3]))
        b = solution["bid"][k][i]
        a = solution["ask"][k][i]
        pb_best = ARRIVAL_PROB * math.exp(-FILL_EXPONENT * b)
        pa_best = ARRIVAL_PROB * math.exp(-FILL_EXPONENT * a)
        best = ((1 - pb_best) * (1 - pa_best) * c[0] + pb_best * (1 - pa_best) * (b + c[1])
                + (1 - pb_best) * pa_best * (a + c[2]) + pb_best * pa_best * (b + a + c[3]))
        margins.append(float(best - grid_value.max()))
    return {"converged_last_change": solution["last_iteration_change"], "max_kkt_residual": worst_kkt,
            "max_kkt_residual_at": worst_where, "max_rho": solution["max_rho"],
            "grid_points_per_side": grid_points, "samples": n_samples,
            "min_value_minus_best_grid_value": float(min(margins)),
            "median_value_minus_best_grid_value": float(np.median(margins))}


def check_boundaries(solution, grid_points=4001):
    """Checks the two inventory bounds, where only one depth matters: the first-order condition of that depth, and
    a fine grid over [0, DEPTH_MAX]. The check runs at all 100 times and for both bounds."""
    axis = np.linspace(0.0, DEPTH_MAX, grid_points)
    fill = ARRIVAL_PROB * np.exp(-FILL_EXPONENT * axis)
    worst_kkt = 0.0
    worst_margin = np.inf
    for k in range(N_STEPS):
        c = solution["outcomes"][k]
        for depth, c_stay, c_move in [(solution["ask"][k][-1], c[0][-1], c[2][-1]), (solution["bid"][k][0], c[0][0], c[1][0])]:
            p = ARRIVAL_PROB * math.exp(-FILL_EXPONENT * depth)
            slope = p * (1 - FILL_EXPONENT * (depth + c_move - c_stay))
            if depth <= 0.0:
                violation = max(slope, 0.0)
            elif depth >= DEPTH_MAX:
                violation = max(-slope, 0.0)
            else:
                violation = abs(slope)
            worst_kkt = max(worst_kkt, violation)
            best = (1 - p) * c_stay + p * (depth + c_move)
            grid_value = (1 - fill) * c_stay + fill * (axis + c_move)
            worst_margin = min(worst_margin, float(best - grid_value.max()))
    return {"max_kkt_residual": float(worst_kkt), "min_value_minus_best_grid_value": float(worst_margin),
            "grid_points": grid_points, "explicit_vs_generic_max_abs_difference": solution["boundary_generic_vs_explicit_gap"]}


# The check against the real mbt_gym market

def git_state(directory):
    """Returns the commit of a git folder and whether it has changes in tracked files, or None."""
    try:
        commit = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        changes = subprocess.run(["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=no"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": commit, "dirty": bool(changes)}
    except (OSError, subprocess.CalledProcessError):
        return None


def load_mbt_gym(directory):
    """Imports mbt_gym from the folder next to the repo. Returns the classes or None."""
    if not (directory / "mbt_gym").is_dir():
        return None
    sys.path.insert(0, str(directory))
    from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent
    from mbt_gym.gym.ModelDynamics import LimitOrderModelDynamics
    from mbt_gym.gym.TradingEnvironment import TradingEnvironment
    from mbt_gym.gym.index_names import CASH_INDEX, INVENTORY_INDEX, ASSET_PRICE_INDEX
    from mbt_gym.rewards.RewardFunctions import CjMmCriterion
    from mbt_gym.stochastic_processes.arrival_models import PoissonArrivalModel
    from mbt_gym.stochastic_processes.fill_probability_models import ExponentialFillFunction
    from mbt_gym.stochastic_processes.midprice_models import BrownianMotionMidpriceModel
    return {"agent": CarteaJaimungalMmAgent, "dynamics": LimitOrderModelDynamics, "env": TradingEnvironment,
            "reward": CjMmCriterion, "arrival": PoissonArrivalModel, "fill": ExponentialFillFunction,
            "midprice": BrownianMotionMidpriceModel, "cash": CASH_INDEX, "inventory": INVENTORY_INDEX,
            "price": ASSET_PRICE_INDEX}


def make_mbt_market(gym_modules, episodes, seed):
    """Builds the market of scripts/check_env.py with the given number of episodes run side by side."""
    g = gym_modules
    midprice = g["midprice"](volatility=VOLATILITY, step_size=DT, num_trajectories=episodes)
    arrival = g["arrival"](intensity=np.array([ARRIVAL_RATE, ARRIVAL_RATE]), step_size=DT, num_trajectories=episodes)
    fill = g["fill"](fill_exponent=FILL_EXPONENT, step_size=DT, num_trajectories=episodes)
    dynamics = g["dynamics"](midprice_model=midprice, arrival_model=arrival, fill_probability_model=fill,
                             num_trajectories=episodes)
    reward = g["reward"](per_step_inventory_aversion=PER_STEP_PENALTY, terminal_inventory_aversion=TERMINAL_PENALTY)
    return g["env"](terminal_time=TERMINAL_TIME, n_steps=N_STEPS, initial_inventory=(-4, 5), model_dynamics=dynamics,
                    max_inventory=N_STEPS, reward_function=reward, normalise_action_space=False,
                    normalise_observation_space=False, normalise_rewards=False, num_trajectories=episodes, seed=seed)


def check_seed(seed):
    """The checks of this script must never use a seed of the held-out test markets."""
    if TEST_SEED_RANGE[0] - CHECK_SEED_STEP <= seed <= TEST_SEED_RANGE[1] + CHECK_SEED_STEP:
        raise ValueError(f"The seed {seed} is too close to the test seeds {TEST_SEED_RANGE}.")
    return seed


def check_mbt_settings(gym_modules):
    """Reads the numbers back from a fresh market object and compares every one of them with the constants of this
    script. Any difference stops the script."""
    market = make_mbt_market(gym_modules, 4, check_seed(CHECK_SEED_BASE))
    dynamics = market.model_dynamics
    found = {
        "terminal_time": market.terminal_time, "n_steps": market.n_steps, "max_inventory": market.max_inventory,
        "initial_inventory": list(market.initial_inventory), "step_size": market.step_size,
        "arrival_intensity": dynamics.arrival_model.intensity.tolist(),
        "fill_exponent": dynamics.fill_probability_model.fill_exponent, "volatility": dynamics.midprice_model.volatility,
        "drift": dynamics.midprice_model.drift,
        "phi": market.reward_function.per_step_inventory_aversion,
        "alpha": market.reward_function.terminal_inventory_aversion,
        "inventory_exponent": market.reward_function.inventory_exponent,
        "action_low": market.action_space.low.tolist(), "action_high": market.action_space.high.tolist(),
        "arrival_probability": float(dynamics.arrival_model.intensity[0] * dynamics.arrival_model.step_size),
        "fill_function": type(dynamics.fill_probability_model).__name__,
        "arrival_model": type(dynamics.arrival_model).__name__,
        "reward_function": type(market.reward_function).__name__,
        "cash_limit": float(market.max_cash),
    }
    expected = {
        "terminal_time": TERMINAL_TIME, "n_steps": N_STEPS, "max_inventory": MAX_INVENTORY, "initial_inventory": [-4, 5],
        "step_size": DT, "arrival_intensity": [ARRIVAL_RATE, ARRIVAL_RATE], "fill_exponent": FILL_EXPONENT,
        "volatility": VOLATILITY, "drift": 0.0, "phi": PER_STEP_PENALTY, "alpha": TERMINAL_PENALTY,
        "inventory_exponent": 2.0, "action_low": [0.0, 0.0], "action_high": [DEPTH_MAX, DEPTH_MAX],
        "arrival_probability": ARRIVAL_PROB, "fill_function": "ExponentialFillFunction",
        "arrival_model": "PoissonArrivalModel", "reward_function": "CjMmCriterion",
    }
    for key, value in expected.items():
        if found[key] != value:
            raise ValueError(f"mbt_gym has {key} = {found[key]}, but this script has {value}.")
    return found


def check_mbt_cj(gym_modules, my_quotes, times):
    """Compares my CJ depths with CarteaJaimungalMmAgent for the inventories -100 to 100 at every step."""
    episodes = 2 * MAX_INVENTORY + 1
    market = make_mbt_market(gym_modules, episodes, check_seed(CHECK_SEED_BASE + CHECK_SEED_STEP))
    agent = gym_modules["agent"](env=market)
    state = np.zeros((episodes, 4))
    state[:, gym_modules["inventory"]] = INVENTORIES
    worst = 0.0
    for k, time_value in enumerate(times):
        state[:, 2] = time_value
        worst = max(worst, float(np.abs(agent.get_action(state) - my_quotes[k]).max()))
    return {"max_abs_difference_all_inventories": worst}


def check_mbt_one_step(gym_modules, episodes=1_000_000):
    """Plays one step of the real market from the inventories -4 to 4, with fixed depths, and compares the frequencies of
    the inventory change (+1, 0, -1) and the mean fill income with the formulas. A model in which the bid and the ask
    cannot fill together, or in which they are not independent, would fail this. It also checks the bounds."""
    g = gym_modules
    results = []
    for number, (bid_depth, ask_depth) in enumerate([(0.3, 1.2), (1.5, 0.0)]):
        market = make_mbt_market(g, episodes, check_seed(CHECK_SEED_BASE + (2 + number) * CHECK_SEED_STEP))
        state = market.reset()
        start = state[:, g["inventory"]].copy()
        next_state, _, _, _ = market.step(np.tile([bid_depth, ask_depth], (episodes, 1)))
        change = next_state[:, g["inventory"]] - start
        income = (next_state[:, g["cash"]] - state[:, g["cash"]]) + state[:, g["price"]] * change
        pb = ARRIVAL_PROB * math.exp(-FILL_EXPONENT * bid_depth)
        pa = ARRIVAL_PROB * math.exp(-FILL_EXPONENT * ask_depth)
        expected = {1: pb * (1 - pa), -1: (1 - pb) * pa, 0: (1 - pb) * (1 - pa) + pb * pa}
        rows = {}
        chi_square = 0.0
        for outcome, probability in expected.items():
            observed = int(np.sum(change == outcome))
            chi_square += (observed - episodes * probability) ** 2 / (episodes * probability)
            rows[str(outcome)] = {"expected": probability, "observed": observed / episodes}
        income_expected = pb * bid_depth + pa * ask_depth
        income_z = (float(income.mean()) - income_expected) / (float(income.std(ddof=1)) / math.sqrt(episodes))
        results.append({"bid_depth": bid_depth, "ask_depth": ask_depth, "inventory_change": rows,
                        "chi_square_2_df": chi_square, "chi_square_p": float(stats.chi2.sf(chi_square, 2)),
                        "income_expected": income_expected, "income_observed": float(income.mean()), "income_z": income_z})
    # At the inventory bounds the fill that leaves the range is removed
    market = make_mbt_market(g, episodes, check_seed(CHECK_SEED_BASE + 4 * CHECK_SEED_STEP))
    boundary = {}
    for bound in (MAX_INVENTORY, -MAX_INVENTORY):
        market.reset()
        market.model_dynamics.state[:, g["inventory"]] = bound
        after, _, _, _ = market.step(np.tile([0.0, 0.0], (episodes, 1)))
        moves = after[:, g["inventory"]] - bound
        boundary[str(bound)] = {"min_change": float(moves.min()), "max_change": float(moves.max()),
                                "share_changed": float(np.mean(moves != 0))}
    if boundary[str(MAX_INVENTORY)]["max_change"] > 0 or boundary[str(-MAX_INVENTORY)]["min_change"] < 0:
        raise ValueError("A fill that leaves the inventory range was not removed at the bound.")
    return {"settings": results, "bounds": boundary}


def play_in_mbt_gym(gym_modules, bid, ask, episodes, seed):
    """Plays one policy with the real market. bid and ask are depth tables of shape (steps, states).
    Returns the cells {start inventory: (episodes, mean, sd)} of the reward, the PnL, the running penalty and the
    terminal penalty, the largest violation of reward = PnL - penalties, and the counts of cash and inventory clipping."""
    g = gym_modules
    market = make_mbt_market(g, episodes, check_seed(seed))
    state = market.reset()
    start = state[:, g["inventory"]].astype(int)
    start_wealth = state[:, g["cash"]] + state[:, g["inventory"]] * state[:, g["price"]]
    total = np.zeros(episodes)
    running = np.zeros(episodes)
    max_abs_cash = 0.0
    cash_events = 0
    inventory_events = 0
    for k in range(N_STEPS):
        index = np.clip(MAX_INVENTORY + state[:, g["inventory"]].astype(int), 0, 2 * MAX_INVENTORY)
        action = np.stack([bid[k][index], ask[k][index]], axis=1)
        state, reward, _, _ = market.step(action)
        total += np.asarray(reward).reshape(-1)
        running += PER_STEP_PENALTY * DT * state[:, g["inventory"]] ** 2
        max_abs_cash = max(max_abs_cash, float(np.abs(state[:, g["cash"]]).max()))
        cash_events += int(np.sum(np.abs(state[:, g["cash"]]) >= market.max_cash))
        inventory_events += int(np.sum(np.abs(state[:, g["inventory"]]) >= market.max_inventory))
    end_wealth = state[:, g["cash"]] + state[:, g["inventory"]] * state[:, g["price"]]
    pnl = end_wealth - start_wealth
    terminal = TERMINAL_PENALTY * state[:, g["inventory"]] ** 2
    identity_gap = float(np.abs(total - (pnl - running - terminal)).max())
    quantities = {"reward": total, "pnl": pnl, "running_penalty": running, "terminal_penalty": terminal}
    cells = {}
    for name, values in quantities.items():
        cells[name] = {inventory: (int(np.sum(start == inventory)), float(values[start == inventory].mean()),
                                   float(values[start == inventory].std(ddof=1))) for inventory in START_INVENTORIES}
    return {"cells": cells, "max_identity_gap": identity_gap, "max_abs_cash": max_abs_cash,
            "cash_limit": float(market.max_cash), "cash_clipping_events": cash_events,
            "inventory_clipping_events": inventory_events}


def components_by_start(policy):
    """Returns the exact PnL and penalties of the undiscounted episode for every start inventory, as arrays over states."""
    result = {name: np.zeros(N_STATES) for name in ["pnl", "running_penalty", "terminal_penalty", "reward"]}
    for inventory in START_INVENTORIES:
        statistics = forward_statistics(policy, point_start(inventory))
        for name in result:
            result[name][MAX_INVENTORY + inventory] = statistics[name]
    return result


# Output helpers

def write_csv(path, rows):
    """Writes a list of dictionaries. The columns are all the keys, in the order in which they first appear."""
    columns = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def figure_measures(bid, ask, cj_bid, cj_ask, dp_bid, dp_ask):
    """The numbers of Figure 3 for one model at t = 0.5 and the inventories -3 to 3 (arrays of length 7).
    The centre is (ask - bid) / 2, the half spread is (bid + ask) / 2, as in the Figure 3 scores of ppo_eval.py."""
    q = np.array(FIGURE_INVENTORIES, dtype=float)
    centre = (ask - bid) / 2
    half_spread = (bid + ask) / 2
    outer = np.abs(q) == 3
    return {
        "mae_vs_cj": float(np.mean(np.concatenate([np.abs(bid - cj_bid), np.abs(ask - cj_ask)]))),
        "mae_vs_dp_gamma_1": float(np.mean(np.concatenate([np.abs(bid - dp_bid), np.abs(ask - dp_ask)]))),
        "spread_at_q0": float(bid[3] + ask[3]),
        "spread_at_abs_q3": float(np.mean((bid + ask)[outer])),
        "mean_spread_over_7": float(np.mean(bid + ask)),
        "centre_slope": float(np.sum(q * centre) / np.sum(q ** 2)),
        "half_spread_slope_on_abs_q": float(np.sum(np.abs(q) * (half_spread - half_spread.mean()))
                                            / np.sum((np.abs(q) - np.abs(q).mean()) ** 2)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Exact dynamic programming reference for the market of the notebook.")
    parser.add_argument("--repo-root", default=str(ROOT), help="the repo root, which holds configs/ and results/raw/")
    parser.add_argument("--attempt-dir", default=None,
                        help="folder of the held-out PPO test. Default: <repo-root>/results/raw/ppo-eval/test/main/attempt-001")
    parser.add_argument("--freeze", default=None, help="Default: <repo-root>/configs/ppo_eval_freeze.json")
    parser.add_argument("--out", default=None, help="folder for the results. Default: <repo-root>/results/raw/dp-reference")
    parser.add_argument("--mbt-gym-dir", default=None, help="the mbt_gym clone. Default: next to the repo root")
    parser.add_argument("--mbt-gym-episodes", type=int, default=100_000,
                        help="episodes played in the real market for each policy. 0 skips the market checks")
    parser.add_argument("--ppo-models", choices=["auto", "require", "skip", "tables"], default="auto",
                        help="auto: query the saved models if they are found and use the saved grid otherwise. "
                             "require: stop if the models cannot be queried. skip: use the saved grid. "
                             "tables: read the saved full policy tables instead of the models")
    parser.add_argument("--ppo-tables", default=None,
                        help="the saved full policy tables for --ppo-models tables. "
                             "Default: <repo-root>/results/raw/dp-reference/ppo_full_policy_tables.npz")
    parser.add_argument("--reference-summary", default=None,
                        help="the summary that records the SHA-256 hash of the saved full policy tables. "
                             "Default: dp_reference_summary.json next to --ppo-tables")
    parser.add_argument("--tables-sha256", default=None,
                        help="the expected SHA-256 hash of the saved full policy tables, if it is not read from a summary")
    return parser.parse_args()


def bucket_summary(contribution, steps):
    """Turns a 4 x 3 matrix of the loss (inventory bucket x time bucket) into dictionaries for the summary."""
    time_names = [name for name, _, _ in TIME_BUCKETS]
    return {
        "total": float(contribution.sum()),
        "by_inventory": {INVENTORY_BUCKETS[i]: float(contribution[i].sum()) for i in range(len(INVENTORY_BUCKETS))},
        "by_time": {time_names[j]: float(contribution[:, j].sum()) for j in range(len(time_names))},
        "cells": {INVENTORY_BUCKETS[i]: {time_names[j]: float(contribution[i, j]) for j in range(len(time_names))}
                  for i in range(len(INVENTORY_BUCKETS))},
        "expected_decision_steps_by_inventory": {INVENTORY_BUCKETS[i]: float(steps[i].sum()) for i in range(len(INVENTORY_BUCKETS))},
        "expected_decision_steps_by_time": {time_names[j]: float(steps[:, j].sum()) for j in range(len(time_names))},
    }


def main():
    args = parse_args()
    start_clock = time.perf_counter()
    repo_root = Path(args.repo_root).resolve()
    attempt = Path(args.attempt_dir) if args.attempt_dir else repo_root / "results" / "raw" / "ppo-eval" / "test" / "main" / "attempt-001"
    freeze_path = Path(args.freeze) if args.freeze else repo_root / "configs" / "ppo_eval_freeze.json"
    if args.out:
        out = Path(args.out)
    elif args.ppo_models == "tables":
        out = repo_root / "results" / "raw" / "dp-reference-recheck"
    else:
        out = repo_root / "results" / "raw" / "dp-reference"
    tables_path = Path(args.ppo_tables) if args.ppo_tables else repo_root / "results" / "raw" / "dp-reference" / "ppo_full_policy_tables.npz"
    summary_path = Path(args.reference_summary) if args.reference_summary else tables_path.parent / "dp_reference_summary.json"
    if args.ppo_models == "tables" and out.resolve() == tables_path.resolve().parent:
        raise ValueError(f"--out {out} is the folder of {tables_path}. Give another --out, so that the saved tables "
                         "and their results are not overwritten.")
    mbt_dir = Path(args.mbt_gym_dir) if args.mbt_gym_dir else repo_root.parent / "mbt_gym"
    out.mkdir(parents=True, exist_ok=True)
    times = decision_times()
    summary = {
        "script": "scripts/dp_reference.py",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "market": {"terminal_time": TERMINAL_TIME, "n_steps": N_STEPS, "dt": DT, "arrival_rate": ARRIVAL_RATE,
                   "fill_exponent": FILL_EXPONENT, "phi": PER_STEP_PENALTY, "alpha": TERMINAL_PENALTY,
                   "max_inventory": MAX_INVENTORY, "start_inventories": START_INVENTORIES, "depth_max": DEPTH_MAX},
        "checks": {},
    }
    checks = summary["checks"]
    checks["attempt_001_provenance"] = verify_attempt_files(attempt, freeze_path)
    print(f"attempt-001 files: {checks['attempt_001_provenance']}")

    # 1. The solution of the Bellman equation, with its certificates
    solutions = {}
    for gamma in GAMMAS:
        begin = time.perf_counter()
        solutions[gamma] = solve_dp(gamma)
        print(f"DP for gamma = {gamma:g} solved in {time.perf_counter() - begin:.2f} s")
    uniform = uniform_start()
    for gamma in GAMMAS:
        solution = solutions[gamma]
        key = f"gamma_{gamma:g}"
        checks[f"symmetry_{key}"] = check_symmetry(solution)
        checks[f"optimality_{key}"] = check_optimality(solution)
        checks[f"boundary_{key}"] = check_boundaries(solution)
        if checks[f"symmetry_{key}"]["max_abs_value_asymmetry"] > SYMMETRY_TOLERANCE:
            raise ValueError(f"The value function for {key} is not symmetric in the inventory.")
        if checks[f"optimality_{key}"]["min_value_minus_best_grid_value"] < -FIXED_POINT_TOLERANCE:
            raise ValueError(f"A grid point beats the DP solution for {key}.")
        if checks[f"boundary_{key}"]["min_value_minus_best_grid_value"] < -FIXED_POINT_TOLERANCE:
            raise ValueError(f"A grid point beats the boundary solution for {key}.")
        print(f"{key}: max rho {solution['max_rho']['value']:.6f} at {solution['max_rho']}, "
              f"KKT {checks[f'optimality_{key}']['max_kkt_residual']:.2e}, "
              f"boundary KKT {checks[f'boundary_{key}']['max_kkt_residual']:.2e}, "
              f"symmetry {checks[f'symmetry_{key}']}")

    # 2. The policies
    cj_raw = cj_quotes(times)
    cj_clipped = np.clip(cj_raw, 0.0, DEPTH_MAX)
    policies = {
        "dp_gamma_1": quote_policy(solutions[1.0]["bid"], solutions[1.0]["ask"]),
        "dp_gamma_0.99": quote_policy(solutions[0.99]["bid"], solutions[0.99]["ask"]),
        "cj_clipped": quote_policy(cj_clipped[:, :, 0], cj_clipped[:, :, 1]),
        "cj_raw": quote_policy(cj_raw[:, :, 0], cj_raw[:, :, 1]),
        "fixed_1": quote_policy(np.ones((N_STEPS, N_STATES)), np.ones((N_STEPS, N_STATES))),
        "random_uniform": random_policy(0.0, DEPTH_MAX),
    }
    window_mask = np.abs(INVENTORIES) <= GRID_LIMIT
    saved_grids = None
    if (attempt / "policy_grid.csv.gz").exists():
        saved_grids, grid_cj_raw, grid_cj_clipped = read_policy_grid(attempt / "policy_grid.csv.gz")
        checks["cj_vs_saved_policy_grid"] = {
            "max_abs_difference_raw": float(np.abs(cj_raw[:, window_mask, :] - grid_cj_raw).max()),
            "max_abs_difference_clipped": float(np.abs(cj_clipped[:, window_mask, :] - grid_cj_clipped).max()),
        }
        if max(checks["cj_vs_saved_policy_grid"].values()) > CJ_TOLERANCE:
            raise ValueError("My CJ depths differ from the CJ depths saved with the PPO test.")
        print(f"CJ depths agree with the saved policy grid: {checks['cj_vs_saved_policy_grid']}")

    full_tables = None
    model_report = None
    table_report = None
    if args.ppo_models == "tables":
        full_tables, table_report = read_committed_policy_tables(
            tables_path, summary_path, args.tables_sha256, args.reference_summary is not None, saved_grids)
    elif args.ppo_models != "skip":
        full_tables, model_report = query_ppo_models(repo_root, freeze_path, saved_grids)
        if full_tables is None:
            if args.ppo_models == "require":
                raise ValueError(f"--ppo-models require was given, but {model_report}.")
            print(f"The PPO models were not queried: {model_report}")
    extrapolated = {policy_id: extend_grid(table) for policy_id, table in saved_grids.items()} if saved_grids else {}
    if table_report is not None:
        ppo_tables, ppo_source = full_tables, "committed_full_tables"
        checks["ppo_models"] = table_report
        print(f"PPO policies: all 201 inventories x 100 times from the saved full policy tables ({table_report['sha256_check']})")
    elif full_tables is not None:
        ppo_tables, ppo_source = full_tables, "full_model_query"
        checks["ppo_models"] = model_report
        print("PPO policies: all 201 inventories x 100 times from the saved models, grid -10 to 10 identical to attempt-001")
    elif extrapolated:
        ppo_tables, ppo_source = extrapolated, "extrapolated_from_attempt_001"
        checks["ppo_models"] = {"not_queried": model_report}
        print("PPO policies: attempt-001 grid -10 to 10 with the quotes at -10 and 10 repeated outside")
    else:
        ppo_tables, ppo_source = {}, "none"
    for policy_id in sorted(ppo_tables):
        policies[policy_id] = quote_policy(ppo_tables[policy_id][:, :, 0], ppo_tables[policy_id][:, :, 1])
    ppo_names = [ppo_id(g, s) for g in (0.99, 1.0) for s in TRAIN_SEEDS if ppo_id(g, s) in ppo_tables]
    summary["ppo_grid_source"] = ppo_source
    if full_tables is not None and table_report is None:
        np.savez_compressed(out / "ppo_full_policy_tables.npz", inventories=INVENTORIES, times=GRID_TIMES,
                            **{name: ppo_tables[name].astype(np.float32) for name in ppo_names})
        summary[TABLES_SHA_KEY] = file_sha256(out / "ppo_full_policy_tables.npz")

    # 3. Exact evaluation of every policy: J_1 and J_0.99 with a uniform start, and the test of ppo_eval.py
    test_cells, test_source = read_test_cells(attempt)
    saved_summary = {}
    if (attempt / "policy_summary.csv").exists():
        saved_summary = {row["policy_id"]: row for row in read_csv_rows(attempt / "policy_summary.csv")}
    test_start = None
    if test_cells is not None:
        test_start = start_from_counts({q: cell[0] for q, cell in test_cells["fixed_1"].items()})
    evaluation_rows = []
    cell_rows = []
    by_start = {1.0: {}, 0.99: {}}
    for name, policy in policies.items():
        for gamma in GAMMAS:
            by_start[gamma][name] = total_by_start(policy, gamma)
        forward = forward_statistics(policy, uniform)
        row = {"policy_id": name,
               "J_1_uniform_start": float(uniform @ by_start[1.0][name]),
               "J_0.99_uniform_start": float(uniform @ by_start[0.99][name]),
               "forward_J_1_check": forward["reward"],
               "exact_pnl": forward["pnl"], "exact_running_penalty": forward["running_penalty"],
               "exact_terminal_penalty": forward["terminal_penalty"],
               "exact_mean_abs_inventory": forward["mean_abs_inventory"],
               "exact_mean_abs_terminal_inventory": forward["mean_abs_terminal_inventory"],
               "occupancy_mean_abs_q_ge_11": forward["occupancy_mean_abs_q_ge_11"],
               "occupancy_max_abs_q_ge_11": forward["occupancy_max_abs_q_ge_11"],
               "expected_steps_abs_q_ge_11": forward["expected_steps_abs_q_ge_11"],
               "probability_ever_abs_q_ge_11": forward["probability_ever_abs_q_ge_11"]}
        if name in ppo_tables:
            row["ppo_grid_source"] = ppo_source
            if full_tables is not None and name in extrapolated:
                other = float(uniform @ total_by_start(quote_policy(extrapolated[name][:, :, 0], extrapolated[name][:, :, 1]), 1.0))
                row["J_1_if_extrapolated_from_attempt_001"] = other
                row["J_1_extrapolation_effect"] = other - row["J_1_uniform_start"]
        if abs(row["J_1_uniform_start"] - row["forward_J_1_check"]) > IDENTITY_TOLERANCE:
            raise ValueError(f"The backward and the forward evaluation of {name} disagree.")
        if abs(forward["mass_total"] - 1.0) > 1e-12:
            raise ValueError(f"The probability of {name} does not add up to 1.")
        if test_cells is not None and name in test_cells:
            comparison, cells = compare_with_sample(by_start[1.0][name], test_cells[name])
            test_forward = forward_statistics(policy, test_start)
            row.update({"exact_J_1_test_starts": comparison["exact_with_test_starts"],
                        "test_mean_reward": comparison["sample_mean"], "difference": comparison["difference"],
                        "standard_error": comparison["standard_error"], "z": comparison["z"],
                        "chi_square_9_cells": comparison["chi_square"], "chi_square_p": comparison["chi_square_p"],
                        "max_abs_cell_z": comparison["max_abs_cell_z"]})
            if name in saved_summary:
                for column, key in [("mean_pnl", "pnl"), ("mean_running_penalty", "running_penalty"),
                                    ("mean_terminal_penalty", "terminal_penalty"),
                                    ("mean_abs_inventory", "mean_abs_inventory"),
                                    ("mean_abs_terminal_inventory", "mean_abs_terminal_inventory")]:
                    row[f"saved_{column}"] = float(saved_summary[name][column])
                    row[f"exact_{column}_test_starts"] = test_forward[key]
            for cell in cells:
                cell_rows.append({"policy_id": name, **cell})
        evaluation_rows.append(row)
    write_csv(out / "policy_evaluation.csv", evaluation_rows)
    if cell_rows:
        write_csv(out / "policy_evaluation_by_start_inventory.csv", cell_rows)
    z_values = [row["z"] for row in evaluation_rows if "z" in row]
    checks["exact_vs_test"] = {
        "policies_compared": len(z_values),
        "z_by_policy": {row["policy_id"]: row["z"] for row in evaluation_rows if "z" in row},
        "max_abs_z": max(abs(z) for z in z_values) if z_values else None,
        "max_abs_cell_z": max(row["max_abs_cell_z"] for row in evaluation_rows if "z" in row) if z_values else None,
        "test_data": test_source}
    if z_values and checks["exact_vs_test"]["max_abs_z"] > 4:
        raise ValueError("An exact expected reward differs from the test mean by more than 4 standard errors.")
    if z_values:
        print(f"exact vs attempt-001 test: {len(z_values)} policies, max |z| = {checks['exact_vs_test']['max_abs_z']:.3f}")

    # The Bellman value of the DP is the evaluation of the DP policy, for both gammas
    dp_value_check = {}
    for gamma in GAMMAS:
        solution = solutions[gamma]
        dp_total = solution["values"][0] + start_constant(INVENTORIES, gamma)
        own = by_start[gamma][f"dp_gamma_{gamma:g}"]
        dp_value_check[f"gamma_{gamma:g}"] = {
            "bellman_value_uniform_start": float(uniform @ dp_total),
            "max_abs_difference_to_policy_evaluation": float(np.abs(dp_total - own).max())}
        if dp_value_check[f"gamma_{gamma:g}"]["max_abs_difference_to_policy_evaluation"] > IDENTITY_TOLERANCE:
            raise ValueError(f"The Bellman value and the evaluation of the DP policy differ for gamma {gamma:g}.")
    checks["bellman_value_equals_policy_evaluation"] = dp_value_check

    # 4. The loss of every policy against the DP, state by state (performance difference lemma)
    regret_names = ["dp_gamma_1", "dp_gamma_0.99", "cj_clipped", "cj_raw", "fixed_1"] + ppo_names
    regret_rows = []
    identity_rows = []
    regret_contributions = {}
    worst_identity = {f"gamma_{g:g}": 0.0 for g in GAMMAS}
    worst_by_start = {f"gamma_{g:g}": {str(q): 0.0 for q in START_INVENTORIES} for g in GAMMAS}
    for gamma in GAMMAS:
        solution = solutions[gamma]
        j_star = float(uniform @ (solution["values"][0] + start_constant(INVENTORIES, gamma)))
        for name in regret_names:
            policy = policies[name]
            decomposition = regret_decomposition(policy["bid"], policy["ask"], solution)
            error = decomposition["identity_error_by_start"]
            if error.max() > REGRET_TOLERANCE:
                raise ValueError(f"The loss of {name} for gamma {gamma:g} is not the sum over the states: error {error.max()}.")
            total_loss = float(decomposition["loss_by_start"].mean())
            j_policy = float(uniform @ by_start[gamma][name])
            if abs((j_star - j_policy) - total_loss) > REGRET_TOLERANCE:
                raise ValueError(f"The total loss of {name} for gamma {gamma:g} differs from J* - J.")
            for number, inventory in enumerate(START_INVENTORIES):
                key = f"gamma_{gamma:g}"
                worst_by_start[key][str(inventory)] = max(worst_by_start[key][str(inventory)], float(error[number]))
                identity_rows.append({"policy_id": name, "evaluation_gamma": gamma, "start_inventory": inventory,
                                      "loss_from_states": float(decomposition["loss_by_start"][number]),
                                      "loss_from_values": float(decomposition["exact_loss_by_start"][number]),
                                      "abs_error": float(error[number])})
            worst_identity[f"gamma_{gamma:g}"] = max(worst_identity[f"gamma_{gamma:g}"], float(error.max()))
            regret_contributions[(name, gamma)] = decomposition
            for i, inventory_name in enumerate(INVENTORY_BUCKETS):
                for j, (time_name, _, _) in enumerate(TIME_BUCKETS):
                    cell = float(decomposition["contribution"][i, j])
                    steps = float(decomposition["expected_steps"][i, j])
                    regret_rows.append({
                        "policy_id": name, "evaluation_gamma": gamma, "row_type": "cell",
                        "inventory_bucket": inventory_name, "time_bucket": time_name, "regret_contribution": cell,
                        "expected_decision_steps": steps, "regret_per_expected_step": cell / steps if steps > 0 else 0.0,
                        "share_of_policy_regret": cell / total_loss if abs(total_loss) > 1e-12 else 0.0,
                        "ppo_grid_source": ppo_source if name in ppo_tables else ""})
            regret_rows.append({
                "policy_id": name, "evaluation_gamma": gamma, "row_type": "total", "inventory_bucket": "all",
                "time_bucket": "all", "regret_contribution": total_loss, "expected_decision_steps": float(N_STEPS),
                "regret_per_expected_step": total_loss / N_STEPS, "share_of_policy_regret": 1.0 if abs(total_loss) > 1e-12 else 0.0,
                "j_star": j_star, "j_policy": j_policy, "max_identity_error_over_starts": float(error.max()),
                "ppo_grid_source": ppo_source if name in ppo_tables else ""})
    write_csv(out / "bellman_regret_decomposition.csv", regret_rows)
    write_csv(out / "bellman_regret_identity_by_start.csv", identity_rows)
    checks["performance_difference_lemma"] = {"tolerance": REGRET_TOLERANCE, "max_abs_error": worst_identity,
                                              "max_abs_error_by_start_inventory": worst_by_start,
                                              "policies": regret_names}
    print(f"performance difference identity, max error: {worst_identity}")
    regret_summary = {"units": "expected reward lost against the DP of the same gamma, uniform start -4 to 4",
                      "ppo_grid_source": ppo_source,
                      "inventory_buckets": INVENTORY_BUCKETS, "time_buckets": [name for name, _, _ in TIME_BUCKETS]}
    for gamma in GAMMAS:
        block = {}
        for group_gamma in (0.99, 1.0):
            members = [ppo_id(group_gamma, s) for s in TRAIN_SEEDS if ppo_id(group_gamma, s) in ppo_tables]
            if members:
                matrix = np.mean([regret_contributions[(m, gamma)]["contribution"] for m in members], axis=0)
                steps = np.mean([regret_contributions[(m, gamma)]["expected_steps"] for m in members], axis=0)
                block[f"ppo_gamma_{group_gamma:g}_mean_of_5_seeds"] = bucket_summary(matrix, steps)
        for name in ("cj_clipped", "dp_gamma_0.99"):
            block[name] = bucket_summary(regret_contributions[(name, gamma)]["contribution"],
                                         regret_contributions[(name, gamma)]["expected_steps"])
        regret_summary[f"evaluation_gamma_{gamma:g}"] = block
    summary["bellman_regret"] = regret_summary

    # 5. The static benchmark: the gamma = 1 DP quotes of one time, played at every time
    curve = static_dp_curve(solutions[1.0], uniform)
    j_dp = float(uniform @ by_start[1.0]["dp_gamma_1"])
    write_csv(out / "static_dp_curve.csv", [{"t_freeze_index": k, "t_freeze": float(times[k]), "J_1": float(curve[k]),
                                             "loss_vs_time_dependent_dp": j_dp - float(curve[k])} for k in range(N_STEPS)])
    best = int(np.argmax(curve))
    summary["static_dp_curve"] = {
        "j_dp_time_dependent": j_dp, "t_freeze_0.50_J_1": float(curve[FIGURE_STEP]),
        "t_freeze_0.50_loss": j_dp - float(curve[FIGURE_STEP]), "best_t_freeze": float(times[best]),
        "best_t_freeze_J_1": float(curve[best]), "minimum_loss_from_time_invariance": j_dp - float(curve[best]),
        "minimum_loss_from_time_invariance_meaning": (
            "the smallest gap to the dynamic DP among the 100 frozen-time DP slices; an upper bound on the minimum "
            "unavoidable loss of any time-invariant inventory policy, which could do better than these slices"),
        "t_freeze_0.00_J_1": float(curve[0]), "t_freeze_0.99_J_1": float(curve[-1])}
    print(f"static DP curve: {summary['static_dp_curve']}")

    # 6. The checks against the real mbt_gym market
    gym_modules = None
    if args.mbt_gym_episodes > 0:
        gym_modules = load_mbt_gym(mbt_dir)
        if gym_modules is None:
            print(f"mbt_gym was not found at {mbt_dir}. The checks against the real market are skipped.")
    market_rows = []
    if gym_modules is not None:
        begin = time.perf_counter()
        state_of_repo = git_state(mbt_dir)
        checks["mbt_gym_git"] = state_of_repo
        if state_of_repo is not None and not state_of_repo["commit"].startswith(MBT_GYM_COMMIT):
            raise ValueError(f"mbt_gym is at commit {state_of_repo['commit']}, but this script was written for {MBT_GYM_COMMIT}.")
        checks["mbt_gym_settings"] = check_mbt_settings(gym_modules)
        checks["mbt_gym_cj"] = check_mbt_cj(gym_modules, cj_raw, times)
        if checks["mbt_gym_cj"]["max_abs_difference_all_inventories"] > CJ_TOLERANCE:
            raise ValueError("My CJ depths differ from CarteaJaimungalMmAgent.")
        checks["mbt_gym_one_step"] = check_mbt_one_step(gym_modules)
        cash_events = inventory_events = 0
        max_cash = identity_gap = 0.0
        components = []
        for number, name in enumerate(["dp_gamma_1", "dp_gamma_0.99", "cj_clipped", "cj_raw", "fixed_1"]):
            policy = policies[name]
            seed = CHECK_SEED_BASE + (10 + number) * CHECK_SEED_STEP
            played = play_in_mbt_gym(gym_modules, policy["bid"], policy["ask"], args.mbt_gym_episodes, seed)
            cash_events += played["cash_clipping_events"]
            inventory_events += played["inventory_clipping_events"]
            max_cash = max(max_cash, played["max_abs_cash"])
            identity_gap = max(identity_gap, played["max_identity_gap"])
            exact_parts = components_by_start(policy)
            exact_parts["reward"] = by_start[1.0][name]
            for part in ["reward", "pnl", "running_penalty", "terminal_penalty"]:
                comparison, _ = compare_with_sample(exact_parts[part], played["cells"][part])
                components.append({"policy_id": name, "quantity": part, "seed": seed, "episodes": comparison["episodes"],
                                   "exact": comparison["exact_with_test_starts"], "mbt_gym_mean": comparison["sample_mean"],
                                   "difference": comparison["difference"], "standard_error": comparison["standard_error"],
                                   "z": comparison["z"]})
            market_rows.append(next(row for row in components if row["policy_id"] == name and row["quantity"] == "reward"))
        write_csv(out / "mbt_gym_check.csv", components)
        checks["mbt_gym_play"] = {
            "episodes_per_policy": args.mbt_gym_episodes, "seeds": [CHECK_SEED_BASE + (10 + n) * CHECK_SEED_STEP for n in range(5)],
            "test_seeds_avoided": list(TEST_SEED_RANGE), "rows": components,
            "max_abs_z_reward": max(abs(row["z"]) for row in components if row["quantity"] == "reward"),
            "max_abs_z_all_quantities": max(abs(row["z"]) for row in components),
            "reward_equals_pnl_minus_penalties_max_gap": identity_gap,
            "cash_clipping_events": cash_events, "inventory_bound_events": inventory_events,
            "max_abs_cash_seen": max_cash, "cash_limit_X_max": checks["mbt_gym_settings"]["cash_limit"],
            "assumption": "the exact evaluation ignores the cash clip at X_max = n_steps * max_stock_price; it holds if no episode reaches it"}
        if cash_events != 0:
            raise ValueError(f"The market clipped the cash {cash_events} times. The exact evaluation ignores the cash limit.")
        if identity_gap > IDENTITY_TOLERANCE:
            raise ValueError(f"The reward differs from PnL minus the penalties by {identity_gap} in the real market.")
        print(f"checks against the real market took {time.perf_counter() - begin:.1f} s: cash clipping events {cash_events}, "
              f"max |cash| {max_cash:.1f} of {checks['mbt_gym_play']['cash_limit_X_max']:.0f}, "
              f"max |z| of the rewards {checks['mbt_gym_play']['max_abs_z_reward']:.2f}")

    # 7. Value function and policy grid of the DP, for the inventories -10 to 10
    grid_rows = []
    window = range(MAX_INVENTORY - GRID_LIMIT, MAX_INVENTORY + GRID_LIMIT + 1)
    for gamma in GAMMAS:
        solution = solutions[gamma]
        for k in range(N_STEPS):
            for i in window:
                grid_rows.append({
                    "gamma": gamma, "time_index": k, "time": float(times[k]), "inventory": int(INVENTORIES[i]),
                    "value": float(solution["values"][k, i]), "bid_depth": float(solution["bid"][k, i]),
                    "ask_depth": float(solution["ask"][k, i]),
                    "cj_clipped_bid": float(cj_clipped[k, i, 0]), "cj_clipped_ask": float(cj_clipped[k, i, 1]),
                    "cj_raw_bid": float(cj_raw[k, i, 0]), "cj_raw_ask": float(cj_raw[k, i, 1])})
    write_csv(out / "dp_policy_grid.csv", grid_rows)
    summary["dp_value_by_start_inventory"] = [
        {"start_inventory": q, "J_1_dp": float(by_start[1.0]["dp_gamma_1"][MAX_INVENTORY + q]),
         "J_1_dp_gamma_0.99_policy": float(by_start[1.0]["dp_gamma_0.99"][MAX_INVENTORY + q]),
         "J_1_cj_clipped": float(by_start[1.0]["cj_clipped"][MAX_INVENTORY + q])} for q in START_INVENTORIES]

    # 8. Figure 3: the quotes at t = 0.5 for the inventories -3 to 3
    figure_index = [MAX_INVENTORY + q for q in FIGURE_INVENTORIES]
    quotes = {
        "dp_gamma_1": (solutions[1.0]["bid"][FIGURE_STEP, figure_index], solutions[1.0]["ask"][FIGURE_STEP, figure_index]),
        "dp_gamma_0.99": (solutions[0.99]["bid"][FIGURE_STEP, figure_index], solutions[0.99]["ask"][FIGURE_STEP, figure_index]),
        "cj_clipped": (cj_clipped[FIGURE_STEP, figure_index, 0], cj_clipped[FIGURE_STEP, figure_index, 1]),
    }
    cj_bid, cj_ask = quotes["cj_clipped"]
    dp_bid, dp_ask = quotes["dp_gamma_1"]
    measures = {}
    ppo_measures = {}
    for gamma in (0.99, 1.0):
        members = [pid for pid in ppo_names if pid.startswith(f"ppo_g{gamma:g}_")]
        if not members:
            continue
        tables = np.array([ppo_tables[pid][FIGURE_STEP, figure_index] for pid in members])
        quotes[f"ppo_gamma_{gamma:g}_mean"] = (tables[:, :, 0].mean(axis=0), tables[:, :, 1].mean(axis=0))
        per_seed = [figure_measures(t[:, 0], t[:, 1], cj_bid, cj_ask, dp_bid, dp_ask) for t in tables]
        ppo_measures[f"gamma_{gamma:g}"] = {
            key: {"mean": float(np.mean([m[key] for m in per_seed])), "sd": float(np.std([m[key] for m in per_seed], ddof=1))}
            for key in per_seed[0]}
    for name, (bid, ask) in quotes.items():
        measures[name] = figure_measures(bid, ask, cj_bid, cj_ask, dp_bid, dp_ask)
    figure_rows = []
    for index, inventory in enumerate(FIGURE_INVENTORIES):
        row = {"time": float(times[FIGURE_STEP]), "inventory": inventory}
        for name, (bid, ask) in quotes.items():
            row[f"{name}_bid"] = float(bid[index])
            row[f"{name}_ask"] = float(ask[index])
        figure_rows.append(row)
    write_csv(out / "figure3_dp_quotes.csv", figure_rows)
    if (attempt / "figure3_scores.csv").exists() and ppo_names:
        saved_mae = {row["policy_id"]: float(row["mae"]) for row in read_csv_rows(attempt / "figure3_scores.csv")}
        gap = max(abs(saved_mae[pid] - figure_measures(ppo_tables[pid][FIGURE_STEP, figure_index, 0],
                                                       ppo_tables[pid][FIGURE_STEP, figure_index, 1],
                                                       cj_bid, cj_ask, dp_bid, dp_ask)["mae_vs_cj"])
                  for pid in saved_mae if pid in ppo_tables)
        checks["figure3_mae_vs_saved"] = {"max_abs_difference": float(gap)}
    window_array = np.array(list(window))
    inside_difference = np.abs(solutions[1.0]["bid"][:, window_array] - cj_clipped[:, window_array, 0])
    summary["dp_vs_cj_clipped_grid"] = {
        "mean_abs_bid_difference_inventories_-10_to_10": float(inside_difference.mean()),
        "max_abs_bid_difference_inventories_-10_to_10": float(inside_difference.max())}
    profile = []
    for k in range(0, N_STEPS, 5):
        row = {"time": float(times[k])}
        for q in (0, 3):
            i = MAX_INVENTORY + q
            row[f"q{q}_dp_spread"] = float(solutions[1.0]["bid"][k, i] + solutions[1.0]["ask"][k, i])
            row[f"q{q}_cj_clipped_spread"] = float(cj_clipped[k, i, 0] + cj_clipped[k, i, 1])
        profile.append(row)
    write_csv(out / "spread_profile_dp_vs_cj.csv", profile)
    summary["figure3_quotes_t0.5"] = {
        "inventories": FIGURE_INVENTORIES,
        "quotes": {name: {"bid": b.tolist(), "ask": a.tolist()} for name, (b, a) in quotes.items()},
        "measures": measures, "ppo_measures_over_seeds": ppo_measures}

    # Summary
    summary["expected_reward"] = {row["policy_id"]: {k: v for k, v in row.items() if k != "policy_id"} for row in evaluation_rows}
    exact = {row["policy_id"]: row for row in evaluation_rows}
    gaps = {"J_1_dp_gamma_1": exact["dp_gamma_1"]["J_1_uniform_start"], "J_1_cj_clipped": exact["cj_clipped"]["J_1_uniform_start"],
            "J_1_dp_minus_cj_clipped": exact["dp_gamma_1"]["J_1_uniform_start"] - exact["cj_clipped"]["J_1_uniform_start"],
            "J_0.99_dp_gamma_0.99": exact["dp_gamma_0.99"]["J_0.99_uniform_start"]}
    for gamma in (0.99, 1.0):
        members = [pid for pid in ppo_names if pid.startswith(f"ppo_g{gamma:g}_")]
        if members:
            for horizon in ("J_1", "J_0.99"):
                mean_ppo = float(np.mean([exact[pid][f"{horizon}_uniform_start"] for pid in members]))
                dp_name = "dp_gamma_1" if horizon == "J_1" else "dp_gamma_0.99"
                gaps[f"{horizon}_ppo_gamma_{gamma:g}_mean"] = mean_ppo
                gaps[f"{horizon}_dp_minus_ppo_gamma_{gamma:g}_mean"] = exact[dp_name][f"{horizon}_uniform_start"] - mean_ppo
    summary["gaps_uniform_start"] = gaps
    summary["test_source"] = test_source
    summary["runtime_seconds"] = round(time.perf_counter() - start_clock, 1)
    write_json(out / "dp_reference_summary.json", summary)

    print()
    print(f"{'policy':<22}{'J_1':>10}{'J_0.99':>10}{'exact(test q0)':>15}{'test mean':>11}{'SE':>8}{'z':>7}")
    for row in evaluation_rows:
        line = f"{row['policy_id']:<22}{row['J_1_uniform_start']:>10.5f}{row['J_0.99_uniform_start']:>10.5f}"
        if "test_mean_reward" in row:
            line += f"{row['exact_J_1_test_starts']:>15.5f}{row['test_mean_reward']:>11.4f}{row['standard_error']:>8.4f}{row['z']:>7.2f}"
        print(line)
    print(f"saved in {out}   total {summary['runtime_seconds']} s   PPO grid source: {ppo_source}")


if __name__ == "__main__":
    main()
