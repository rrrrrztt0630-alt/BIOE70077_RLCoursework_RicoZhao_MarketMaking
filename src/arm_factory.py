# This module builds the four arms of Stage 3 for one seed. Run its tests from the repo root:
#   python src/arm_factory.py
#
# The four arms differ only in the action map and the policy class.
#   Arm A: the plain MlpPolicy of Stage 2 on the depths [0, h]. It is Stage 2 itself.
#   Arm B: the plain MlpPolicy on the latent actions (u, v) of BoundedSpreadCentreVecWrapper.
#   Arm C: BidAskReflectionPolicy on the depths [0, h].
#   Arm D: SpreadCentreReflectionPolicy on the latent actions (u, v).
# The market, the wrappers of the notebook, VecMonitor and every PPO setting are those of scripts/ppo_train.py.
# Stage 3 uses gamma 0.99, the default of Stage 2.
# I take make_market, the market checks, the network size and the PPO settings of Stage 2 from scripts/ppo_train.py.
# I do not change scripts/ppo_train.py. The tests below compare the factory with its make_model.
#
# Seeds. One seed sets the market and PPO, as in Stage 2. PPO(seed=s) calls env.seed(s) through every wrapper.
# Every seed is checked against the seed registry of src/seed_registry.py for the role of the run.
# The roles stage3_training and stage3_extension are the main runs. stage3_development is for development runs.
# stage2_parity lets Arm A reuse a Stage 2 training seed, such as 1000, only to compare it with Stage 2.
# The main runs refuse every Stage 2 seed.
#
# Matched start (Plan.md). PPO(seed=s) reseeds the global generators of Python, numpy and torch and then builds
# the policy. So the four arms draw the same initial weights for the same seed.
# For Arms B, C and D I first build the Arm A policy of the same seed directly, without PPO and without a market.
# This happens while the global generators are saved, and they are put back afterwards.
# Then I build the PPO of the arm itself last, with the seed.
# Before I copy anything, every actor and critic tensor of the arm must already equal the Arm A tensor bit for bit.
# So the copy cannot hide a different initialisation. Then I copy the Arm A tensors.
# After the construction the global generators must be in the state that the Arm A policy left them in.
# So the extra policy moves no random number of the training.
# Arm A is built directly with its seed. It never gets an extra policy, an extra market or an extra draw.
#
# Calibration. Arms B and D can get the calibrated start (b_u, log_std_u, log_std_v).
# The output bias becomes (b_u, 0) and the log standard deviations become (log_std_u, log_std_v).
# Nothing else changes. The main runs of B and D refuse to start without a frozen calibration.
# Arms A and C refuse a calibration, because they keep the start of Stage 2.
#
# Training threads. torch must use one thread before any policy is built.
# The thread count changes even the initial weights, so build_arm sets it and checks it.
#
# Checks. build_arm and validate_arm_model also check the live objects.
# These are the number of trajectories, the frozen market settings, the PPO settings and their schedules,
# the seed of the model, the rollout buffer, the Adam settings and the Adam state.
# After the calibration only action_net.bias and log_std may differ from the Arm A start.
# The seed registry is rebuilt from Module 1 and compared with configs/seed_registry.json.
# The check of the calibration hash is only a check of its format here. The file itself is checked later.
#
# The tests at the bottom need the market of scripts/check_env.py and mbt_gym.

import copy
import dataclasses
import hashlib
import inspect
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if __name__ == "__main__":
    # The thread variables must be set before numpy and torch are imported.
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    # As a script, Python puts the folder src itself first on sys.path.
    # Then the modules of src could be imported twice, so that folder is taken off the path.
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

import gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import get_schedule_fn, set_random_seed
from stable_baselines3.common.vec_env import VecMonitor

from src.action_maps import (
    BoundedSpreadCentreVecWrapper,
    H,
    check_latent_space,
    execution_quotes,
    has_vec_normalize,
    latent_space,
    read_depth_bound,
)
from src.seed_registry import build_registry, check_registry, load_check_env
from src.symmetric_policy import (
    ARM_POLICY_CLASSES,
    BidAskReflectionPolicy,
    SpreadCentreReflectionPolicy,
    check_observation_space,
    deterministic_quotes,
    log_std_problem,
    validate_loaded_policy,
)

# load_check_env puts scripts on sys.path and mbt_gym with it, so ppo_train and mbt_gym can be imported after it.
check_env = load_check_env()
import ppo_train  # noqa: E402
from mbt_gym.gym.StableBaselinesTradingEnvironment import StableBaselinesTradingEnvironment  # noqa: E402
from mbt_gym.gym.TradingEnvironment import TradingEnvironment  # noqa: E402
from mbt_gym.gym.index_names import ASSET_PRICE_INDEX  # noqa: E402
from mbt_gym.gym.index_names import INVENTORY_INDEX as MARKET_INVENTORY_INDEX  # noqa: E402
from mbt_gym.gym.index_names import TIME_INDEX as MARKET_TIME_INDEX  # noqa: E402
from mbt_gym.gym.wrappers import ReduceStateSizeWrapper  # noqa: E402

ARMS = ("A", "B", "C", "D")
N_EPISODES = check_env.N_EPISODES
REGISTRY_FILE = ROOT / "configs" / "seed_registry.json"
LATENT_ARMS = ("B", "D")
GAMMA = ppo_train.DEFAULT_GAMMA
LEARNING_RATE = 3e-4

# Every PPO setting. The first four are the ones that make_model of scripts/ppo_train.py sets.
# Stage 2 kept all the others at the defaults of stable-baselines3 1.6.2. I write them out here,
# and check_ppo_defaults checks that each one is still that default, so writing them changes nothing.
STAGE2_SETTINGS = {
    "n_steps": ppo_train.PPO_N_STEPS,
    "batch_size": ppo_train.PPO_BATCH_SIZE,
    "n_epochs": ppo_train.PPO_N_EPOCHS,
    "gamma": GAMMA,
}
DEFAULT_SETTINGS = {
    "learning_rate": LEARNING_RATE,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "clip_range_vf": None,
    "normalize_advantage": True,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "use_sde": False,
    "sde_sample_freq": -1,
    "target_kl": None,
    "verbose": 0,
}

# The settings of the live Adam optimizer. Module 3 checks the keywords that build it. These are the values it holds.
ADAM_SETTINGS = {"lr": LEARNING_RATE, "eps": 1e-5, "betas": (0.9, 0.999), "weight_decay": 0, "amsgrad": False}
# The only tensors that the calibration may change.
CALIBRATED_NAMES = ("action_net.bias", "log_std")

# The parameters of one arm. The actor is the two hidden layers and the output head, the critic its own layers.
ACTOR_WEIGHTS = 67_074
CRITIC_WEIGHTS = 66_817
# The tensors of a policy that the optimizer holds: log_std, four actor layers, four critic layers and two heads.
POLICY_TENSORS = 13
LOG_STD_WEIGHTS = {"A": 2, "B": 2, "C": 1, "D": 2}

# The roles of the factory and the roles of the seed registry they read their seeds from.
PRODUCTION_ROLES = ("stage3_training", "stage3_extension")
PARITY_ROLE = "stage2_parity"
DEVELOPMENT_ROLE = "stage3_development"
CALIBRATION_ROLE = "stage3_calibration"
BUILD_ROLES = PRODUCTION_ROLES + (DEVELOPMENT_ROLE, PARITY_ROLE)
START_POLICY_ROLES = BUILD_ROLES + (CALIBRATION_ROLE,)

# Recorded Stage 2 hashes of Arm A, seed 1000, gamma 0.99, one torch thread, on my Windows laptop.
# Step 0 is in results/raw/ppo-train-g0.99-seed1000.
# The 100,000 step hash is from results/raw/ppo-train-g0.99-seed1000-quick, whose first chunk has 100,000 steps.
# That run also evaluated the development market at step 0, but it saves and restores the random generators.
# The initial weights differ between machines, so every machine also compares with a fresh Stage 2 run.
# The recorded hashes are required on the laptop, with the flag --require-laptop-hashes.
# On another machine they are only checked if the step 0 hash is the recorded one.
LAPTOP_PARITY_SEED = 1000
LAPTOP_STEP0_HASH = "9ccdedd938a8ef00f44e9611c21ac6433b2a97ff24d46b4cdff509fca67d6a00"
LAPTOP_100K_HASH = "55d7643bcb8053ac71451a9a67bba0984abbe552e547a334f6ea064ba7817eb8"


@dataclasses.dataclass(frozen=True)
class StartCalibration:
    """The calibrated start of Arms B and D. The output bias is (b_u, 0).
    source_sha256 is the SHA-256 of the frozen calibration file. The main runs need it."""

    b_u: float
    log_std_u: float
    log_std_v: float
    source_sha256: str = ""

    def output_bias(self):
        return np.array([self.b_u, 0.0], dtype=np.float64)

    def log_std(self):
        return np.array([self.log_std_u, self.log_std_v], dtype=np.float64)


@dataclasses.dataclass
class ArmBundle:
    """Everything build_arm made for one arm and one seed."""

    arm: str
    seed: int
    role: str
    registry_role: str
    model: PPO
    env: VecMonitor
    market: TradingEnvironment
    wrapper: object
    raw_step0_hash: str
    step0_hash: str
    calibration: object
    calibration_applied: bool
    parameter_counts: dict
    rng_fingerprint: str
    torch_threads: int
    chain: list


# Seeds and roles

_REGISTRY = {}


def check_registry_file(seeds, path):
    """Stops unless the roles and seeds of the registry built from Module 1 are those of the committed JSON file.
    A later change of seed_registry.py would otherwise change the allowed seeds without notice."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"The seed registry file {path} is missing. Write it with src/seed_registry.py.")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = {entry["role"]: tuple(entry["seeds"]) for entry in data["roles"]}
    if set(recorded) != set(seeds):
        raise ValueError(f"The roles of {Path(path).name} differ from the registry: "
                         f"{sorted(set(recorded) ^ set(seeds))}.")
    for name, values in seeds.items():
        if recorded[name] != values:
            raise ValueError(f"The seeds of the role {name} in {Path(path).name} differ from the registry.")


def registry_seeds():
    """Returns the seeds of every role of the seed registry as a read-only mapping of tuples.
    The registry is built, checked for overlaps and compared with its JSON file once per process."""
    if "seeds" not in _REGISTRY:
        roles = build_registry()
        check_registry(roles, check_env.market_seeds)
        seeds = {entry["role"]: tuple(entry["seeds"]) for entry in roles}
        check_registry_file(seeds, REGISTRY_FILE)
        _REGISTRY["seeds"] = MappingProxyType(seeds)
    return _REGISTRY["seeds"]


def registry_role_of(arm, role):
    """Returns the name of the registry role that holds the seeds of a factory role."""
    if role == "stage3_training":
        return f"stage3_training_arm_{arm}"
    if role == "stage3_extension":
        return f"stage3_extension_arm_{arm}"
    if role == DEVELOPMENT_ROLE:
        return "stage3_development"
    if role == PARITY_ROLE:
        return "stage2_training"
    if role == CALIBRATION_ROLE:
        return "stage3_calibration_initialisations"
    raise ValueError(f"The role {role!r} is unknown. It must be one of {list(START_POLICY_ROLES)}.")


def check_arm(arm):
    if arm not in ARMS:
        raise ValueError(f"The arm {arm!r} is unknown. It must be one of {list(ARMS)}.")


def check_seed(arm, seed, role, allowed_roles=BUILD_ROLES):
    """Stops unless the seed is registered for the role. Returns the name of the registry role.
    The parity role is only for Arm A. The main runs refuse every Stage 2 seed, also if a registry had it."""
    check_arm(arm)
    if role not in allowed_roles:
        raise ValueError(f"The role {role!r} cannot be used here. It must be one of {list(allowed_roles)}.")
    # The market ignores the seed 0, so a seed must be positive.
    if type(seed) is not int or seed <= 0:
        raise ValueError(f"The seed {seed!r} must be a positive int.")
    if role == PARITY_ROLE and arm != "A":
        raise ValueError(f"The role {PARITY_ROLE} only compares Arm A with Stage 2. Arm {arm} cannot use it.")
    seeds = registry_seeds()
    name = registry_role_of(arm, role)
    if seed not in seeds[name]:
        raise ValueError(f"The seed {seed:,} is not registered for the role {role} (registry role {name}).")
    if role in PRODUCTION_ROLES and seed in seeds["stage2_training"]:
        raise ValueError(f"The seed {seed:,} is a Stage 2 training seed. A main run of Stage 3 must not use it.")
    return name


# Calibration

def check_calibration(calibration):
    """Returns the calibration as a StartCalibration after checking its values.
    A dict must have exactly the keys b_u, log_std_u and log_std_v, and may have source_sha256.
    The values must be finite in float64 and in float32, and the log standard deviations must give a usable Gaussian."""
    if isinstance(calibration, dict):
        required = {"b_u", "log_std_u", "log_std_v"}
        keys = set(calibration)
        if not required <= keys or not keys <= required | {"source_sha256"}:
            raise ValueError(f"The calibration has the keys {sorted(keys)}. It needs exactly {sorted(required)}, "
                             "and source_sha256 may be added.")
        calibration = StartCalibration(**calibration)
    if not isinstance(calibration, StartCalibration):
        raise TypeError(f"The calibration is a {type(calibration).__name__}. It must be a StartCalibration or a dict.")
    for name in ("b_u", "log_std_u", "log_std_v"):
        value = getattr(calibration, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"The calibration value {name} is a {type(value).__name__}. It must be a number.")
        try:
            with np.errstate(over="ignore"):
                finite = math.isfinite(value) and bool(np.isfinite(np.float32(value)))
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"The calibration value {name} = {value} is not finite in float64 and float32.")
    problem = log_std_problem(torch.as_tensor(calibration.log_std(), dtype=torch.float32))
    if problem is not None:
        raise ValueError(f"The calibrated log standard deviations cannot be used. {problem}")
    if not isinstance(calibration.source_sha256, str):
        raise TypeError("The source_sha256 of the calibration must be a string.")
    return calibration


def is_sha256(text):
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def check_calibration_request(arm, role, calibration):
    """Returns the checked calibration of a build, or None.
    Arms A and C refuse a calibration. The main runs of B and D need one with the SHA-256 of its frozen file.
    Here the SHA-256 is only checked for its format. The calibration module checks it against the file."""
    if calibration is None:
        if arm in LATENT_ARMS and role in PRODUCTION_ROLES:
            raise ValueError(f"A main run of Arm {arm} needs the frozen calibration. It refuses to start without it.")
        return None
    if arm not in LATENT_ARMS:
        raise ValueError(f"Arm {arm} keeps the Stage 2 start, so it refuses a calibration.")
    calibration = check_calibration(calibration)
    if role in PRODUCTION_ROLES and not is_sha256(calibration.source_sha256):
        raise ValueError(f"A main run of Arm {arm} needs the SHA-256 of the frozen calibration file in source_sha256.")
    return calibration


def float32_bits(values):
    """Returns the float32 values as unsigned ints, so two values can be compared bit for bit (0.0 and -0.0 differ)."""
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def apply_calibration(policy, arm, calibration):
    """Sets the output bias to (b_u, 0) and the log standard deviations to (log_std_u, log_std_v), in place.
    It is only for the start, before the first update, so the Adam state must be empty.
    Arm D uses the helpers of src/symmetric_policy.py. Arm B is the plain policy, so I do the same steps here.
    Afterwards the stored float32 bits must be exactly the float32 values of the calibration."""
    calibration = check_calibration(calibration)
    if arm not in LATENT_ARMS:
        raise ValueError(f"Arm {arm} keeps the Stage 2 start, so it refuses a calibration.")
    if len(policy.optimizer.state) != 0:
        raise RuntimeError("The optimizer already has Adam state. The calibration is only for the start.")
    check_latent_space(policy.action_space)
    bias = calibration.output_bias()
    log_std = calibration.log_std()
    if arm == "D":
        if type(policy) is not SpreadCentreReflectionPolicy:
            raise TypeError(f"Arm D needs SpreadCentreReflectionPolicy, not {type(policy).__name__}.")
        policy.set_output_bias(bias)
        policy.set_log_std(log_std)
    else:
        if type(policy) is not ActorCriticPolicy:
            raise TypeError(f"Arm B needs the plain ActorCriticPolicy, not {type(policy).__name__}.")
        new_bias = torch.as_tensor(bias, dtype=policy.action_net.bias.dtype)
        new_log_std = torch.as_tensor(log_std, dtype=policy.log_std.dtype)
        if new_bias.shape != policy.action_net.bias.shape or new_log_std.shape != policy.log_std.shape:
            raise ValueError("The calibration does not have the shape of the output bias and the log_std of Arm B.")
        with torch.no_grad():
            policy.action_net.bias.copy_(new_bias)
            policy.log_std.copy_(new_log_std)
    stored_bias = policy.action_net.bias.detach().cpu().numpy()
    stored_log_std = policy.log_std.detach().cpu().numpy()
    if not np.array_equal(float32_bits(stored_bias), float32_bits(bias)):
        raise ValueError(f"The stored output bias {stored_bias.tolist()} is not the float32 calibration "
                         f"{bias.tolist()}.")
    if not np.array_equal(float32_bits(stored_log_std), float32_bits(log_std)):
        raise ValueError(f"The stored log_std {stored_log_std.tolist()} is not the float32 calibration.")
    return calibration


# Global random generators and hashes

def global_rng_states():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_global_rng(states):
    python_state, numpy_state, torch_state = states
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)


class preserved_global_rng:
    """Saves the global generators of Python, numpy and torch and puts them back at the end, also after an error."""

    def __enter__(self):
        self.states = global_rng_states()
        return self

    def __exit__(self, *details):
        restore_global_rng(self.states)
        return False


def rng_fingerprint():
    """Returns a SHA-256 of the states of the global generators of Python, numpy and torch."""
    digest = hashlib.sha256()
    digest.update(repr(random.getstate()).encode())
    name, keys, position, has_gauss, cached = np.random.get_state()
    digest.update(name.encode())
    digest.update(np.asarray(keys).tobytes())
    digest.update(repr((int(position), int(has_gauss), float(cached))).encode())
    digest.update(torch.get_rng_state().numpy().tobytes())
    return digest.hexdigest()


def market_streams(market):
    """Returns the states of the generator of the start inventories and of the three stochastic processes."""
    states = {"initial_inventory": market.rng.bit_generator.state}
    for name, process in market.stochastic_processes.items():
        states[name] = process.rng.bit_generator.state
    return states


def fresh_streams(seed):
    """Returns the generator states that market.seed(seed) gives, from market_seeds of scripts/check_env.py."""
    return {name: np.random.default_rng(value).bit_generator.state
            for name, value in check_env.market_seeds(seed).items()}


def state_hash(policy):
    """Returns the SHA-256 of all policy tensors, in the order of state_dict: the name and then the raw bytes.
    This is parameter_hash of scripts/ppo_train.py, so the hashes of the two can be compared directly."""
    digest = hashlib.sha256()
    for name, tensor in policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def parameter_hash(model):
    """Returns the SHA-256 of the policy of a PPO model, as parameter_hash of scripts/ppo_train.py."""
    return state_hash(model.policy)


# Spaces, environments and policies

def observation_space():
    """Returns the observation box (q, t) of the frozen market, as ReduceStateSizeWrapper builds it."""
    return gym.spaces.Box(low=np.array([-100.0, 0.0]), high=np.array([100.0, 1.0]), dtype=np.float64)


def physical_space():
    """Returns the action box [0, h]^2 of the frozen market."""
    return gym.spaces.Box(low=0.0, high=np.float32(H), shape=(2,), dtype=np.float32)


def same_box(first, second):
    """True if two boxes have the same type, dtype, shape and bounds, bit for bit."""
    return (type(first) is type(second) is gym.spaces.Box and first.dtype == second.dtype
            and first.shape == second.shape and np.array_equal(first.low, second.low)
            and np.array_equal(first.high, second.high))


def configure_torch_threads():
    """Sets torch to one thread and checks it. The thread count changes even the initial weights."""
    torch.set_num_threads(1)
    threads = torch.get_num_threads()
    if threads != 1:
        raise RuntimeError(f"torch uses {threads} threads. Stage 3 needs exactly one.")
    return threads


def policy_kwargs():
    """Returns the network of Stage 2. It is a new dict each time, so nothing can change the frozen NET_ARCH."""
    return dict(net_arch=copy.deepcopy(ppo_train.NET_ARCH))


def ppo_settings(seed):
    """Returns the keyword arguments of PPO for one seed: the settings of Stage 2, the network and the CPU."""
    settings = dict(STAGE2_SETTINGS)
    settings.update(DEFAULT_SETTINGS)
    settings.update(policy_kwargs=policy_kwargs(), seed=seed, device="cpu")
    return settings


def check_ppo_defaults():
    """Stops unless every setting of DEFAULT_SETTINGS is the default of PPO in the installed stable-baselines3.
    Stage 2 kept these at the defaults, so they must still be the defaults."""
    parameters = inspect.signature(PPO.__init__).parameters
    for name, value in DEFAULT_SETTINGS.items():
        default = parameters[name].default
        if type(default) is not type(value) or default != value:
            raise ValueError(f"The PPO setting {name} is {value!r}, "
                             f"but the default of stable-baselines3 is {default!r}.")


def policy_of_arm(arm):
    """Returns the policy that PPO is built with. Arms A and B use the string "MlpPolicy", exactly as Stage 2."""
    check_arm(arm)
    if arm in ("A", "B"):
        return "MlpPolicy"
    return BidAskReflectionPolicy if arm == "C" else SpreadCentreReflectionPolicy


def build_environment(arm, seed):
    """Returns the market, the bounded wrapper or None, and the environment of the arm.
    The market is make_market of scripts/ppo_train.py. The chain is that of wrap_market,
    with BoundedSpreadCentreVecWrapper between StableBaselinesTradingEnvironment and VecMonitor for Arms B and D."""
    check_arm(arm)
    market = ppo_train.make_market(seed)
    inner = StableBaselinesTradingEnvironment(ReduceStateSizeWrapper(market))
    wrapper = BoundedSpreadCentreVecWrapper(inner) if arm in LATENT_ARMS else None
    env = VecMonitor(wrapper if wrapper is not None else inner)
    return market, wrapper, env


def environment_chain(env, arm, market=None):
    """Stops unless the environment is exactly the chain of the arm. Returns the class names from the top down.
    Each level is checked by its exact type, so a wrapper that forwards attributes cannot pass for another one.
    Arms A and C have no bounded wrapper. Arms B and D have exactly one, and its h must be the frozen h."""
    check_arm(arm)
    chain = []
    if type(env) is not VecMonitor:
        raise ValueError(f"The top of the environment is {type(env).__name__}. It must be VecMonitor.")
    chain.append("VecMonitor")
    level = env.venv
    if arm in LATENT_ARMS:
        if type(level) is not BoundedSpreadCentreVecWrapper:
            raise ValueError(f"Arm {arm} needs BoundedSpreadCentreVecWrapper below VecMonitor, "
                             f"not {type(level).__name__}.")
        if level.h != H:
            raise ValueError(f"The bounded wrapper uses h = {level.h}. It must be the frozen h = {H}.")
        chain.append("BoundedSpreadCentreVecWrapper")
        level = level.venv
    if type(level) is not StableBaselinesTradingEnvironment:
        raise ValueError(f"Arm {arm} needs StableBaselinesTradingEnvironment here, not {type(level).__name__}. "
                         "Arms A and C have no bounded wrapper, and Arms B and D have exactly one.")
    chain.append("StableBaselinesTradingEnvironment")
    adapter = level
    reduced = level.env
    if type(reduced) is not ReduceStateSizeWrapper:
        raise ValueError(f"The market is wrapped by {type(reduced).__name__}. It must be ReduceStateSizeWrapper.")
    if list(reduced.list_of_state_indices) != [MARKET_INVENTORY_INDEX, MARKET_TIME_INDEX]:
        raise ValueError(f"ReduceStateSizeWrapper keeps the columns {reduced.list_of_state_indices}. "
                         f"It must keep the inventory and the time, {[MARKET_INVENTORY_INDEX, MARKET_TIME_INDEX]}.")
    chain.append("ReduceStateSizeWrapper")
    core = reduced.env
    if type(core) is not TradingEnvironment:
        raise ValueError(f"The market is {type(core).__name__}. It must be TradingEnvironment.")
    chain.append("TradingEnvironment")
    if market is not None and core is not market:
        raise ValueError("The environment does not hold the market that was built for it.")
    # The market settings are read back from the live market, so an attached environment is checked as well.
    ppo_train.check_market(core)
    holders = [("VecMonitor", env), ("StableBaselinesTradingEnvironment", adapter)]
    if arm in LATENT_ARMS:
        holders.append(("BoundedSpreadCentreVecWrapper", env.venv))
    for name, holder in holders:
        if holder.num_envs != N_EPISODES or type(holder.num_envs) is not int:
            raise ValueError(f"{name} has {holder.num_envs} environments. It must have {N_EPISODES}.")
    if read_depth_bound(level.action_space) != H:
        raise ValueError("The action box of the market is not [0, h] with the frozen h.")
    if arm in LATENT_ARMS:
        check_latent_space(env.action_space)
    elif not same_box(env.action_space, physical_space()):
        raise ValueError("The action box of the arm is not the box [0, h]^2 of the market.")
    if not same_box(env.observation_space, observation_space()):
        raise ValueError("The observation box is not the box (q, t) of the frozen market.")
    check_observation_space(env.observation_space)
    if has_vec_normalize(env):
        raise ValueError("The environment has a VecNormalize wrapper. No arm may have one.")
    return chain


def start_policy(observation, action, seed, policy_class=ActorCriticPolicy):
    """Builds the policy of a seed directly, as PPO(seed=seed) builds it, without PPO and without a market.
    OnPolicyAlgorithm._setup_model of stable-baselines3 1.6.2 calls set_random_seed and then builds the policy.
    The rollout buffer between the two draws no random numbers.
    This changes the global generators, so callers keep them with preserved_global_rng."""
    set_random_seed(seed, using_cuda=False)
    return policy_class(observation, action, get_schedule_fn(LEARNING_RATE), use_sde=False, **policy_kwargs())


def build_start_policy(arm, seed, role=CALIBRATION_ROLE):
    """Returns the untrained policy of an arm for a registered seed, built directly and without a market.
    Arm A is the plain policy on the box [0, h]. The other arms are built on their own box, with their own class.
    They get the Arm A start with the same comparison and copy as build_arm, so they have the start of that arm.
    The calibration fits the starts of B and D with these policies.
    The global generators of the caller stay unchanged."""
    check_seed(arm, seed, role, allowed_roles=START_POLICY_ROLES)
    configure_torch_threads()
    with preserved_global_rng():
        reference = start_policy(observation_space(), physical_space(), seed)
        if arm == "A":
            return reference
        action = latent_space() if arm in LATENT_ARMS else physical_space()
        policy = start_policy(observation_space(), action, seed, ARM_POLICY_CLASSES[arm])
        compare_start_tensors(policy, reference, arm)
        copy_start(policy, reference, arm)
        compare_start_tensors(policy, reference, arm)
        return policy


def same_bits(first, second):
    """True if two tensors have the same dtype, shape and bytes. So +0.0 and -0.0 differ."""
    return (first.dtype == second.dtype and first.shape == second.shape
            and first.detach().cpu().numpy().tobytes() == second.detach().cpu().numpy().tobytes())


def compare_start_tensors(policy, reference, arm, allowed=()):
    """Stops unless every tensor of the arm equals the tensor of the Arm A policy of the same seed, bit for bit.
    The tensors named in allowed are not compared. After the calibration these are action_net.bias and log_std.
    Arm C keeps one log standard deviation. It must be bit for bit both values of Arm A, and those must be equal."""
    ours = policy.state_dict()
    theirs = reference.state_dict()
    if list(ours) != list(theirs):
        raise ValueError(f"Arm {arm} has the tensors {list(ours)}, but Arm A has {list(theirs)}.")
    if tuple(theirs["log_std"].shape) != (2,):
        raise ValueError(f"The log_std of Arm A has the shape {tuple(theirs['log_std'].shape)}. It must be (2,).")
    for name, tensor in theirs.items():
        if name in allowed:
            continue
        mine = ours[name]
        if mine.dtype != tensor.dtype:
            raise ValueError(f"The tensor {name} of Arm {arm} has the dtype {mine.dtype}, not {tensor.dtype}.")
        if arm == "C" and name == "log_std":
            same = tuple(mine.shape) == (1,) and same_bits(tensor[0], mine[0]) and same_bits(tensor[1], mine[0])
        else:
            same = same_bits(mine, tensor)
        if not same:
            raise ValueError(f"The tensor {name} of Arm {arm} differs from the Arm A start. Before the copy, the "
                             "initialisations differ and the copy would hide it. Later, a step changed a tensor "
                             "that it must not change.")


def copy_start(policy, reference, arm):
    """Copies the start of the Arm A policy into the arm, in place, so the optimizer keeps its parameters.
    Arm B is a plain policy and loads the Arm A tensors strictly. Arms C and D use copy_from_arm_a of Module 3."""
    if arm == "B":
        policy.load_state_dict(reference.state_dict(), strict=True)
    else:
        policy.copy_from_arm_a(reference)


def check_parameter_counts(policy, arm):
    """Stops unless the actor, the critic and the log standard deviations have the sizes of the arm."""
    actor = (sum(p.numel() for p in policy.mlp_extractor.policy_net.parameters())
             + sum(p.numel() for p in policy.action_net.parameters()))
    critic = (sum(p.numel() for p in policy.mlp_extractor.value_net.parameters())
              + sum(p.numel() for p in policy.value_net.parameters()))
    counts = {"actor": actor, "critic": critic, "log_std": policy.log_std.numel(),
              "total": sum(p.numel() for p in policy.parameters())}
    expected = {"actor": ACTOR_WEIGHTS, "critic": CRITIC_WEIGHTS, "log_std": LOG_STD_WEIGHTS[arm],
                "total": ACTOR_WEIGHTS + CRITIC_WEIGHTS + LOG_STD_WEIGHTS[arm]}
    if counts != expected:
        raise ValueError(f"Arm {arm} has the parameter counts {counts}. They must be {expected}.")
    return counts


def check_optimizer(policy):
    """Stops unless the optimizer is Adam with the settings of Stage 2 and holds exactly the parameters of the policy,
    once each and in order. If it has state, every first and second moment must have the shape of its parameter
    and must be finite."""
    optimizer = policy.optimizer
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError(f"The optimizer is {type(optimizer).__name__}. It must be Adam.")
    held = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if held != [id(p) for p in policy.parameters()]:
        raise ValueError("The optimizer does not hold exactly the parameters of the policy in their order.")
    if len(optimizer.param_groups) != 1:
        raise ValueError(f"The optimizer has {len(optimizer.param_groups)} parameter groups. It must have one.")
    group = optimizer.param_groups[0]
    for name, value in ADAM_SETTINGS.items():
        if name not in group or group[name] != value:
            raise ValueError(f"The Adam setting {name} is {group.get(name)!r}. It must be {value!r}.")
    for name, parameter in policy.named_parameters():
        entry = optimizer.state.get(parameter)
        if not entry:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            moment = entry[key]
            if moment.shape != parameter.shape or not bool(torch.isfinite(moment).all()):
                raise ValueError(f"The Adam moment {key} of {name} has a wrong shape or is not finite.")


def check_model_settings(model, seed=None):
    """Stops unless the PPO settings read back from the model are the settings of Stage 2.
    This includes the seed of the model, the number of environments, the rollout buffer and the schedules at three
    points. If a seed is given, the seed of the model must be that seed."""
    found = {
        "n_steps": model.n_steps, "batch_size": model.batch_size, "n_epochs": model.n_epochs, "gamma": model.gamma,
        "learning_rate": model.learning_rate, "gae_lambda": model.gae_lambda, "clip_range": model.clip_range(1.0),
        "clip_range_vf": model.clip_range_vf, "normalize_advantage": model.normalize_advantage,
        "ent_coef": model.ent_coef, "vf_coef": model.vf_coef, "max_grad_norm": model.max_grad_norm,
        "use_sde": model.use_sde, "sde_sample_freq": model.sde_sample_freq, "target_kl": model.target_kl,
        "verbose": model.verbose,
    }
    expected = dict(STAGE2_SETTINGS)
    expected.update(DEFAULT_SETTINGS)
    for name, value in expected.items():
        if found[name] != value or type(found[name]) is not type(value):
            raise ValueError(f"The PPO setting {name} is {found[name]!r}. It must be {value!r}.")
    for progress in (1.0, 0.5, 0.0):
        if model.clip_range(progress) != 0.2 or model.lr_schedule(progress) != LEARNING_RATE:
            raise ValueError(f"The clip range or the learning rate is not constant at the progress {progress}.")
    if type(model.seed) is not int or model.seed <= 0:
        raise ValueError(f"The seed of the model is {model.seed!r}. It must be a positive int.")
    if seed is not None and model.seed != seed:
        raise ValueError(f"The seed of the model is {model.seed}. It must be {seed}.")
    if model.n_envs != N_EPISODES:
        raise ValueError(f"The model has {model.n_envs} environments. It must have {N_EPISODES}.")
    buffer = model.rollout_buffer
    if buffer.buffer_size != model.n_steps or buffer.n_envs != N_EPISODES:
        raise ValueError(f"The rollout buffer holds {buffer.buffer_size} steps of {buffer.n_envs} environments. "
                         f"It must hold {model.n_steps} steps of {N_EPISODES}.")
    if model.device.type != "cpu":
        raise ValueError(f"The model runs on {model.device}. It must run on the CPU.")
    if model.policy.net_arch != ppo_train.NET_ARCH:
        raise ValueError(f"The network is {model.policy.net_arch}. It must be {ppo_train.NET_ARCH}.")
    if model.policy.activation_fn is not torch.nn.Tanh or not model.policy.ortho_init:
        raise ValueError("The network must use Tanh and the orthogonal start of SB3.")
    if model.policy.log_std_init != 0.0:
        raise ValueError(f"log_std_init is {model.policy.log_std_init}. Stage 2 keeps the default 0.")


def validate_arm_model(model, arm, seed=None):
    """Stops unless the model is a model of the arm. Returns the parameter counts.
    validate_loaded_policy of Module 3 checks the policy class and its module, the spaces, the frozen network,
    finite parameters and the log standard deviations. Here I add the PPO settings, the seed, the parameter counts,
    the optimizer and, if the model has an environment, the whole chain of the arm with its market settings."""
    check_arm(arm)
    if type(model) is not PPO:
        raise TypeError(f"The model is a {type(model).__name__}. It must be PPO.")
    validate_loaded_policy(model, arm)
    if arm in LATENT_ARMS:
        check_latent_space(model.action_space)
    elif not same_box(model.action_space, physical_space()):
        raise ValueError(f"Arm {arm} needs the action box [0, h]^2 of the market.")
    if not same_box(model.observation_space, observation_space()):
        raise ValueError("The observation box of the model is not the box (q, t) of the frozen market.")
    check_model_settings(model, seed)
    counts = check_parameter_counts(model.policy, arm)
    check_optimizer(model.policy)
    if model.get_env() is not None:
        environment_chain(model.get_env(), arm)
    return counts


def build_arm(arm, seed, role, calibration=None):
    """Builds PPO of one arm for one registered seed and returns an ArmBundle.
    The model has not been trained and the environment has not been reset.
    The steps, in this order:
    1. check the arm, the seed, the role and the calibration, before anything is built;
    2. set torch to one thread;
    3. build the market and the chain of the arm, and check them with the frozen market settings;
    4. for B, C and D only: build the Arm A policy of the seed directly, with the global generators saved and restored;
    5. build PPO of the arm last, with the seed, and check that its market has the fresh generators of the seed;
    6. for B, C and D: compare the raw tensors with Arm A, copy the Arm A start, and apply the calibration if given;
       after the calibration only action_net.bias and log_std may differ from Arm A, and no parameter object changes;
    7. validate the model, and check that steps 4 to 6 moved no global random number and no market generator."""
    registry_role = check_seed(arm, seed, role)
    calibration = check_calibration_request(arm, role, calibration)
    check_ppo_defaults()
    threads = configure_torch_threads()

    market, wrapper, env = build_environment(arm, seed)
    chain = environment_chain(env, arm, market)
    physical = env.venv.venv.action_space if wrapper is not None else env.venv.action_space

    reference = None
    expected_rng = None
    if arm != "A":
        with preserved_global_rng():
            reference = start_policy(env.observation_space, physical, seed)
            expected_rng = rng_fingerprint()

    model = PPO(policy_of_arm(arm), env, **ppo_settings(seed))
    after_build = rng_fingerprint()
    if expected_rng is not None and after_build != expected_rng:
        raise RuntimeError(f"After building Arm {arm} the global generators are not where the Arm A policy left them.")
    # PPO(seed=...) calls env.seed(seed) through every wrapper. This reads the four generators back from the market.
    ppo_train.check_training_market(market, seed)
    raw_step0_hash = parameter_hash(model)
    parameter_ids = tuple(id(parameter) for parameter in model.policy.parameters())

    applied = False
    if reference is not None:
        compare_start_tensors(model.policy, reference, arm)
        copy_start(model.policy, reference, arm)
        compare_start_tensors(model.policy, reference, arm)
    if calibration is not None:
        apply_calibration(model.policy, arm, calibration)
        applied = True
    if reference is not None:
        compare_start_tensors(model.policy, reference, arm, CALIBRATED_NAMES if applied else ())
        del reference
    if tuple(id(parameter) for parameter in model.policy.parameters()) != parameter_ids:
        raise RuntimeError("The copy or the calibration replaced a parameter object. They must work in place.")
    if len(model.policy.optimizer.state) != 0:
        raise RuntimeError("The optimizer has Adam state before the first update.")

    counts = validate_arm_model(model, arm, seed)
    if rng_fingerprint() != after_build:
        raise RuntimeError("The copy, the calibration or the checks moved a global random generator.")
    if market_streams(market) != fresh_streams(seed):
        raise RuntimeError(f"The market of Arm {arm} does not have the fresh generators of the seed {seed:,}.")
    return ArmBundle(
        arm=arm, seed=seed, role=role, registry_role=registry_role, model=model, env=env, market=market,
        wrapper=wrapper, raw_step0_hash=raw_step0_hash, step0_hash=parameter_hash(model), calibration=calibration,
        calibration_applied=applied, parameter_counts=counts, rng_fingerprint=after_build, torch_threads=threads,
        chain=chain,
    )


# Everything below is the test code. It needs mbt_gym, so it is only used when I run this file.

DEV_SEED = 20_000_000
OTHER_DEV_SEED = 21_000_000
PARITY_STEPS = 100_000
PARITY_TIMEOUT = 900
REQUIRE_LAPTOP_FLAG = "--require-laptop-hashes"
# The values of the calibration probe. They only test the code here. The frozen values come from the calibration.
PROBE_CALIBRATION = StartCalibration(b_u=-2.80296, log_std_u=0.09124, log_std_v=0.42357)
BUNDLES = {}


def check(condition, message):
    """Stops the test with the message if the condition is false. A NaN comparison counts as false."""
    if not bool(condition):
        raise AssertionError(message)


def expect_error(error_type, function, *arguments, match=None, **keywords):
    """Checks that the call raises the given error type and returns the error.
    If match is given, the message must contain it, so the call failed for the reason the test is about."""
    try:
        function(*arguments, **keywords)
    except error_type as error:
        check(match is None or match in str(error), f"{function.__name__} failed for another reason: {error}")
        return error
    raise AssertionError(f"{function.__name__} did not raise {error_type.__name__}.")


def tensors_of(policy):
    return {name: tensor.detach().clone() for name, tensor in policy.state_dict().items()}


def changed_names(first, second):
    return [name for name in first if not same_bits(first[name], second[name])]


def dev_bundle(arm):
    """Returns the uncalibrated bundle of an arm on the development seed. Each arm is built once.
    Only tests that do not step or change the bundle use it. The others build their own."""
    if arm not in BUNDLES:
        BUNDLES[arm] = build_arm(arm, DEV_SEED, DEVELOPMENT_ROLE)
    return BUNDLES[arm]


# The two fresh processes of the 100,000 step parity. Both print the same report as one JSON line.
# The report holds the hashes of the policy and of the Adam state (the step and both moments of every parameter).
CHILD_REPORT = """
import hashlib, json, random
import numpy as np
import torch
def streams_hash(market):
    states = [market.rng.bit_generator.state]
    states += [process.rng.bit_generator.state for process in market.stochastic_processes.values()]
    return hashlib.sha256(repr(states).encode()).hexdigest()
def rng_hash():
    digest = hashlib.sha256()
    digest.update(repr(random.getstate()).encode())
    name, keys, position, has_gauss, cached = np.random.get_state()
    digest.update(np.asarray(keys).tobytes())
    digest.update(repr((int(position), int(has_gauss), float(cached))).encode())
    digest.update(torch.get_rng_state().numpy().tobytes())
    return digest.hexdigest()
def adam_hash(model):
    digest = hashlib.sha256()
    count = 0
    for name, parameter in model.policy.named_parameters():
        entry = model.policy.optimizer.state[parameter]
        digest.update(name.encode())
        digest.update(repr(float(entry["step"])).encode())
        digest.update(entry["exp_avg"].numpy().tobytes())
        digest.update(entry["exp_avg_sq"].numpy().tobytes())
        count += 1
    return digest.hexdigest(), count
first = hash_of(model)
streams_before = streams_hash(market)
model.learn(total_timesteps=steps, reset_num_timesteps=False)
adam_steps = sorted({int(state["step"]) for state in model.policy.optimizer.state.values()})
adam, adam_parameters = adam_hash(model)
print(json.dumps({"step0": first, "final": hash_of(model), "num_timesteps": model.num_timesteps,
                  "n_updates": model._n_updates, "adam_steps": adam_steps, "adam_hash": adam,
                  "adam_parameters": adam_parameters, "streams_before": streams_before,
                  "streams_after": streams_hash(market), "rng_after": rng_hash(),
                  "threads": torch.get_num_threads()}))
"""
STAGE2_CHILD = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
torch.set_num_threads(1)
import ppo_train
seed, steps = int(sys.argv[2]), int(sys.argv[3])
market = ppo_train.make_market(seed)
model = ppo_train.make_model(ppo_train.wrap_market(market), ppo_train.DEFAULT_GAMMA, seed)
hash_of = ppo_train.parameter_hash
""" + CHILD_REPORT
FACTORY_CHILD = """
import sys
sys.path.insert(0, sys.argv[1])
from src.arm_factory import PARITY_ROLE, build_arm, parameter_hash
seed, steps = int(sys.argv[2]), int(sys.argv[3])
bundle = build_arm("A", seed, PARITY_ROLE)
model, market = bundle.model, bundle.market
hash_of = parameter_hash
""" + CHILD_REPORT


def run_jobs(jobs, timeout, started=None):
    """Runs the commands at the same time in fresh processes and returns their outputs by name.
    A command that fails or takes more than timeout seconds stops the test, and every process that still runs is
    killed first, so no process is left behind. started, if given, receives the processes, for the tests of this."""
    env = dict(os.environ)
    env.update({variable: "1" for variable in THREAD_VARIABLES})
    running = {}
    outputs = {}
    try:
        for name, command in jobs.items():
            running[name] = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE, text=True)
            if started is not None:
                started.append(running[name])
        for name, process in running.items():
            try:
                out, err = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                raise AssertionError(f"The {name} process did not finish in {timeout} s.") from None
            check(process.returncode == 0, f"The {name} process ended with the status {process.returncode}:\n"
                                           f"{err[-3000:]}")
            outputs[name] = out
    finally:
        for process in running.values():
            if process.poll() is None:
                process.kill()
            process.wait()
            for stream in (process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
    return outputs


def run_parity_children(seed, steps):
    """Runs the Stage 2 code and the factory in two fresh processes and returns their reports."""
    jobs = {
        "stage2": [sys.executable, "-B", "-c", STAGE2_CHILD, str(ROOT / "scripts"), str(seed), str(steps)],
        "factory": [sys.executable, "-B", "-c", FACTORY_CHILD, str(ROOT), str(seed), str(steps)],
    }
    outputs = run_jobs(jobs, PARITY_TIMEOUT)
    return {name: json.loads(out.strip().splitlines()[-1]) for name, out in outputs.items()}


def test_stage2_parity():
    seed = LAPTOP_PARITY_SEED
    configure_torch_threads()
    # In this process: the factory against make_model of Stage 2, and the hash function against parameter_hash.
    stage2 = ppo_train.make_model(ppo_train.wrap_market(ppo_train.make_market(seed)), ppo_train.DEFAULT_GAMMA, seed)
    stage2_rng = rng_fingerprint()
    bundle = build_arm("A", seed, PARITY_ROLE)
    check(bundle.rng_fingerprint == stage2_rng, "The global generators after the factory differ from Stage 2.")
    check(list(bundle.model.policy.state_dict()) == list(stage2.policy.state_dict()),
          "The tensor names or their order differ from Stage 2.")
    check(parameter_hash(stage2) == ppo_train.parameter_hash(stage2), "parameter_hash differs from Stage 2.")
    check(parameter_hash(bundle.model) == ppo_train.parameter_hash(bundle.model), "parameter_hash differs.")
    check(bundle.step0_hash == ppo_train.parameter_hash(stage2),
          f"The step 0 hash {bundle.step0_hash} differs from Stage 2 {ppo_train.parameter_hash(stage2)}.")
    check(bundle.raw_step0_hash == bundle.step0_hash, "Arm A changed after its construction.")
    check(ppo_train.read_hyperparameters(bundle.model) == ppo_train.read_hyperparameters(stage2),
          "The PPO settings read back differ from Stage 2.")
    print(f"  step 0, seed {seed}: factory {bundle.step0_hash[:16]}... = make_model of Stage 2, "
          "same tensor names and order, same global generators, same settings read back")
    direct = build_start_policy("A", seed, PARITY_ROLE)
    check(state_hash(direct) == bundle.step0_hash, "The direct Arm A policy differs from PPO(seed).")
    print("  the Arm A policy built directly without PPO has the same hash as PPO(seed)")
    del stage2, bundle, direct

    start = time.perf_counter()
    reports = run_parity_children(seed, PARITY_STEPS)
    seconds = time.perf_counter() - start
    old, new = reports["stage2"], reports["factory"]
    check(set(old) == set(new), "The two reports have different keys.")
    for key in old:
        check(old[key] == new[key], f"The {PARITY_STEPS:,} step parity differs in {key}: {old[key]} and {new[key]}.")
    check(old["num_timesteps"] == PARITY_STEPS and old["n_updates"] == ppo_train.PPO_N_EPOCHS,
          f"The run made {old['num_timesteps']} steps and {old['n_updates']} updates.")
    adam = PARITY_STEPS // ppo_train.PPO_BATCH_SIZE * ppo_train.PPO_N_EPOCHS
    check(old["adam_steps"] == [adam], f"Adam made {old['adam_steps']} steps. It must make {adam}.")
    check(old["adam_parameters"] == POLICY_TENSORS, f"Adam has state for {old['adam_parameters']} tensors.")
    check(old["threads"] == 1, "A fresh process used more than one torch thread.")
    print(f"  {PARITY_STEPS:,} steps in two fresh processes ({seconds:.1f} s): Stage 2 and the factory agree in")
    print(f"    the hash at step 0 {old['step0'][:16]}... and at {PARITY_STEPS:,} {old['final'][:16]}...,")
    print(f"    {old['n_updates']} updates, {adam} Adam steps, the Adam state of all {old['adam_parameters']} tensors")
    print(f"    {old['adam_hash'][:16]}..., the market generators and the global generators")
    require = REQUIRE_LAPTOP_FLAG in sys.argv[1:]
    recorded = (LAPTOP_STEP0_HASH, LAPTOP_100K_HASH)
    if require or old["step0"] == LAPTOP_STEP0_HASH:
        check((old["step0"], old["final"]) == recorded,
              "The hashes are not the recorded laptop hashes 9ccdedd9... and 55d7643b....")
        print("  the recorded laptop hashes 9ccdedd9... and 55d7643b... are matched")
    else:
        print(f"  the recorded laptop hashes: not applicable on this runtime ({platform.system()}, "
              f"{platform.machine()}, torch {torch.__version__}), because its step 0 hash is another one;")
        print(f"    on the laptop I run this file with {REQUIRE_LAPTOP_FLAG}, which makes them required")


def test_children_cleanup():
    """The runner stops on a failure or a timeout and leaves no process behind."""
    sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
    failing = [sys.executable, "-c", "import sys; sys.exit(3)"]
    started = []
    expect_error(AssertionError, run_jobs, {"sleeper": sleeper}, 1, started, match="did not finish")
    check(all(process.poll() is not None for process in started), "A timed out process was left running.")
    started = []
    expect_error(AssertionError, run_jobs, {"failing": failing, "sleeper": sleeper}, 20, started, match="status 3")
    check(len(started) == 2 and all(process.poll() is not None for process in started),
          "A process was left running after another one failed.")
    print("  a process that takes too long and a failing process stop the run,")
    print("    and the other processes are killed and collected")


def test_four_arms():
    bundles = {arm: dev_bundle(arm) for arm in ARMS}
    reference = tensors_of(bundles["A"].model.policy)
    for arm, bundle in bundles.items():
        check(bundle.torch_threads == 1 and torch.get_num_threads() == 1, f"Arm {arm} did not use one thread.")
        check(bundle.registry_role == "stage3_development", f"Arm {arm} has the registry role {bundle.registry_role}.")
        check(bundle.rng_fingerprint == bundles["A"].rng_fingerprint,
              f"Arm {arm} left the global generators in another state than Arm A.")
        check(not bundle.calibration_applied and bundle.calibration is None, f"Arm {arm} was calibrated.")
        expected_chain = (["VecMonitor"] + (["BoundedSpreadCentreVecWrapper"] if arm in LATENT_ARMS else [])
                          + ["StableBaselinesTradingEnvironment", "ReduceStateSizeWrapper", "TradingEnvironment"])
        check(bundle.chain == expected_chain, f"Arm {arm} has the chain {bundle.chain}.")
        check((bundle.wrapper is not None) == (arm in LATENT_ARMS), f"Arm {arm} has the wrong wrapper.")
        policy_type = type(bundle.model.policy)
        check(policy_type is ARM_POLICY_CLASSES[arm], f"Arm {arm} has the policy {policy_type.__name__}.")
        check(bundle.env.num_envs == N_EPISODES and bundle.model.n_envs == N_EPISODES, f"Arm {arm}: environments.")
        check(bundle.model.seed == DEV_SEED, f"Arm {arm}: the seed of the model is {bundle.model.seed}.")
        mine = tensors_of(bundle.model.policy)
        for name, tensor in reference.items():
            if arm == "C" and name == "log_std":
                check(mine[name].shape == (1,) and same_bits(tensor[0], mine[name][0]), "C log_std differs.")
            else:
                check(same_bits(mine[name], tensor), f"Arm {arm}: {name} differs from Arm A.")
        counts = bundle.parameter_counts
        print(f"  Arm {arm}: {type(bundle.model.policy).__name__} on {bundle.chain[1]}, actor {counts['actor']:,} "
              f"+ log_std {counts['log_std']} + critic {counts['critic']:,} = {counts['total']:,} parameters")
    for arm in ("B", "D"):
        check(bundles[arm].raw_step0_hash == bundles["A"].step0_hash == bundles[arm].step0_hash,
              f"Arm {arm} has another hash than Arm A before or after the copy.")
    check(bundles["C"].raw_step0_hash == bundles["C"].step0_hash, "The copy changed Arm C.")
    print(f"  seed {DEV_SEED:,}, one torch thread: the raw tensors of B, C and D equal those of A bit for bit")
    print("    before the copy, B and D even have the hash of A, and all four arms leave the global generators")
    print("    of Python, numpy and torch in the same state")
    again = build_arm("A", DEV_SEED, DEVELOPMENT_ROLE)
    check(again.step0_hash == bundles["A"].step0_hash, "Two builds of Arm A with one seed differ.")
    other = build_arm("A", OTHER_DEV_SEED, DEVELOPMENT_ROLE)
    check(other.step0_hash != bundles["A"].step0_hash, "Two seeds gave the same Arm A.")
    print(f"  the same seed gives the same Arm A again, the seed {OTHER_DEV_SEED:,} another one")

    # The direct start policy of every arm is the policy of build_arm, and it leaves the generators of the caller.
    before = rng_fingerprint()
    for arm in ARMS:
        policy = build_start_policy(arm, DEV_SEED, DEVELOPMENT_ROLE)
        check(type(policy) is ARM_POLICY_CLASSES[arm], f"Arm {arm}: the start policy is a {type(policy).__name__}.")
        check(not changed_names(tensors_of(policy), tensors_of(bundles[arm].model.policy)),
              f"Arm {arm}: the start policy differs from the policy of build_arm.")
        check(len(policy.optimizer.state) == 0, f"Arm {arm}: the start policy has Adam state.")
        if arm in LATENT_ARMS:
            check_latent_space(policy.action_space)
        else:
            check(same_box(policy.action_space, physical_space()), f"Arm {arm}: wrong action box.")
    check(rng_fingerprint() == before, "build_start_policy moved a global generator.")
    for arm in LATENT_ARMS:
        policy = build_start_policy(arm, DEV_SEED, DEVELOPMENT_ROLE)
        apply_calibration(policy, arm, PROBE_CALIBRATION)
        calibrated = build_arm(arm, DEV_SEED, DEVELOPMENT_ROLE, PROBE_CALIBRATION)
        check(not changed_names(tensors_of(policy), tensors_of(calibrated.model.policy)),
              f"Arm {arm}: the calibrated start policy differs from build_arm.")
    print("  build_start_policy(arm, seed) gives the policy of build_arm for all four arms, also after")
    print("    the calibration of B and D, builds B, C and D with their own class and box, and moves no generator")

    before = rng_fingerprint()
    try:
        with preserved_global_rng():
            random.random()
            np.random.rand()
            torch.rand(1)
            check(rng_fingerprint() != before, "The test draws did not change the generators.")
            with preserved_global_rng():
                torch.rand(3)
            raise KeyError("test")
    except KeyError:
        pass
    check(rng_fingerprint() == before, "preserved_global_rng did not restore the generators after an error.")
    print("  preserved_global_rng puts back the generators of Python, numpy and torch after an error, also nested")


def test_roles_and_seeds():
    registry = registry_seeds()
    check(registry is registry_seeds(), "The registry is not cached.")
    check(registry_role_of("A", "stage3_training") == "stage3_training_arm_A", "The registry role names changed.")
    expect_error(ValueError, check_seed, "A", 12_345, DEVELOPMENT_ROLE, match="is not registered")
    expect_error(ValueError, check_seed, "A", 1000, "stage3_training", match="is not registered")
    expect_error(ValueError, check_seed, "D", 1000, "stage3_extension", match="is not registered")
    expect_error(ValueError, check_seed, "A", 6000, PARITY_ROLE, match="is not registered")
    expect_error(ValueError, check_seed, "B", 1000, PARITY_ROLE, match="only compares Arm A")
    expect_error(ValueError, check_seed, "A", DEV_SEED, "stage3_training", match="is not registered")
    expect_error(ValueError, check_seed, "A", 6000, DEVELOPMENT_ROLE, match="is not registered")
    expect_error(ValueError, check_seed, "A", 16_000, "stage3_training", match="is not registered")
    expect_error(ValueError, check_seed, "E", 6000, "stage3_training", match="is unknown")
    expect_error(ValueError, check_seed, "A", 6000, "training", match="cannot be used here")
    expect_error(ValueError, check_seed, "A", 22_000_000, CALIBRATION_ROLE, match="cannot be used here")
    expect_error(ValueError, check_seed, "A", True, DEVELOPMENT_ROLE, match="positive int")
    expect_error(ValueError, check_seed, "A", 6000.0, "stage3_training", match="positive int")
    expect_error(ValueError, check_seed, "A", np.int64(6000), "stage3_training", match="positive int")
    for arm in ARMS:
        for seed in registry[f"stage3_training_arm_{arm}"]:
            check(check_seed(arm, seed, "stage3_training") == f"stage3_training_arm_{arm}", "A training seed failed.")
        check(check_seed(arm, 16_000, "stage3_extension") == f"stage3_extension_arm_{arm}", "16000 failed.")
    check(check_seed("A", 1000, PARITY_ROLE) == "stage2_training", "Seed 1000 failed for the parity of Arm A.")
    for arm in ARMS:
        check(check_seed(arm, 22_000_000, CALIBRATION_ROLE, START_POLICY_ROLES) == "stage3_calibration_initialisations",
              f"A calibration seed failed for the start policy of Arm {arm}.")
    expect_error(ValueError, build_start_policy, "A", 23_000_000, match="is not registered")
    expect_error(ValueError, build_start_policy, "A", 6000, "stage3_training_arm_A", match="cannot be used here")
    expect_error(ValueError, build_start_policy, "E", 22_000_000, match="is unknown")
    print("  refused: unregistered seed, Stage 2 seed 1000 and dev seeds in main runs, training seeds in")
    print("    the parity and the development role, the parity role for Arm B, a calibration seed for build_arm,")
    print("    unknown arm or role, and seeds that are not a plain int")
    print("  allowed: all 10 training seeds of every arm, extension seed 16000, seed 1000 for the parity of Arm A,")
    print("    and calibration seed 22,000,000 for the direct start policy of every arm")

    def assign():
        registry["stage3_training_arm_B"] = (12_345,)

    expect_error(TypeError, assign)
    expect_error(AttributeError, lambda: registry["stage3_training_arm_B"].append(12_345))
    expect_error(ValueError, check_seed, "B", 12_345, "stage3_training", match="is not registered")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "seed_registry.json"
        data = {"roles": [{"role": name, "seeds": list(values)} for name, values in registry.items()]}
        path.write_text(json.dumps(data), encoding="utf-8")
        check_registry_file(registry, path)
        data["roles"][0]["seeds"].append(1)
        path.write_text(json.dumps(data), encoding="utf-8")
        expect_error(ValueError, check_registry_file, registry, path, match="differ")
        data["roles"] = data["roles"][1:]
        path.write_text(json.dumps(data), encoding="utf-8")
        expect_error(ValueError, check_registry_file, registry, path, match="differ")
        expect_error(FileNotFoundError, check_registry_file, registry, Path(folder) / "missing.json")
    check_registry_file(registry, REGISTRY_FILE)
    print(f"  the registry is a read-only mapping of tuples, equal to {REGISTRY_FILE.relative_to(ROOT).as_posix()};")
    print("    a changed seed, a missing role and a missing file are found")

    frozen = dataclasses.replace(PROBE_CALIBRATION, source_sha256="0" * 64)
    for arm in ("A", "C"):
        expect_error(ValueError, build_arm, arm, DEV_SEED, DEVELOPMENT_ROLE, PROBE_CALIBRATION, match="refuses")
        expect_error(ValueError, build_arm, arm, 6000, "stage3_training", frozen, match="refuses")
    for arm in LATENT_ARMS:
        expect_error(ValueError, build_arm, arm, 6000, "stage3_training", match="needs the frozen calibration")
        expect_error(ValueError, build_arm, arm, 6000, "stage3_training", PROBE_CALIBRATION, match="SHA-256")
        loose = {"b_u": -2.8, "log_std_u": 0.1, "log_std_v": 0.4, "source_sha256": "x"}
        expect_error(ValueError, build_arm, arm, 16_000, "stage3_extension", loose, match="SHA-256")
        check(check_calibration_request(arm, "stage3_training", frozen) == frozen, "A frozen calibration failed.")
    print("  refused: a calibration for A or C, a main run of B or D without a calibration")
    print("    or without the SHA-256 of its frozen file; such a request fails before anything is built")


def test_calibration():
    plain = {arm: tensors_of(dev_bundle(arm).model.policy) for arm in LATENT_ARMS}
    calibrated = {arm: build_arm(arm, DEV_SEED, DEVELOPMENT_ROLE, PROBE_CALIBRATION) for arm in LATENT_ARMS}
    bias_bits = float32_bits([PROBE_CALIBRATION.b_u, 0.0])
    log_std_bits = float32_bits([PROBE_CALIBRATION.log_std_u, PROBE_CALIBRATION.log_std_v])
    for arm, bundle in calibrated.items():
        policy = bundle.model.policy
        after = tensors_of(policy)
        check(bundle.calibration_applied and bundle.calibration == PROBE_CALIBRATION, f"Arm {arm} was not calibrated.")
        check(changed_names(plain[arm], after) == ["log_std", "action_net.bias"],
              f"Arm {arm}: the calibration changed {changed_names(plain[arm], after)}.")
        check(np.array_equal(float32_bits(after["action_net.bias"].numpy()), bias_bits), f"Arm {arm}: bias bits.")
        check(np.array_equal(float32_bits(after["log_std"].numpy()), log_std_bits), f"Arm {arm}: log_std bits.")
        check(bundle.raw_step0_hash == dev_bundle("A").step0_hash, f"Arm {arm}: the raw start is not that of A.")
        check(bundle.rng_fingerprint == dev_bundle("A").rng_fingerprint, f"Arm {arm}: the generators moved.")
        check(len(policy.optimizer.state) == 0, f"Arm {arm}: the calibration made Adam state.")
    first, second = (tensors_of(calibrated[arm].model.policy) for arm in LATENT_ARMS)
    check(not changed_names(first, second), "Arms B and D have different calibrated starts.")
    print(f"  B and D: only action_net.bias = float32 ({PROBE_CALIBRATION.b_u}, 0.0) and log_std = float32 "
          f"({PROBE_CALIBRATION.log_std_u}, {PROBE_CALIBRATION.log_std_v}) changed,")
    print("    bit for bit, the v bias is +0.0, B and D have the same tensors, Adam has no state")

    # The production allow-list: a step of the calibration that changes another tensor is found by build_arm.
    original = globals()["apply_calibration"]

    def tampering(policy, arm, calibration):
        result = original(policy, arm, calibration)
        with torch.no_grad():
            policy.mlp_extractor.policy_net[0].bias[0] += 1.0
        return result

    globals()["apply_calibration"] = tampering
    try:
        for arm in LATENT_ARMS:
            expect_error(ValueError, build_arm, arm, DEV_SEED, DEVELOPMENT_ROLE, PROBE_CALIBRATION,
                         match="differs from the Arm A start")
    finally:
        globals()["apply_calibration"] = original
    reference = build_start_policy("A", DEV_SEED, DEVELOPMENT_ROLE)
    for arm in LATENT_ARMS:
        policy = calibrated[arm].model.policy
        compare_start_tensors(policy, reference, arm, CALIBRATED_NAMES)
        expect_error(ValueError, compare_start_tensors, policy, reference, arm, match="differs from the Arm A start")
    print("  build_arm keeps the Arm A start until after the calibration and finds any other changed tensor,")
    print("    also one hidden bias changed by a calibration step; parameter objects stay the same")

    model = calibrated["D"].model
    grid = np.array([[q, k / 100] for q in range(-4, 5) for k in range(100)], dtype=np.float64)
    mirror = grid * np.array([-1.0, 1.0]) + 0.0
    quotes = deterministic_quotes(model, "D", grid)
    mirrored = deterministic_quotes(model, "D", mirror)
    gap = float(np.abs(mirrored - quotes[:, ::-1]).max())
    check(gap == 0.0, f"Arm D: the quotes at -q are not the swapped quotes at q (gap {gap:.3e}).")
    zero = grid[:, 0] == 0.0
    check(np.array_equal(quotes[zero, 0], quotes[zero, 1]), "Arm D: bid and ask differ at q = 0.")
    centre = float(np.abs(quotes[:, 1] - quotes[:, 0]).max())
    print("  Arm D after the calibration: on the 900 calibration states the quotes at -q are exactly the")
    print(f"    swapped quotes at q, bid = ask at q = 0, largest |ask - bid| {centre:.2e}, "
          f"mean depth {quotes.mean():.4f} (h sigmoid(b_u) = {H / (1 + math.exp(-PROBE_CALIBRATION.b_u)):.4f})")

    bad_values = [dataclasses.replace(PROBE_CALIBRATION, log_std_u=float("nan")),
                  dataclasses.replace(PROBE_CALIBRATION, log_std_v=100.0),
                  dataclasses.replace(PROBE_CALIBRATION, b_u=1e39),
                  dataclasses.replace(PROBE_CALIBRATION, b_u=10 ** 400),
                  {"b_u": -2.8, "log_std_u": 0.1}, {"b_u": -2.8, "b_v": 0.1, "log_std_u": 0.1, "log_std_v": 0.4}]
    for arm in LATENT_ARMS:
        policy = calibrated[arm].model.policy
        before = tensors_of(policy)
        ids = [id(parameter) for parameter in policy.parameters()]
        for bad in bad_values:
            expect_error(ValueError, apply_calibration, policy, arm, bad)
        expect_error(TypeError, apply_calibration, policy, arm, [-2.8, 0.1, 0.4])
        expect_error(TypeError, apply_calibration, policy, arm, {"b_u": "-2.8", "log_std_u": 0.1, "log_std_v": 0.4})
        expect_error(ValueError, apply_calibration, policy, "C", PROBE_CALIBRATION)
        expect_error(ValueError, apply_calibration, dev_bundle("A").model.policy, arm, PROBE_CALIBRATION)
        wrong = "B" if arm == "D" else "D"
        expect_error(TypeError, apply_calibration, policy, wrong, PROBE_CALIBRATION)
        check(not changed_names(before, tensors_of(policy)), f"A refused calibration changed Arm {arm}.")
        check(ids == [id(parameter) for parameter in policy.parameters()], f"Arm {arm}: parameter objects changed.")
        for parameter in policy.parameters():
            parameter.grad = torch.zeros_like(parameter)
        policy.optimizer.step()
        expect_error(RuntimeError, apply_calibration, policy, arm, PROBE_CALIBRATION)
    print("  refused for B and D without a change: NaN, log_std 100, b_u beyond float32 (also 10^400), missing or")
    print("    extra keys such as b_v, text values, Arm C, the wrong policy class or action box, and a policy")
    print("    that has Adam state")


def step_market(bundle):
    """Resets the environment of the arm and takes one step with a fixed action of its own coordinates.
    Arms A and C quote depth 1 on both sides. Arms B and D send the latent (0, 0), which is depth h / 2."""
    obs = bundle.env.reset()
    q0 = obs[:, 0].copy()
    streams_after_reset = market_streams(bundle.market)
    if bundle.arm in LATENT_ARMS:
        action = np.zeros((bundle.env.num_envs, 2), dtype=np.float32)
    else:
        action = np.ones((bundle.env.num_envs, 2), dtype=np.float32)
    bundle.env.step(action)
    state = bundle.market.state
    return {"q0": q0, "streams_after_reset": streams_after_reset, "streams_after_step": market_streams(bundle.market),
            "midprice": state[:, ASSET_PRICE_INDEX].copy(), "time": state[:, MARKET_TIME_INDEX].copy(),
            "inventory": state[:, MARKET_INVENTORY_INDEX].copy()}


def test_market_streams():
    # Each arm is built here and stepped once, so the test does not depend on the other tests.
    expected_q0 = np.random.default_rng(check_env.market_seeds(DEV_SEED)["initial_inventory"]).integers(-4, 5, 1000)
    bundles = {arm: build_arm(arm, DEV_SEED, DEVELOPMENT_ROLE) for arm in ARMS}
    results = {}
    for arm, bundle in bundles.items():
        check(market_streams(bundle.market) == fresh_streams(DEV_SEED), f"Arm {arm}: the market is not fresh.")
        results[arm] = step_market(bundle)
        check(np.array_equal(results[arm]["q0"], expected_q0.astype(np.float64)), f"Arm {arm}: q0 is not the seed's.")
    for arm in ("B", "C", "D"):
        for key in ("q0", "streams_after_reset", "streams_after_step", "midprice", "time"):
            first, second = results["A"][key], results[arm][key]
            same = first == second if isinstance(first, dict) else np.array_equal(first, second)
            check(same, f"Arm {arm}: {key} differs from Arm A.")
    for arm in LATENT_ARMS:
        wrapper = bundles[arm].wrapper
        check(wrapper.map_calls == 1, f"Arm {arm}: the map ran {wrapper.map_calls} times.")
        quotes = execution_quotes(np.zeros((1, 2), dtype=np.float32), H)
        check(np.array_equal(wrapper.last_quotes, np.repeat(quotes, 1000, axis=0)), f"Arm {arm}: wrong quotes.")
    check(not np.array_equal(results["A"]["inventory"], results["B"]["inventory"]),
          "Depth 1 and depth h / 2 gave the same inventories.")
    print(f"  seed {DEV_SEED:,}: after PPO(seed) every arm has the fresh generators of the seed; after reset and")
    print("    one step all four arms have the same start inventories, mid prices, times and generator states,")
    print("    while depth 1 and depth h / 2 give other fills (the inventories differ)")

    other = build_arm("A", OTHER_DEV_SEED, DEVELOPMENT_ROLE)
    check(not np.array_equal(step_market(other)["q0"], results["A"]["q0"]), "Another seed gave the same q0.")
    for arm in LATENT_ARMS:
        # PPO reseeds through env.seed. Here I call it by hand on the bounded chain with another seed.
        bundle = build_arm(arm, DEV_SEED, DEVELOPMENT_ROLE)
        bundle.env.seed(OTHER_DEV_SEED)
        check(market_streams(bundle.market) == fresh_streams(OTHER_DEV_SEED),
              f"Arm {arm}: env.seed did not reach the market through BoundedSpreadCentreVecWrapper.")
    print(f"  the seed {OTHER_DEV_SEED:,} gives other start inventories, and env.seed reaches the market")
    print("    through VecMonitor and BoundedSpreadCentreVecWrapper with all four generators")


def test_validation():
    models = {arm: dev_bundle(arm).model for arm in ARMS}
    for arm, model in models.items():
        validate_arm_model(model, arm, DEV_SEED)
        for other in ARMS:
            if other != arm:
                expect_error(ValueError, validate_arm_model, model, other)
    expect_error(ValueError, validate_arm_model, models["A"], "E")
    expect_error(TypeError, validate_arm_model, models["A"].policy, "A")
    expect_error(ValueError, validate_arm_model, models["A"], "A", DEV_SEED + 1, match="seed of the model")
    print("  each model passes for its own arm and seed and fails for the other three arms, a wrong seed and an")
    print("    unknown arm")

    model = models["A"]
    weight = model.policy.action_net.weight
    with torch.no_grad():
        kept = weight[0, 0].clone()
        weight[0, 0] = float("nan")
    expect_error(ValueError, validate_arm_model, model, "A")
    with torch.no_grad():
        weight[0, 0] = kept
        log_std = model.policy.log_std.clone()
        model.policy.log_std.fill_(100.0)
    expect_error(ValueError, validate_arm_model, model, "A")
    with torch.no_grad():
        model.policy.log_std.copy_(log_std)
    model.gamma = 1.0
    expect_error(ValueError, validate_arm_model, model, "A", match="gamma")
    model.gamma = GAMMA
    model.max_grad_norm = 0.6
    expect_error(ValueError, validate_arm_model, model, "A", match="max_grad_norm")
    model.max_grad_norm = 0.5
    kept_clip = model.clip_range
    model.clip_range = lambda progress: 0.1 + 0.1 * progress
    expect_error(ValueError, validate_arm_model, model, "A", match="not constant")
    model.clip_range = kept_clip
    kept_seed = model.seed
    model.seed = 5
    expect_error(ValueError, validate_arm_model, model, "A", DEV_SEED, match="seed of the model")
    model.seed = -1
    expect_error(ValueError, validate_arm_model, model, "A", match="positive int")
    model.seed = kept_seed
    kept_envs = model.n_envs
    model.n_envs = 100
    expect_error(ValueError, validate_arm_model, model, "A", match="environments")
    model.n_envs = kept_envs
    buffer = model.rollout_buffer
    buffer.buffer_size = 99
    expect_error(ValueError, validate_arm_model, model, "A", match="rollout buffer")
    buffer.buffer_size = model.n_steps
    group = model.policy.optimizer.param_groups[0]
    for key, value in (("eps", 1e-8), ("lr", 1e-3), ("weight_decay", 0.1), ("betas", (0.8, 0.999))):
        kept_value = group[key]
        group[key] = value
        expect_error(ValueError, validate_arm_model, model, "A", match=f"Adam setting {key}")
        group[key] = kept_value
    kept_activation = model.policy.activation_fn
    model.policy.activation_fn = torch.nn.ReLU
    expect_error(ValueError, validate_arm_model, model, "A")
    model.policy.activation_fn = kept_activation
    validate_arm_model(model, "A", DEV_SEED)
    check(parameter_hash(model) == dev_bundle("A").step0_hash, "A test change was not undone.")
    print("  a NaN weight, log_std 100, gamma 1, max_grad_norm 0.6, a clip range that changes with the progress,")
    print("    another seed, 100 environments, a short rollout buffer, other Adam settings and ReLU are found,")
    print("    and every change is undone afterwards")

    for arm in ("A", "D"):
        model = models[arm]
        env = model.get_env()
        adapter = env.venv.venv if arm == "D" else env.venv
        for holder in [env] + ([env.venv] if arm == "D" else []) + [adapter]:
            holder.num_envs = 999
            expect_error(ValueError, validate_arm_model, model, arm, match="999 environments")
            holder.num_envs = N_EPISODES
        core = adapter.env.env
        kept_rate = core.model_dynamics.arrival_model.intensity.copy()
        core.model_dynamics.arrival_model.intensity[0] = 11.0
        expect_error(ValueError, validate_arm_model, model, arm, match="arrival_rate")
        core.model_dynamics.arrival_model.intensity[:] = kept_rate
        kept_penalty = core.reward_function.per_step_inventory_aversion
        core.reward_function.per_step_inventory_aversion = 0.6
        expect_error(ValueError, validate_arm_model, model, arm, match="per_step_penalty")
        core.reward_function.per_step_inventory_aversion = kept_penalty
        validate_arm_model(model, arm, DEV_SEED)
    print("  an environment with 999 trajectories on any level, another arrival rate and another penalty of the")
    print("    attached market are found, for Arm A and Arm D")

    model = models["B"]
    kept_env = model.env
    model.env = dev_bundle("A").env
    expect_error(ValueError, validate_arm_model, model, "B")
    model.env = kept_env
    expect_error(ValueError, environment_chain, VecMonitor(dev_bundle("B").wrapper.venv), "B")
    expect_error(ValueError, environment_chain, dev_bundle("B").env, "A")
    expect_error(ValueError, environment_chain, dev_bundle("D").env.venv, "D")
    expect_error(ValueError, environment_chain, dev_bundle("A").env, "A", dev_bundle("C").market)
    validate_arm_model(model, "B", DEV_SEED)
    print("  a missing or extra bounded wrapper, a missing VecMonitor and a foreign market are found")

    reference = build_start_policy("A", DEV_SEED, DEVELOPMENT_ROLE)
    with torch.no_grad():
        reference.mlp_extractor.policy_net[0].bias[0] += 1e-7
    for arm in ("B", "C", "D"):
        expect_error(ValueError, compare_start_tensors, models[arm].policy, reference, arm)
    reference = build_start_policy("A", DEV_SEED, DEVELOPMENT_ROLE)
    with torch.no_grad():
        reference.log_std.copy_(torch.tensor([0.0, 0.5]))
    expect_error(ValueError, compare_start_tensors, models["C"].policy, reference, "C")
    check(not same_bits(torch.tensor([0.0]), torch.tensor([-0.0])), "same_bits does not tell +0.0 from -0.0.")
    check(same_bits(torch.tensor([0.0]), torch.tensor([0.0])), "same_bits does not accept equal tensors.")
    print("  one hidden bias changed by 1e-7 in the Arm A start is found before the copy in B, C and D,")
    print("    and so are two different log standard deviations for Arm C; +0.0 and -0.0 are different bits")


def main():
    version = stable_baselines3.__version__
    check(version == "1.6.2", f"These tests are written for stable-baselines3 1.6.2, not {version}.")
    configure_torch_threads()
    print(f"stable-baselines3 {version}, torch {torch.__version__}, numpy {np.__version__}, gym {gym.__version__}, "
          f"Python {platform.python_version()} on {platform.system()}")
    print(f"thread variables {[os.environ.get(variable) for variable in THREAD_VARIABLES]}, "
          f"{os.cpu_count()} logical CPUs, torch threads {torch.get_num_threads()}")
    tests = [
        ("Test 1: Arm A against Stage 2 at step 0 and after 100,000 steps", test_stage2_parity),
        ("Test 2: the four arms, one thread, parameter counts, the matched start and the start policies",
         test_four_arms),
        ("Test 3: roles, seeds, the registry and calibration requests", test_roles_and_seeds),
        ("Test 4: the calibration of Arms B and D", test_calibration),
        ("Test 5: market seeds and common random numbers of the four arms", test_market_streams),
        ("Test 6: validate_arm_model and the start comparison find wrong models", test_validation),
        ("Test 7: the runner of the child processes stops and cleans up", test_children_cleanup),
    ]
    start = time.perf_counter()
    for name, test in tests:
        print(name)
        test_start = time.perf_counter()
        test()
        print(f"  passed ({time.perf_counter() - test_start:.1f} s)")
    print(f"All arm factory tests passed in {time.perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    import src.action_maps as imported_action_maps
    import src.symmetric_policy as imported_symmetric_policy

    SCRIPT = Path(__file__).resolve()
    for module in (imported_action_maps, imported_symmetric_policy):
        if Path(module.__file__).resolve().parent != SCRIPT.parent:
            raise RuntimeError(f"{module.__name__} was imported from {module.__file__}, not from {SCRIPT.parent}.")
    print("src.action_maps and src.symmetric_policy are imported from the src folder of this file")
    main()
