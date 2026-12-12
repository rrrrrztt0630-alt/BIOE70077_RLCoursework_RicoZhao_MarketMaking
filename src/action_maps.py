# This module holds the bounded spread and centre action map of Arm B and Arm D. Run its tests from the repo root:
#   python src/action_maps.py
#
# The market takes two depths, bid and ask, each in [0, h]. In Arms B and D the network does not output the depths.
# It outputs two latent numbers (u, v), and the map below turns them into depths.
#   half spread = h * sigmoid(u)
#   centre limit = min(half spread, h - half spread)
#   centre = centre limit * tanh(v)
#   bid = half spread - centre
#   ask = half spread + centre
# This is the map of Plan.md, written with half = s / 2. The two forms are equal, because h - s / 2 = h * sigmoid(-u).
# In real arithmetic the map is a bijection from finite (u, v) onto the open box (0, h)^2.
# The closure of its image is the whole box.
# In float64 and float32 the map saturates. Very large |u| or |v| give depths of exactly 0 or h.
# After the cast to float32 many latent values give the same depth, so the executed map is not injective.
# The map has a kink at u = 0, where the half spread is h / 2 and the centre limit switches branch.
# The map is continuous there. The learning of PPO does not differentiate through the map.
#
# The code does not compute the centre as centre limit * tanh(v). That form loses all digits of a depth near 0.
# It uses 1 - tanh(v) = 2 * sigmoid(-2v) and 1 + tanh(v) = 2 * sigmoid(2v) instead.
#   If u <= 0, then bid = s * sigmoid(-2v) and ask = s * sigmoid(2v), where s = 2h * sigmoid(u).
#   If u > 0, then bid = base + room * sigmoid(-2v) and ask = base + room * sigmoid(2v).
#   Here base = h * tanh(u / 2) and room = 2h * sigmoid(-u).
# This form follows from h - room = h * tanh(u / 2).
# For u > 0 both base and room are not negative, so no subtraction is left anywhere in the plane of (u, v).
# So a small depth keeps its relative accuracy in both halves of the box.
# The tests compare this form with the literal formula of Plan.md and with a high precision reference.
#
# In stable-baselines3 1.6.2 the policy samples the latent action.
# Then collect_rollouts sends a clipped copy to the environment and stores the original action with its log probability.
# The clip uses the action space that the environment declares.
# So the wrapper below declares a box of the largest finite float32 values.
# This clip never changes a finite float32 sample.
# On this clip path plus and minus infinity become plus and minus the largest float32. NaN passes the clip.
# So the wrapper only sees NaN. It cannot see an infinite sample.
# The rollout buffer keeps the original samples. FiniteActionCallback checks them during the rollout.
# The wrapper maps the latent numbers to depths once, in step_async, before the market sees them.
# The log probabilities stay in latent coordinates, so no Jacobian term is needed.
# The entropy that PPO logs is the entropy of the latent Gaussian. It is not the variety of the executed quotes.
#
# The same function execution_quotes is used by the wrapper and by latent_mean_to_quotes.
# The tests check that the wrapper, the mean path, model.predict and a reloaded model give the same depths.
# The wrapper has a latent box that PPO uses to sample. Box.sample of this box is not a random quote baseline.
#
# PPO(seed=...) reseeds the market of its environment. The test code below sets the market seed after PPO is built.
# Stage 3 training code has to do the same, or it has to use the same seed for both.
#
# The tests at the bottom need the market of scripts/check_env.py and mbt_gym. I do not change scripts/check_env.py.

import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

import gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper, VecMonitor, VecNormalize

ROOT = Path(__file__).resolve().parents[1]

F32_MAX = np.float32(np.finfo(np.float32).max)
COORDINATES = 2
OVERSHOOT_UNITS = 8.0


def check_h(h):
    """Returns h as a float and stops if it is not a positive finite number."""
    h = float(h)
    if not np.isfinite(h):
        raise ValueError(f"The upper bound h is {h}. It must be finite.")
    if h <= 0.0:
        raise ValueError(f"The upper bound h is {h}. It must be positive.")
    return h


def as_pairs(values, name):
    """Returns the values as a float64 array whose last axis has length 2. Stops on NaN, infinite values and empty batches."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != COORDINATES:
        raise ValueError(f"{name} has the shape {array.shape}. The last axis must have length {COORDINATES}.")
    if array.size == 0:
        raise ValueError(f"{name} has the shape {array.shape} and holds no pairs. An empty batch is not accepted.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values. All values must be finite.")
    return array


def stable_sigmoid_parts(x):
    """Returns sigmoid(x) and sigmoid(-x) for float64 x without overflow.
    The exponent is always minus the absolute value of x, so exp never gets a large positive argument.
    For a large |x| the exponential underflows to 0.
    This is the right value.
    I switch the underflow warning off here."""
    with np.errstate(under="ignore"):
        decay = np.exp(-np.abs(x))
    larger = 1.0 / (1.0 + decay)
    smaller = decay / (1.0 + decay)
    positive = x >= 0.0
    sigmoid_plus = np.where(positive, larger, smaller)
    sigmoid_minus = np.where(positive, smaller, larger)
    return sigmoid_plus, sigmoid_minus


def check_overshoot(quotes, h):
    """Stops if a quote is not finite or lies outside [0, h] by more than the configured round-off tolerance.
    The last bit of rounding can put an ask one unit above h.
    That is fine, and the clip removes it.
    A larger overshoot means that the map has a mistake, and the clip must not hide it.
    NaN and infinite values are rejected first, because a comparison with NaN is always false.
    An empty batch is rejected, because it would pass without checking anything."""
    quotes = np.asarray(quotes, dtype=np.float64)
    if quotes.size == 0:
        raise ValueError("There are no quotes to check. An empty batch is not accepted.")
    if not np.all(np.isfinite(quotes)):
        raise FloatingPointError("A quote is NaN or infinite. The map has a mistake.")
    limit = OVERSHOOT_UNITS * np.finfo(np.float64).eps * h
    above = float(np.max(quotes - h))
    below = float(np.max(-quotes))
    if above > limit:
        raise FloatingPointError(f"A quote is {above:.3e} above h. The configured round-off tolerance is {limit:.3e}.")
    if below > limit:
        raise FloatingPointError(f"A quote is {below:.3e} below 0. The configured round-off tolerance is {limit:.3e}.")


def latent_to_quotes(latent, h):
    """Maps latent numbers (u, v) to depths (bid, ask) in [0, h]. The input has the shape (2,) or (..., 2).
    The result is float64 and has the same shape. NaN and infinite inputs raise a ValueError.
    The math is done in float64 with the cancellation free form that is described at the top of this file.
    No step subtracts two nearly equal numbers, in the lower half or in the upper half of the box.
    The final clip only removes the rounding of the last bit.
    A larger overshoot raises a FloatingPointError before the clip."""
    h = check_h(h)
    pair = as_pairs(latent, "The latent actions")
    u = pair[..., 0]
    v = pair[..., 1]
    sigmoid_u, sigmoid_minus_u = stable_sigmoid_parts(u)
    sigmoid_2v, sigmoid_minus_2v = stable_sigmoid_parts(2.0 * v)
    lower_half = u <= 0.0
    spread = 2.0 * h * sigmoid_u
    room = 2.0 * h * sigmoid_minus_u
    base = h * np.tanh(u / 2.0)
    bid_lower = spread * sigmoid_minus_2v
    ask_lower = spread * sigmoid_2v
    bid_upper = base + room * sigmoid_minus_2v
    ask_upper = base + room * sigmoid_2v
    bid = np.where(lower_half, bid_lower, bid_upper)
    ask = np.where(lower_half, ask_lower, ask_upper)
    quotes = np.stack([bid, ask], axis=-1)
    check_overshoot(quotes, h)
    return np.clip(quotes, 0.0, h)


def quotes_to_latent(quotes, h):
    """Maps interior depths (bid, ask) in (0, h)^2 back to latent numbers (u, v). This is the inverse of the map.
    It uses logarithms of the depths and of their distances to h, so it does not divide nearly equal numbers.
    Depths on the boundary, outside [0, h] or not finite raise a ValueError, because they are not in the image."""
    h = check_h(h)
    pair = as_pairs(quotes, "The quotes")
    bid = pair[..., 0]
    ask = pair[..., 1]
    if np.any(bid <= 0.0) or np.any(ask <= 0.0) or np.any(bid >= h) or np.any(ask >= h):
        raise ValueError(f"The quotes must lie strictly inside (0, {h}) on both sides. The map does not reach the boundary.")
    bid_gap = h - bid
    ask_gap = h - ask
    spread = bid + ask
    remaining = bid_gap + ask_gap
    u = np.log(spread) - np.log(remaining)
    v_lower = 0.5 * (np.log(ask) - np.log(bid))
    v_upper = 0.5 * (np.log(bid_gap) - np.log(ask_gap))
    v = np.where(spread <= h, v_lower, v_upper)
    return np.stack([u, v], axis=-1)


def latent_to_quotes_torch(latent, h):
    """The same map for a float32 or float64 torch tensor of shape (..., 2). It keeps gradients.
    It is for calibration and diagnostics. The math is done in float64 and the result has the dtype of the input.
    At u = 0 the gradient is the one of the lower branch, because of the kink of the map.
    The sum of the two depths has the correct gradient h / 2 with respect to u there.
    The upper half uses the same subtraction free form as the numpy helper."""
    h = check_h(h)
    if not isinstance(latent, torch.Tensor):
        raise TypeError(f"The latent actions have the type {type(latent).__name__}. They must be a torch tensor.")
    if latent.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"The latent tensor has the dtype {latent.dtype}. It must be float32 or float64.")
    if latent.ndim == 0 or latent.shape[-1] != COORDINATES:
        raise ValueError(f"The latent tensor has the shape {tuple(latent.shape)}. The last axis must have length 2.")
    if latent.numel() == 0:
        raise ValueError(f"The latent tensor has the shape {tuple(latent.shape)} and holds no pairs. An empty batch is not accepted.")
    if not bool(torch.isfinite(latent).all()):
        raise ValueError("The latent tensor contains NaN or infinite values. All values must be finite.")
    wide = latent.to(torch.float64)
    u = wide[..., 0]
    v = wide[..., 1]
    sigmoid_u = torch.sigmoid(u)
    sigmoid_minus_u = torch.sigmoid(-u)
    sigmoid_2v = torch.sigmoid(2.0 * v)
    sigmoid_minus_2v = torch.sigmoid(-2.0 * v)
    lower_half = u <= 0.0
    spread = 2.0 * h * sigmoid_u
    room = 2.0 * h * sigmoid_minus_u
    base = h * torch.tanh(u / 2.0)
    bid_lower = spread * sigmoid_minus_2v
    ask_lower = spread * sigmoid_2v
    bid_upper = base + room * sigmoid_minus_2v
    ask_upper = base + room * sigmoid_2v
    bid = torch.where(lower_half, bid_lower, bid_upper)
    ask = torch.where(lower_half, ask_lower, ask_upper)
    quotes = torch.stack([bid, ask], dim=-1)
    quotes = torch.clamp(quotes, 0.0, h)
    return quotes.to(latent.dtype)


def execution_quotes(latent, h):
    """Returns the float32 depths that reach the market for the given latent numbers.
    The latent numbers are first cast to float32, because that is what PPO samples.
    So float32 and float64 versions of the same latent array give the same depths.
    A float64 value that does not fit into float32 raises a ValueError.
    The wrapper and latent_mean_to_quotes call this one function."""
    h = check_h(h)
    upper = np.float32(h)
    if not np.isfinite(upper):
        raise ValueError(f"The upper bound h is {h}. It does not fit into float32.")
    with np.errstate(over="ignore"):
        latent32 = np.asarray(latent, dtype=np.float32)
    quotes = latent_to_quotes(latent32, h)
    return np.clip(quotes.astype(np.float32), np.float32(0.0), upper)


def latent_space():
    """Returns the box that Arms B and D declare to stable-baselines3.
    The bounds allow every finite float32 latent value.
    The width of this box does not fit into float32, so nothing may rescale actions with it."""
    return gym.spaces.Box(low=-F32_MAX, high=F32_MAX, shape=(COORDINATES,), dtype=np.float32)


def check_latent_space(space):
    """Stops unless the space is exactly the latent box of Arms B and D."""
    if not isinstance(space, gym.spaces.Box):
        raise ValueError(f"The action space is {type(space).__name__}. It must be the latent Box.")
    if space.dtype != np.dtype(np.float32):
        raise ValueError(f"The action space has the dtype {space.dtype}. It must be float32.")
    if space.shape != (COORDINATES,):
        raise ValueError(f"The action space has the shape {space.shape}. It must be ({COORDINATES},).")
    if not np.all(space.low == -F32_MAX):
        raise ValueError(f"The lower bounds are {space.low.tolist()}. They must be minus the largest float32.")
    if not np.all(space.high == F32_MAX):
        raise ValueError(f"The upper bounds are {space.high.tolist()}. They must be the largest float32.")


def read_depth_bound(space):
    """Checks that the space is the box [0, h] on two coordinates and returns h as a float.
    The latent box of an already wrapped environment fails this check, so a double wrap raises a ValueError."""
    if not isinstance(space, gym.spaces.Box):
        raise ValueError(f"The action space is {type(space).__name__}. It must be a Box.")
    if space.dtype != np.dtype(np.float32):
        raise ValueError(f"The action space has the dtype {space.dtype}. It must be float32.")
    if space.shape != (COORDINATES,):
        raise ValueError(f"The action space has the shape {space.shape}. It must be ({COORDINATES},).")
    if not np.array_equal(space.low, np.zeros(COORDINATES)):
        raise ValueError(f"The lower bounds are {space.low.tolist()}. They must be [0.0, 0.0].")
    if space.high[0] != space.high[1]:
        raise ValueError(f"The upper bounds are {space.high.tolist()}. They must be equal.")
    return check_h(space.high[0])


def has_vec_normalize(env):
    """Returns True if a VecNormalize sits anywhere in the chain of vector wrappers around env."""
    current = env
    while current is not None:
        if isinstance(current, VecNormalize):
            return True
        current = getattr(current, "venv", None)
    return False


def check_policy_settings(model):
    """Stops if the model shows a setting that could change or rescale the latent actions.
    It checks the settings that are visible now. These are state dependent exploration, a squashed output and a VecNormalize wrapper.
    PPO has no action noise.
    A model that was loaded without an environment has no wrapper to look at.
    For such a model the normalisation of the training run has to be checked against the frozen run metadata."""
    if model.use_sde:
        raise ValueError("The model uses state dependent exploration. Arms B and D must not.")
    if model.policy.squash_output:
        raise ValueError("The policy squashes its output. Arms B and D must not.")
    if has_vec_normalize(model.get_env()):
        raise ValueError("The environment of the model has a VecNormalize wrapper. Arms B and D must not.")


def check_latent_model(model):
    """Stops unless the action space is the latent box of Arms B and D and the visible settings are safe.
    The evaluation helpers below call this, so a model with the box [0, h] cannot be mapped by mistake.
    The action space does not tell h or the arm. These have to be checked against the frozen run metadata."""
    check_latent_space(model.action_space)
    check_policy_settings(model)


def check_physical_model(model):
    """Stops unless the action space is the physical box [0, h]^2 and the visible settings are safe. Returns h from that box.
    The evaluation helpers of Arms A and C can call this, so a latent model is not clipped by mistake.
    The action space does not tell the arm. The arm and the training normalisation have to be checked against the frozen run metadata."""
    h = read_depth_bound(model.action_space)
    check_policy_settings(model)
    return h


class BoundedSpreadCentreVecWrapper(VecEnvWrapper):
    """Wraps a stable-baselines3 vector environment whose actions are depths in [0, h]^2.
    Outside, the wrapper takes float32 latent numbers (u, v). Inside, it hands the mapped depths to the market.
    The wrapper keeps the last latent actions and the last depths, so a test can compare them with the rollout."""

    def __init__(self, venv):
        self.h = read_depth_bound(venv.action_space)
        VecEnvWrapper.__init__(self, venv, action_space=latent_space())
        self.last_latent = None
        self.last_quotes = None
        self.map_calls = 0

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions):
        latent = np.asarray(actions)
        expected = (self.num_envs, COORDINATES)
        if latent.dtype != np.dtype(np.float32):
            raise TypeError(f"The actions have the dtype {latent.dtype}. They must be float32.")
        if latent.shape != expected:
            raise ValueError(f"The actions have the shape {latent.shape}. They must have the shape {expected}.")
        if not np.all(np.isfinite(latent)):
            raise ValueError("The latent actions contain NaN or infinite values.")
        quotes = execution_quotes(latent, self.h)
        self.map_calls += 1
        self.last_latent = latent.copy()
        self.last_quotes = quotes.copy()
        self.venv.step_async(quotes)

    def step_wait(self):
        return self.venv.step_wait()


class FiniteActionCallback(BaseCallback):
    """Stops the training if PPO samples a latent action, a log probability or a value that is not finite.
    SB3 samples the latent action, sends a clipped copy to the environment and then stores the original action with its log probability.
    On its clip path SB3 turns an infinite sample into plus or minus the largest float32, so the wrapper cannot see it.
    The callback reads the original action, the log probability and the value from the local variables of collect_rollouts.
    It runs after the market took that one step, which does not matter, because the run is stopped."""

    def _on_step(self):
        actions = np.asarray(self.locals["actions"])
        log_probs = self.locals["log_probs"].cpu().numpy()
        values = self.locals["values"].cpu().numpy()
        if not np.all(np.isfinite(actions)):
            raise FloatingPointError("PPO sampled a latent action that is not finite.")
        if not np.all(np.isfinite(log_probs)):
            raise FloatingPointError("PPO computed a log probability that is not finite.")
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("PPO computed a value that is not finite.")
        return True


def latent_mean(model, obs):
    """Returns the mean of the Gaussian policy as float32 latent numbers, before any map and before any clip."""
    check_latent_model(model)
    model.policy.set_training_mode(False)
    with torch.no_grad():
        tensor = model.policy.obs_to_tensor(obs)[0]
        distribution = model.policy.get_distribution(tensor)
        mean = distribution.get_actions(deterministic=True)
    return mean.cpu().numpy()


def latent_mean_to_quotes(model, obs, h):
    """Returns the float32 depths that the deterministic policy of Arm B or D executes.
    It reads the Gaussian mean and maps it once. It is the only production path for deterministic evaluation.
    Sampled PPO evaluation is a separate path and is not covered by this function.
    There is no clip of SB3 on this path, so an infinite mean raises a ValueError.
    Give these depths to the exact evaluator or to an unwrapped market.
    Do not give them to BoundedSpreadCentreVecWrapper, because that would map them a second time."""
    return execution_quotes(latent_mean(model, obs), h)


# Everything below is the test code. It needs mbt_gym, so it is only used when I run this file.

H = float(np.float32(4.605170249938965))
MARKET_SEED = 20_000_000
N_STEPS = 100


def check(condition, message):
    """Stops the test with the message if the condition is false. A NaN comparison counts as false."""
    if not bool(condition):
        raise AssertionError(message)


def expect_error(error_type, function, *arguments):
    """Checks that the call raises the given error type and returns the error."""
    try:
        function(*arguments)
    except error_type as caught:
        return caught
    raise AssertionError(f"{function.__name__} did not raise {error_type.__name__}.")


def plan_formula(latent, h):
    """The map written literally as in Plan.md. It shares no code with latent_to_quotes.
    It is only reliable for moderate latent values, because it divides and subtracts without care."""
    latent = np.asarray(latent, dtype=np.float64)
    u = latent[..., 0]
    v = latent[..., 1]
    s = 2.0 * h / (1.0 + np.exp(-u))
    c = np.minimum(s / 2.0, h - s / 2.0) * np.tanh(v)
    bid = s / 2.0 - c
    ask = s / 2.0 + c
    return np.stack([bid, ask], axis=-1)


def oracle_predict_quotes(model, obs, h, deterministic=True):
    """Returns the executed depths of model.predict. The latent output of predict is mapped once.
    This is the path of a direct call and of a model that was saved and loaded again.
    It is only a test reference. The production path is latent_mean_to_quotes."""
    check_latent_model(model)
    latent = model.predict(obs, deterministic=deterministic)[0]
    return execution_quotes(latent, h)


def load_market_tools():
    """Imports the market of scripts/check_env.py and the wrappers that scripts/ppo_train.py uses."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import check_env
    from mbt_gym.gym.StableBaselinesTradingEnvironment import StableBaselinesTradingEnvironment
    from mbt_gym.gym.wrappers import ReduceStateSizeWrapper
    return check_env, StableBaselinesTradingEnvironment, ReduceStateSizeWrapper


def build_inner_env(seed):
    """Returns the vector environment that Arm A trains on, as in wrap_market of scripts/ppo_train.py, without VecMonitor."""
    check_env, trading_env, reduce_wrapper = load_market_tools()
    market = check_env.make_env()
    market.seed(seed)
    return trading_env(reduce_wrapper(market))


def core_market(env):
    """Follows the chain of wrappers down to the market itself."""
    current = env
    while True:
        if hasattr(current, "venv"):
            current = current.venv
        elif hasattr(current, "env"):
            current = current.env
        else:
            return current


def market_streams(env):
    """Returns the states of the generators of the market and of its three stochastic processes."""
    market = core_market(env)
    states = [market.rng.bit_generator.state]
    for process in market.stochastic_processes.values():
        states.append(process.rng.bit_generator.state)
    return states


def streams_of_seed(seed):
    """Returns the generator states that market.seed(seed) must give."""
    market = core_market(build_inner_env(seed))
    return market_streams(market)


def build_model(env, seed, market_seed):
    """Returns PPO with the settings of Stage 2, as in make_model of scripts/ppo_train.py.
    PPO reseeds the market with its own seed, so the market is reseeded afterwards with market_seed."""
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=100,
        batch_size=10_000,
        n_epochs=3,
        gamma=0.99,
        policy_kwargs=dict(net_arch=[dict(pi=[256, 256], vf=[256, 256])]),
        seed=seed,
        device="cpu",
    )
    env.seed(market_seed)
    return model


def collect_one_rollout(model, callback=None):
    """Runs one rollout of 100 steps in every episode and stops before the first gradient update.
    This uses model._setup_learn of stable-baselines3 1.6.2, so it is only for these tests."""
    total, callback = model._setup_learn(
        total_timesteps=model.n_steps * model.env.num_envs,
        eval_env=None,
        callback=callback,
        eval_freq=-1,
        n_eval_episodes=5,
        log_path=None,
        reset_num_timesteps=True,
        tb_log_name="PPO",
    )
    callback.on_training_start(locals(), globals())
    finished = model.collect_rollouts(model.env, callback, model.rollout_buffer, n_rollout_steps=model.n_steps)
    check(finished, "The rollout did not finish.")
    callback.on_training_end()


def spy_on(env):
    """Records a copy of every action array that reaches env.step_async. Returns the list."""
    seen = []
    original = env.step_async

    def recording_step_async(actions):
        seen.append(np.array(actions))
        original(actions)

    env.step_async = recording_step_async
    return seen


def make_setup(market_seed=MARKET_SEED, model_seed=0):
    """Returns the inner environment, the wrapper, the monitor on top, the model and the list of depths seen by the market."""
    inner = build_inner_env(market_seed)
    reaching_market = spy_on(inner)
    wrapper = BoundedSpreadCentreVecWrapper(inner)
    monitored = VecMonitor(wrapper)
    model = build_model(monitored, model_seed, market_seed)
    return inner, wrapper, monitored, model, reaching_market


def edge_latent(bid, ask, magnitude):
    """Returns the latent pair whose quotes approach the boundary pair (bid, ask) as the magnitude grows.
    The spread of the limit pair is the spread of the quotes, so u comes from it. The sign of v follows the centre."""
    spread = bid + ask
    u = float(np.log(spread / (2.0 * H - spread)))
    sign = 1.0 if ask > bid else -1.0
    return np.array([u, sign * magnitude])


def test_forward_reference():
    h = H
    rng = np.random.default_rng(0)
    u = rng.uniform(-12.0, 12.0, size=300_000)
    v = rng.uniform(-6.0, 6.0, size=300_000)
    latent = np.stack([u, v], axis=-1)
    mine = latent_to_quotes(latent, h)
    literal = plan_formula(latent, h)
    difference = float(np.abs(mine - literal).max())
    print(f"  300,000 random latent pairs against the literal formula of Plan.md, largest difference {difference:.3e}")
    check(difference < 1e-12, "The map differs from the literal formula of Plan.md.")
    upper_share = float((u > 0.0).mean())
    print(f"  share of pairs in the upper half of the box (u > 0): {upper_share:.3f}")
    check(0.4 < upper_share < 0.6, "The random pairs do not cover both halves of the box.")
    golden = [
        ([0.0, 0.0], [h / 2.0, h / 2.0]),
        ([float(np.log(3.0)), 0.0], [0.75 * h, 0.75 * h]),
        ([float(-np.log(3.0)), 0.0], [0.25 * h, 0.25 * h]),
        ([float(np.log(3.0)), float(np.arctanh(0.5))], [0.625 * h, 0.875 * h]),
        ([float(np.log(3.0)), float(-np.arctanh(0.5))], [0.875 * h, 0.625 * h]),
        ([float(-np.log(3.0)), float(np.arctanh(0.5))], [0.125 * h, 0.375 * h]),
        ([float(-np.log(3.0)), float(-np.arctanh(0.5))], [0.375 * h, 0.125 * h]),
    ]
    for latent_pair, target in golden:
        result = latent_to_quotes(np.array(latent_pair), h)
        error = float(np.abs(result - np.array(target)).max())
        check(error < 1e-14, f"The golden value for {latent_pair} is wrong: {result.tolist()} against {target}.")
    print(f"  {len(golden)} golden values, with hand computed depths in both halves of the box, agree within 1e-14")
    swapped = latent_to_quotes(np.array([0.7, -0.4]), h)
    mirrored = latent_to_quotes(np.array([0.7, 0.4]), h)
    check(np.array_equal(swapped, mirrored[::-1]), "F(u, -v) is not the swap of F(u, v).")
    for item in [np.array([0.3, -1.2]), np.zeros((7, 2)), np.zeros((3, 4, 2))]:
        check(latent_to_quotes(item, h).shape == item.shape, f"The shape changed for an input of shape {item.shape}.")
    strided = np.zeros((4, 4), dtype=np.float32)[:, ::2]
    check(not strided.flags["C_CONTIGUOUS"], "The strided test array is contiguous.")
    check(latent_to_quotes(strided, h).shape == (4, 2), "A non contiguous float32 array was not accepted.")
    print("  F(u, -v) is the swap of F(u, v), the shapes (2,), (n, 2), (a, b, 2) are kept and a strided float32 array works")
    for bad_shape in [(), (3,), (2, 3), (5, 1)]:
        expect_error(ValueError, latent_to_quotes, np.zeros(bad_shape), h)
    expect_error(ValueError, latent_to_quotes, 0.5, h)
    print("  a scalar and arrays of shape (3,), (2, 3) and (5, 1) are rejected with ValueError")


def test_round_trip_and_edges():
    h = H
    u_values = np.linspace(-10.0, 10.0, 201)
    v_values = np.linspace(-6.0, 6.0, 121)
    grid_u, grid_v = np.meshgrid(u_values, v_values)
    latent = np.stack([grid_u.ravel(), grid_v.ravel()], axis=-1)
    quotes = latent_to_quotes(latent, h)
    check(np.all(quotes >= 0.0) and np.all(quotes <= h), "A quote is outside [0, h].")
    back = quotes_to_latent(quotes, h)
    error = float(np.abs(back - latent).max())
    lower_error = float(np.abs(back - latent)[latent[:, 0] <= 0.0].max())
    print(f"  latent grid {len(latent)} points, largest latent round trip error {error:.3e}, in the lower half {lower_error:.3e}")
    check(lower_error < 1e-10, "The latent round trip is not accurate in the lower half of the box.")
    check(error < 1e-6, "The latent round trip is not accurate on the grid.")
    rng = np.random.default_rng(0)
    interior = rng.uniform(1e-3, h - 1e-3, size=(100_000, 2))
    again = latent_to_quotes(quotes_to_latent(interior, h), h)
    quote_error = float(np.abs(again - interior).max())
    print(f"  random interior quotes {len(interior)}, largest quote round trip error {quote_error:.3e}")
    check(quote_error < 1e-12, "The quote round trip is not accurate on the interior.")
    log_scale = np.exp(rng.uniform(np.log(1e-12), np.log(h / 2.0), size=(50_000, 2)))
    log_back = latent_to_quotes(quotes_to_latent(log_scale, h), h)
    relative = float((np.abs(log_back - log_scale) / log_scale).max())
    print(f"  quotes from 1e-12 to h / 2 on a log scale, largest relative round trip error {relative:.3e}")
    check(relative < 1e-9, "The quote round trip is not accurate for small depths.")
    extreme_pairs = [[1e-30, 1.0], [1.0, 1e-30], [1e-300, 1e-300], [1e-30, h - 1e-12], [h - 1e-12, 1e-30], [h - 1e-12, h - 1e-12]]
    for pair in extreme_pairs:
        recovered = latent_to_quotes(quotes_to_latent(np.array(pair), h), h)
        distance = np.abs(recovered - np.array(pair))
        scale = np.minimum(np.array(pair), h - np.array(pair))
        scale = np.maximum(scale, 1e-300)
        check(np.all(np.isfinite(recovered)), f"The pair {pair} did not give finite quotes.")
        check(float((distance / scale).max()) < 1e-3, f"The round trip fails for the interior pair {pair}: {recovered.tolist()}.")
    print(f"  extreme interior pairs such as [1e-30, 1.0] and [1e-300, 1e-300] are inverted and mapped back with {len(extreme_pairs)} cases")
    for bad in [[0.0, 0.0], [h, 1.0], [-1.0, 1.0], [1.0, h + 1.0], [np.nan, 1.0], [1.0, np.inf], [1.0, 0.0], [1.0, h]]:
        expect_error(ValueError, quotes_to_latent, np.array(bad), h)
    print("  quotes_to_latent rejects boundary, out of range, NaN and infinite quotes")
    targets = {
        "corner (0, 0)": ([0.0, 0.0], "u"),
        "corner (h, h)": ([h, h], "u"),
        "corner (0, h)": ([0.0, h], "v"),
        "corner (h, 0)": ([h, 0.0], "v"),
        "lower edge, bid 0 and ask 2": ([0.0, 2.0], "v"),
        "lower edge, bid 2 and ask 0": ([2.0, 0.0], "v"),
        "upper half, bid h and ask 2": ([h, 2.0], "v"),
        "upper half, bid 2 and ask h": ([2.0, h], "v"),
        "left edge in the upper half, bid 0 and ask 4": ([0.0, 4.0], "v"),
    }
    for name, (target, kind) in targets.items():
        target_array = np.array(target)
        distances = []
        if kind == "u":
            ladder = [5.0, 10.0, 15.0, 20.0, 30.0]
            sign = -1.0 if target[0] == 0.0 else 1.0
            for size in ladder:
                latent_pair = np.array([sign * size, 0.0])
                distances.append(float(np.abs(latent_to_quotes(latent_pair, h) - target_array).max()))
        else:
            ladder = [2.0, 4.0, 6.0, 8.0, 10.0]
            for size in ladder:
                distances.append(float(np.abs(latent_to_quotes(edge_latent(target[0], target[1], size), h) - target_array).max()))
        print(f"  {name}: distances to the limit along the ladder {[f'{d:.2e}' for d in distances]}")
        check(all(later < earlier for earlier, later in zip(distances, distances[1:])), f"The distances do not shrink strictly for {name}.")
        check(distances[-1] < 1e-8, f"The quotes do not come close to the limit for {name}.")
        if kind == "v":
            far_latent = edge_latent(target[0], target[1], 60.0)
        else:
            far_latent = np.array([-60.0 if target[0] == 0.0 else 60.0, 0.0])
        far = latent_to_quotes(far_latent, h)
        check(float(np.abs(far - target_array).max()) < 1e-9, f"The quotes are not at the limit for {name} far out.")
    for v in [1.0, 3.0, 5.0, 8.0, 12.0]:
        x = h / 2.0
        expected_bid = 2.0 * x / (1.0 + np.exp(2.0 * v))
        got = float(latent_to_quotes(np.array([0.0, v]), h)[0])
        check(abs(got - expected_bid) / expected_bid < 1e-12, f"The bid at u = 0 and v = {v} is {got}, not {expected_bid}.")
    print("  at u = 0 the bid equals h / (1 + exp(2v)) with relative error below 1e-12 for v from 1 to 12")


def test_overshoot_guard():
    h = H
    eps = np.finfo(np.float64).eps
    check_overshoot(np.array([[0.0, h + 4.0 * eps * h]]), h)
    check_overshoot(np.array([[-4.0 * eps * h, h]]), h)
    expect_error(FloatingPointError, check_overshoot, np.array([[0.0, h + 1e-6]]), h)
    expect_error(FloatingPointError, check_overshoot, np.array([[-1e-6, h]]), h)
    expect_error(FloatingPointError, check_overshoot, np.array([[0.0, 1.01 * h]]), h)
    print("  an overshoot of 4 rounding units is accepted. An overshoot of 1e-6 or 1 percent raises FloatingPointError")
    limit = OVERSHOOT_UNITS * eps * h
    step = float(np.spacing(h))
    steps_inside = int(np.floor(limit / step))
    inside_top = h + steps_inside * step
    outside_top = float(np.nextafter(inside_top, np.inf))
    check(inside_top - h <= limit, "The float inside the tolerance above h is beyond the tolerance.")
    check(outside_top - h > limit, "The next float above h is not beyond the tolerance.")
    check_overshoot(np.array([[0.0, inside_top]]), h)
    expect_error(FloatingPointError, check_overshoot, np.array([[0.0, outside_top]]), h)
    inside_bottom = -limit
    outside_bottom = float(np.nextafter(inside_bottom, -np.inf))
    check_overshoot(np.array([[inside_bottom, h]]), h)
    expect_error(FloatingPointError, check_overshoot, np.array([[outside_bottom, h]]), h)
    print(f"  the last float inside the tolerance {limit:.3e} passes and the next float outside it raises, above h and below 0")
    for bad in [np.nan, np.inf, -np.inf]:
        expect_error(FloatingPointError, check_overshoot, np.array([[0.0, bad]]), h)
        expect_error(FloatingPointError, check_overshoot, np.array([[bad, h]]), h)
    print("  NaN, plus infinity and minus infinity in the quotes raise FloatingPointError before any comparison")
    rng = np.random.default_rng(3)
    wide = np.stack([rng.uniform(-40.0, 40.0, 1_000_000), rng.uniform(-40.0, 40.0, 1_000_000)], axis=-1)
    quotes = latent_to_quotes(wide, h)
    check(np.all(quotes >= 0.0) and np.all(quotes <= h), "A mapped quote is outside [0, h].")
    raw_u = wide[:, 0]
    raw_v = wide[:, 1]
    sigmoid_u, sigmoid_minus_u = stable_sigmoid_parts(raw_u)
    centre = h * np.minimum(sigmoid_u, sigmoid_minus_u) * np.tanh(raw_v)
    old_ask = h * sigmoid_u + centre
    old_bid = h * sigmoid_u - centre
    old_bid_low = int((old_bid < 0.0).sum())
    old_bid_high = int((old_bid > h).sum())
    old_ask_low = int((old_ask < 0.0).sum())
    old_ask_high = int((old_ask > h).sum())
    old_violation = (old_bid < 0.0) | (old_bid > h) | (old_ask < 0.0) | (old_ask > h)
    clipped = int(old_violation.sum())
    print(f"  1,000,000 random latent pairs pass the guard. The form centre limit times tanh(v) would have needed the clip {clipped} times")
    print(f"  of these, bid below 0: {old_bid_low}, bid above h: {old_bid_high}, ask below 0: {old_ask_low}, ask above h: {old_ask_high}")
    real_parts = stable_sigmoid_parts
    try:
        globals()["stable_sigmoid_parts"] = lambda x: (2.0 * real_parts(x)[0], real_parts(x)[1])
        expect_error(FloatingPointError, latent_to_quotes, np.array([-1.0, 3.0]), h)
    finally:
        globals()["stable_sigmoid_parts"] = real_parts
    restored = latent_to_quotes(np.array([-1.0, 3.0]), h)
    check(np.abs(restored - plan_formula(np.array([-1.0, 3.0]), h)).max() < 1e-12, "The sigmoid was not restored.")
    print("  a deliberately broken sigmoid (twice too large) is caught by latent_to_quotes before the clip, then restored")


def tensor_gradient(u, v, h, quantity):
    """Returns the gradient with respect to (u, v) of the sum of the depths or of the centre difference."""
    latent = torch.tensor([u, v], dtype=torch.float64, requires_grad=True)
    quotes = latent_to_quotes_torch(latent, h)
    if quantity == "sum":
        value = quotes[0] + quotes[1]
    else:
        value = quotes[1] - quotes[0]
    value.backward()
    return latent.grad.numpy()


def test_torch_helper():
    h = H
    u_values = np.linspace(-10.0, 10.0, 201)
    v_values = np.linspace(-6.0, 6.0, 121)
    grid_u, grid_v = np.meshgrid(u_values, v_values)
    latent = np.stack([grid_u.ravel(), grid_v.ravel()], axis=-1)
    numpy_quotes = latent_to_quotes(latent, h)
    wide = latent_to_quotes_torch(torch.tensor(latent, dtype=torch.float64), h).numpy()
    wide_error = float(np.abs(wide - numpy_quotes).max())
    narrow_input = torch.tensor(latent, dtype=torch.float32)
    narrow = latent_to_quotes_torch(narrow_input, h)
    check(narrow.dtype == torch.float32, "The float32 input did not give a float32 result.")
    narrow_error = float(np.abs(narrow.numpy().astype(np.float64) - latent_to_quotes(narrow_input.numpy(), h)).max())
    print(f"  torch helper against numpy helper: float64 largest difference {wide_error:.3e}, float32 {narrow_error:.3e}")
    check(wide_error < 1e-12, "The float64 torch helper differs from the numpy helper.")
    check(narrow_error < 1e-6, "The float32 torch helper differs from the numpy helper.")
    for v in [0.0, 0.5, -1.0, 2.0]:
        gradient = tensor_gradient(0.0, v, h, "sum")
        check(abs(gradient[0] - h / 2.0) < 1e-12, f"d(bid + ask)/du at u = 0 and v = {v} is {gradient[0]}, not h / 2.")
        check(abs(gradient[1]) < 1e-12, f"d(bid + ask)/dv at u = 0 and v = {v} is {gradient[1]}, not 0.")
    print(f"  at u = 0 the derivative of bid + ask with respect to u is h / 2 = {h / 2.0:.6f} for v = 0, 0.5, -1 and 2")
    sigma = lambda x: 1.0 / (1.0 + np.exp(-x))
    for u, v in [(-2.0, 0.3), (-0.5, -0.8), (0.5, 0.8), (2.0, -0.3), (0.0, 1.0)]:
        sum_gradient = tensor_gradient(u, v, h, "sum")
        expected_u = 2.0 * h * sigma(u) * sigma(-u)
        check(abs(sum_gradient[0] - expected_u) < 1e-12, f"d(bid + ask)/du is wrong at u = {u}.")
        centre_gradient = tensor_gradient(u, v, h, "centre")
        limit = h * min(sigma(u), sigma(-u))
        expected_v = 2.0 * limit / np.cosh(v) ** 2
        check(abs(centre_gradient[1] - expected_v) < 1e-12, f"d(ask - bid)/dv is wrong at u = {u}, v = {v}.")
        slope = h * sigma(u) * sigma(-u) * (1.0 if u <= 0.0 else -1.0)
        expected_centre_u = 2.0 * slope * np.tanh(v)
        check(abs(centre_gradient[0] - expected_centre_u) < 1e-12, f"d(ask - bid)/du is wrong at u = {u}, v = {v}.")
    print("  the gradients of bid + ask and of ask - bid match their analytic values for u < 0, u = 0 and u > 0")
    points = torch.tensor([[0.7, 0.3], [-0.7, -0.4], [2.0, 1.0], [-3.0, 0.5], [1.2, -2.0], [-0.2, 1.5]], dtype=torch.float64, requires_grad=True)
    passed = torch.autograd.gradcheck(lambda x: latent_to_quotes_torch(x, h), (points,), eps=1e-6, atol=1e-6, rtol=0.0)
    check(passed, "gradcheck failed away from the kink.")
    print("  torch gradcheck passes on six float64 points away from the kink")
    extremes = [[0.0, 0.0], [20.0, 20.0], [-20.0, -20.0], [20.0, -20.0], [float(F32_MAX), float(F32_MAX)], [-float(F32_MAX), -float(F32_MAX)],
                [float(F32_MAX), 0.0], [0.0, float(-F32_MAX)]]
    for pair in extremes:
        tensor = torch.tensor(pair, dtype=torch.float32, requires_grad=True)
        output = latent_to_quotes_torch(tensor, h)
        (output[0] + 2.0 * output[1]).backward()
        check(bool(torch.isfinite(output).all()), f"The torch output is not finite for {pair}.")
        check(bool((output >= 0.0).all()) and bool((output <= h).all()), f"The torch output is outside [0, h] for {pair}.")
        check(bool(torch.isfinite(tensor.grad).all()), f"The torch gradient is not finite for {pair}.")
    print("  Outputs lie in [0, h] and gradients are finite.")
    expect_error(TypeError, latent_to_quotes_torch, torch.tensor([1, 2]), h)
    expect_error(TypeError, latent_to_quotes_torch, [0.0, 0.0], h)
    expect_error(ValueError, latent_to_quotes_torch, torch.tensor(0.5), h)
    expect_error(ValueError, latent_to_quotes_torch, torch.zeros(3), h)
    expect_error(ValueError, latent_to_quotes_torch, torch.zeros(4, 3), h)
    for bad in [np.nan, np.inf, -np.inf]:
        expect_error(ValueError, latent_to_quotes_torch, torch.tensor([bad, 0.0]), h)
        expect_error(ValueError, latent_to_quotes_torch, torch.tensor([0.0, bad]), h)
    expect_error(ValueError, latent_to_quotes_torch, torch.zeros(2), 0.0)
    print("  the torch helper rejects integer tensors, lists, scalars, wrong shapes, NaN, infinite values and a bad h")


def test_numerical_stability():
    h = H
    big = float(F32_MAX)
    corners = np.array([[-big, -big], [-big, big], [big, -big], [big, big], [0.0, big], [0.0, -big], [big, 0.0], [-big, 0.0]])
    expected = np.array([[0.0, 0.0], [0.0, 0.0], [h, h], [h, h], [0.0, h], [h, 0.0], [h, h], [0.0, 0.0]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        quotes = latent_to_quotes(corners, h)
    print(f"  quotes at plus and minus float32 max:\n{quotes}")
    check(np.all(np.isfinite(quotes)), "Large latent values gave a non finite quote.")
    check(np.all(quotes >= 0.0) and np.all(quotes <= h), "Large latent values gave a quote outside [0, h].")
    check(np.array_equal(quotes, expected), "The quotes at float32 max are not the limits of the map.")
    wide = np.array([[big, big], [-big, big]], dtype=np.float32)
    executed = execution_quotes(wide, h)
    check(executed.dtype == np.float32 and np.all(np.isfinite(executed)), "The executed quotes are not finite float32 numbers.")
    torch_big = latent_to_quotes_torch(torch.tensor(corners, dtype=torch.float32), h).numpy()
    check(np.all(np.isfinite(torch_big)), "The torch helper is not finite at float32 max.")
    check(np.all(torch_big >= 0.0) and np.all(torch_big <= h), "The torch helper is outside [0, h] at float32 max.")
    check(np.allclose(torch_big, expected, rtol=0.0, atol=1e-6), "The torch helper does not give the limits at float32 max.")
    random_wide = np.random.default_rng(1).uniform(-big, big, size=(10_000, 2)).astype(np.float32)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = execution_quotes(random_wide, h)
    check(np.all(np.isfinite(result)), "Random values up to float32 max gave a non finite quote.")
    check(np.all(result >= 0.0) and np.all(result <= np.float32(h)), "Random values up to float32 max gave a quote outside [0, h].")
    print("  10,000 random latent pairs up to float32 max give finite float32 quotes inside [0, h]")
    for bad in [np.nan, np.inf, -np.inf]:
        for position in [0, 1]:
            latent = np.array([0.5, 0.5])
            latent[position] = bad
            expect_error(ValueError, latent_to_quotes, latent, h)
            expect_error(ValueError, execution_quotes, latent, h)
    print("  NaN, plus infinity and minus infinity are rejected with ValueError by latent_to_quotes and execution_quotes")
    for bad_h in [0.0, -1.0, np.nan, np.inf]:
        expect_error(ValueError, latent_to_quotes, np.zeros(2), bad_h)
        expect_error(ValueError, execution_quotes, np.zeros(2), bad_h)
    expect_error(ValueError, execution_quotes, np.zeros(2), 1e39)
    print("  a bad upper bound h, including one that does not fit into float32, is rejected with ValueError")
    grid = np.random.default_rng(2).normal(0.0, 2.0, size=(5_000, 2))
    from_64 = execution_quotes(grid, h)
    from_32 = execution_quotes(grid.astype(np.float32), h)
    check(from_64.dtype == np.float32, "execution_quotes did not return float32.")
    check(np.array_equal(from_64, from_32), "A float64 grid and its float32 copy give different executed depths.")
    expect_error(ValueError, execution_quotes, np.array([1e39, 0.0]), h)
    print("  a float64 latent grid gives exactly the same float32 depths as its float32 copy, and 1e39 is rejected")
    for empty in [np.zeros((0, 2)), np.zeros((3, 0, 2))]:
        expect_error(ValueError, latent_to_quotes, empty, h)
        expect_error(ValueError, quotes_to_latent, empty, h)
        expect_error(ValueError, check_overshoot, empty, h)
        expect_error(ValueError, execution_quotes, empty, h)
        expect_error(ValueError, latent_to_quotes_torch, torch.zeros(tuple(empty.shape)), h)
    print("  an empty batch is rejected with ValueError by every helper, so an empty grid cannot pass a test without comparing anything")


def test_space_contracts():
    h32 = np.float32(H)
    good = gym.spaces.Box(low=0.0, high=h32, shape=(2,), dtype=np.float32)
    check(read_depth_bound(good) == H, "The good physical box was not read.")
    bad_spaces = {
        "a discrete space": gym.spaces.Discrete(3),
        "three coordinates": gym.spaces.Box(low=0.0, high=h32, shape=(3,), dtype=np.float32),
        "a lower bound above 0": gym.spaces.Box(low=np.array([0.0, 0.1], dtype=np.float32), high=np.array([h32, h32]), dtype=np.float32),
        "unequal upper bounds": gym.spaces.Box(low=0.0, high=np.array([h32, 2.0 * h32]), dtype=np.float32),
        "dtype float64": gym.spaces.Box(low=0.0, high=H, shape=(2,), dtype=np.float64),
        "the latent box (already wrapped)": latent_space(),
    }
    for name, space in bad_spaces.items():
        expect_error(ValueError, read_depth_bound, space)
    print(f"  read_depth_bound rejects {len(bad_spaces)} bad spaces, among them the latent box of an already wrapped environment")
    check_latent_space(latent_space())
    for name, space in bad_spaces.items():
        if name != "the latent box (already wrapped)":
            expect_error(ValueError, check_latent_space, space)
    expect_error(ValueError, check_latent_space, good)
    expect_error(ValueError, check_latent_space, gym.spaces.Box(low=-1e30, high=1e30, shape=(2,), dtype=np.float32))
    print("  check_latent_space accepts only the exact latent box")
    sample = latent_space().sample()
    check(sample.dtype == np.float32, "The latent box sample is not float32.")
    check(np.all(np.isfinite(sample)), "The latent box sample is not finite.")
    check(latent_space().contains(sample), "The latent box sample is not inside the box.")
    import pickle
    check(pickle.loads(pickle.dumps(latent_space())) == latent_space(), "The latent box changed after pickling.")
    print("  the latent box can be sampled and pickled, and the sample is a finite float32 pair inside the box")
    check(stable_baselines3.__version__ == "1.6.2", f"These tests are written for stable-baselines3 1.6.2, not {stable_baselines3.__version__}.")
    print("  stable-baselines3 is 1.6.2, the version that these tests were written for")


def test_wrapper_contract_and_seeds():
    inner, wrapper, monitored, model, reaching_market = make_setup()
    first_market = core_market(inner)
    check(market_streams(inner) == streams_of_seed(MARKET_SEED), "The market streams are not the ones of the market seed after PPO was built.")
    print(f"  after PPO is built and the market is reseeded, the market and its three processes have the streams of seed {MARKET_SEED:,}")
    plain = build_inner_env(MARKET_SEED)
    build_model(plain, 0, MARKET_SEED)
    check(market_streams(plain) == market_streams(inner), "Arm A and the bounded arms have different market streams.")
    print("  an Arm A style environment built the same way has identical market streams")
    check(first_market is core_market(wrapper), "The wrapper does not sit on the same market.")
    num_envs = wrapper.num_envs
    wrong = np.zeros((num_envs, 2), dtype=np.float32)
    expect_error(ValueError, wrapper.step_async, wrong[:-1])
    expect_error(ValueError, wrapper.step_async, wrong[0])
    expect_error(ValueError, wrapper.step_async, wrong[:, :1])
    expect_error(TypeError, wrapper.step_async, wrong.astype(np.float64))
    for bad in [np.nan, np.inf, -np.inf]:
        broken = wrong.copy()
        broken[0, 0] = bad
        expect_error(ValueError, wrapper.step_async, broken)
    check(wrapper.map_calls == 0, "A rejected action was counted as a map call.")
    print("  the wrapper rejects wrong shapes, a float64 array, NaN and infinite actions, and none of them reached the market")
    expect_error(ValueError, BoundedSpreadCentreVecWrapper, wrapper)
    expect_error(ValueError, BoundedSpreadCentreVecWrapper, monitored)
    print("  wrapping an already wrapped environment raises ValueError")
    check_latent_model(model)
    check(not has_vec_normalize(model.get_env()), "A VecNormalize was found by mistake.")
    check(has_vec_normalize(VecNormalize(VecMonitor(build_inner_env(MARKET_SEED)))), "A VecNormalize was not found.")
    model.use_sde = True
    expect_error(ValueError, check_latent_model, model)
    model.use_sde = False
    model.policy._squash_output = True
    expect_error(ValueError, check_latent_model, model)
    model.policy._squash_output = False
    check_latent_model(model)
    model.set_env(VecNormalize(VecMonitor(wrapper)))
    expect_error(ValueError, check_latent_model, model)
    print("  the model checks reject state dependent exploration, a squashed output and a VecNormalize wrapper")


def test_sb3_pass_through():
    inner, wrapper, monitored, model, reaching_market = make_setup()
    h = wrapper.h
    print(f"  h from the action space of the market {h!r}, num_envs {wrapper.num_envs}, dtype {inner.action_space.dtype}")
    check(h == H, "h is not 4.605170249938965.")
    check_latent_space(wrapper.action_space)
    check_latent_model(model)
    print("  PPO('MlpPolicy', wrapped env) was built, its action space is the latent box and its settings are safe")
    seen_by_wrapper = []
    original = wrapper.step_async

    def recording(actions):
        seen_by_wrapper.append(np.array(actions))
        original(actions)

    wrapper.step_async = recording
    collect_one_rollout(model, FiniteActionCallback())
    buffer = model.rollout_buffer
    latent_seen = np.stack(seen_by_wrapper)
    print(f"  rollout buffer actions {buffer.actions.shape}, wrapper received {latent_seen.shape}")
    check(np.array_equal(latent_seen, buffer.actions), "The wrapper received different actions from the ones in the rollout buffer.")
    negative_u = int((latent_seen[..., 0] < 0.0).sum())
    print(f"  negative u values that reached the wrapper unchanged: {negative_u} of {latent_seen[..., 0].size}")
    check(negative_u > 0, "No negative u was sampled, so the test shows nothing.")
    mapped = np.stack(reaching_market)
    expected = execution_quotes(latent_seen, h)
    check(np.array_equal(mapped, expected), "The market received depths that differ from one application of the map.")
    twice = execution_quotes(expected, h)
    gap = float(np.abs(twice - expected).max())
    print(f"  the market received exactly one application of the map, a second application would change them by {gap:.3f}")
    check(gap > 1e-3, "A double map cannot be told from a single map here.")
    check(wrapper.map_calls == model.n_steps, f"The map ran {wrapper.map_calls} times for {model.n_steps} steps.")
    print(f"  the wrapper mapped {wrapper.map_calls} times for {model.n_steps} steps")
    outside = float(((latent_seen < 0.0) | (latent_seen > h)).mean())
    print(f"  share of latent coordinates outside [0, h]: {outside:.3f}. They were not clipped.")
    check(outside > 0.0, "No latent value was outside [0, h].")
    wrapper.step_async = original
    for name, parameter in model.policy.named_parameters():
        check(bool(torch.isfinite(parameter).all()), f"The parameter {name} is not finite.")
    with torch.no_grad():
        model.policy.action_net.bias.copy_(torch.tensor([-3.0e38, 3.0e38]))
    seen_by_wrapper.clear()
    reaching_market.clear()
    wrapper.step_async = recording
    collect_one_rollout(model, FiniteActionCallback())
    wrapper.step_async = original
    extreme = np.stack(seen_by_wrapper)
    print(f"  extreme policy: smallest u {extreme[..., 0].min():.3e}, largest v {extreme[..., 1].max():.3e}")
    check(np.array_equal(extreme, model.rollout_buffer.actions), "The extreme actions were changed on their way to the wrapper.")
    market_extreme = np.stack(reaching_market)
    check(np.all(np.isfinite(market_extreme)), "The extreme actions gave non finite depths.")
    check(np.all(market_extreme >= 0.0) and np.all(market_extreme <= np.float32(h)), "The extreme actions gave depths outside [0, h].")
    check(extreme[..., 0].max() < -2.9e38 and extreme[..., 1].min() > 2.9e38, "The extreme latent values were clipped before the wrapper.")
    extreme_log_probs = torch.as_tensor(model.rollout_buffer.log_probs)
    extreme_rewards = torch.as_tensor(model.rollout_buffer.rewards)
    check(bool(torch.isfinite(extreme_log_probs).all()), "The extreme rollout has a log probability that is not finite.")
    check(bool(torch.isfinite(extreme_rewards).all()), "The extreme rollout has a reward that is not finite.")
    print("  values near plus and minus float32 max pass through SB3 unchanged and give finite depths, log probabilities and rewards")
    print("  this shows the transport of extreme finite values. It does not show that PPO trains well there")
    plain = build_inner_env(MARKET_SEED)
    plain_seen = spy_on(plain)
    plain_model = build_model(plain, 0, MARKET_SEED)
    collect_one_rollout(plain_model)
    stored = plain_model.rollout_buffer.actions
    clipped = np.stack(plain_seen)
    below = float((stored < 0.0).mean())
    print(f"  contrast, Arm A with the box [0, h]: {below:.3f} of the stored actions are below 0, but the market got "
          f"values from {clipped.min():.3f} to {clipped.max():.3f}")
    check(clipped.min() >= 0.0 and clipped.max() <= h and below > 0.0, "The contrast with the box [0, h] did not show the clip.")


def start_rollout_test(bias=None):
    """Returns a fresh model, wrapper and list of depths seen by the market. The action bias can be set to bad numbers."""
    inner, wrapper, monitored, model, reaching_market = make_setup()
    if bias is not None:
        with torch.no_grad():
            model.policy.action_net.bias.copy_(torch.tensor(bias))
    return model, wrapper, reaching_market


def run_recorded_rollout(model, wrapper, callback=None):
    """Runs one rollout and records every latent action that reaches the wrapper.
    Returns the recorded actions and the error that stopped the rollout, or None."""
    seen_by_wrapper = []
    original = wrapper.step_async

    def recording(actions):
        seen_by_wrapper.append(np.array(actions))
        original(actions)

    wrapper.step_async = recording
    error = None
    try:
        collect_one_rollout(model, callback)
    except (ValueError, FloatingPointError) as caught:
        error = caught
    wrapper.step_async = original
    return np.array(seen_by_wrapper), error


def break_policy_output(model, name, value):
    """Makes the policy return one bad number in the first entry of its actions, values or log probabilities.
    Everything else stays as it is. The same method is used for NaN and for infinite numbers."""
    policy = model.policy
    original = policy.forward

    def broken(obs, deterministic=False):
        actions, values, log_probs = original(obs, deterministic)
        if name == "actions":
            actions = actions.clone()
            actions[0, 0] = value
        if name == "values":
            values = values.clone()
            values[0] = value
        if name == "log_probs":
            log_probs = log_probs.clone()
            log_probs[0] = value
        return actions, values, log_probs

    policy.forward = broken


def test_non_finite_actions():
    for sign, name, limit in [(1.0, "plus", F32_MAX), (-1.0, "minus", -F32_MAX)]:
        infinity = sign * np.inf
        model, wrapper, market = start_rollout_test([infinity, 0.0])
        received, error = run_recorded_rollout(model, wrapper)
        stored = model.rollout_buffer.actions
        check(error is None, f"The rollout with a {name} infinite mean stopped without a callback: {error}.")
        wrapper_u = np.unique(received[..., 0]).tolist()
        buffer_u = np.unique(stored[..., 0]).tolist()
        print(f"  {name} infinite policy mean without the callback: the wrapper saw u values {wrapper_u}, the buffer holds {buffer_u}")
        check(np.all(received[..., 0] == limit), f"The wrapper did not receive u equal to {name} the largest float32.")
        check(np.all(np.isfinite(received)), "The wrapper received a value that is not finite.")
        check(bool(np.all(stored[..., 0] == infinity)), "The rollout buffer does not hold the infinite samples.")
        print(f"  SB3 1.6.2 clips a {name} infinite sample to the largest float32 on its clip path, so the wrapper cannot see it")
        model, wrapper, market = start_rollout_test([infinity, 0.0])
        received, error = run_recorded_rollout(model, wrapper, FiniteActionCallback())
        check(isinstance(error, FloatingPointError), f"FiniteActionCallback did not stop the rollout with a {name} infinite mean: {error}.")
        check("latent action" in str(error), f"The error does not come from the action branch of the callback: {error}.")
        check(len(received) == 1, f"The wrapper was called {len(received)} times before the callback stopped the rollout.")
        check(np.all(received[..., 0] == limit), f"The wrapper did not receive u equal to {name} the largest float32 before the callback stopped.")
        print(f"  FiniteActionCallback stops the rollout with a {name} infinite mean through its action branch, message: {error}")
    model, wrapper, market = start_rollout_test([np.nan, 0.0])
    received, error = run_recorded_rollout(model, wrapper)
    check(isinstance(error, ValueError), f"A NaN policy mean was not rejected with ValueError: {error}.")
    check(len(market) == 0, "The market received depths although the policy mean was NaN.")
    print("  A NaN policy mean is rejected.")
    print(f"  the error message starts with: {str(error).splitlines()[0][:90]}")
    model, wrapper, market = start_rollout_test()
    break_policy_output(model, "actions", np.nan)
    received, error = run_recorded_rollout(model, wrapper, FiniteActionCallback())
    check(isinstance(error, ValueError), f"The wrapper did not reject an injected NaN action with ValueError: {error}.")
    check("actions contain NaN" in str(error), f"The error does not come from the wrapper: {error}.")
    check(len(received) == 1, f"The wrapper was called {len(received)} times.")
    check(bool(np.isnan(received[0, 0, 0])), "The wrapper did not receive the injected NaN.")
    check(wrapper.map_calls == 0, "The wrapper mapped a NaN action.")
    check(len(market) == 0, "The market received something after an injected NaN action.")
    print("  an injected NaN action reaches the wrapper, the wrapper raises ValueError, and the market received nothing")
    model, wrapper, market = start_rollout_test()
    nan_actions = np.zeros((wrapper.num_envs, COORDINATES), dtype=np.float32)
    nan_actions[0, 1] = np.nan
    error = expect_error(ValueError, wrapper.step_async, nan_actions)
    check("actions contain NaN" in str(error), f"The error of a direct NaN call does not come from the wrapper: {error}.")
    check(wrapper.map_calls == 0, "A direct NaN call was counted as a map call.")
    check(len(market) == 0, "The market received something after a direct NaN call.")
    print("  a direct call of the wrapper with NaN raises ValueError and the market received nothing")
    model, wrapper, market = start_rollout_test()
    break_policy_output(model, "log_probs", np.nan)
    received, error = run_recorded_rollout(model, wrapper, FiniteActionCallback())
    check(isinstance(error, FloatingPointError), f"The callback did not stop for a non finite log probability: {error}.")
    check("log probability" in str(error), f"The error is not the log probability branch: {error}.")
    check(np.all(np.isfinite(received)), "The actions were not finite in the log probability test.")
    print(f"  with finite actions and one NaN log probability the callback stops through its log probability branch, message: {error}")
    model, wrapper, market = start_rollout_test()
    break_policy_output(model, "values", np.inf)
    received, error = run_recorded_rollout(model, wrapper, FiniteActionCallback())
    check(isinstance(error, FloatingPointError), f"The callback did not stop for a non finite value: {error}.")
    check("value" in str(error) and "log probability" not in str(error), f"The error is not the value branch: {error}.")
    check(np.all(np.isfinite(received)), "The actions were not finite in the value test.")
    print(f"  with finite actions and one infinite value the callback stops through its value branch, message: {error}")
    model, wrapper, market = start_rollout_test([np.inf, 0.0])
    obs = wrapper.reset()
    expect_error(ValueError, latent_mean_to_quotes, model, obs, H)
    print("  latent_mean_to_quotes has no clip of SB3, so an infinite mean raises ValueError there")


def test_log_prob_and_ratio():
    inner, wrapper, monitored, model, reaching_market = make_setup()
    collect_one_rollout(model, FiniteActionCallback())
    buffer = model.rollout_buffer
    observations = torch.as_tensor(buffer.observations.reshape(-1, 2))
    actions = torch.as_tensor(buffer.actions.reshape(-1, COORDINATES))
    old_log_prob = torch.as_tensor(buffer.log_probs.reshape(-1))
    model.policy.set_training_mode(False)
    with torch.no_grad():
        values, new_log_prob, entropy = model.policy.evaluate_actions(observations, actions)
    ratio = torch.exp(new_log_prob - old_log_prob)
    for name, tensor in [("old log probabilities", old_log_prob), ("new log probabilities", new_log_prob), ("values", values),
                         ("entropy", entropy), ("ratios", ratio)]:
        check(bool(torch.isfinite(tensor).all()), f"The {name} are not finite.")
    difference = float((new_log_prob - old_log_prob).abs().max())
    ratio_error = float((ratio - 1.0).abs().max())
    print(f"  {len(old_log_prob)} samples, largest log probability difference {difference:.3e}")
    print(f"  ratio before the first update: smallest {float(ratio.min()):.8f}, largest {float(ratio.max()):.8f}")
    check(difference < 1e-5, "The log probabilities of the rollout and of evaluate_actions differ.")
    check(ratio_error < 1e-5, "The ratio before the first update is not 1.")
    check(bool(np.isfinite(buffer.advantages).all()) and bool(np.isfinite(buffer.returns).all()), "The advantages or returns are not finite.")
    before = {name: parameter.detach().clone() for name, parameter in model.policy.named_parameters()}
    model.train()
    for name, parameter in model.policy.named_parameters():
        check(bool(torch.isfinite(parameter).all()), f"The parameter {name} is not finite after the update.")
    parameters = dict(model.policy.named_parameters())
    actor_names = [name for name in parameters if "policy_net" in name or "action_net" in name]
    critic_names = [name for name in parameters if "value_net" in name]
    check(len(actor_names) > 0, "No actor parameter was found.")
    check(len(critic_names) > 0, "No critic parameter was found.")
    check("log_std" in parameters, "The policy has no log_std parameter.")
    for name in actor_names + critic_names + ["log_std"]:
        gradient = parameters[name].grad
        check(gradient is not None, f"The parameter {name} has no gradient after the update.")
        check(bool(torch.isfinite(gradient).all()), f"The gradient of {name} is not finite after the update.")
    print(f"  the last gradients are finite for {len(actor_names)} actor tensors, {len(critic_names)} critic tensors and log_std")
    changed = {name for name, parameter in model.policy.named_parameters() if not torch.equal(parameter, before[name])}
    actor_changed = [name for name in changed if "policy_net" in name or "action_net" in name]
    critic_changed = [name for name in changed if "value_net" in name]
    print(f"  after one PPO training cycle: {len(actor_changed)} actor tensors and {len(critic_changed)} critic tensors changed")
    check(len(actor_changed) > 0, "No actor parameter changed in the training cycle.")
    check(len(critic_changed) > 0, "No critic parameter changed in the training cycle.")
    check(bool(torch.isfinite(model.policy.log_std).all()), "The log standard deviation is not finite.")
    losses = {key: value for key, value in model.logger.name_to_value.items() if key.startswith("train/")}
    for key in ["train/loss", "train/policy_gradient_loss", "train/value_loss", "train/entropy_loss"]:
        check(key in losses, f"The logger has no {key}.")
        check(np.isfinite(losses[key]), f"{key} is not finite.")
    print("  the PPO losses are finite and the parameters and gradients are finite after one PPO training cycle")


def physical_grid():
    """Returns the observation grid of the full evaluation: inventories -100 to 100 and the 100 decision times."""
    times = np.arange(N_STEPS) * 0.01
    return np.array([[inventory, t] for inventory in range(-100, 101) for t in times])


def test_paths_agree():
    inner, wrapper, monitored, model, reaching_market = make_setup()
    h = wrapper.h
    obs = monitored.reset()
    model.policy.set_training_mode(False)
    latent = latent_mean(model, obs)
    wrapper.step_async(latent)
    from_wrapper = reaching_market[-1]
    wrapper.step_wait()
    direct = oracle_predict_quotes(model, obs, h, deterministic=True)
    from_mean = latent_mean_to_quotes(model, obs, h)
    print(f"  random start, wrapper against model.predict on {len(obs)} states: equal {np.array_equal(from_wrapper, direct)}")
    check(np.array_equal(from_wrapper, direct), "The wrapper and the predict path disagree.")
    check(np.array_equal(from_mean, direct), "The mean path and the predict path disagree.")
    check(not np.array_equal(execution_quotes(from_wrapper, h), from_wrapper), "A double map cannot be told from a single map here.")
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.copy_(torch.tensor([-0.7, 0.4]))
    negative_latent = latent_mean(model, obs)
    check(np.all(negative_latent[:, 0] < 0.0), "The controlled actor does not give a negative u everywhere.")
    wrapper.step_async(negative_latent)
    from_wrapper = reaching_market[-1]
    wrapper.step_wait()
    direct = oracle_predict_quotes(model, obs, h, deterministic=True)
    from_mean = latent_mean_to_quotes(model, obs, h)
    reference = plan_formula(np.array([-0.7, 0.4]), h).astype(np.float32)
    print(f"  controlled actor with mean (-0.7, 0.4): wrapper {from_wrapper[0].tolist()}, Plan.md formula {reference.tolist()}")
    check(np.array_equal(from_wrapper, direct) and np.array_equal(from_mean, direct), "The three paths disagree for a negative u.")
    check(np.all(np.abs(from_wrapper - reference) < 2e-6), "The executed quotes differ from the Plan.md formula for (-0.7, 0.4).")
    clipped_instead = np.clip(negative_latent, 0.0, h)
    check(not np.array_equal(clipped_instead, from_wrapper), "The test cannot tell the map from a clip of the latent mean.")
    grid = physical_grid()
    check(grid.shape == (201 * 100, 2), "The evaluation grid does not have 20,100 states.")
    before = latent_mean_to_quotes(model, grid, h)
    before_oracle = oracle_predict_quotes(model, grid, h)
    check(np.array_equal(before, before_oracle), "The two paths disagree on the full grid.")
    check(np.all(before >= 0.0) and np.all(before <= np.float32(h)), "A grid quote is outside [0, h].")
    with torch.no_grad():
        model.policy.action_net.weight.normal_(0.0, 0.05)
    random_before = latent_mean_to_quotes(model, grid, h)
    check(np.array_equal(random_before, oracle_predict_quotes(model, grid, h)), "The paths disagree for a random actor on the full grid.")
    check(len(np.unique(random_before, axis=0)) > 100, "The random actor gives almost no variety of depths.")
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "model")
        model.save(path)
        loaded = PPO.load(path, device="cpu")
        fresh_inner = build_inner_env(MARKET_SEED)
        fresh_wrapper = BoundedSpreadCentreVecWrapper(fresh_inner)
        fresh_monitored = VecMonitor(fresh_wrapper)
        loaded_with_env = PPO.load(path, env=fresh_monitored, device="cpu")
        physical_env = VecMonitor(build_inner_env(MARKET_SEED))
        expect_error(ValueError, PPO.load, path, physical_env, "cpu")
    for name, other in [("without an environment", loaded), ("with the wrapped environment", loaded_with_env)]:
        check_latent_model(other)
        after = latent_mean_to_quotes(other, grid, h)
        after_oracle = oracle_predict_quotes(other, grid, h)
        mean_equal = np.array_equal(random_before, after)
        predict_equal = np.array_equal(random_before, after_oracle)
        print(f"  grid of {len(grid)} states, reloaded {name}: mean path equal {mean_equal}, predict path equal {predict_equal}")
        check(np.array_equal(random_before, after), f"The mean path changed after reloading {name}.")
        check(np.array_equal(random_before, after_oracle), f"The predict path changed after reloading {name}.")
    print("  loading with the physical environment of Arm A is rejected with ValueError")
    obs_after = latent_mean_to_quotes(loaded_with_env, obs, h)
    check(obs_after.shape == (len(obs), 2), "The reloaded model gave quotes of the wrong shape.")
    state = torch.random.get_rng_state()
    sample_policy = model.policy(torch.as_tensor(obs, dtype=torch.float32))[0].detach().numpy()
    torch.random.set_rng_state(state)
    sample_predict = model.predict(obs, deterministic=False)[0]
    check(np.array_equal(sample_policy, sample_predict), "The sampled latent actions of policy forward and predict differ for one RNG state.")
    stochastic = execution_quotes(sample_predict, h)
    torch.random.set_rng_state(state)
    oracle_stochastic = oracle_predict_quotes(model, obs, h, deterministic=False)
    check(np.array_equal(stochastic, oracle_stochastic), "The stochastic predict path is not the map of the sample.")
    check(np.all(stochastic >= 0.0) and np.all(stochastic <= np.float32(h)), "A stochastic quote is outside [0, h].")
    wrapper.step_async(sample_predict.astype(np.float32))
    reached = reaching_market[-1]
    wrapper.step_wait()
    check(np.array_equal(reached, stochastic), "The wrapper and the stochastic predict path disagree.")
    print("  with one RNG state the rollout sample, the predict sample and the wrapper depths agree, and they lie in [0, h]")


def test_wrong_model_types():
    inner, wrapper, monitored, model, reaching_market = make_setup()
    plain = build_inner_env(MARKET_SEED)
    arm_a_model = build_model(VecMonitor(plain), 0, MARKET_SEED)
    obs = monitored.reset()
    expect_error(ValueError, check_latent_model, arm_a_model)
    expect_error(ValueError, latent_mean_to_quotes, arm_a_model, obs, H)
    expect_error(ValueError, oracle_predict_quotes, arm_a_model, obs, H)
    expect_error(ValueError, latent_mean, arm_a_model, obs)
    print("  an Arm A model with the box [0, h] is rejected by every latent helper")
    check(check_physical_model(arm_a_model) == H, "check_physical_model did not accept the Arm A model.")
    expect_error(ValueError, check_physical_model, model)
    print("  check_physical_model accepts an Arm A model and rejects a latent model, so Arm A helpers can guard against the opposite mistake")


def test_trajectory_equivalence():
    plain = build_inner_env(MARKET_SEED)
    wrapped_inner = build_inner_env(MARKET_SEED)
    wrapper = BoundedSpreadCentreVecWrapper(wrapped_inner)
    check(market_streams(plain) == market_streams(wrapper), "The two markets do not start from the same streams.")
    first = plain.reset()
    second = wrapper.reset()
    check(np.array_equal(first, second), "The first observations differ.")
    rng = np.random.default_rng(5)
    steps = N_STEPS + 20
    terminal_checked = 0
    for step in range(steps):
        latent = rng.normal(0.0, 1.5, size=(wrapper.num_envs, COORDINATES)).astype(np.float32)
        physical = execution_quotes(latent, wrapper.h)
        obs_a, reward_a, done_a, info_a = plain.step(physical)
        obs_b, reward_b, done_b, info_b = wrapper.step(latent)
        check(np.array_equal(obs_a, obs_b), f"The observations differ at step {step}.")
        check(np.array_equal(reward_a, reward_b), f"The rewards differ at step {step}.")
        check(np.array_equal(done_a, done_b), f"The done flags differ at step {step}.")
        for left, right in zip(info_a, info_b):
            if "terminal_observation" in left:
                same_terminal = np.array_equal(left["terminal_observation"], right["terminal_observation"])
                check(same_terminal, f"The terminal observations differ at step {step}.")
                terminal_checked += 1
    check(terminal_checked > 0, "No episode ended, so no terminal observation was compared.")
    print(f"  {steps} steps on two markets with the same seed: observations, rewards and done flags are identical")
    print(f"  {terminal_checked} terminal observations were also identical. The wrapper changes only the action representation")


def reference_depths(u, v, h):
    """The literal formula of Plan.md in decimal arithmetic with 100 digits. It shares no code with latent_to_quotes."""
    with localcontext() as context:
        context.prec = 100
        u = Decimal(float(u))
        v = Decimal(float(v))
        h = Decimal(float(h))
        one = Decimal(1)
        s = 2 * h / (one + (-u).exp())
        half = s / 2
        limit = min(half, h - half)
        e = (2 * v).exp()
        tanh_v = (e - one) / (e + one)
        centre = limit * tanh_v
        bid = half - centre
        ask = half + centre
    return float(bid), float(ask)


def relative_error(value, reference):
    return abs(value - reference) / abs(reference)


def test_upper_half_without_subtraction():
    h = H
    u_values = np.concatenate([np.logspace(-300.0, 2.5, 400), [float(F32_MAX)]])
    sigmoid_plus, sigmoid_minus = stable_sigmoid_parts(u_values)
    base = h * np.tanh(u_values / 2.0)
    room = 2.0 * h * sigmoid_minus
    check(np.all(base > 0.0), "The base is not positive for some u > 0.")
    check(np.all(room >= 0.0), "The room is negative for some u > 0.")
    total_gap = float(np.abs(2.0 * base + room - 2.0 * h * sigmoid_plus).max())
    print(f"  for {len(u_values)} values of u > 0 from 1e-300 up to float32 max, base > 0 and room >= 0, so no subtraction is left")
    print(f"  2 * base + room equals 2h * sigmoid(u) within {total_gap:.3e}")
    check(total_gap < 1e-14 * h, "The upper half form does not add up to the spread.")
    u = 1e-20
    for v in [20.0, -20.0]:
        small = 0 if v > 0.0 else 1
        large = 1 - small
        reference = reference_depths(u, v, h)
        got = latent_to_quotes(np.array([u, v]), h)
        small_error = relative_error(got[small], reference[small])
        large_error = relative_error(got[large], reference[large])
        executed = execution_quotes(np.array([u, v]), h)
        executed_reference = reference_depths(float(np.float32(u)), v, h)
        executed_error = relative_error(float(executed[small]), executed_reference[small])
        sigmoid_minus_u = stable_sigmoid_parts(np.float64(u))[1]
        sigmoid_2v, sigmoid_minus_2v = stable_sigmoid_parts(np.float64(2.0 * v))
        old_bid = h - 2.0 * h * sigmoid_minus_u * sigmoid_2v
        old_ask = h - 2.0 * h * sigmoid_minus_u * sigmoid_minus_2v
        old_small = float(old_bid if small == 0 else old_ask)
        old_error = relative_error(old_small, reference[small])
        print(f"  u = 1e-20, v = {v:+.0f}: small depth {got[small]:.6e}, high precision reference {reference[small]:.6e}, relative error {small_error:.2e}")
        print(f"  the other depth has relative error {large_error:.2e}, the float32 executed small depth {float(executed[small]):.6e} has relative error {executed_error:.2e}")
        print(f"  the old form h - room * sigmoid would give {old_small:.6e}, relative error {old_error:.2e}")
        check(abs(reference[small] / 1.95874e-17 - 1.0) < 1e-5, "The reference is not the expected 1.95874e-17.")
        check(small_error < 1e-15, "The small depth is not accurate in relative terms.")
        check(large_error < 1e-15, "The large depth is not accurate in relative terms.")
        check(executed_error <= 6.0e-8, "The executed small depth is off by more than half a float32 step.")
        check(old_error > 0.5, "The old form is not a clear contrast, so this test cannot tell the two forms apart.")
    mirrored = latent_to_quotes(np.array([u, -20.0]), h)
    check(np.array_equal(latent_to_quotes(np.array([u, 20.0]), h), mirrored[::-1]), "The two signs of v are not exact mirrors at u = 1e-20.")
    u_ladder = [-30.0, -10.0, -3.0, -0.5, -1e-12, -1e-20, 0.0, 1e-20, 1e-12, 1e-6, 1e-3, 0.5, 3.0, 10.0, 30.0]
    v_ladder = [-30.0, -20.0, -15.0, -8.0, -3.0, 0.0, 3.0, 8.0, 15.0, 20.0, 30.0]
    worst_numpy = 0.0
    worst_torch = 0.0
    for u_value in u_ladder:
        for v_value in v_ladder:
            reference = reference_depths(u_value, v_value, h)
            numpy_result = latent_to_quotes(np.array([u_value, v_value]), h)
            torch_input = torch.tensor([u_value, v_value], dtype=torch.float64)
            torch_result = latent_to_quotes_torch(torch_input, h).numpy()
            for side in [0, 1]:
                worst_numpy = max(worst_numpy, relative_error(numpy_result[side], reference[side]))
                worst_torch = max(worst_torch, relative_error(torch_result[side], reference[side]))
    print(f"  {len(u_ladder) * len(v_ladder)} points in both halves against the high precision reference, largest relative error numpy {worst_numpy:.2e}, torch {worst_torch:.2e}")
    check(worst_numpy < 1e-14, "The numpy map is not accurate in relative terms on the ladder.")
    check(worst_torch < 1e-14, "The torch map is not accurate in relative terms on the ladder.")
    for v in [20.0, -20.0]:
        tensor = torch.tensor([1e-20, v], dtype=torch.float64, requires_grad=True)
        output = latent_to_quotes_torch(tensor, h)
        (output[0] + 2.0 * output[1]).backward()
        check(bool(torch.isfinite(tensor.grad).all()), f"The torch gradient is not finite at u = 1e-20, v = {v}.")
    print("  the torch gradient is finite at u = 1e-20 with v = 20 and v = -20")


def main():
    tests = [
        ("Test 1: forward map against the literal formula of Plan.md, golden values and input checks", test_forward_reference),
        ("Test 2: round trip, edges, corners and the upper half of the box", test_round_trip_and_edges),
        ("Test 3: the overshoot guard before the clip", test_overshoot_guard),
        ("Test 4: torch helper, forward values, gradients and input checks", test_torch_helper),
        ("Test 5: numerical stability, float32 execution and rejection of bad values", test_numerical_stability),
        ("Test 6: action space checks, latent box and SB3 version", test_space_contracts),
        ("Test 7: wrapper contract, double wrap guard, market seeds and model settings", test_wrapper_contract_and_seeds),
        ("Test 8: PPO accepts the finite box and SB3 passes latent actions unchanged", test_sb3_pass_through),
        ("Test 9: infinite and NaN actions", test_non_finite_actions),
        ("Test 10: rollout log probabilities, the ratio and one PPO training cycle", test_log_prob_and_ratio),
        ("Test 11: wrapper, mean path, predict path and reloaded models give the same depths", test_paths_agree),
        ("Test 12: helpers reject models of the wrong arm", test_wrong_model_types),
        ("Test 13: wrapped and unwrapped markets follow the same trajectory", test_trajectory_equivalence),
        ("Test 14: the upper half of the box has no subtraction and keeps small depths exact", test_upper_half_without_subtraction),
    ]
    for name, test in tests:
        print(name)
        test()
        print("  passed")
    print("All action map tests passed.")


if __name__ == "__main__":
    main()
