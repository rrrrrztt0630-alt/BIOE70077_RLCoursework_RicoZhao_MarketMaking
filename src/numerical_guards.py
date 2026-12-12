# This module trains PPO with numerical guards for Stage 3. Run its tests from the repo root:
#   python src/numerical_guards.py
#
# The model stays the plain PPO of stable-baselines3 1.6.2. There is no subclass and no copy of its train().
# learn_checked(bundle, steps) calls model.learn once. The guards below are on for exactly that call.
#
# 1. Entry checks, before any step.
#    torch uses one thread, and validate_arm_model of src/arm_factory.py accepts the model.
#    gamma is 0.99 and gae_lambda is 0.95, in the model and in its rollout buffer.
#    Every policy tensor has requires_grad, and Adam has the settings of Stage 2, its flags included.
#    The Adam state is empty or complete and sound.
#    The step counter, the update counter and the Adam step agree with a whole number of rollouts.
#    The steps asked for are a whole number of rollouts. A model that has trained refuses reset_num_timesteps=True.
#    A model at step 0 has no Adam state at all. A bundle at step 0 still has the generators that build_arm left,
#    so no stray random draw happened in between. A model at step 0 checks its first rollout. Only a bundle of the
#    role stage3_development or stage2_parity may switch that off. A main run takes no callback.
#    A model that failed in an earlier learn_checked call is refused first, as a bundle or as a bare PPO model.
#    FAILED_MODELS is a weak set, so the model, its attributes and its saved files stay as they were.
# 2. Checked clipping.
#    ppo.py of stable-baselines3 1.6.2 calls th.nn.utils.clip_grad_norm_ at lines 278-279.
#    It looks the function up on the module at each call, so during learn_checked I put a checked version there.
#    It calls the original with error_if_nonfinite=True, which computes the same norm, so a finite run is unchanged.
#    The plain clip_grad_norm_ scales a finite gradient whose norm overflows float32 (like 3e38) to zero, and the
#    run goes on without notice. A NaN or infinite gradient can turn into NaN. With error_if_nonfinite=True every
#    one of these stops the run before the Adam step.
# 3. Adam step hooks on the live optimizer.
#    The pre hook takes the one token that the checked clipping gives, so a step without a checked clip stops.
#    It also checks that every gradient that Adam is about to use is there and finite.
#    The post hook checks that every policy tensor is finite and that the Adam state is sound at the next step.
# 4. A read-only forward hook on the policy.
#    collect_rollouts calls the policy and only then env.step. The hook checks the observations that go in and
#    the actions, values and log probabilities that come out, so a bad action never reaches the market.
#    SB3 clips an infinite action to a finite one, so the market alone could not see it.
# 5. Stage3GuardCallback, the same for all four arms.
#    After each step it checks the actions, log probabilities and values (FiniteActionCallback of
#    src/action_maps.py), and the rewards and the next observations.
#    At the end of every rollout it checks every array of the full rollout buffer, before the update.
#    At the end of the first rollout of a run it also computes the log probabilities of the stored actions again.
#    They must equal the stored ones, so the ratio of PPO starts at 1 within 1e-5.
#    It reads the arrays of the buffer directly. rollout_buffer.get() would draw a numpy permutation and change
#    the layout of the buffer, so it is never called here.
#    Any further callback runs after the guard. A last check at the end of each rollout makes sure that no
#    further callback changed the buffer.
#    Each of the 8 arrays must have its exact shape and the dtype float32: (100, 1000, 2) for the observations and
#    the actions, (100, 1000) for the other six.
#    An external callback is a trusted hook of a development or test run. It runs before the step is stored, so it
#    could change a reward or a random number. For that reason the main runs take no callback.
#    After every update, the scalar losses that SB3 logs (train/loss, train/policy_gradient_loss, train/value_loss,
#    train/entropy_loss, train/approx_kl and train/clip_fraction) must be finite. train/explained_variance is not
#    checked, because it can be NaN when the variance of the returns is zero.
# 6. Exit checks. The call must have made exactly the steps, rollouts, updates and Adam steps asked for, and every
#    guard must have run the expected number of times. A callback that stops the run early makes it fail.
#
# Everything is put back in a finally block, also after an error. Each hook is removed on its own, so one failure
# does not leave the others behind. learn_checked refuses to run inside itself or in two threads at once, because
# the checked clipping replaces a function of the whole process. The lock is held until the exit checks and the
# report are done.
# The cleanup does not undo the training. From the start of model.learn the model counts as a failed attempt. It
# leaves FAILED_MODELS only when the call, the cleanup, every exit check and the report all succeeded.
# None of the guards draws a random number or changes a tensor, so Arm A keeps the Stage 2 hashes (Test 1).
#
# Chunks. A run of several chunks calls learn_checked once per chunk. reset_num_timesteps is False by default.
# The check of the first rollout runs at the start of a run only, unless it is asked for.
# The main runs (stage3_training and stage3_extension) cannot switch it off at the start.
#
# The tests at the bottom need the market of scripts/check_env.py and mbt_gym.

import dataclasses
import hashlib
import io
import json
import math
import os
import platform
import sys
import threading
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if __name__ == "__main__":
    # The thread variables must be set before numpy and torch are imported.
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    # As a script, Python puts the folder src itself first on sys.path, so the modules of src could be imported
    # twice. That folder is taken off the path.
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from src.action_maps import FiniteActionCallback
from src.arm_factory import (
    ADAM_SETTINGS,
    DEFAULT_SETTINGS,
    DEVELOPMENT_ROLE,
    GAMMA,
    LATENT_ARMS,
    PARITY_ROLE,
    POLICY_TENSORS,
    PRODUCTION_ROLES,
    ArmBundle,
    check_arm,
    fresh_streams,
    market_streams,
    parameter_hash,
    preserved_global_rng,
    rng_fingerprint,
    validate_arm_model,
)

GAE_LAMBDA = DEFAULT_SETTINGS["gae_lambda"]
RATIO_TOLERANCE = 1e-5
RATIO_CHUNK_ROWS = 1_000
# The clipping function of torch. learn_checked puts it back after every call.
# It must be the function of torch itself, not a wrapper that another module put there before this import.
ORIGINAL_CLIP = torch.nn.utils.clip_grad_norm_
if ORIGINAL_CLIP.__module__ != "torch.nn.utils.clip_grad":
    raise RuntimeError(f"torch.nn.utils.clip_grad_norm_ comes from {ORIGINAL_CLIP.__module__}, not from torch.")
# Adam flags that Stage 2 kept at the defaults of torch 2.14.1. Each one changes the update or how it is computed.
ADAM_FLAGS = {"maximize": False, "foreach": None, "capturable": False, "differentiable": False, "fused": None,
              "decoupled_weight_decay": False}
ADAM_STATE_KEYS = {"step", "exp_avg", "exp_avg_sq"}
# The arrays of the rollout buffer that PPO trains on. All must have their exact shape, the dtype float32 and only
# finite numbers before an update.
BUFFER_ARRAYS = ("observations", "actions", "rewards", "returns", "episode_starts", "values", "log_probs",
                 "advantages")
OBSERVATION_SIZE = 2
ACTION_SIZE = 2
# The scalar losses that SB3 1.6.2 logs after each update. train/explained_variance is left out on purpose, because
# it can be NaN when the variance of the returns is zero.
LOSS_KEYS = ("train/loss", "train/policy_gradient_loss", "train/value_loss", "train/entropy_loss",
             "train/approx_kl", "train/clip_fraction")
LEARN_LOCK = threading.Lock()
# The models that started a learn_checked call and did not finish it clean. A weak set, so a model is never changed
# and the file of PPO.save is the same. learn_checked refuses every model in it.
FAILED_MODELS = weakref.WeakSet()


@dataclasses.dataclass
class GuardReport:
    """What the guards saw during one call of learn_checked.
    The ratio fields are None if the first rollout was not checked, so the report is strict JSON."""

    arm: str
    seed: int
    total_timesteps: int
    timesteps_before: int
    n_updates_before: int
    adam_step_before: int
    expected_rollouts: int
    timesteps_after: int = 0
    n_updates_after: int = 0
    adam_step_after: int = 0
    rollouts_completed: int = 0
    rollouts_checked: int = 0
    rollouts_rechecked: int = 0
    checked_clip_count: int = 0
    optimizer_step_count: int = 0
    post_step_checks: int = 0
    max_gradient_norm: float = 0.0
    forward_checks: int = 0
    finite_action_checks: int = 0
    loss_checks: int = 0
    first_rollout_checked: bool = False
    ratio_rows: int = 0
    max_abs_log_prob_diff: object = None
    max_abs_ratio_diff: object = None
    ratio_check_rng_unchanged: object = None
    ratio_check_buffer_unchanged: object = None
    parameter_hash_after: str = ""
    seconds: float = 0.0

    def to_json(self):
        """Returns the report as strict JSON. A NaN or an infinite value raises a ValueError."""
        return json.dumps(dataclasses.asdict(self), allow_nan=False, sort_keys=True)


# Entry checks

def check_threads():
    threads = torch.get_num_threads()
    if threads != 1:
        raise RuntimeError(f"torch uses {threads} threads. Stage 3 trains with exactly one.")


def rollout_size(model):
    """The steps of one rollout: n_steps steps of every environment, 100,000 in Stage 3."""
    return model.n_steps * model.n_envs


def adam_steps_per_update(model):
    """The Adam steps of one call of train(): n_epochs passes over the buffer in minibatches of batch_size."""
    return model.n_epochs * math.ceil(rollout_size(model) / model.batch_size)


def check_rollout_settings(model):
    """Stops unless gamma and gae_lambda are 0.99 and 0.95 in the model and in the rollout buffer.
    The buffer computes the returns and the advantages with its own copies of the two values."""
    buffer = model.rollout_buffer
    if type(buffer) is not RolloutBuffer:
        raise ValueError(f"The rollout buffer is a {type(buffer).__name__}. It must be the plain RolloutBuffer.")
    for owner, holder in (("model", model), ("rollout buffer", buffer)):
        for name, value in (("gamma", GAMMA), ("gae_lambda", GAE_LAMBDA)):
            found = getattr(holder, name)
            if type(found) is not float or found != value:
                raise ValueError(f"The {name} of the {owner} is {found!r}. It must be {value!r}.")


def check_requires_grad(policy):
    """Stops unless the policy has its 13 tensors and every one of them is trained."""
    named = list(policy.named_parameters())
    if len(named) != POLICY_TENSORS:
        raise ValueError(f"The policy has {len(named)} parameter tensors. It must have {POLICY_TENSORS}.")
    frozen = [name for name, parameter in named if not parameter.requires_grad]
    if frozen:
        raise ValueError(f"The policy tensors {frozen} have requires_grad=False. PPO must train all of them.")


def check_adam_settings(optimizer):
    """Stops unless the optimizer is Adam with the settings of Stage 2, flags included, with their exact types."""
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError(f"The optimizer is {type(optimizer).__name__}. It must be Adam.")
    if len(optimizer.param_groups) != 1:
        raise ValueError(f"The optimizer has {len(optimizer.param_groups)} parameter groups. It must have one.")
    group = optimizer.param_groups[0]
    expected = dict(ADAM_SETTINGS)
    expected.update(ADAM_FLAGS)
    for name, value in expected.items():
        if name not in group or group[name] != value or type(group[name]) is not type(value):
            raise ValueError(f"The Adam setting {name} is {group.get(name)!r}. It must be {value!r}.")


def check_finite_parameters(policy):
    for name, parameter in policy.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise FloatingPointError(f"The policy tensor {name} is not finite after an Adam step.")


def check_gradients(policy):
    """Stops unless every policy tensor has a finite gradient of its own shape, dtype and device."""
    for name, parameter in policy.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            raise RuntimeError(f"The policy tensor {name} has no gradient before the Adam step.")
        if (gradient.shape != parameter.shape or gradient.dtype != parameter.dtype
                or gradient.device != parameter.device):
            raise RuntimeError(f"The gradient of {name} does not have the shape, dtype and device of its tensor.")
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError(f"The gradient of {name} is not finite after the checked clip.")


def check_adam_state(policy, expected_step=None):
    """Stops unless the Adam state is empty or complete and sound. Returns its step count.
    Empty means no entry at all. Complete means a non-empty entry for each of the 13 policy tensors and nothing else,
    each with exactly step, exp_avg and exp_avg_sq.
    The step must be a float32 scalar tensor on the CPU, as torch 2.14.1 stores it, holding the same finite
    non-negative integer everywhere, and expected_step if given.
    The moments must have the shape, dtype and device of their tensor and be finite, and exp_avg_sq must be >= 0."""
    optimizer = policy.optimizer
    named = list(policy.named_parameters())
    if len(named) != POLICY_TENSORS:
        raise ValueError(f"The policy has {len(named)} parameter tensors. It must have {POLICY_TENSORS}.")
    known = {id(parameter) for _, parameter in named}
    if any(id(key) not in known for key in optimizer.state):
        raise ValueError("The Adam state holds a tensor that is not a parameter of the policy.")
    if len(optimizer.state) == 0:
        if expected_step not in (None, 0):
            raise ValueError(f"The Adam state is empty, but it must be at step {expected_step}.")
        return 0
    missing = [name for name, parameter in named if not optimizer.state.get(parameter)]
    if missing:
        raise ValueError(f"The Adam state covers only some policy tensors. It misses {missing}.")
    steps = set()
    for name, parameter in named:
        entry = optimizer.state[parameter]
        if set(entry) != ADAM_STATE_KEYS:
            raise ValueError(f"The Adam state of {name} has the keys {sorted(entry)}, not {sorted(ADAM_STATE_KEYS)}.")
        step = entry["step"]
        if (not torch.is_tensor(step) or step.dim() != 0 or step.dtype != torch.float32
                or step.device.type != "cpu"):
            raise ValueError(f"The Adam step of {name} is not a float32 scalar tensor on the CPU.")
        value = float(step)
        if not math.isfinite(value) or value < 0 or value != int(value):
            raise ValueError(f"The Adam step of {name} is {value}. It must be a finite non-negative integer.")
        steps.add(int(value))
        for key in ("exp_avg", "exp_avg_sq"):
            moment = entry[key]
            if (moment.shape != parameter.shape or moment.dtype != parameter.dtype
                    or moment.device != parameter.device):
                raise ValueError(f"The Adam moment {key} of {name} has the shape {tuple(moment.shape)}, the dtype "
                                 f"{moment.dtype} and the device {moment.device}, not those of its tensor.")
            if not bool(torch.isfinite(moment).all()):
                raise FloatingPointError(f"The Adam moment {key} of {name} is not finite.")
        if bool((entry["exp_avg_sq"] < 0).any()):
            raise FloatingPointError(f"The Adam moment exp_avg_sq of {name} has a negative entry.")
    if len(steps) != 1:
        raise ValueError(f"The Adam steps differ between the policy tensors: {sorted(steps)}.")
    step = steps.pop()
    if expected_step is not None and step != expected_step:
        raise ValueError(f"The Adam state is at step {step}. It must be at step {expected_step}.")
    return step


def check_training_history(model, adam_step):
    """Stops unless the step counter, the update counter and the Adam step describe the same whole number of
    rollouts: k rollouts mean k * 100,000 steps, k * 3 updates and k * 30 Adam steps. Returns k.
    A model that has trained must keep its last observation, so the next chunk goes on without a reset."""
    size = rollout_size(model)
    if type(model.num_timesteps) is not int or model.num_timesteps < 0 or model.num_timesteps % size != 0:
        raise ValueError(f"The model has made {model.num_timesteps} steps, which is not a whole number of rollouts "
                         f"of {size:,} steps.")
    rollouts = model.num_timesteps // size
    if model._n_updates != rollouts * model.n_epochs or adam_step != rollouts * adam_steps_per_update(model):
        raise ValueError(f"The training history does not agree: {model.num_timesteps:,} steps are {rollouts} "
                         f"rollouts, but the model counts {model._n_updates} updates and Adam is at step {adam_step}. "
                         f"They must be {rollouts * model.n_epochs} and {rollouts * adam_steps_per_update(model)}.")
    if rollouts == 0 and len(model.policy.optimizer.state) != 0:
        raise ValueError("The model is at step 0, but its Adam state is not empty. A fresh model has no Adam state.")
    if rollouts > 0 and model._last_obs is None:
        raise ValueError("The model has trained but has no last observation, so the next chunk would reset it.")
    return rollouts


def validate_training_entry(model, arm, seed=None):
    """Runs every entry check of a model and returns the Adam step count of the model.
    My own checks come first, so their messages name the problem. validate_arm_model then checks the whole arm."""
    check_arm(arm)
    if type(model) is not PPO:
        raise TypeError(f"The model is a {type(model).__name__}. It must be PPO.")
    check_threads()
    check_rollout_settings(model)
    check_requires_grad(model.policy)
    check_adam_settings(model.policy.optimizer)
    step = check_adam_state(model.policy)
    check_training_history(model, step)
    validate_arm_model(model, arm, seed)
    if model.get_env() is None:
        raise ValueError("The model has no environment to train on.")
    return step


def resolve_target(target, arm, seed):
    """Returns the model, the arm, the seed and the role of an ArmBundle, or of a PPO model with its arm.
    A PPO model has no role, so the rules of the main runs do not apply to it."""
    if isinstance(target, ArmBundle):
        if arm is not None and arm != target.arm:
            raise ValueError(f"The bundle is Arm {target.arm}, not Arm {arm}.")
        if seed is not None and seed != target.seed:
            raise ValueError(f"The bundle has the seed {target.seed}, not {seed}.")
        if target.model.get_env() is not target.env:
            raise ValueError("The model of the bundle no longer trains on the environment of the bundle.")
        return target.model, target.arm, target.seed, target.role
    if type(target) is PPO:
        if arm is None:
            raise ValueError("A PPO model needs its arm, so that it can be validated.")
        return target, arm, seed, None
    raise TypeError(f"learn_checked needs an ArmBundle or a PPO model, not a {type(target).__name__}.")


# Checks of the rollout buffer

def check_rollout_buffer(model):
    """Stops unless the rollout buffer is full, not yet flattened by get(), has the exact shape and the dtype float32
    in every array that PPO trains on, and holds only finite numbers in them."""
    buffer = model.rollout_buffer
    if not buffer.full or buffer.generator_ready or buffer.pos != buffer.buffer_size:
        raise ValueError("The rollout buffer must be full and not yet flattened by rollout_buffer.get().")
    if buffer.buffer_size != model.n_steps or buffer.n_envs != model.n_envs:
        raise ValueError(f"The rollout buffer holds {buffer.buffer_size} steps of {buffer.n_envs} environments.")
    rows = (model.n_steps, model.n_envs)
    shapes = {name: rows for name in BUFFER_ARRAYS}
    shapes["observations"] = rows + (OBSERVATION_SIZE,)
    shapes["actions"] = rows + (ACTION_SIZE,)
    for name in BUFFER_ARRAYS:
        array = getattr(buffer, name)
        if not isinstance(array, np.ndarray) or array.shape != shapes[name]:
            raise ValueError(f"The buffer array {name} has the shape {getattr(array, 'shape', None)}. "
                             f"It must have {shapes[name]}.")
        if array.dtype != np.float32:
            raise ValueError(f"The buffer array {name} has the dtype {array.dtype}. It must be float32.")
        if not np.all(np.isfinite(array)):
            raise FloatingPointError(f"The buffer array {name} is not finite. The update does not start.")


def buffer_digest(buffer):
    """A SHA-256 of every array of the rollout buffer, with its name, shape and dtype, and of its counters."""
    digest = hashlib.sha256()
    digest.update(repr((buffer.pos, buffer.full, buffer.generator_ready, buffer.buffer_size,
                        buffer.n_envs)).encode())
    for name in BUFFER_ARRAYS:
        array = getattr(buffer, name)
        digest.update(repr((name, array.shape, str(array.dtype))).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def first_rollout_ratio(model):
    """Computes the log probabilities of the stored actions of the full rollout buffer again and compares them with
    the stored ones. Returns (rows, max |new - old|, max |exp(new - old) - 1|, generators unchanged, buffer unchanged).
    It reads copies of the arrays in chunks of 1,000 rows under no_grad, and never calls rollout_buffer.get().
    The global generators are put back in any case. It stops if they or the buffer changed, if the buffer is not a
    full rollout, or if a difference is above 1e-5."""
    check_rollout_buffer(model)
    buffer = model.rollout_buffer
    observations = buffer.observations.reshape((-1,) + tuple(buffer.obs_shape))
    actions = buffer.actions.reshape(-1, buffer.action_dim)
    old = buffer.log_probs.reshape(-1)
    rows = old.shape[0]
    if rows != rollout_size(model) or observations.shape[0] != rows or actions.shape[0] != rows:
        raise ValueError(f"The rollout buffer holds {rows} rows. It must hold {rollout_size(model)}.")
    policy = model.policy
    was_training = policy.training
    digest_before = buffer_digest(buffer)
    largest_log = 0.0
    largest_ratio = 0.0
    with preserved_global_rng():
        rng_before = rng_fingerprint()
        policy.set_training_mode(False)
        try:
            with torch.no_grad():
                for start in range(0, rows, RATIO_CHUNK_ROWS):
                    stop = min(start + RATIO_CHUNK_ROWS, rows)
                    obs = torch.tensor(observations[start:stop], device=model.device)
                    acts = torch.tensor(actions[start:stop], device=model.device)
                    _, log_prob, _ = policy.evaluate_actions(obs, acts)
                    if tuple(log_prob.shape) != (stop - start,):
                        raise RuntimeError(f"evaluate_actions returned log probabilities of the shape "
                                           f"{tuple(log_prob.shape)}, not one per row.")
                    new = log_prob.double().cpu().numpy()
                    difference = new - old[start:stop].astype(np.float64)
                    ratio = np.abs(np.expm1(difference))
                    if not (np.all(np.isfinite(difference)) and np.all(np.isfinite(ratio))):
                        raise FloatingPointError("A log probability of the first rollout is not finite.")
                    largest_log = max(largest_log, float(np.max(np.abs(difference))))
                    largest_ratio = max(largest_ratio, float(np.max(ratio)))
        finally:
            policy.set_training_mode(was_training)
        rng_unchanged = rng_fingerprint() == rng_before
    if not rng_unchanged:
        raise RuntimeError("The ratio check drew a global random number. The generators were put back.")
    buffer_unchanged = buffer_digest(buffer) == digest_before
    if not buffer_unchanged:
        raise RuntimeError("The ratio check changed the rollout buffer.")
    if largest_log > RATIO_TOLERANCE or largest_ratio > RATIO_TOLERANCE:
        raise FloatingPointError(f"In the first rollout the log probabilities differ by up to {largest_log:.3e} and "
                                 f"the ratio by up to {largest_ratio:.3e}. Both must be within {RATIO_TOLERANCE}.")
    return rows, largest_log, largest_ratio, rng_unchanged, buffer_unchanged


def check_fresh_start(bundle):
    """Stops unless a bundle at step 0 still has the generators that build_arm left, the global ones and the four of
    its market. A random draw between build_arm and learn_checked would move the whole run."""
    if rng_fingerprint() != bundle.rng_fingerprint:
        raise RuntimeError("A global random generator moved between build_arm and learn_checked.")
    if market_streams(bundle.market) != fresh_streams(bundle.seed):
        raise RuntimeError("A market generator moved between build_arm and learn_checked.")


def check_training_losses(model, report):
    """Stops unless every scalar loss that SB3 logged after its last update is finite. explained_variance is not
    one of them, because it can be NaN when the variance of the returns is zero."""
    logged = model.logger.name_to_value
    missing = [key for key in LOSS_KEYS if key not in logged]
    if missing:
        raise RuntimeError(f"SB3 did not log {missing} after the update, so its losses cannot be checked.")
    bad = {}
    for key in LOSS_KEYS:
        if not np.all(np.isfinite(np.asarray(logged[key], dtype=np.float64))):
            bad[key] = logged[key]
    if bad:
        raise FloatingPointError(f"The training losses {bad} are not finite after the update.")
    report.loss_checks += 1


class Stage3GuardCallback(FiniteActionCallback):
    """The callback of every Stage 3 run, the same for all four arms.
    After each step it checks the sampled actions, log probabilities and values (FiniteActionCallback), and then the
    rewards, the next observations and the terminal observations of finished episodes.
    At the end of every rollout it checks the whole buffer. If check_ratio is true, it also checks the first rollout
    once, after the returns and before the update. It keeps a digest of the buffer for BufferRecheckCallback."""

    def __init__(self, report, check_ratio):
        super().__init__()
        self.report = report
        self.check_ratio = bool(check_ratio)
        self.ratio_done = False
        self.digest = None

    def _on_step(self):
        result = super()._on_step()
        if not np.all(np.isfinite(np.asarray(self.locals["rewards"]))):
            raise FloatingPointError("The market returned a reward that is not finite.")
        if not np.all(np.isfinite(np.asarray(self.locals["new_obs"]))):
            raise FloatingPointError("The market returned an observation that is not finite.")
        infos = self.locals["infos"]
        for index in np.flatnonzero(np.asarray(self.locals["dones"])):
            terminal = infos[index].get("terminal_observation")
            if terminal is not None and not np.all(np.isfinite(np.asarray(terminal))):
                raise FloatingPointError("The market returned a terminal observation that is not finite.")
        self.report.finite_action_checks += 1
        return result

    def _on_rollout_start(self):
        # The update of the rollout before has logged its losses by now. The last update is checked at the exit.
        if self.report.loss_checks < self.report.rollouts_checked:
            check_training_losses(self.model, self.report)

    def _on_rollout_end(self):
        check_rollout_buffer(self.model)
        self.report.rollouts_checked += 1
        if self.check_ratio and not self.ratio_done:
            self.ratio_done = True
            rows, largest_log, largest_ratio, rng_unchanged, buffer_unchanged = first_rollout_ratio(self.model)
            self.report.first_rollout_checked = True
            self.report.ratio_rows = rows
            self.report.max_abs_log_prob_diff = largest_log
            self.report.max_abs_ratio_diff = largest_ratio
            self.report.ratio_check_rng_unchanged = rng_unchanged
            self.report.ratio_check_buffer_unchanged = buffer_unchanged
        self.digest = buffer_digest(self.model.rollout_buffer)


class BufferRecheckCallback(BaseCallback):
    """Runs last at the end of every rollout. It stops unless the buffer is still finite and exactly the buffer that
    Stage3GuardCallback checked, so a further callback cannot change it before the update."""

    def __init__(self, guard):
        super().__init__()
        self.guard = guard

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        check_rollout_buffer(self.model)
        if buffer_digest(self.model.rollout_buffer) != self.guard.digest:
            raise RuntimeError("A callback changed the rollout buffer after the guard checked it.")
        self.guard.report.rollouts_rechecked += 1


# learn_checked

def combined_callback(guard, callback):
    """Puts the guard callback first, any further callbacks after it and the recheck of the buffer last."""
    extra = []
    if callback is not None:
        extra = list(callback) if isinstance(callback, (list, tuple)) else [callback]
    for item in extra:
        if not isinstance(item, BaseCallback):
            raise TypeError(f"A callback must be a BaseCallback, not a {type(item).__name__}.")
    return CallbackList([guard] + extra + [BufferRecheckCallback(guard)])


def learn_checked(target, total_timesteps, arm=None, *, seed=None, callback=None, reset_num_timesteps=False,
                  check_first_rollout_ratio="auto", log_interval=1):
    """Trains with model.learn(total_timesteps) under every guard and returns a GuardReport.
    target is an ArmBundle of src/arm_factory.py, or a PPO model with its arm (and its seed, if it is to be checked).
    total_timesteps must be a whole number of rollouts of 100,000 steps.
    reset_num_timesteps=True is only allowed on a model that has not trained. The default False continues the run.
    check_first_rollout_ratio is True, False or "auto". "auto" checks the first rollout only if the model has made
    no step yet, so later chunks skip it. A main run at step 0 cannot switch it off.
    A model that failed in an earlier call is refused. A main run takes no callback. A callback of a development or
    test run is a trusted hook.
    Every hook and the clipping function are put back in a finally block, also after an error. The lock is held
    until the report is made, and the model leaves FAILED_MODELS only then."""
    if not LEARN_LOCK.acquire(blocking=False):
        raise RuntimeError("learn_checked is already running in this process. It cannot be nested or run in two "
                           "threads at once.")
    handles = []
    patched = False
    # The lock is held until the exit checks and the report are done, and it is released in the outer finally.
    try:
        if torch.nn.utils.clip_grad_norm_ is not ORIGINAL_CLIP:
            raise RuntimeError("torch.nn.utils.clip_grad_norm_ is not the function of torch. Another guard is active.")
        model, arm, seed, role = resolve_target(target, arm, seed)
        if model in FAILED_MODELS:
            raise RuntimeError("This model failed in an earlier learn_checked call and cannot be used again. Its "
                               "training state is not trustworthy, so build a new model from scratch with build_arm.")
        if callback is not None and role in PRODUCTION_ROLES:
            raise ValueError(f"A main run ({role}) takes no external callback. A callback runs before the step is "
                             f"stored, so it could change a reward or a random number.")
        size = rollout_size(model)
        if type(total_timesteps) is not int or total_timesteps <= 0 or total_timesteps % size != 0:
            raise ValueError(f"total_timesteps is {total_timesteps!r}. It must be a positive whole number of "
                             f"rollouts of {size:,} steps.")
        if type(reset_num_timesteps) is not bool:
            raise TypeError("reset_num_timesteps must be True or False.")
        adam_step = validate_training_entry(model, arm, seed)
        if reset_num_timesteps and (model.num_timesteps > 0 or model._n_updates > 0 or adam_step > 0):
            raise ValueError("reset_num_timesteps=True on a model that has trained would reset the step counter and "
                             "the market in the middle of a run. A later chunk uses False.")
        if check_first_rollout_ratio == "auto":
            check_ratio = model.num_timesteps == 0
        elif type(check_first_rollout_ratio) is bool:
            check_ratio = check_first_rollout_ratio
        else:
            raise ValueError("check_first_rollout_ratio must be True, False or \"auto\".")
        if model.num_timesteps == 0:
            if not check_ratio and role not in (DEVELOPMENT_ROLE, PARITY_ROLE):
                raise ValueError(f"A model at step 0 must check its first rollout (role {role}). Only a bundle of the "
                                 f"role {DEVELOPMENT_ROLE} or {PARITY_ROLE} can switch it off.")
            if isinstance(target, ArmBundle):
                check_fresh_start(target)

        policy = model.policy
        optimizer = policy.optimizer
        parameter_ids = [id(parameter) for parameter in policy.parameters()]
        report = GuardReport(arm=arm, seed=model.seed, total_timesteps=total_timesteps,
                             timesteps_before=model.num_timesteps, n_updates_before=model._n_updates,
                             adam_step_before=adam_step, expected_rollouts=total_timesteps // size)
        tokens = {"clip": 0}

        def checked_clip(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
            if tokens["clip"] != 0:
                raise RuntimeError("The gradients were clipped twice without an Adam step in between.")
            tensors = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
            if [id(tensor) for tensor in tensors] != parameter_ids:
                raise RuntimeError("clip_grad_norm_ was called on other parameters than those of the policy.")
            if max_norm != model.max_grad_norm or norm_type != 2.0:
                raise RuntimeError(f"clip_grad_norm_ was called with max_norm {max_norm} and norm_type {norm_type}. "
                                   f"PPO uses {model.max_grad_norm} and 2.0.")
            try:
                norm = ORIGINAL_CLIP(tensors, max_norm, norm_type=norm_type, error_if_nonfinite=True,
                                     foreach=foreach)
            except RuntimeError as error:
                # Only the error of error_if_nonfinite becomes a FloatingPointError. Any other error stays as it is.
                if "non-finite" not in str(error):
                    raise
                raise FloatingPointError("The gradient norm is not finite, so the run stops before the Adam step.") \
                    from error
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError(f"The gradient norm {float(norm)} is not finite.")
            tokens["clip"] = 1
            report.checked_clip_count += 1
            report.max_gradient_norm = max(report.max_gradient_norm, float(norm))
            return norm

        def before_step(optimizer_, args, kwargs):
            if tokens["clip"] != 1:
                raise RuntimeError("An Adam step was started without a checked clip of the gradients.")
            tokens["clip"] = 0
            check_gradients(policy)
            report.optimizer_step_count += 1
            return None

        def after_step(optimizer_, args, kwargs):
            check_finite_parameters(policy)
            check_adam_state(policy, adam_step + report.optimizer_step_count)
            report.post_step_checks += 1
            return None

        def check_forward(module, inputs, output):
            # Read only: it returns None, so the outputs go on unchanged, and it draws no random number.
            if not inputs or not bool(torch.isfinite(inputs[0]).all()):
                raise FloatingPointError("The policy was given observations that are not finite. "
                                         "The rollout stops before env.step.")
            if not isinstance(output, tuple) or len(output) != 3:
                raise RuntimeError("The policy did not return (actions, values, log probabilities).")
            for name, tensor in zip(("actions", "values", "log probabilities"), output):
                if not bool(torch.isfinite(tensor).all()):
                    raise FloatingPointError(f"The policy returned {name} that are not finite. "
                                             "The rollout stops before env.step.")
            report.forward_checks += 1
            return None

        guard = Stage3GuardCallback(report, check_ratio)
        callbacks = combined_callback(guard, callback)
        start = time.perf_counter()
        cleanup_errors = []
        try:
            handles.append(policy.register_forward_hook(check_forward))
            handles.append(optimizer.register_step_pre_hook(before_step))
            handles.append(optimizer.register_step_post_hook(after_step))
            torch.nn.utils.clip_grad_norm_ = checked_clip
            patched = True
            # From here on the model counts as failed. It is taken out again at the very end of this function.
            FAILED_MODELS.add(model)
            model.learn(total_timesteps=total_timesteps, callback=callbacks, log_interval=log_interval,
                        reset_num_timesteps=reset_num_timesteps)
            if model.policy is not policy or model.policy.optimizer is not optimizer:
                raise RuntimeError("The policy or its optimizer was replaced during the training.")
            if tokens["clip"] != 0:
                raise RuntimeError("The gradients were clipped once more without an Adam step.")
        finally:
            # Every step of the cleanup runs on its own, so a failing step cannot leave the others undone.
            if patched:
                try:
                    torch.nn.utils.clip_grad_norm_ = ORIGINAL_CLIP
                except Exception as error:
                    cleanup_errors.append(error)
            for handle in reversed(handles):
                try:
                    handle.remove()
                except Exception as error:
                    cleanup_errors.append(error)
        if cleanup_errors:
            raise RuntimeError(f"{len(cleanup_errors)} steps of the cleanup failed. The first error is: "
                               f"{cleanup_errors[0]!r}") from cleanup_errors[0]

        # Checks of the whole call. The expected counts come from the steps asked for, so a call that stopped
        # early fails here. The lock is still held and the model is still in FAILED_MODELS.
        rollouts = report.expected_rollouts
        found = {
            "steps": model.num_timesteps - report.timesteps_before,
            "updates": model._n_updates - report.n_updates_before,
            "Adam steps": report.optimizer_step_count,
            "checked clips": report.checked_clip_count,
            "post step checks": report.post_step_checks,
            "forward checks": report.forward_checks,
            "finite action checks": report.finite_action_checks,
            "rollout checks": report.rollouts_checked,
            "rollout rechecks": report.rollouts_rechecked,
        }
        expected = {
            "steps": total_timesteps,
            "updates": rollouts * model.n_epochs,
            "Adam steps": rollouts * adam_steps_per_update(model),
            "checked clips": rollouts * adam_steps_per_update(model),
            "post step checks": rollouts * adam_steps_per_update(model),
            "forward checks": rollouts * model.n_steps,
            "finite action checks": rollouts * model.n_steps,
            "rollout checks": rollouts,
            "rollout rechecks": rollouts,
        }
        wrong = {name: (found[name], expected[name]) for name in expected if found[name] != expected[name]}
        if wrong:
            raise RuntimeError(f"The training call is incomplete or a guard did not run as often as it must "
                               f"(found, expected): {wrong}.")
        # The losses of the last update. The losses of the updates before were checked at the start of each rollout.
        check_training_losses(model, report)
        if report.loss_checks != rollouts:
            raise RuntimeError(f"The training losses were checked {report.loss_checks} times, not {rollouts}.")
        if check_ratio and not (report.first_rollout_checked and report.ratio_rows == size):
            raise RuntimeError("The first rollout was to be checked, but the check did not cover one full rollout.")
        check_finite_parameters(policy)
        report.adam_step_after = check_adam_state(policy, adam_step + expected["Adam steps"])
        report.rollouts_completed = check_training_history(model, report.adam_step_after) - (
            report.timesteps_before // size)
        validate_arm_model(model, arm, seed)
        check_threads()
        report.timesteps_after = model.num_timesteps
        report.n_updates_after = model._n_updates
        report.parameter_hash_after = parameter_hash(model)
        report.seconds = time.perf_counter() - start
        report.to_json()
        # Only now is the attempt clean. A failure anywhere above leaves the model in FAILED_MODELS.
        FAILED_MODELS.discard(model)
        return report
    finally:
        LEARN_LOCK.release()


def guard_hook_counts(model):
    """The number of forward hooks on the policy and of step hooks on its optimizer, to find stray hooks."""
    optimizer = model.policy.optimizer
    return (len(model.policy._forward_hooks), len(model.policy._forward_pre_hooks),
            len(optimizer._optimizer_step_pre_hooks), len(optimizer._optimizer_step_post_hooks))


# Everything below is the test code. It needs mbt_gym, so it is only used when I run this file.

if __name__ == "__main__":
    import src.arm_factory as factory
    from src.arm_factory import (
        ARMS,
        CHILD_REPORT,
        DEV_SEED,
        LAPTOP_100K_HASH,
        LAPTOP_PARITY_SEED,
        LAPTOP_STEP0_HASH,
        PARITY_STEPS,
        PARITY_TIMEOUT,
        PROBE_CALIBRATION,
        REQUIRE_LAPTOP_FLAG,
        STAGE2_CHILD,
        build_arm,
        changed_names,
        check,
        configure_torch_threads,
        expect_error,
        registry_seeds,
        run_jobs,
        tensors_of,
    )
    import ppo_train

LEARN_LINE = "model.learn(total_timesteps=steps, reset_num_timesteps=False)"
GUARDED_LEARN = "guard = learn_checked(bundle, steps, reset_num_timesteps=False)"
REPORT_LINE = 'print(json.dumps({"step0": first,'
TAGGED_REPORT_LINE = 'print("REPORT " + json.dumps({"step0": first,'
GUARDED_HEAD = """
import sys
sys.path.insert(0, sys.argv[1])
from src.arm_factory import PARITY_ROLE, build_arm, parameter_hash
from src.numerical_guards import learn_checked
seed, steps = int(sys.argv[2]), int(sys.argv[3])
bundle = build_arm("A", seed, PARITY_ROLE)
model, market = bundle.model, bundle.market
hash_of = parameter_hash
"""
GUARDED_TAIL = """
print("GUARD " + guard.to_json())
"""


def tagged_line(output, tag):
    """Returns the JSON of the one output line that starts with the tag. Other printed lines are ignored."""
    lines = [line[len(tag) + 1:] for line in output.splitlines() if line.startswith(tag + " ")]
    check(len(lines) == 1, f"The child printed {len(lines)} lines with the tag {tag}, not one.")
    return json.loads(lines[0])


def fresh(arm, calibrated=False):
    """A new bundle of the arm on the development seed. B and D get the probe calibration if asked."""
    calibration = PROBE_CALIBRATION if calibrated and arm in LATENT_ARMS else None
    return build_arm(arm, DEV_SEED, DEVELOPMENT_ROLE, calibration)


def adam_state_hash(model):
    """A SHA-256 of the step and both moments of every policy tensor, as the child report of arm_factory.py."""
    digest = hashlib.sha256()
    for name, parameter in model.policy.named_parameters():
        entry = model.policy.optimizer.state[parameter]
        digest.update(name.encode())
        digest.update(repr(float(entry["step"])).encode())
        digest.update(entry["exp_avg"].numpy().tobytes())
        digest.update(entry["exp_avg_sq"].numpy().tobytes())
    return digest.hexdigest()


def adam_steps_of(model):
    return {int(float(entry["step"])) for entry in model.policy.optimizer.state.values()}


def check_clean(model, counts, label):
    """Stops unless learn_checked left no hook, no patched clipping and no held lock behind."""
    check(guard_hook_counts(model) == counts, f"{label}: a hook was left on the policy or the optimizer.")
    check(torch.nn.utils.clip_grad_norm_ is ORIGINAL_CLIP, f"{label}: clip_grad_norm_ was not put back.")
    check(not LEARN_LOCK.locked(), f"{label}: the lock of learn_checked is still held.")


class count_steps:
    """Counts the calls of step_async of the environment below VecMonitor, while the block runs."""

    def __init__(self, bundle):
        self.target = bundle.env.venv
        self.calls = 0

    def __enter__(self):
        original = self.target.step_async

        def counted(actions):
            self.calls += 1
            return original(actions)

        self.target.step_async = counted
        return self

    def __exit__(self, *details):
        del self.target.step_async
        return False


class count_resets:
    """Counts the calls of reset of the environment of the bundle, while the block runs."""

    def __init__(self, bundle):
        self.target = bundle.env
        self.calls = 0

    def __enter__(self):
        original = self.target.reset

        def counted(*args, **kwargs):
            self.calls += 1
            return original(*args, **kwargs)

        self.target.reset = counted
        return self

    def __exit__(self, *details):
        del self.target.reset
        return False


class CallOnRollout(BaseCallback):
    """Runs a function once, at the end of the first rollout or at the first step, for the tests."""

    def __init__(self, function, at_step=False):
        super().__init__()
        self.function = function
        self.at_step = at_step
        self.done = False

    def _on_step(self):
        if self.at_step and not self.done:
            self.done = True
            self.function(self.model)
        return True

    def _on_rollout_end(self):
        if not self.at_step and not self.done:
            self.done = True
            self.function(self.model)


class StopAtStep(BaseCallback):
    """Returns False at the given step of the call, which makes SB3 end the training early without an error."""

    def __init__(self, step):
        super().__init__()
        self.step = step
        self.calls = 0

    def _on_step(self):
        self.calls += 1
        return self.calls < self.step


def test_stage2_parity():
    check(CHILD_REPORT.count(LEARN_LINE) == 1 and CHILD_REPORT.count(REPORT_LINE) == 1,
          "The child report of arm_factory.py no longer has its learn line and its report line.")
    stage2_child = STAGE2_CHILD.replace(REPORT_LINE, TAGGED_REPORT_LINE)
    guarded_report = CHILD_REPORT.replace(LEARN_LINE, GUARDED_LEARN).replace(REPORT_LINE, TAGGED_REPORT_LINE)
    guarded_child = GUARDED_HEAD + guarded_report + GUARDED_TAIL
    seed = LAPTOP_PARITY_SEED
    jobs = {
        "stage2": [sys.executable, "-B", "-c", stage2_child, str(ROOT / "scripts"), str(seed), str(PARITY_STEPS)],
        "guarded": [sys.executable, "-B", "-c", guarded_child, str(ROOT), str(seed), str(PARITY_STEPS)],
    }
    start = time.perf_counter()
    outputs = run_jobs(jobs, PARITY_TIMEOUT)
    seconds = time.perf_counter() - start
    old = tagged_line(outputs["stage2"], "REPORT")
    new = tagged_line(outputs["guarded"], "REPORT")
    guard = tagged_line(outputs["guarded"], "GUARD")
    check(set(old) == set(new), "The two reports have different keys.")
    for key in old:
        check(old[key] == new[key], f"The guarded {PARITY_STEPS:,} step run differs from Stage 2 in {key}: "
                                    f"{old[key]} and {new[key]}.")
    adam = PARITY_STEPS // ppo_train.PPO_BATCH_SIZE * ppo_train.PPO_N_EPOCHS
    check(old["num_timesteps"] == PARITY_STEPS and old["n_updates"] == ppo_train.PPO_N_EPOCHS == 3,
          f"The run made {old['num_timesteps']} steps and {old['n_updates']} updates.")
    check(old["adam_steps"] == [adam] == [30], f"Adam made {old['adam_steps']} steps. It must make 30.")
    check(old["adam_parameters"] == POLICY_TENSORS and old["threads"] == 1, "Adam state or threads differ.")
    for name in ("checked_clip_count", "optimizer_step_count", "post_step_checks", "adam_step_after"):
        check(guard[name] == 30, f"The guard report has {name} = {guard[name]}, not 30.")
    check(guard["n_updates_after"] == 3 and guard["rollouts_completed"] == 1 and guard["rollouts_checked"] == 1
          and guard["rollouts_rechecked"] == 1, "The guard report has wrong rollout counts.")
    check(guard["first_rollout_checked"] and guard["ratio_rows"] == PARITY_STEPS, "The first rollout was not checked.")
    check(guard["max_abs_ratio_diff"] <= RATIO_TOLERANCE and guard["max_abs_log_prob_diff"] <= RATIO_TOLERANCE,
          f"The first rollout ratio differs by {guard['max_abs_ratio_diff']}.")
    check(guard["ratio_check_rng_unchanged"] is True and guard["ratio_check_buffer_unchanged"] is True,
          "The ratio check changed a generator or the buffer.")
    check(guard["forward_checks"] == 100 and guard["finite_action_checks"] == 100,
          f"The forward hook ran {guard['forward_checks']} times and the callback {guard['finite_action_checks']}.")
    check(guard["parameter_hash_after"] == old["final"], "The hash in the guard report differs.")
    print(f"  {PARITY_STEPS:,} steps in two fresh processes ({seconds:.1f} s): Stage 2 make_model + learn and")
    print("    build_arm(\"A\", 1000, \"stage2_parity\") + learn_checked with every guard agree bit for bit in")
    print(f"    the hash at step 0 {old['step0'][:16]}... and at {PARITY_STEPS:,} {old['final'][:16]}...,")
    print(f"    the Adam state of all {old['adam_parameters']} tensors {old['adam_hash'][:16]}...,")
    print(f"    the market generators and the global generators; {old['n_updates']} updates and {adam} Adam steps")
    print(f"  guards: {guard['checked_clip_count']} checked clips, {guard['optimizer_step_count']} guarded Adam steps "
          f"(largest gradient norm {guard['max_gradient_norm']:.4g}),")
    print(f"    {guard['forward_checks']} forward checks, {guard['finite_action_checks']} step checks, "
          f"{guard['rollouts_checked']} full buffer check and recheck,")
    print(f"    first rollout of {guard['ratio_rows']:,} rows: max |log p diff| {guard['max_abs_log_prob_diff']:.3e}, "
          f"max |ratio - 1| {guard['max_abs_ratio_diff']:.3e}; the guard report is strict JSON (tagged lines)")
    require = REQUIRE_LAPTOP_FLAG in sys.argv[1:]
    if require or old["step0"] == LAPTOP_STEP0_HASH:
        check((old["step0"], old["final"]) == (LAPTOP_STEP0_HASH, LAPTOP_100K_HASH),
              "The hashes are not the recorded laptop hashes 9ccdedd9... and 55d7643b....")
        print("  the recorded laptop hashes 9ccdedd9... and 55d7643b... are matched with every guard on")
    else:
        print(f"  the recorded laptop hashes: not applicable on this runtime ({platform.system()}, "
              f"{platform.machine()}, torch {torch.__version__}), because its step 0 hash is another one;")
        print(f"    on the laptop I run this file with {REQUIRE_LAPTOP_FLAG}, which makes them required")


def poison_gradient(bundle, value, fired):
    """Makes every gradient of the first actor layer equal to value during backward. Returns the hook handle."""
    weight = bundle.model.policy.mlp_extractor.policy_net[0].weight

    def replace(gradient):
        fired.append(1)
        return torch.full_like(gradient, value)

    return weight.register_hook(replace)


def check_no_step(bundle, start, counts, label):
    """Stops unless the failed call changed no policy tensor, made no Adam step and left nothing behind."""
    model = bundle.model
    check(not changed_names(start, tensors_of(model.policy)), f"{label}: a policy tensor changed.")
    check(len(model.policy.optimizer.state) == 0 and model._n_updates == 0, f"{label}: Adam made a step.")
    check_clean(model, counts, label)


def test_gradient_guard():
    global ORIGINAL_CLIP
    # Plain torch: a finite gradient of 3e38 has an L2 norm that overflows float32, and the default clip silently
    # scales every gradient to zero. With error_if_nonfinite=True the same call raises.
    tensor = torch.nn.Parameter(torch.zeros(64))
    tensor.grad = torch.full((64,), 3e38)
    check(bool(torch.isfinite(tensor.grad).all()), "3e38 is not finite in float32, so the test shows nothing.")
    norm = ORIGINAL_CLIP([tensor], 0.5, error_if_nonfinite=False)
    check(math.isinf(float(norm)) and float(tensor.grad.abs().max()) == 0.0, "The plain clip did not zero 3e38.")
    tensor.grad = torch.full((64,), 3e38)
    expect_error(RuntimeError, ORIGINAL_CLIP, [tensor], 0.5, error_if_nonfinite=True, match="non-finite")
    print("  plain clip_grad_norm_ turns finite 3e38 gradients into a norm of inf and silently zeroes them;")
    print("    with error_if_nonfinite=True it raises")

    cases = [("A", math.nan, "NaN"), ("A", math.inf, "+inf"), ("A", -math.inf, "-inf"), ("A", 3e38, "finite 3e38"),
             ("C", math.nan, "NaN"), ("C", 3e38, "finite 3e38")]
    for arm, value, label in cases:
        bundle = fresh(arm)
        counts = guard_hook_counts(bundle.model)
        start = tensors_of(bundle.model.policy)
        fired = []
        handle = poison_gradient(bundle, value, fired)
        try:
            expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="gradient norm is not finite")
        finally:
            handle.remove()
        check(len(fired) == 1, f"Arm {arm} {label}: the poisoned gradient was made {len(fired)} times, not once.")
        gradient = bundle.model.policy.mlp_extractor.policy_net[0].weight.grad
        if label == "finite 3e38":
            check(bool(torch.isfinite(gradient).all()) and float(gradient.max()) == np.float32(3e38),
                  "The 3e38 gradient was changed, so it was clipped before the guard stopped.")
        check_no_step(bundle, start, counts, f"Arm {arm} {label}")
    print("  learn_checked stops on NaN, +inf, -inf and finite 3e38 gradients in Arm A, and on NaN and 3e38 in")
    print("    Arm C (rebuilt optimizer, one log_std), at the first clip and before any Adam step: no tensor changed,")
    print("    the Adam state is empty, the 3e38 gradients are still there, and everything is put back")

    bundle = fresh("A")
    counts = guard_hook_counts(bundle.model)
    start = tensors_of(bundle.model.policy)

    def spoil_after_clip(optimizer, args, kwargs):
        bundle.model.policy.log_std.grad[0] = math.nan

    # The test pre hook is registered before learn_checked, so it runs after the checked clip and before the guard.
    handle = bundle.model.policy.optimizer.register_step_pre_hook(spoil_after_clip)
    try:
        expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="gradient of log_std is not finite")
    finally:
        handle.remove()
    check_no_step(bundle, start, counts, "NaN after the clip")
    print("  a NaN put into a gradient after the checked clip is found by the Adam pre hook before the step")
    # The failed call had already collected its rollout, so the failed model cannot be trained again.
    check(bundle.model in FAILED_MODELS, "The failed model is not in FAILED_MODELS.")
    expect_error(RuntimeError, learn_checked, bundle, 100_000, match="failed in an earlier learn_checked call")
    print("  the failed model is refused afterwards, because it is in FAILED_MODELS (100,000 steps without 3 updates")
    print("    and 30 Adam steps are not a valid history either), so a failed attempt cannot be trained on by mistake")

    bundle = fresh("A")
    counts = guard_hook_counts(bundle.model)
    start = tensors_of(bundle.model.policy)
    unchecked = CallOnRollout(lambda model: model.policy.optimizer.step())
    expect_error(RuntimeError, learn_checked, bundle, 100_000, callback=unchecked, match="without a checked clip")
    check(unchecked.done, "The unchecked step was not tried.")
    check_no_step(bundle, start, counts, "unchecked step")
    bundle = fresh("A")
    counts = guard_hook_counts(bundle.model)
    start = tensors_of(bundle.model.policy)
    other = CallOnRollout(lambda model: torch.nn.utils.clip_grad_norm_([torch.zeros(2, requires_grad=True)], 0.5))
    expect_error(RuntimeError, learn_checked, bundle, 100_000, callback=other, match="other parameters")
    check_no_step(bundle, start, counts, "foreign clip")
    print("  an Adam step without a checked clip stops at the pre hook, and a clip of other tensors stops too")

    # Only the non-finite error of torch becomes a FloatingPointError. Here the clip of torch is replaced for the
    # time of the test by one that fails for another reason, which must come out unchanged.
    real_clip = ORIGINAL_CLIP
    bundle = fresh("A")
    counts = guard_hook_counts(bundle.model)
    start = tensors_of(bundle.model.policy)

    def failing_clip(*args, **kwargs):
        raise RuntimeError("Expected all tensors to be on the same device (test)")

    ORIGINAL_CLIP = failing_clip
    torch.nn.utils.clip_grad_norm_ = failing_clip
    try:
        error = expect_error(RuntimeError, learn_checked, bundle, 100_000, match="same device (test)")
        check(type(error) is RuntimeError, f"The other error became a {type(error).__name__}.")
    finally:
        ORIGINAL_CLIP = real_clip
        torch.nn.utils.clip_grad_norm_ = real_clip
    check_no_step(bundle, start, counts, "other clip error")
    print("  any other RuntimeError of the clip comes out unchanged, not as a non-finite gradient")

    bundle = fresh("A")
    counts = guard_hook_counts(bundle.model)
    start = tensors_of(bundle.model.policy)
    optimizer = bundle.model.policy.optimizer

    def failing_registration(hook):
        raise RuntimeError("registration fails (test)")

    optimizer.register_step_post_hook = failing_registration
    try:
        expect_error(RuntimeError, learn_checked, bundle, 100_000, match="registration fails (test)")
    finally:
        del optimizer.register_step_post_hook
    check_no_step(bundle, start, counts, "failed registration")
    check(bundle.model not in FAILED_MODELS, "A model that never started model.learn was marked as failed.")
    print("  if a hook cannot be registered, the hooks already registered are removed and the lock is released")


def test_forward_and_steps():
    cases = (("actions", 0, math.inf), ("actions", 0, -math.inf), ("actions", 0, math.nan),
             ("values", 1, math.nan), ("values", 1, math.inf), ("log probabilities", 2, math.inf))
    for name, index, value in cases:
        bundle = fresh("A")
        counts = guard_hook_counts(bundle.model)

        def corrupt(module, inputs, output, index=index, value=value):
            changed = list(output)
            changed[index] = changed[index].clone()
            changed[index][0] = value
            return tuple(changed)

        # The test hook is registered before learn_checked, so it runs before the guard hook.
        handle = bundle.model.policy.register_forward_hook(corrupt)
        try:
            with count_steps(bundle) as counter:
                expect_error(FloatingPointError, learn_checked, bundle, 100_000, match=f"returned {name}")
        finally:
            handle.remove()
        check(counter.calls == 0 and bundle.model.num_timesteps == 0, f"{name} = {value}: env.step ran.")
        check_clean(bundle.model, counts, f"{name} = {value}")
    print("  +inf, -inf and NaN actions, NaN and +inf values and +inf log probabilities from the policy")
    print("    stop the rollout in the forward hook, and step_async of the environment is never called")

    bundle = fresh("A")
    counts = guard_hook_counts(bundle.model)
    outputs = []

    def infinite_observation(module, args):
        changed = args[0].clone()
        changed[0, 0] = math.inf
        return (changed,) + tuple(args[1:])

    def keep_outputs(module, inputs, output):
        outputs.append(all(bool(torch.isfinite(tensor).all()) for tensor in output))

    handles = [bundle.model.policy.register_forward_pre_hook(infinite_observation),
               bundle.model.policy.register_forward_hook(keep_outputs)]
    try:
        with count_steps(bundle) as counter:
            expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="given observations")
    finally:
        for handle in handles:
            handle.remove()
    check(outputs == [True], f"The policy outputs with an infinite inventory were not finite: {outputs}.")
    check(counter.calls == 0, "env.step ran with an infinite observation.")
    check_clean(bundle.model, counts, "infinite observation")
    print("  an infinite inventory goes through tanh to finite outputs, but the forward hook stops it")

    for label, position, match in (("NaN reward", 1, "reward that is not finite"),
                                   ("infinite next observation", 0, "observation that is not finite")):
        bundle = fresh("B", calibrated=True)
        counts = guard_hook_counts(bundle.model)
        target = bundle.env.venv
        original = target.step_wait

        def spoiled_step(original=original, position=position):
            result = list(original())
            result[position] = np.array(result[position], dtype=np.float64)
            result[position][0] = math.nan if position == 1 else math.inf
            return tuple(result)

        target.step_wait = spoiled_step
        try:
            with count_steps(bundle) as counter:
                expect_error(FloatingPointError, learn_checked, bundle, 100_000, match=match)
        finally:
            del target.step_wait
        check(counter.calls == 1 and bundle.model.rollout_buffer.pos == 0, f"{label}: the step was stored.")
        check_clean(bundle.model, counts, label)
    print("  a NaN reward and an infinite next observation from the market stop the run after that one step,")
    print("    before it is stored in the buffer")

    for arm in ("A", "B"):
        bundle = fresh(arm, calibrated=True)
        counts = guard_hook_counts(bundle.model)
        handle = bundle.model.policy.action_net.register_forward_hook(
            lambda module, inputs, output: torch.full_like(output, math.inf))
        try:
            with count_steps(bundle) as counter:
                expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="returned actions")
        finally:
            handle.remove()
        check(counter.calls == 0, f"Arm {arm}: env.step ran with an infinite mean.")
        check_clean(bundle.model, counts, f"Arm {arm} infinite mean")
    print("  an infinite Gaussian mean in Arms A and B (the plain policy, whose actions SB3 would clip)")
    print("    stops before env.step")

    outer = fresh("A")
    inner = fresh("C")
    outer_counts = guard_hook_counts(outer.model)
    inner_counts = guard_hook_counts(inner.model)
    nested = CallOnRollout(lambda model: learn_checked(inner, 100_000), at_step=True)
    expect_error(RuntimeError, learn_checked, outer, 100_000, callback=nested, match="cannot be nested")
    check(nested.done, "The nested call was not tried.")
    check(inner.model.num_timesteps == 0 and len(inner.model.policy.optimizer.state) == 0, "The inner call ran.")
    check_clean(outer.model, outer_counts, "nested outer")
    check_clean(inner.model, inner_counts, "nested inner")
    errors = []

    def from_thread(model):
        def run():
            try:
                learn_checked(inner, 100_000)
            except RuntimeError as error:
                errors.append(str(error))

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        return None

    outer = fresh("A")
    outer_counts = guard_hook_counts(outer.model)
    report = learn_checked(outer, 100_000, callback=CallOnRollout(from_thread, at_step=True))
    check(len(errors) == 1 and "two threads" in errors[0], f"The second thread was not refused: {errors}.")
    check(report.optimizer_step_count == 30 and inner.model.num_timesteps == 0, "The threads disturbed each other.")
    check_clean(outer.model, outer_counts, "thread outer")
    check_clean(inner.model, inner_counts, "thread inner")
    print("  learn_checked inside learn_checked raises RuntimeError and the outer call cleans up; a second thread")
    print("    is refused by the lock while the first one trains on, and the inner model is untouched")


def fake_adam_state(policy, step=30.0):
    """Gives every policy tensor a sound Adam state of zeros at the step, for the entry tests."""
    for parameter in policy.parameters():
        policy.optimizer.state[parameter] = {"step": torch.tensor(step), "exp_avg": torch.zeros_like(parameter),
                                             "exp_avg_sq": torch.zeros_like(parameter)}


def test_entry_history_and_post_step():
    bundle = fresh("A")
    model = bundle.model
    policy = model.policy
    counts = guard_hook_counts(model)
    buffer = model.rollout_buffer
    log_std = policy.log_std
    first = next(iter(policy.parameters()))

    def refused(error_type, match, steps=100_000, **keywords):
        with count_steps(bundle) as counter:
            expect_error(error_type, learn_checked, bundle, steps, match=match, **keywords)
        check(model.num_timesteps == 0 and model._n_updates == 0, f"{match}: the model trained.")
        check(counter.calls == 0 and model._last_obs is None, f"{match}: the market was reset or stepped.")
        check(model not in FAILED_MODELS, f"{match}: an entry error marked the model as failed.")
        check_clean(model, counts, match)

    torch.set_num_threads(2)
    try:
        refused(RuntimeError, "threads")
    finally:
        configure_torch_threads()
    for name, value in (("gamma", 1.0), ("gae_lambda", 0.0)):
        saved = getattr(buffer, name)
        setattr(buffer, name, value)
        try:
            refused(ValueError, f"The {name} of the rollout buffer")
        finally:
            setattr(buffer, name, saved)
    log_std.requires_grad_(False)
    try:
        refused(ValueError, "requires_grad=False")
    finally:
        log_std.requires_grad_(True)
    group = policy.optimizer.param_groups[0]
    for name in ADAM_FLAGS:
        saved = group[name]
        group[name] = True
        try:
            refused(ValueError, f"The Adam setting {name}")
        finally:
            group[name] = saved
    for steps in (1, 99_999, 100_001, 150_000, 0, -100_000):
        refused(ValueError, "whole number of rollouts", steps=steps)
    refused(TypeError, "reset_num_timesteps must be", reset_num_timesteps=1)
    print("  refused at the entry, before any reset of the market: two torch threads, rollout_buffer.gamma = 1.0,")
    print("    rollout_buffer.gae_lambda = 0.0, log_std with requires_grad=False, each of the Adam flags maximize,")
    print("    foreach, capturable, differentiable, fused and decoupled_weight_decay, the budgets 1, 99,999,")
    print("    100,001, 150,000, 0 and -100,000 steps, and a reset_num_timesteps that is not a bool")

    fake_adam_state(policy)
    check(check_adam_state(policy) == 30, "A sound Adam state at step 30 was refused by check_adam_state.")
    try:
        refused(ValueError, "training history does not agree")
    finally:
        policy.optimizer.state.clear()
    stray = torch.nn.Parameter(torch.zeros(2))
    tampering = (
        ("negative exp_avg_sq", lambda state: state[log_std]["exp_avg_sq"].__setitem__(0, -1.0),
         FloatingPointError, "has a negative entry"),
        ("NaN step", lambda state: state[first].__setitem__("step", torch.tensor(math.nan)),
         ValueError, "finite non-negative integer"),
        ("negative step", lambda state: state[first].__setitem__("step", torch.tensor(-1.0)),
         ValueError, "finite non-negative integer"),
        ("fractional step", lambda state: state[first].__setitem__("step", torch.tensor(2.5)),
         ValueError, "finite non-negative integer"),
        ("step with one element", lambda state: state[first].__setitem__("step", torch.tensor([30.0])),
         ValueError, "float32 scalar tensor"),
        ("float step", lambda state: state[first].__setitem__("step", 30.0), ValueError, "float32 scalar tensor"),
        ("different steps", lambda state: state[log_std].__setitem__("step", torch.tensor(31.0)),
         ValueError, "steps differ"),
        ("missing entry", lambda state: state.pop(log_std), ValueError, "only some policy tensors"),
        ("empty entry", lambda state: state[log_std].clear(), ValueError, "only some policy tensors"),
        ("stray tensor", lambda state: state.__setitem__(stray, {}), ValueError, "not a parameter of the policy"),
        ("float64 moment", lambda state: state[log_std].__setitem__("exp_avg", torch.zeros(2, dtype=torch.float64)),
         ValueError, "dtype"),
        ("wrong moment shape", lambda state: state[log_std].__setitem__("exp_avg_sq", torch.zeros(3)),
         ValueError, "the shape"),
        ("infinite exp_avg", lambda state: state[log_std]["exp_avg"].__setitem__(0, math.inf),
         FloatingPointError, "is not finite"),
        ("extra key", lambda state: state[log_std].__setitem__("max_exp_avg_sq", torch.zeros(2)),
         ValueError, "has the keys"),
    )
    for label, tamper, error_type, match in tampering:
        fake_adam_state(policy)
        tamper(policy.optimizer.state)
        try:
            refused(error_type, match)
        finally:
            policy.optimizer.state.clear()
    # A model at step 0 must have no Adam state at all, also not one with step 0 and non-empty moments.
    for parameter in policy.parameters():
        policy.optimizer.state[parameter] = {"step": torch.tensor(0.0), "exp_avg": torch.ones_like(parameter),
                                             "exp_avg_sq": torch.ones_like(parameter)}
    check(check_adam_state(policy) == 0, "A state at step 0 with moments of ones was refused by check_adam_state.")
    try:
        refused(ValueError, "Adam state is not empty")
    finally:
        policy.optimizer.state.clear()
    print("  a sound Adam state at step 30 on an untrained model is refused, because the history does not agree;")
    print("    refused: negative exp_avg_sq, NaN, negative or fractional step, a step that is not a float32 scalar")
    print("    tensor, different steps, a missing or empty entry, a stray tensor, a float64 moment, a moment of the")
    print("    wrong shape, an infinite exp_avg and an extra key; a model at step 0 with the Adam step 0 but moments")
    print("    of ones is refused too, because a fresh model has no Adam state")

    # A bundle at step 0 must still have the generators that build_arm left.
    strays = (("torch", lambda victim: torch.rand(1)), ("numpy", lambda victim: np.random.random()),
              ("market", lambda victim: victim.market.rng.random()))
    for label, draw in strays:
        victim = fresh("A")
        draw(victim)
        victim_counts = guard_hook_counts(victim.model)
        with count_steps(victim) as counter, count_resets(victim) as resets:
            expect_error(RuntimeError, learn_checked, victim, 100_000, match="moved between build_arm")
        check(counter.calls == 0 and resets.calls == 0 and victim.model._last_obs is None,
              f"{label} draw: the market was reset or stepped.")
        check(victim.model not in FAILED_MODELS, f"{label} draw: an entry error marked the model as failed.")
        check_clean(victim.model, victim_counts, f"{label} draw")
    print("  a stray draw of torch, numpy or the market after build_arm is refused at the entry, before any reset")

    # Only a development or parity bundle may switch off the first rollout check at step 0. A bare PPO has no role.
    with count_steps(bundle) as counter, count_resets(bundle) as resets:
        expect_error(ValueError, learn_checked, bundle.model, 100_000, "A", seed=DEV_SEED,
                     check_first_rollout_ratio=False, match="must check its first rollout")
    check(counter.calls == 0 and resets.calls == 0 and bundle.model._last_obs is None, "The bare PPO was started.")
    check(bundle.model not in FAILED_MODELS, "The refused bare PPO was marked as failed.")
    check_clean(bundle.model, counts, "bare PPO without the ratio check")
    print("  a bare PPO model at step 0 cannot switch the first rollout check off, and a refused call leaves it")
    print("    out of FAILED_MODELS")

    # A real chunk, then the counters of the trained model are changed one at a time.
    trained = fresh("A")
    model = trained.model
    counts = guard_hook_counts(model)
    learn_checked(trained, 100_000)
    check(check_training_history(model, check_adam_state(model.policy)) == 1, "The trained model has no rollout.")
    checks = (("num_timesteps", 150_000, "not a whole number of rollouts"),
              ("num_timesteps", 200_000, "training history does not agree"),
              ("_n_updates", 4, "training history does not agree"),
              ("_last_obs", None, "no last observation"))
    for name, value, match in checks:
        saved = getattr(model, name)
        setattr(model, name, value)
        try:
            expect_error(ValueError, learn_checked, trained, 100_000, match=match)
        finally:
            setattr(model, name, saved)
        check_clean(model, counts, f"{name} = {value}")
    for state in model.policy.optimizer.state.values():
        state["step"] += 1
    try:
        expect_error(ValueError, learn_checked, trained, 100_000, match="training history does not agree")
    finally:
        for state in model.policy.optimizer.state.values():
            state["step"] -= 1
    expect_error(ValueError, learn_checked, trained, 100_000, reset_num_timesteps=True, match="has trained")
    check(model.num_timesteps == 100_000 and adam_steps_of(model) == {30}, "A refused call changed the model.")
    check_clean(model, counts, "reset of a trained model")
    seed = registry_seeds()["stage3_training_arm_A"][0]
    main_run = build_arm("A", seed, "stage3_training")
    expect_error(ValueError, learn_checked, main_run, 100_000, check_first_rollout_ratio=False,
                 match="must check its first rollout")
    for role, role_seed in (("stage3_training", seed), ("stage3_extension", 16_000)):
        production = build_arm("A", role_seed, role)
        callback = CallOnRollout(lambda model_: None)
        with count_steps(production) as counter, count_resets(production) as resets:
            expect_error(ValueError, learn_checked, production, 100_000, callback=callback,
                         match="takes no external callback")
            expect_error(ValueError, learn_checked, production, 100_000, callback=[callback],
                         match="takes no external callback")
        check(counter.calls == 0 and resets.calls == 0 and production.model._last_obs is None
              and production.model not in FAILED_MODELS and not callback.done, f"{role}: the callback was used.")
    print("  a main run of the roles stage3_training and stage3_extension refuses every external callback before it")
    print("    touches the market")
    print("  after one chunk the history is 100,000 steps, 3 updates and Adam step 30; refused: 150,000 or")
    print("    200,000 steps, 4 updates, Adam step 31, no last observation, reset_num_timesteps=True on the")
    print(f"    trained model, and a main run (stage3_training, seed {seed:,}) without the first rollout check")

    def set_nan_bias(optimizer, args, kwargs):
        with torch.no_grad():
            optimizer.param_groups[0]["params"][-3].fill_(math.nan)

    def set_negative_moment(optimizer, args, kwargs):
        optimizer.state[optimizer.param_groups[0]["params"][0]]["exp_avg_sq"][0] = -1.0

    for label, corrupt, match in (("NaN parameter", set_nan_bias, "is not finite after an Adam step"),
                                  ("negative exp_avg_sq", set_negative_moment, "has a negative entry")):
        bundle = fresh("A")
        counts = guard_hook_counts(bundle.model)
        # The test hook is registered before learn_checked, so it runs before the guard post hook.
        handle = bundle.model.policy.optimizer.register_step_post_hook(corrupt)
        try:
            expect_error(FloatingPointError, learn_checked, bundle, 100_000, match=match)
        finally:
            handle.remove()
        check(adam_steps_of(bundle.model) == {1}, f"{label}: the run did not stop right after the first Adam step.")
        check_clean(bundle.model, counts, label)
    print("  the post hook stops the run right after the first Adam step that leaves a NaN parameter or a")
    print("    negative exp_avg_sq, and every hook is removed")

    bundle = fresh("D", calibrated=True)
    counts = guard_hook_counts(bundle.model)
    stopper = StopAtStep(150)
    expect_error(RuntimeError, learn_checked, bundle, 200_000, callback=stopper, match="incomplete")
    check(bundle.model.num_timesteps == 150_000 and adam_steps_of(bundle.model) == {30}, "The early stop differs.")
    check_clean(bundle.model, counts, "early stop")
    print("  a callback that returns False in the second rollout of a 200,000 step call (SB3 ends without an")
    print("    error after 150,000 steps and 30 Adam steps) makes learn_checked fail instead of report success")

    bundle = fresh("A")
    model = bundle.model
    counts = guard_hook_counts(model)
    learn_checked(bundle, 100_000)
    after_first = tensors_of(model.policy)
    adam_first = adam_state_hash(model)
    fired = []
    handle = poison_gradient(bundle, math.nan, fired)
    try:
        expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="gradient norm is not finite")
    finally:
        handle.remove()
    check(len(fired) == 1 and adam_steps_of(model) == {30} and adam_state_hash(model) == adam_first,
          "The failure in chunk 2 changed the Adam state.")
    check(not changed_names(after_first, tensors_of(model.policy)), "The failure in chunk 2 changed a tensor.")
    check(model.num_timesteps == 200_000 and model._n_updates == 3, "The counters after the failure differ.")
    check_clean(model, counts, "failure in chunk 2")
    expect_error(RuntimeError, learn_checked, bundle, 100_000, match="failed in an earlier learn_checked call")
    check(model.num_timesteps == 200_000 and model._n_updates == 3, "The refused retry changed the model.")
    print("  a NaN gradient at the first Adam step of chunk 2, after a clean chunk 1: the run stops with the")
    print("    tensors and the Adam state of the end of chunk 1 (step 30, 3 updates); the rollout of chunk 2 was")
    print("    collected, so num_timesteps is 200,000, and the attempt is marked failed by the exception")


def negative_ratio_checks(model):
    """Runs at the end of the first rollout, after the guard. Each change must make the checks fail, and each is
    undone exactly, so the recheck of the buffer afterwards still passes."""
    buffer = model.rollout_buffer
    policy = model.policy
    results = []

    def expect(error_type, label, function):
        expect_error(error_type, function, model)
        results.append(label)

    saved = buffer.log_probs[0, 0]
    buffer.log_probs[0, 0] = saved + np.float32(1e-3)
    expect(FloatingPointError, "log_probs + 1e-3", first_rollout_ratio)
    buffer.log_probs[0, 0] = np.nan
    expect(FloatingPointError, "log_probs NaN", first_rollout_ratio)
    buffer.log_probs[0, 0] = saved
    log_std = policy.log_std.detach().clone()
    with torch.no_grad():
        policy.log_std.add_(1e-3)
    expect(FloatingPointError, "log_std + 1e-3", first_rollout_ratio)
    with torch.no_grad():
        policy.log_std.copy_(log_std)
    buffer.generator_ready = True
    expect(ValueError, "generator_ready", first_rollout_ratio)
    buffer.generator_ready = False
    buffer.full = False
    expect(ValueError, "buffer not full", first_rollout_ratio)
    buffer.full = True
    for name in BUFFER_ARRAYS:
        array = getattr(buffer, name)
        kept = array.flat[0]
        array.flat[0] = np.nan
        expect(FloatingPointError, f"{name} NaN", check_rollout_buffer)
        array.flat[0] = kept
    # The exact shape and the dtype float32 of each array. The array object is put back, so the buffer is as before.
    for name in BUFFER_ARRAYS:
        array = getattr(buffer, name)
        setattr(buffer, name, array.astype(np.float64))
        expect(ValueError, f"{name} float64", check_rollout_buffer)
        setattr(buffer, name, array[:, :, :1] if array.ndim == 3 else array.reshape(array.shape + (1,)))
        expect(ValueError, f"{name} wrong shape", check_rollout_buffer)
        setattr(buffer, name, array)
    first_rollout_ratio(model)
    model.negative_results = results


def test_four_arms_and_chunks():
    for arm in ARMS:
        bundle = fresh(arm, calibrated=True)
        model = bundle.model
        counts = guard_hook_counts(model)
        buffer = model.rollout_buffer
        original_get = buffer.get
        get_calls = []

        def counted_get(*args, **kwargs):
            get_calls.append(1)
            return original_get(*args, **kwargs)

        buffer.get = counted_get
        seen = {}

        def probe(model_):
            seen["get_calls"] = len(get_calls)
            seen["generator_ready"] = model_.rollout_buffer.generator_ready
            negative_ratio_checks(model_)

        try:
            first = learn_checked(bundle, 100_000, callback=CallOnRollout(probe))
            gets_after_first = len(get_calls)
            second = learn_checked(bundle, 100_000, check_first_rollout_ratio=False)
            third = learn_checked(bundle, 100_000)
        finally:
            del buffer.get
        results = model.__dict__.pop("negative_results")
        check(len(results) == 5 + 3 * len(BUFFER_ARRAYS), f"Arm {arm}: not every negative check ran: {results}.")
        check(first.first_rollout_checked and first.ratio_rows == 100_000, f"Arm {arm}: the first rollout was skipped.")
        check(first.max_abs_ratio_diff <= RATIO_TOLERANCE and first.max_abs_log_prob_diff <= RATIO_TOLERANCE,
              f"Arm {arm}: the first rollout ratio differs by {first.max_abs_ratio_diff}.")
        check(first.ratio_check_rng_unchanged is True and first.ratio_check_buffer_unchanged is True,
              f"Arm {arm}: the ratio check changed state.")
        check(seen == {"get_calls": 0, "generator_ready": False},
              f"Arm {arm}: rollout_buffer.get was called before or during the ratio check: {seen}.")
        check(gets_after_first == ppo_train.PPO_N_EPOCHS, f"Arm {arm}: train() called get {gets_after_first} times.")
        for index, report in enumerate((first, second, third)):
            check(report.checked_clip_count == report.optimizer_step_count == report.post_step_checks == 30,
                  f"Arm {arm}, chunk {index + 1}: wrong clip or step counts.")
            check(report.adam_step_after == 30 * (index + 1) and report.n_updates_after == 3 * (index + 1)
                  and report.timesteps_after == 100_000 * (index + 1), f"Arm {arm}, chunk {index + 1}: wrong counts.")
            check(report.forward_checks == report.finite_action_checks == 100, f"Arm {arm}: hook counts.")
            check(report.rollouts_completed == report.rollouts_checked == report.rollouts_rechecked == 1,
                  f"Arm {arm}, chunk {index + 1}: wrong rollout counts.")
            json.loads(report.to_json())
        check(not second.first_rollout_checked and not third.first_rollout_checked,
              f"Arm {arm}: a later chunk checked the first rollout again.")
        check(second.max_abs_ratio_diff is None and second.ratio_rows == 0, f"Arm {arm}: chunk 2 has a ratio.")
        check_clean(model, counts, f"Arm {arm}")
        print(f"  Arm {arm}: first rollout max |log p diff| {first.max_abs_log_prob_diff:.2e}, "
              f"max |ratio - 1| {first.max_abs_ratio_diff:.2e}, {len(results)} negative checks failed as they must;")
        print(f"    3 chunks of 100,000 steps with 30 checked clips and 30 Adam steps each "
              f"({first.seconds:.1f} + {second.seconds:.1f} + {third.seconds:.1f} s)")
    print("  the ratio check fails for a stored log probability + 1e-3 or NaN, log_std + 1e-3, a flattened or a")
    print("    not full buffer, and the buffer check fails for a NaN, a float64 copy and a wrong trailing dimension in")
    print("    each of the 8 arrays (exact shapes and float32); the valid ratio check")
    print("    moved no global generator, left the buffer unchanged and ran before the first rollout_buffer.get();")
    print("    chunk 2 (check_first_rollout_ratio=False) and chunk 3 (\"auto\") did not check again, their ratio")
    print("    fields are None and every report is strict JSON; no hook was left on the policy or optimizer")

    for label, change, error_type, match in (
            ("NaN advantage", lambda array: array.__setitem__((0, 0), np.nan), FloatingPointError,
             "advantages is not finite"),
            ("finite change of an advantage", lambda array: array.__setitem__((0, 0), array[0, 0] + 1.0),
             RuntimeError, "changed the rollout buffer")):
        bundle = fresh("A")
        model = bundle.model
        counts = guard_hook_counts(model)
        learn_checked(bundle, 100_000)
        spoil = CallOnRollout(lambda model_, change=change: change(model_.rollout_buffer.advantages))
        expect_error(error_type, learn_checked, bundle, 100_000, callback=spoil, match=match)
        check(adam_steps_of(model) == {30} and model._n_updates == 3, f"{label}: an update ran on the spoiled buffer.")
        check_clean(model, counts, label)
    print("  a further callback that puts a NaN into an advantage in chunk 2, or changes one by 1.0, is caught by")
    print("    the last recheck of the buffer before any update of chunk 2 (Adam stays at step 30)")


def run_summary(bundle):
    model = bundle.model
    return (parameter_hash(model), adam_state_hash(model), repr(market_streams(bundle.market)), rng_fingerprint())


def test_chunk_equivalence():
    import importlib
    imported = importlib.import_module("src.numerical_guards")
    for arm in ("A", "D"):
        chunked = fresh(arm, calibrated=True)
        # A development bundle may skip the first rollout check, which must not change the run in any way.
        learn_checked(chunked, 100_000, check_first_rollout_ratio=False)
        learn_checked(chunked, 100_000)
        chunked_summary = run_summary(chunked)
        check(imported.run_summary(chunked) == chunked_summary, "run_summary fails or differs after a plain import.")
        whole = fresh(arm, calibrated=True)
        report = learn_checked(whole, 200_000)
        whole_summary = run_summary(whole)
        names = ("policy hash", "Adam state hash", "market generators", "global generators")
        for name, first, second in zip(names, chunked_summary, whole_summary):
            check(first == second, f"Arm {arm}: 2 x 100,000 and 1 x 200,000 differ in the {name}.")
        check(report.rollouts_completed == 2 and report.optimizer_step_count == 60, f"Arm {arm}: wrong counts.")
        print(f"  Arm {arm}: 2 x learn_checked(100,000) and 1 x learn_checked(200,000) agree bit for bit in the policy")
        print(f"    hash {chunked_summary[0][:16]}..., the Adam state {chunked_summary[1][:16]}..., the market")
        print("    generators and the global generators (the first chunk without the ratio check, the whole run with")
        print("    it); run_summary also works in a module imported as src.numerical_guards")


def test_save_and_reload():
    for arm in ("A", "C"):
        bundle = fresh(arm)
        learn_checked(bundle, 100_000)
        saved = io.BytesIO()
        bundle.model.save(saved)
        saved.seek(0)
        loaded = PPO.load(saved, env=bundle.env, device="cpu")
        check(parameter_hash(loaded) == parameter_hash(bundle.model), f"Arm {arm}: the reloaded policy differs.")
        check(adam_state_hash(loaded) == adam_state_hash(bundle.model), f"Arm {arm}: the reloaded Adam state differs.")
        check(type(loaded.policy) is type(bundle.model.policy), f"Arm {arm}: the reloaded policy class differs.")
        check(tuple(loaded.policy.log_std.shape) == tuple(bundle.model.policy.log_std.shape),
              f"Arm {arm}: the reloaded log_std has another shape.")
        counts = guard_hook_counts(loaded)
        check(counts == (0, 0, 0, 0), f"Arm {arm}: the reloaded model came with hooks {counts}.")
        # PPO.load with an environment drops the last observation, so a plain continuation would reset the market.
        # learn_checked refuses that. Stage 3 does not resume runs, so here, for this test only, the reloaded model
        # gets the last observation of the model it was saved from.
        check(loaded._last_obs is None, f"Arm {arm}: the reloaded model kept its last observation.")
        expect_error(ValueError, learn_checked, loaded, 100_000, arm, seed=DEV_SEED, match="no last observation")
        check_clean(loaded, counts, f"Arm {arm} reloaded without its last observation")
        loaded._last_obs = bundle.model._last_obs.copy()
        loaded._last_episode_starts = bundle.model._last_episode_starts.copy()
        report = learn_checked(loaded, 100_000, arm, seed=DEV_SEED)
        check(report.optimizer_step_count == report.checked_clip_count == report.post_step_checks == 30
              and report.adam_step_after == 60 and report.timesteps_after == 200_000
              and not report.first_rollout_checked, f"Arm {arm}: the guarded chunk after reloading differs.")
        check_clean(loaded, counts, f"Arm {arm} reloaded")
        start = tensors_of(loaded.policy)
        adam_before = adam_state_hash(loaded)
        weight = loaded.policy.mlp_extractor.policy_net[0].weight
        handle = weight.register_hook(lambda gradient: torch.full_like(gradient, math.nan))
        try:
            expect_error(FloatingPointError, learn_checked, loaded, 100_000, arm, seed=DEV_SEED,
                         match="gradient norm is not finite")
        finally:
            handle.remove()
        check(not changed_names(start, tensors_of(loaded.policy)) and adam_state_hash(loaded) == adam_before,
              f"Arm {arm}: the NaN gradient after reloading changed the model.")
        check_clean(loaded, counts, f"Arm {arm} reloaded poison")
        print(f"  Arm {arm}: saved after one guarded chunk to memory and loaded with plain PPO.load: same policy and")
        print("    Adam state, no hooks come with it; PPO.load drops the last observation, so learn_checked refuses")
        print("    to go on (it would reset the market); with the last observation given back, learn_checked")
        print("    installs every guard again (30 checked clips and 30 guarded steps, Adam step 60), and a NaN")
        print("    gradient after the reload is stopped before Adam")


class FailAtEnd(BaseCallback):
    """Trains normally and fails in on_training_end, after the whole call is done."""

    def _on_step(self):
        return True

    def _on_training_end(self):
        raise RuntimeError("training end fails (test)")


def refuse_retries(bundle, label):
    """Stops unless a retry of a failed model is refused before env.reset, as a bundle and as a bare PPO model."""
    model = bundle.model
    steps = model.num_timesteps
    last_obs = model._last_obs
    with count_resets(bundle) as resets, count_steps(bundle) as counter:
        expect_error(RuntimeError, learn_checked, bundle, 100_000, match="failed in an earlier learn_checked call")
        expect_error(RuntimeError, learn_checked, model, 100_000, bundle.arm, seed=bundle.seed,
                     match="failed in an earlier learn_checked call")
    check(resets.calls == 0 and counter.calls == 0, f"{label}: a retry reached env.reset or env.step.")
    check(model.num_timesteps == steps and model._last_obs is last_obs, f"{label}: a refused retry changed the model.")
    check(model in FAILED_MODELS and not LEARN_LOCK.locked(), f"{label}: the failed model left FAILED_MODELS.")


def test_failed_models_and_cleanup():
    from torch.utils.hooks import RemovableHandle

    baseline = fresh("A").step0_hash
    clean = fresh("A")
    learn_checked(clean, 100_000)
    clean_hashes = (parameter_hash(clean.model), adam_state_hash(clean.model))
    check(clean.model not in FAILED_MODELS, "A clean call left its model in FAILED_MODELS.")

    # A failure at the very first forward, before env.step.
    bundle = fresh("A")
    model = bundle.model
    counts = guard_hook_counts(model)
    check(bundle.step0_hash == baseline, "Two bundles of the same seed differ at step 0.")

    def infinite_action(module, inputs, output):
        changed = list(output)
        changed[0] = changed[0].clone()
        changed[0][0] = math.inf
        return tuple(changed)

    handle = model.policy.register_forward_hook(infinite_action)
    try:
        with count_steps(bundle) as counter:
            expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="returned actions")
    finally:
        handle.remove()
    check(counter.calls == 0 and model.num_timesteps == 0 and model._n_updates == 0, "The first forward failed late.")
    check(len(model.policy.optimizer.state) == 0 and adam_steps_of(model) == set(), "Adam made a step.")
    check(model._last_obs is not None, "The failed model has no last observation, so env.reset did not run.")
    check(model in FAILED_MODELS, "The model of a failed first forward is not in FAILED_MODELS.")
    check_clean(model, counts, "failure at the first forward")
    refuse_retries(bundle, "failure at the first forward")
    rebuilt = fresh("A")
    check(rebuilt.step0_hash == baseline and rebuilt.model not in FAILED_MODELS, "The rebuilt model differs.")
    learn_checked(rebuilt, 100_000)
    check((parameter_hash(rebuilt.model), adam_state_hash(rebuilt.model)) == clean_hashes,
          "The model rebuilt after a failure did not reach the baseline hashes.")
    print("  an infinite action in the very first forward stops before env.step (0 steps, 0 updates, no Adam state,")
    print("    the last observation exists); the failed model is refused as a bundle and as a bare PPO model before")
    print("    any env.reset or env.step; the same seed rebuilt gives the step 0 hash and, after 100,000 steps, the")
    print("    policy and Adam hashes of a clean run")

    # A failure in on_training_end, when the counts agree with a whole rollout.
    bundle = fresh("A")
    model = bundle.model
    counts = guard_hook_counts(model)
    expect_error(RuntimeError, learn_checked, bundle, 100_000, callback=FailAtEnd(), match="training end fails")
    check(model.num_timesteps == 100_000 and model._n_updates == 3 and adam_steps_of(model) == {30},
          "The failure at the end of training changed the counts.")
    check(check_training_history(model, check_adam_state(model.policy)) == 1, "The history does not agree.")
    check(model in FAILED_MODELS, "The model of a failed on_training_end is not in FAILED_MODELS.")
    check_clean(model, counts, "failure in on_training_end")
    refuse_retries(bundle, "failure in on_training_end")
    print("  a failure in on_training_end after 100,000 steps, 3 updates and 30 Adam steps (a history that looks")
    print("    valid) is refused as a bundle and as a bare PPO model before env.reset")

    # The lock is held and the model is still marked while the exit checks run. Afterwards the model is clean.
    bundle = fresh("A")
    seen = {}
    real_hash = parameter_hash

    def watching(model_):
        seen["locked"] = LEARN_LOCK.locked()
        seen["failed"] = model_ in FAILED_MODELS
        return real_hash(model_)

    globals()["parameter_hash"] = watching
    try:
        learn_checked(bundle, 100_000)
    finally:
        globals()["parameter_hash"] = real_hash
    check(seen == {"locked": True, "failed": True}, f"The exit checks ran without the lock or the mark: {seen}.")
    check(bundle.model not in FAILED_MODELS and not LEARN_LOCK.locked(), "A clean call did not leave clean.")
    # A failing report keeps the mark and still releases the lock.
    bundle = fresh("A")
    seen = {}
    real_json = GuardReport.to_json

    def failing_json(self):
        seen["locked"] = LEARN_LOCK.locked()
        seen["failed"] = bundle.model in FAILED_MODELS
        raise ValueError("report fails (test)")

    GuardReport.to_json = failing_json
    try:
        expect_error(ValueError, learn_checked, bundle, 100_000, match="report fails (test)")
    finally:
        GuardReport.to_json = real_json
    check(seen == {"locked": True, "failed": True}, f"The report was made without the lock or the mark: {seen}.")
    check(bundle.model in FAILED_MODELS and not LEARN_LOCK.locked(), "A failing report left the wrong state.")
    refuse_retries(bundle, "failing report")
    print("  the lock is held and the model is marked until the report is made; a clean call then leaves the mark")
    print("    and the lock, while a failing report keeps the mark, releases the lock and is refused afterwards")

    # One handle that cannot be removed does not stop the cleanup of the others.
    original_remove = RemovableHandle.remove
    for label, spoil in (("after a clean run", None), ("after a failed run", math.nan)):
        bundle = fresh("A")
        model = bundle.model
        counts = guard_hook_counts(model)
        removals = []

        def flaky(self, removals=removals):
            removals.append(1)
            if len(removals) == 1:
                raise RuntimeError("remove fails (test)")
            return original_remove(self)

        poison = poison_gradient(bundle, spoil, []) if spoil is not None else None
        RemovableHandle.remove = flaky
        try:
            if spoil is None:
                error = expect_error(RuntimeError, learn_checked, bundle, 100_000, match="steps of the cleanup failed")
                check("remove fails (test)" in repr(error.__cause__), "The first cleanup error is not the cause.")
            else:
                expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="gradient norm is not finite")
        finally:
            RemovableHandle.remove = original_remove
            if poison is not None:
                poison.remove()
        check(len(removals) == 3, f"{label}: {len(removals)} hooks were removed, not 3.")
        check(guard_hook_counts(model) == counts[:3] + (counts[3] + 1,), f"{label}: the wrong hooks are left.")
        check(torch.nn.utils.clip_grad_norm_ is ORIGINAL_CLIP and not LEARN_LOCK.locked(),
              f"{label}: the clipping or the lock was not put back.")
        check(model in FAILED_MODELS, f"{label}: the model left FAILED_MODELS.")
        model.policy.optimizer._optimizer_step_post_hooks.clear()
        check_clean(model, counts, label)
    print("  if one handle fails to be removed (the first one, the Adam post hook), the other two are still removed,")
    print("    the clipping is put back and the lock is released; after a clean run the cleanup error is raised and")
    print("    after a failed run the original error stays; the model stays in FAILED_MODELS in both cases")


def spoil_rewards(bundle, value, calls=None):
    """Replaces the rewards of the market by one finite value, for the first calls steps or for all of them."""
    target = bundle.env.venv
    original = target.step_wait
    state = {"calls": 0}

    def spoiled():
        result = list(original())
        state["calls"] += 1
        if calls is None or state["calls"] <= calls:
            result[1] = np.full(np.shape(result[1]), value, dtype=np.float64)
        return tuple(result)

    target.step_wait = spoiled
    return target


def test_training_losses():
    from types import SimpleNamespace

    logged = {key: 0.5 for key in LOSS_KEYS}
    logged["train/explained_variance"] = math.nan
    holder = SimpleNamespace(logger=SimpleNamespace(name_to_value=logged))
    report = SimpleNamespace(loss_checks=0)
    check_training_losses(holder, report)
    check(report.loss_checks == 1, "A NaN explained_variance was rejected.")
    for key in LOSS_KEYS:
        for value in (math.nan, math.inf, -math.inf):
            logged[key] = value
            expect_error(FloatingPointError, check_training_losses, holder, report, match=key)
        logged[key] = 0.5
    logged.pop("train/value_loss")
    expect_error(RuntimeError, check_training_losses, holder, report, match="did not log")
    check(report.loss_checks == 1, "A rejected check was counted.")
    print("  the six losses must be finite and present; a NaN explained_variance is accepted, and each of the six")
    print("    with NaN, +inf or -inf, or a missing one, is refused")

    # Finite rewards of 3e17 make the returns about 3e19. The value loss overflows float32, while the gradient
    # norm stays finite, so only the loss check can stop this run. The explained variance is NaN here, and it is
    # not checked.
    bundle = fresh("A")
    model = bundle.model
    counts = guard_hook_counts(model)
    target = spoil_rewards(bundle, 3e17)
    try:
        error = expect_error(FloatingPointError, learn_checked, bundle, 100_000, match="train/value_loss")
    finally:
        del target.step_wait
    check(model.num_timesteps == 100_000 and model._n_updates == 3 and adam_steps_of(model) == {30},
          "The update did not run before the loss check.")
    check(bool(np.isinf(model.logger.name_to_value["train/value_loss"])), "The value loss is not infinite.")
    check(model in FAILED_MODELS, "The model of a failed loss check is not in FAILED_MODELS.")
    check_clean(model, counts, "infinite value loss")
    print("  finite rewards of 3e17 give train/value_loss = inf after the update with finite gradients; stopped at")
    print(f"    the exit check: {str(error)[:90]}...")

    # The same in the first rollout of a call of two rollouts: stopped at the start of the second one.
    bundle = fresh("A")
    model = bundle.model
    counts = guard_hook_counts(model)
    target = spoil_rewards(bundle, 3e17, calls=100)
    try:
        with count_steps(bundle) as counter:
            expect_error(FloatingPointError, learn_checked, bundle, 200_000, match="train/value_loss")
    finally:
        del target.step_wait
    check(counter.calls == 100 and model.num_timesteps == 100_000 and adam_steps_of(model) == {30},
          f"The second rollout started after a bad update: {counter.calls} steps.")
    check_clean(model, counts, "infinite value loss in a long call")
    print("  with the 3e17 rewards in the first rollout of a call of 200,000 steps, the run stops at the start of the")
    print("    second rollout, before its first step")


def main():
    version = stable_baselines3.__version__
    check(version == "1.6.2", f"These tests are written for stable-baselines3 1.6.2, not {version}.")
    configure_torch_threads()
    print(f"stable-baselines3 {version}, torch {torch.__version__}, numpy {np.__version__}, "
          f"Python {platform.python_version()} on {platform.system()}")
    print(f"thread variables {[os.environ.get(variable) for variable in THREAD_VARIABLES]}, "
          f"{os.cpu_count()} logical CPUs, torch threads {torch.get_num_threads()}")
    tests = [
        ("Test 1: guarded Arm A against Stage 2 after 100,000 steps", test_stage2_parity),
        ("Test 2: the gradient guard, the Adam pre hook and the cleanup", test_gradient_guard),
        ("Test 3: bad policy outputs, observations and rewards, nesting and threads", test_forward_and_steps),
        ("Test 4: entry checks, the training history, the post hook and incomplete calls",
         test_entry_history_and_post_step),
        ("Test 5: the four arms, the ratio check, the buffer checks and chunks", test_four_arms_and_chunks),
        ("Test 6: two chunks against one call", test_chunk_equivalence),
        ("Test 7: the guards after saving and loading", test_save_and_reload),
        ("Test 8: failed models are never reused, the lock and the cleanup", test_failed_models_and_cleanup),
        ("Test 9: the training losses", test_training_losses),
    ]
    start = time.perf_counter()
    for name, test in tests:
        print(name)
        test_start = time.perf_counter()
        test()
        print(f"  passed ({time.perf_counter() - test_start:.1f} s)")
    print(f"All numerical guard tests passed in {time.perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    SCRIPT = Path(__file__).resolve()
    if Path(factory.__file__).resolve().parent != SCRIPT.parent:
        raise RuntimeError(f"src.arm_factory was imported from {factory.__file__}, not from {SCRIPT.parent}.")
    print("src.arm_factory is imported from the src folder of this file")
    main()
