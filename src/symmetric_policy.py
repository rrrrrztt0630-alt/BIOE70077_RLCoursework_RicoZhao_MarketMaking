# This module holds the mirror symmetric actors of Arm C and Arm D.
# Run its tests from the repo root:
#   python src/symmetric_policy.py
#
# The observation is x = (q, t).
# The market is symmetric under q -> -q, if bid and ask swap their roles.
# The actor f has the two outputs of Arm A.
# It is evaluated at x and at the mirror state Rx = (-q, t).
# Arm C keeps bid and ask as its actions.
#   mean bid = 1/2 f_bid(x) + 1/2 f_ask(Rx)
#   mean ask = 1/2 f_ask(x) + 1/2 f_bid(Rx)
# So the mean at Rx is the mean at x with bid and ask swapped.
# Both actions of Arm C share one log standard deviation, so the sampled policy mirrors as well.
# Arm D uses the latent actions (u, v) of the bounded map in src/action_maps.py.
#   mean u = 1/2 f_u(x) + 1/2 f_u(Rx), which is even in q
#   mean v = 1/2 f_v(x) - 1/2 f_v(Rx), which is odd in q
# The map gives F(u, -v) = swap(F(u, v)), so the quotes of Arm D mirror as well.
# Arm D keeps two log standard deviations, because the reflection only changes the sign of v.
# The critic has the same structure as the critic of Arm A.
# It only sees the original observation.
#
# How the code does this in stable-baselines3 1.6.2.
# The features of FlattenExtractor are the observation as float32.
# So I reflect the features once.
# The actor runs once on the stacked batch [x, Rx].
# The output is split into two halves.
# At q = 0 the two halves belong to the same point.
# I reuse the first half there.
# So bid = ask and v = 0 hold exactly at q = 0, whatever the matrix kernel does with the second half.
# In exact arithmetic this does not change the gradient with respect to the network parameters.
# The projection multiplies by 1/2 before it adds.
# So two outputs near the largest float32 do not overflow.
# SB3 changes its distribution object in place on every call.
# Two distributions taken one after the other are then the same object.
# So every call here builds a fresh DiagGaussianDistribution.
# self.action_dist is only kept for the checks of SB3.
# forward, evaluate_actions, get_distribution and predict all go through _distribution_from_features.
# _get_action_dist_from_latent gets no observation, so it cannot reflect.
# It raises an error.
# A finite mean and a finite standard deviation do not make every float32 log probability finite.
# So the policy also stops on a variance that is 0, subnormal or infinite, or whose double is infinite.
# It also stops on a log probability, an entropy or a value that is not finite.
# It never clips the log standard deviation, because that would change the method.
# Arm C replaces the log standard deviation by one number after SB3 builds the network.
# Then it builds the optimizer again, so the optimizer holds the new parameter.
# This takes no random numbers.
# So the initial weights are the same as those of Arm A with the same seed.
#
# Training and evaluation code imports this file as src.symmetric_policy, with the repo root on sys.path.
# A saved model stores the policy class by its module name.
# So plain PPO.load works when this name can be imported.
# When I run this file directly, the tests import src.symmetric_policy.
# They use its classes, not the ones of __main__.
#
# The tests at the bottom need the market of scripts/check_env.py and mbt_gym.
# I do not change scripts/check_env.py.

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    # As a script, Python puts the folder src itself first on sys.path.
    # Then import action_maps would give a second copy of Module 2, so that folder is taken off the path.
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

import gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecMonitor
from torch import nn

from src.action_maps import (
    BoundedSpreadCentreVecWrapper,
    FiniteActionCallback,
    H,
    MARKET_SEED,
    N_STEPS,
    build_inner_env,
    check,
    check_latent_space,
    check_policy_settings,
    collect_one_rollout,
    core_market,
    execution_quotes,
    expect_error,
    latent_mean_to_quotes,
    latent_space,
    market_streams,
    physical_grid,
    read_depth_bound,
    spy_on,
    streams_of_seed,
)

CANONICAL_MODULE = "src.symmetric_policy"
INVENTORY_INDEX = 0
TIME_INDEX = 1
OBS_DIM = 2
ACTION_DIM = 2
INVENTORY_BOUND = 100.0
TIME_LOW = 0.0
TIME_HIGH = 1.0
FROZEN_NET_ARCH = [dict(pi=[256, 256], vf=[256, 256])]
FROZEN_OPTIMIZER_KWARGS = {"eps": 1e-5}


def check_observation_space(space):
    """Stops unless the space is the float64 observation box (q, t) of the frozen market.
    The bounds do not prove which column is the inventory.
    A test against the real market checks that."""
    if not isinstance(space, gym.spaces.Box):
        raise ValueError(f"The observation space is {type(space).__name__}. It must be a Box.")
    if space.dtype != np.dtype(np.float64):
        raise ValueError(f"The observation space has the dtype {space.dtype}. It must be float64.")
    if space.shape != (OBS_DIM,):
        raise ValueError(f"The observation space has the shape {space.shape}. It must be ({OBS_DIM},).")
    expected_low = np.array([-INVENTORY_BOUND, TIME_LOW])
    expected_high = np.array([INVENTORY_BOUND, TIME_HIGH])
    if not np.array_equal(space.low, expected_low):
        raise ValueError(f"The lower bounds are {space.low.tolist()}. They must be {expected_low.tolist()}.")
    if not np.array_equal(space.high, expected_high):
        raise ValueError(f"The upper bounds are {space.high.tolist()}. They must be {expected_high.tolist()}.")


def reflect_inventory(features):
    """Returns a new tensor with the inventory negated and the time unchanged.
    The input is not changed.
    It takes one observation of shape (2,) or a batch of shape (N, 2).
    The result keeps the dtype, the device and the autograd graph of the input.
    I write 0.0 - q, so q = 0 gives +0.0 and not -0.0."""
    if not torch.is_tensor(features):
        raise TypeError(f"The features are a {type(features).__name__}. They must be a torch tensor.")
    if not torch.is_floating_point(features):
        raise TypeError(f"The features have the dtype {features.dtype}. They must be a float type.")
    shape = tuple(features.shape)
    if features.dim() not in (1, 2):
        raise ValueError(f"The features have the shape {shape}. They must have the shape (2,) or (N, 2).")
    if features.shape[-1] != OBS_DIM:
        raise ValueError(f"The features have the shape {shape}. The last axis must have length {OBS_DIM}.")
    inventory = 0.0 - features[..., INVENTORY_INDEX]
    time = features[..., TIME_INDEX]
    return torch.stack([inventory, time], dim=-1)


def zero_inventory_mask(features):
    """Returns a boolean mask of shape (N, 1) that is True in the rows with q = 0.
    The shape (N, 1) makes torch.where pick whole rows.
    A mask of shape (N,) would pick columns instead when N = 2, so the shape matters."""
    zero = features[:, INVENTORY_INDEX] == 0.0
    return zero.unsqueeze(-1)


def check_finite(tensor, message):
    """Raises FloatingPointError with the message if the tensor holds NaN or infinite values."""
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(message)


def log_std_problem(log_std):
    """Returns why a tensor of log standard deviations cannot give a Gaussian, or None if it can.
    It works in the dtype of the tensor, as the Gaussian of the policy does.
    The Gaussian of torch divides by 2 * variance in its log probability.
    If 2 * variance is infinite, the quadratic term becomes 0 and the log probability is finite but wrong.
    In float32 this happens at log_std = 44.1, although the variance itself is still finite.
    A subnormal variance gives a finite log probability, but the gradient with respect to log_std can be infinite.
    In float32 this happens at log_std = -50.
    So the variance must be at least the smallest normal number of its dtype."""
    if not bool(torch.isfinite(log_std).all()):
        return "A log standard deviation is NaN or infinite."
    std = torch.exp(log_std)
    if not bool(torch.isfinite(std).all()):
        return "A standard deviation is infinite."
    if not bool((std > 0.0).all()):
        return "A standard deviation is 0."
    variance = std * std
    if not bool(torch.isfinite(variance).all()):
        return "A variance is infinite, so the log probability can be invalid."
    if not bool((variance > 0.0).all()):
        return "A variance is 0, so the log probability would be NaN."
    tiny = torch.finfo(variance.dtype).tiny
    if not bool((variance >= tiny).all()):
        return (
            f"A variance is below {tiny:.3e}, the smallest normal {variance.dtype} number, "
            "so the gradient with respect to log_std can be infinite."
        )
    if not bool(torch.isfinite(2.0 * variance).all()):
        return (
            f"Twice a variance is infinite in {variance.dtype}, "
            "so the log probability loses its quadratic term and is wrong."
        )
    return None


class ReflectionActorCriticPolicy(ActorCriticPolicy):
    """The shared part of the mirror symmetric actors of Arm C and Arm D.
    A subclass sets ARM and defines check_action_space, project_mean and check_output_bias.
    This class is not used on its own, so these three methods raise NotImplementedError here."""

    ARM = None

    def _build(self, lr_schedule):
        """Checks the settings, lets SB3 build the networks and the optimizer, then checks the built networks.
        SB3 calls _build from its constructor, after it made the features extractor and the action distribution."""
        self.check_settings()
        super()._build(lr_schedule)
        if len(self.mlp_extractor.shared_net) != 0:
            raise ValueError(
                "The actor and the critic share layers. "
                "The critic must not see the mirror states, so this is not allowed."
            )

    def check_settings(self):
        """Stops if a setting would break the reflection or the projection."""
        if type(self.features_extractor) is not FlattenExtractor:
            name = type(self.features_extractor).__name__
            raise ValueError(
                f"The features extractor is {name}. "
                "It must be exactly FlattenExtractor, so the features keep the order (q, t)."
            )
        if self.features_dim != OBS_DIM:
            raise ValueError(f"The features have {self.features_dim} entries. They must have {OBS_DIM}.")
        if self.use_sde:
            raise ValueError("The policy uses state dependent exploration. Arms C and D must not.")
        if self.squash_output:
            raise ValueError("The policy squashes its output. Arms C and D must not.")
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            name = type(self.action_dist).__name__
            raise ValueError(f"The action distribution is {name}. It must be DiagGaussianDistribution.")
        check_observation_space(self.observation_space)
        self.check_action_space(self.action_space)

    def check_action_space(self, space):
        raise NotImplementedError("Only the policies of Arm C and Arm D define check_action_space.")

    def project_mean(self, raw_orig, raw_refl):
        raise NotImplementedError("Only the policies of Arm C and Arm D define project_mean.")

    def check_output_bias(self, bias):
        raise NotImplementedError("Only the policies of Arm C and Arm D define check_output_bias.")

    def features_of(self, obs):
        """Returns the features of a numpy or torch observation, as the policy computes them.
        One observation of shape (2,) becomes a batch of one row, for numpy and for torch."""
        if not torch.is_tensor(obs):
            obs = self.obs_to_tensor(obs)[0]
        elif obs.dim() == 1:
            obs = obs.unsqueeze(0)
        return self.extract_features(obs)

    def check_features(self, features):
        """Stops if the features are not a non empty (N, 2) batch of finite numbers."""
        if features.dim() != 2 or features.shape[1] != OBS_DIM:
            shape = tuple(features.shape)
            raise ValueError(f"The features have the shape {shape}. They must have the shape (N, {OBS_DIM}).")
        if features.shape[0] == 0:
            raise ValueError("The batch of observations is empty. An empty batch is not accepted.")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("An observation contains NaN or infinite values.")

    def check_log_std(self):
        """Stops unless the log standard deviations give a usable Gaussian in their own dtype.
        A finite log standard deviation can still give a float32 variance that log_std_problem refuses."""
        with torch.no_grad():
            problem = log_std_problem(self.log_std)
        if problem is not None:
            raise FloatingPointError(problem)

    def _projected_mean_from_features(self, features):
        """Returns the symmetric mean of the Gaussian for a batch of features.
        The actor runs once on [x, Rx].
        Both halves are checked before the q = 0 rows reuse the first half."""
        self.check_features(features)
        count = features.shape[0]
        reflected = reflect_inventory(features)
        stacked = torch.cat([features, reflected], dim=0)
        latent = self.mlp_extractor.forward_actor(stacked)
        raw = self.action_net(latent)
        raw_orig = raw[:count]
        raw_refl = raw[count:]
        check_finite(raw_orig, "The actor output at the original states is NaN or infinite.")
        check_finite(raw_refl, "The actor output at the mirror states is NaN or infinite.")
        zero_mask = zero_inventory_mask(features)
        raw_refl_used = torch.where(zero_mask, raw_orig, raw_refl)
        mean = self.project_mean(raw_orig, raw_refl_used)
        check_finite(mean, "The projected mean is NaN or infinite.")
        return mean

    def _values_from_features(self, features):
        """Returns the critic values of the original features.
        Every value path uses this one function, so the critic never sees a mirror state."""
        latent_vf = self.mlp_extractor.forward_critic(features)
        values = self.value_net(latent_vf)
        check_finite(values, "A critic value is NaN or infinite.")
        return values

    def _distribution_from_features(self, features):
        """Returns a fresh Gaussian with the symmetric mean.
        Every action path of the policy uses this one function."""
        mean = self._projected_mean_from_features(features)
        self.check_log_std()
        distribution = DiagGaussianDistribution(ACTION_DIM)
        return distribution.proba_distribution(mean, self.log_std)

    def forward(self, obs, deterministic=False):
        """Returns the actions, the values and the log probabilities, as ActorCriticPolicy.forward does.
        The critic gets the original features only.
        A non finite action stops here, before SB3 clips it."""
        features = self.extract_features(obs)
        distribution = self._distribution_from_features(features)
        actions = distribution.get_actions(deterministic=deterministic)
        check_finite(actions, "The policy sampled an action that is not finite.")
        log_prob = distribution.log_prob(actions)
        check_finite(log_prob, "The log probability of a sampled action is not finite.")
        values = self._values_from_features(features)
        actions = actions.reshape((-1,) + self.action_space.shape)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions):
        """Returns the values, the log probabilities of the actions and the entropy.
        The actions must have exactly one row of two numbers per observation, so torch cannot broadcast them.
        The critic gets the original features only."""
        features = self.extract_features(obs)
        self.check_features(features)
        expected = (features.shape[0], ACTION_DIM)
        if actions.dim() != 2 or tuple(actions.shape) != expected:
            raise ValueError(
                f"The actions have the shape {tuple(actions.shape)}. They must have the shape {expected}, "
                "one row per observation."
            )
        if not bool(torch.isfinite(actions).all()):
            raise ValueError("An action given to evaluate_actions is NaN or infinite.")
        distribution = self._distribution_from_features(features)
        log_prob = distribution.log_prob(actions)
        check_finite(log_prob, "The log probability of a stored action is not finite.")
        entropy = distribution.entropy()
        check_finite(entropy, "The entropy is not finite.")
        values = self._values_from_features(features)
        return values, log_prob, entropy

    def predict_values(self, obs):
        """Returns the critic values of the observations, as ActorCriticPolicy.predict_values does.
        The observations are checked first, because tanh would turn an infinite observation into a finite value."""
        features = self.extract_features(obs)
        self.check_features(features)
        return self._values_from_features(features)

    def get_distribution(self, obs):
        """Returns a fresh symmetric Gaussian for the observations."""
        features = self.extract_features(obs)
        return self._distribution_from_features(features)

    def _predict(self, observation, deterministic=False):
        """Returns the actions of predict.
        It uses get_distribution and stops on a non finite action before SB3 clips it."""
        actions = self.get_distribution(observation).get_actions(deterministic=deterministic)
        check_finite(actions, "The policy gave an action that is not finite.")
        return actions

    def _get_action_dist_from_latent(self, latent_pi):
        raise RuntimeError(
            "The mirror symmetric policy needs the observations, because it evaluates the actor at the mirror states. "
            "Use get_distribution, forward or evaluate_actions instead of _get_action_dist_from_latent."
        )

    def raw_actor_output(self, obs):
        """Returns f(x), the two outputs of the actor before the reflection and the projection."""
        features = self.features_of(obs)
        self.check_features(features)
        latent = self.mlp_extractor.forward_actor(features)
        raw = self.action_net(latent)
        check_finite(raw, "The actor output is NaN or infinite.")
        return raw

    def projected_mean(self, obs):
        """Returns the symmetric mean of the Gaussian for numpy or torch observations."""
        features = self.features_of(obs)
        return self._projected_mean_from_features(features)

    def log_std_vector(self):
        """Returns the two log standard deviations of the Gaussian.
        For Arm C both entries are the one shared parameter.
        The result is an expanded view for computing and reading, so do not change it in place."""
        return self.log_std.expand(ACTION_DIM)

    def check_not_trained(self):
        """Stops if the optimizer already has Adam state.
        The calibration helpers change parameters in place and keep the Adam moments.
        So they are only for the start, before the first update."""
        if len(self.optimizer.state) != 0:
            raise RuntimeError("The optimizer already has Adam state. The calibration helpers are only for the start.")

    def check_log_std_values(self, values):
        """Stops unless the two log standard deviations give a usable Gaussian.
        They are checked in float64 and then in the dtype of the parameter, which is what the policy uses.
        Returns them as a tensor in that dtype."""
        if values.shape != (ACTION_DIM,):
            raise ValueError(f"The log standard deviations have the shape {values.shape}. It must be ({ACTION_DIM},).")
        if not np.all(np.isfinite(values)):
            raise ValueError("A log standard deviation is NaN or infinite.")
        stored = torch.as_tensor(values, dtype=self.log_std.dtype, device=self.log_std.device)
        with torch.no_grad():
            problem = log_std_problem(stored)
        if problem is not None:
            raise ValueError(f"The log standard deviations {values.tolist()} cannot be used. {problem}")
        return stored

    def copy_from_arm_a(self, source_policy):
        """Copies the hidden layers, the output head, the critic and the log standard deviation of an Arm A policy.
        The parameters are changed in place, so the optimizer keeps pointing at them.
        It is only for the start, before either policy is trained.
        Both policies must have the frozen Stage 2 network, and the source must quote in the frozen box [0, h].
        Every source tensor must have the dtype of its target and be finite.
        All tensors are checked and staged before the first one is written, so a refused copy changes nothing."""
        self.check_not_trained()
        if type(source_policy) is not ActorCriticPolicy:
            name = type(source_policy).__name__
            raise TypeError(f"The source policy is {name}. It must be a plain ActorCriticPolicy of Arm A.")
        if len(source_policy.optimizer.state) != 0:
            raise RuntimeError("The source policy has Adam state. Only an untrained Arm A policy can be copied.")
        check_frozen_network(source_policy)
        check_frozen_network(self)
        check_observation_space(source_policy.observation_space)
        h = read_depth_bound(source_policy.action_space)
        if h != H:
            raise ValueError(f"The action box of the source policy has the upper bound {h}. It must be h = {H}.")
        source = dict(source_policy.named_parameters())
        target = dict(self.named_parameters())
        if set(source) != set(target):
            raise ValueError("The source policy has different parameter names.")
        staged = {}
        for name, parameter in target.items():
            value = source[name].detach()
            if value.dtype != parameter.dtype:
                raise ValueError(
                    f"The parameter {name} has the dtype {value.dtype} in the source policy. "
                    f"It must be {parameter.dtype}."
                )
            if name != "log_std" and value.shape != parameter.shape:
                raise ValueError(f"The parameter {name} has the shape {tuple(value.shape)} in the source policy.")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"The parameter {name} of the source policy is NaN or infinite.")
            staged[name] = value.clone()
        with torch.no_grad():
            problem = log_std_problem(staged["log_std"])
        if problem is not None:
            raise ValueError(f"The log standard deviation of the source policy cannot be used. {problem}")
        self.check_log_std_values(staged["log_std"].cpu().numpy().astype(np.float64))
        staged["log_std"] = staged["log_std"][: self.log_std.numel()]
        with torch.no_grad():
            for name, parameter in target.items():
                parameter.copy_(staged[name])

    def set_output_bias(self, bias):
        """Sets the bias of the output head in place.
        The subclass decides which biases are allowed.
        The bias must also be finite in the dtype of the parameter, so 1e100 is refused for float32.
        Nothing is changed if a check fails."""
        self.check_not_trained()
        bias = np.asarray(bias, dtype=np.float64)
        if bias.shape != (ACTION_DIM,):
            raise ValueError(f"The bias has the shape {bias.shape}. It must have the shape ({ACTION_DIM},).")
        if not np.all(np.isfinite(bias)):
            raise ValueError("The bias contains NaN or infinite values.")
        self.check_output_bias(bias)
        parameter = self.action_net.bias
        values = torch.as_tensor(bias, dtype=parameter.dtype, device=parameter.device)
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"The bias {bias.tolist()} is not finite in {values.dtype}, the dtype of the parameter.")
        with torch.no_grad():
            parameter.copy_(values)

    def set_log_std(self, values):
        """Sets the log standard deviations in place.
        Arm C needs two equal values and stores one.
        Nothing is changed if a check fails."""
        self.check_not_trained()
        values = np.asarray(values, dtype=np.float64)
        stored = self.check_log_std_values(values)
        count = self.log_std.numel()
        with torch.no_grad():
            self.log_std.copy_(stored[:count])


class BidAskReflectionPolicy(ReflectionActorCriticPolicy):
    """Arm C. The actions are bid and ask, and SB3 clips them to [0, h] as in Arm A.
    The mirror state swaps bid and ask.
    Both actions share one log standard deviation.
    Only the sum of the two head biases has an effect, because each mean takes half of each bias."""

    ARM = "C"

    def _build(self, lr_schedule):
        """Builds the networks of Arm A, then ties the two log standard deviations and builds the optimizer again."""
        super()._build(lr_schedule)
        initial = self.log_std.detach()
        if tuple(initial.shape) != (ACTION_DIM,):
            shape = tuple(initial.shape)
            raise ValueError(f"The log standard deviation of SB3 has the shape {shape}. It must be ({ACTION_DIM},).")
        if not bool(initial[0] == initial[1]):
            raise ValueError(
                f"The two initial log standard deviations {initial.tolist()} differ, so they cannot be tied."
            )
        self.log_std = nn.Parameter(initial[:1].clone(), requires_grad=True)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def check_action_space(self, space):
        read_depth_bound(space)

    def project_mean(self, raw_orig, raw_refl):
        """Column 0 is the bid and column 1 is the ask."""
        bid = 0.5 * raw_orig[:, 0] + 0.5 * raw_refl[:, 1]
        ask = 0.5 * raw_orig[:, 1] + 0.5 * raw_refl[:, 0]
        return torch.stack([bid, ask], dim=1)

    def check_output_bias(self, bias):
        if bias[0] != bias[1]:
            raise ValueError(f"The bias {bias.tolist()} has different bid and ask entries. Arm C needs equal entries.")

    def check_log_std_values(self, values):
        stored = super().check_log_std_values(values)
        if values[0] != values[1]:
            raise ValueError(f"The log standard deviations {values.tolist()} differ. Arm C needs equal values.")
        return stored


class SpreadCentreReflectionPolicy(ReflectionActorCriticPolicy):
    """Arm D. The actions are the latent numbers (u, v) of the bounded map.
    The mean of u is even in q and the mean of v is odd in q.
    Both keep their own log standard deviation.
    The odd projection cancels the v bias of the head, so that bias is inert up to float32 rounding."""

    ARM = "D"

    def check_action_space(self, space):
        check_latent_space(space)

    def project_mean(self, raw_orig, raw_refl):
        """Column 0 is u and column 1 is v."""
        u = 0.5 * raw_orig[:, 0] + 0.5 * raw_refl[:, 0]
        v = 0.5 * raw_orig[:, 1] - 0.5 * raw_refl[:, 1]
        return torch.stack([u, v], dim=1)

    def check_output_bias(self, bias):
        if bias[1] != 0.0:
            raise ValueError(
                f"The bias {bias.tolist()} has a v entry that is not 0. "
                "The odd projection cancels it, so it must be 0."
            )


ARM_POLICY_CLASSES = {
    "A": ActorCriticPolicy,
    "B": ActorCriticPolicy,
    "C": BidAskReflectionPolicy,
    "D": SpreadCentreReflectionPolicy,
}


def check_frozen_network(policy):
    """Stops unless the policy has the network and the optimizer settings of Stage 2.
    These are two hidden layers of 256 for the actor and for the critic, tanh, the orthogonal start,
    FlattenExtractor and Adam with eps 1e-5."""
    if policy.net_arch != FROZEN_NET_ARCH:
        raise ValueError(f"The network is {policy.net_arch}. It must be {FROZEN_NET_ARCH}.")
    if policy.activation_fn is not nn.Tanh:
        raise ValueError(f"The activation is {policy.activation_fn.__name__}. It must be Tanh.")
    if not policy.ortho_init:
        raise ValueError("The network does not use the orthogonal start of SB3.")
    if type(policy.features_extractor) is not FlattenExtractor:
        raise ValueError(
            f"The features extractor is {type(policy.features_extractor).__name__}. It must be FlattenExtractor."
        )
    if policy.optimizer_class is not torch.optim.Adam:
        raise ValueError(f"The optimizer is {policy.optimizer_class.__name__}. It must be Adam.")
    if policy.optimizer_kwargs != FROZEN_OPTIMIZER_KWARGS:
        raise ValueError(
            f"The optimizer settings are {policy.optimizer_kwargs}. They must be {FROZEN_OPTIMIZER_KWARGS}."
        )


def validate_loaded_policy(model, arm):
    """Stops unless the policy class, its module, the spaces and the network of the model belong to the arm.
    It also stops on a parameter that is not finite and on a log standard deviation that log_std_problem refuses.
    The arm comes from the frozen run metadata.
    The hashes of the source files are checked by the evaluator."""
    if arm not in ARM_POLICY_CLASSES:
        raise ValueError(f"The arm {arm!r} is unknown. It must be one of {sorted(ARM_POLICY_CLASSES)}.")
    expected = ARM_POLICY_CLASSES[arm]
    policy_type = type(model.policy)
    if policy_type is not expected:
        raise ValueError(f"The policy of the model is {policy_type.__name__}. Arm {arm} needs {expected.__name__}.")
    if arm in ("C", "D"):
        if policy_type.__module__ != CANONICAL_MODULE:
            module = policy_type.__module__
            raise ValueError(f"The policy class comes from the module {module}. It must come from {CANONICAL_MODULE}.")
        if policy_type.ARM != arm:
            raise ValueError(f"The policy class says it belongs to Arm {policy_type.ARM}, not Arm {arm}.")
    check_observation_space(model.observation_space)
    if arm in ("A", "C"):
        h = read_depth_bound(model.action_space)
        if h != H:
            raise ValueError(f"The action box has the upper bound {h}. It must be the frozen h = {H}.")
    else:
        check_latent_space(model.action_space)
    check_policy_settings(model)
    check_frozen_network(model.policy)
    for name, parameter in model.policy.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise ValueError(f"The parameter {name} of the policy is NaN or infinite.")
    with torch.no_grad():
        problem = log_std_problem(model.policy.log_std)
    if problem is not None:
        raise ValueError(f"The log standard deviation of the policy cannot be used. {problem}")


def deterministic_quotes(model, arm, obs):
    """Returns the float32 depths that the deterministic policy of the arm executes, one row per observation.
    Arms A and C clip the Gaussian mean to [0, h], as predict does.
    The mean is checked before the clip, because the clip would turn an infinite mean into 0 or h.
    Arms B and D map the latent mean once with the bounded map.
    The evaluator and the exact policy evaluation use this one function for all four arms.
    It validates the model for the arm first."""
    validate_loaded_policy(model, arm)
    obs = np.asarray(obs)
    if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
        raise ValueError(f"The observations have the shape {obs.shape}. They must have the shape (N, {OBS_DIM}).")
    if arm in ("A", "C"):
        policy = model.policy
        policy.set_training_mode(False)
        with torch.no_grad():
            tensor = policy.obs_to_tensor(obs)[0]
            mean = policy.get_distribution(tensor).get_actions(deterministic=True)
        check_finite(mean, "A deterministic mean is NaN or infinite, so its clipped quote would hide the problem.")
        mean = mean.cpu().numpy().reshape((-1, ACTION_DIM))
        quotes = np.clip(mean, model.action_space.low, model.action_space.high)
    else:
        quotes = latent_mean_to_quotes(model, obs, H)
    quotes = np.asarray(quotes)
    if quotes.dtype != np.dtype(np.float32) or quotes.shape != (len(obs), ACTION_DIM):
        raise ValueError(f"The quotes have the dtype {quotes.dtype} and the shape {quotes.shape}.")
    if not np.all(np.isfinite(quotes)):
        raise FloatingPointError("A deterministic quote is NaN or infinite.")
    if not np.all((quotes >= 0.0) & (quotes <= np.float32(H))):
        raise ValueError("A deterministic quote is outside [0, h].")
    return quotes


def gaussian_of(policy, obs):
    """Returns the torch Normal of the policy for numpy or torch observations, one row per observation."""
    if not torch.is_tensor(obs):
        obs = policy.obs_to_tensor(obs)[0]
    elif obs.dim() == 1:
        obs = obs.unsqueeze(0)
    return policy.get_distribution(obs).distribution


def noisy_actions(distribution, noise):
    """Returns mean + std * noise for a torch Normal. The result keeps the autograd graph."""
    mean = distribution.mean
    std = distribution.stddev
    if not torch.is_tensor(noise) or tuple(noise.shape) != tuple(mean.shape):
        raise ValueError(f"The noise must be a tensor of the shape {tuple(mean.shape)}.")
    if not bool(torch.isfinite(noise).all()):
        raise ValueError("The noise contains NaN or infinite values.")
    actions = mean + std * noise.to(dtype=mean.dtype, device=mean.device)
    check_finite(actions, "An action built from the noise is not finite.")
    return actions


def actions_from_noise(policy, obs, noise):
    """Returns mean + std * noise for the Gaussian of the policy, one row per observation.
    The calibration can draw its noise once and reuse it for every candidate start.
    It works for the plain policy of Arms A and B and for Arms C and D.
    The result keeps the autograd graph."""
    return noisy_actions(gaussian_of(policy, obs), noise)


def sample_actions(policy, obs, generator):
    """Draws one action per observation from the Gaussian of the policy with its own torch generator.
    The global torch generator is not touched, and it is refused as the generator.
    So a calibration of Arms B and D does not shift the action noise of PPO against Arms A and C."""
    if not isinstance(generator, torch.Generator):
        raise TypeError(f"The generator is a {type(generator).__name__}. It must be a torch.Generator.")
    if generator is torch.default_generator:
        raise ValueError("The generator is the global torch generator. sample_actions needs a generator of its own.")
    distribution = gaussian_of(policy, obs)
    mean = distribution.mean
    noise = torch.randn(tuple(mean.shape), generator=generator, dtype=mean.dtype, device=mean.device)
    return noisy_actions(distribution, noise)


# Everything below is the test code. It needs mbt_gym, so it is only used when I run this file.

LEARNING_RATE = 3e-4
ACTOR_WEIGHTS = 67_074
CRITIC_WEIGHTS = 66_817
TOLERANCE = 1e-6
GRADIENT_TOLERANCE = 1e-5
GRADIENT_FLOOR = 1e-8
RATIO_TOLERANCE = 1e-5
QUOTE_TOLERANCE = RATIO_TOLERANCE * H
TRAINED_MODELS = {}


def policy_kwargs():
    """Returns the network of Stage 2, as in make_model of scripts/ppo_train.py."""
    return dict(net_arch=[dict(pi=[256, 256], vf=[256, 256])])


def observation_space():
    low = np.array([-INVENTORY_BOUND, TIME_LOW])
    high = np.array([INVENTORY_BOUND, TIME_HIGH])
    return gym.spaces.Box(low=low, high=high, dtype=np.float64)


def physical_space():
    return gym.spaces.Box(low=0.0, high=np.float32(H), shape=(ACTION_DIM,), dtype=np.float32)


def space_of_arm(arm):
    if arm in ("A", "C"):
        return physical_space()
    return latent_space()


def make_policy(policy_class, action_space, **changes):
    """Builds a policy directly, without PPO and without a market. The changes replace the Stage 2 settings."""
    kwargs = policy_kwargs()
    kwargs.update(changes)
    return policy_class(observation_space(), action_space, get_schedule_fn(LEARNING_RATE), **kwargs)


def make_arm_policy(arm):
    return make_policy(ARM_POLICY_CLASSES[arm], space_of_arm(arm))


def randomize_actor(policy, seed, head_scale, head_bias):
    """Gives the actor large random weights, so its outputs depend on q and t and are far from symmetric."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in policy.mlp_extractor.policy_net.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.copy_(0.3 * noise)
        weight_noise = torch.randn(policy.action_net.weight.shape, generator=generator)
        policy.action_net.weight.copy_(head_scale * 0.3 * weight_noise)
        bias_noise = torch.randn(policy.action_net.bias.shape, generator=generator)
        policy.action_net.bias.copy_(torch.tensor(head_bias) + 0.1 * bias_noise)


def randomize_critic(policy, seed):
    """Gives the critic random weights, so its values differ between q and -q."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in policy.mlp_extractor.value_net.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.copy_(0.3 * noise)
        for parameter in policy.value_net.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.copy_(0.3 * noise)


def asymmetric_twin(seed, head_scale=1.0, head_bias=(0.4, -0.3)):
    """Returns a plain Arm A policy with random asymmetric actor and critic weights."""
    twin = make_policy(ActorCriticPolicy, physical_space())
    randomize_actor(twin, seed, head_scale, head_bias)
    randomize_critic(twin, seed + 1)
    return twin


def policy_from_twin(arm, twin):
    policy = make_arm_policy(arm)
    policy.copy_from_arm_a(twin)
    return policy


def mirror(obs):
    """Returns a copy of the numpy observations with q replaced by -q."""
    mirrored = np.array(obs, copy=True)
    mirrored[:, INVENTORY_INDEX] = 0.0 - mirrored[:, INVENTORY_INDEX]
    return mirrored


def means_of(policy, obs):
    """Returns the projected means as a float32 numpy array."""
    with torch.no_grad():
        mean = policy.projected_mean(obs)
    return mean.cpu().numpy()


def twin_features(twin, obs):
    if torch.is_tensor(obs):
        return twin.extract_features(obs)
    return twin.extract_features(twin.obs_to_tensor(obs)[0])


def raw_outputs(policy, obs):
    """Returns f(x) of any of the four policies, without reflection and projection."""
    features = twin_features(policy, obs)
    return policy.action_net(policy.mlp_extractor.forward_actor(features))


def raw_scale(policy, obs):
    """Returns the largest |f| of the actor at the numpy observations and at their mirror states."""
    with torch.no_grad():
        raw = raw_outputs(policy, obs)
        raw_mirror = raw_outputs(policy, mirror(obs))
    return max(float(raw.abs().max()), float(raw_mirror.abs().max()))


def oracle_mean(twin, arm, features):
    """The projection of Plan.md with two separate actor calls and no q = 0 mask.
    It shares no code with the policy."""
    reflected = features.clone()
    reflected[:, 0] = -features[:, 0]
    raw = twin.action_net(twin.mlp_extractor.forward_actor(features))
    raw_mirror = twin.action_net(twin.mlp_extractor.forward_actor(reflected))
    if arm == "C":
        bid = (raw[:, 0] + raw_mirror[:, 1]) / 2.0
        ask = (raw[:, 1] + raw_mirror[:, 0]) / 2.0
        return torch.stack([bid, ask], dim=1)
    u = (raw[:, 0] + raw_mirror[:, 0]) / 2.0
    v = (raw[:, 1] - raw_mirror[:, 1]) / 2.0
    return torch.stack([u, v], dim=1)


def largest_gap(value, reference, scale=1.0):
    """Returns the largest absolute difference and whether every difference is within the float32 tolerance.
    The bound is 1e-6 * (max(1, scale) + |reference|).
    scale is the largest size of the numbers that the result was computed from, such as the raw actor outputs.
    A float32 result near 0 can carry the rounding of these larger numbers, so the bound grows with them.
    This keeps the test independent of the CPU and of the number of threads."""
    value = np.asarray(value, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    gap = np.abs(value - reference)
    bound = TOLERANCE * (max(1.0, float(scale)) + np.abs(reference))
    return float(gap.max()), bool(np.all(gap <= bound))


def check_against_oracle(policy, twin, arm, obs):
    """Checks the projected means against the two call oracle. Returns the largest difference."""
    mean = means_of(policy, obs)
    with torch.no_grad():
        reference = oracle_mean(twin, arm, twin_features(twin, obs)).numpy()
    gap, inside = largest_gap(mean, reference, raw_scale(twin, obs))
    check(inside, f"Arm {arm}: the projected means differ from the two call oracle by up to {gap:.3e}.")
    return gap


def check_zero_symmetry(policy, arm, obs):
    """Checks bid = ask for Arm C and v = 0 for Arm D exactly in the rows with q = 0.
    The batch must contain such rows, so the check is never empty.
    Returns the number of rows with q = 0."""
    mean = means_of(policy, obs)
    zero = obs[:, INVENTORY_INDEX] == 0.0
    check(bool(zero.any()), "The symmetry test at q = 0 contains no row with q = 0.")
    if arm == "C":
        check(np.array_equal(mean[zero, 0], mean[zero, 1]), "Arm C: the mean bid and ask differ at q = 0.")
    else:
        check(np.all(mean[zero, 1] == 0.0), "Arm D: the mean of v is not exactly 0 at q = 0.")
    return int(zero.sum())


def expected_mirror(arm, values):
    """Returns what the mirror state must give: bid and ask swapped for Arm C, v negated for Arm D."""
    if arm == "C":
        return values[:, ::-1]
    return np.stack([values[:, 0], -values[:, 1]], axis=1)


def check_equivariance(policy, arm, obs):
    """Checks that the mean at the mirror states is the mirrored mean, and the exact symmetry at q = 0.
    The mirror states are built with numpy, not with reflect_inventory.
    Returns the largest difference."""
    mean = means_of(policy, obs)
    mirror_mean = means_of(policy, mirror(obs))
    gap, inside = largest_gap(mirror_mean, expected_mirror(arm, mean), raw_scale(policy, obs))
    check(inside, f"Arm {arm}: the mean at the mirror states is not the mirrored mean, largest difference {gap:.3e}.")
    check_zero_symmetry(policy, arm, obs)
    return gap


def executed(arm, latent):
    """Returns the depths that reach the market for sampled actions: the clip of SB3 for Arm C, the map for Arm D."""
    if arm == "C":
        return np.clip(latent, np.float32(0.0), np.float32(H))
    return execution_quotes(latent, H)


def check_coupled_noise(policy, arm, obs, seed):
    """Draws real SB3 samples at x and couples their noise at Rx: swapped for Arm C, v sign flipped for Arm D.
    Checks that the coupled sample is the mirrored sample and has the same log probability.
    It also checks that the executed quotes of the coupled sample are the swapped quotes.
    The clip has slope 1 and the bounded map has slope at most h, so the quote tolerance is h * 1e-5.
    Returns the largest action, log probability and quote errors."""
    tensor = torch.as_tensor(obs)
    mirrored = torch.as_tensor(mirror(obs))
    with torch.no_grad():
        distribution = policy.get_distribution(tensor)
        mirror_distribution = policy.get_distribution(mirrored)
        torch.manual_seed(seed)
        action = distribution.get_actions(deterministic=False)
        mean = distribution.distribution.mean
        std = distribution.distribution.stddev
        noise = (action - mean) / std
        mirror_mean = mirror_distribution.distribution.mean
        mirror_std = mirror_distribution.distribution.stddev
        if arm == "C":
            swapped = torch.equal(mirror_std, std.flip(1))
            check(swapped, "Arm C: the standard deviations at the mirror states are not the swapped ones.")
            coupled = noise.flip(1)
            expected = action.flip(1)
        else:
            check(torch.equal(mirror_std, std), "Arm D: the standard deviations at the mirror states are not the same.")
            sign = torch.tensor([1.0, -1.0])
            coupled = noise * sign
            expected = action * sign
        mirror_action = mirror_mean + mirror_std * coupled
        log_prob = distribution.log_prob(action)
        mirror_log_prob = mirror_distribution.log_prob(mirror_action)
    action_error = float((mirror_action - expected).abs().max())
    log_prob_error = float((mirror_log_prob - log_prob).abs().max())
    quotes = executed(arm, action.numpy())
    mirror_quotes = executed(arm, mirror_action.numpy())
    quote_error = float(np.abs(mirror_quotes.astype(np.float64) - quotes[:, ::-1].astype(np.float64)).max())
    check(
        action_error <= RATIO_TOLERANCE,
        f"Arm {arm}: the coupled sample is not the mirrored sample, error {action_error:.3e}.",
    )
    check(
        log_prob_error <= RATIO_TOLERANCE,
        f"Arm {arm}: the coupled sample has another log probability, error {log_prob_error:.3e}.",
    )
    check(
        quote_error <= QUOTE_TOLERANCE,
        f"Arm {arm}: the executed coupled quotes are not swapped, error {quote_error:.3e}.",
    )
    return action_error, log_prob_error, quote_error


def asymmetric_loss(mean):
    """A scalar loss whose weights differ between rows and between the two coordinates."""
    rows = torch.arange(1, mean.shape[0] + 1, dtype=mean.dtype) / mean.shape[0]
    terms = 1.3 * mean[:, 0] - 0.4 * mean[:, 1] + 0.25 * mean[:, 0] * mean[:, 1]
    return (rows * terms).sum()


def actor_names(policy):
    names = []
    for name, parameter in policy.named_parameters():
        if "policy_net" in name or name.startswith("action_net"):
            names.append(name)
    return names


def critic_names(policy):
    return [name for name, parameter in policy.named_parameters() if "value_net" in name]


def gradient_gap(policy, twin, arm, obs):
    """Compares the parameter gradients of the policy with those of the two call oracle for one asymmetric loss.
    The two computations add the rows in a different order, so a float32 gradient can differ in its last bits.
    So each tensor is compared with a tolerance of 1e-5 times its largest oracle gradient, plus a floor of 1e-8.
    The floor matters only for a tensor whose correct gradient is 0 or almost 0.
    Returns the largest difference relative to that scale and the largest gradient."""
    policy.zero_grad()
    twin.zero_grad()
    asymmetric_loss(policy.projected_mean(obs)).backward()
    asymmetric_loss(oracle_mean(twin, arm, twin_features(twin, obs))).backward()
    policy_parameters = dict(policy.named_parameters())
    twin_parameters = dict(twin.named_parameters())
    worst = 0.0
    largest = 0.0
    for name in actor_names(policy):
        gradient = policy_parameters[name].grad.numpy()
        reference = twin_parameters[name].grad.numpy()
        scale = float(np.abs(reference).max())
        gap = float(np.abs(gradient - reference).max())
        relative = gap / max(scale, 1e-12)
        inside = gap <= GRADIENT_TOLERANCE * scale + GRADIENT_FLOOR
        check(inside, f"Arm {arm}: the gradient of {name} differs from the oracle by {gap:.3e}, scale {scale:.3e}.")
        worst = max(worst, relative)
        largest = max(largest, scale)
    check(largest > 1e-3, f"Arm {arm}: the oracle gradients are almost 0, so the gradient test shows nothing.")
    return worst, largest


def refuses(error_type, function, *arguments, **keywords):
    """Checks that the call with these arguments and keywords raises the given error type. Returns the error."""
    try:
        function(*arguments, **keywords)
    except error_type as caught:
        return caught
    raise AssertionError(f"{function.__name__} did not raise {error_type.__name__}.")


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def optimizer_ids(policy):
    return [id(parameter) for group in policy.optimizer.param_groups for parameter in group["params"]]


def check_optimizer_holds_parameters(policy):
    """Checks that the optimizer holds exactly the parameters of the policy, each one once."""
    held = optimizer_ids(policy)
    own = [id(parameter) for parameter in policy.parameters()]
    check(len(held) == len(set(held)), "The optimizer holds a parameter twice.")
    check(sorted(held) == sorted(own), "The optimizer does not hold exactly the parameters of the policy.")
    check(id(policy.log_std) in held, "The optimizer does not hold the current log_std.")


def snapshot(policy):
    return {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}


def changed_names(policy, before, names):
    """Returns the names among names whose parameter differs from the snapshot."""
    current = dict(policy.named_parameters())
    return [name for name in names if not torch.equal(current[name].detach(), before[name])]


def watch_gradients(policy):
    """Puts a hook on every parameter that counts its gradients and records every gradient that is not finite.
    Returns the record and the hook handles."""
    record = dict(calls={}, bad=[])
    handles = []
    for name, parameter in policy.named_parameters():
        record["calls"][name] = 0

        def hook(gradient, name=name):
            record["calls"][name] += 1
            if not bool(torch.isfinite(gradient).all()):
                record["bad"].append(name)

        handles.append(parameter.register_hook(hook))
    return record, handles


def check_gradient_record(record, handles, arm, expected_calls):
    """Removes the hooks and checks that every parameter got expected_calls gradients, all of them finite."""
    for handle in handles:
        handle.remove()
    check(not record["bad"], f"Arm {arm}: non finite gradients reached {sorted(set(record['bad']))}.")
    calls = set(record["calls"].values())
    check(calls == {expected_calls}, f"Arm {arm}: the parameters got {sorted(calls)} gradients, not {expected_calls}.")


def build_model(policy, env, seed=0, market_seed=MARKET_SEED, **changes):
    """Returns PPO with the settings of Stage 2 and the given policy class.
    PPO reseeds the market with its own seed, so the market is reseeded afterwards with market_seed.
    The changes replace the network settings, for the guard tests only."""
    kwargs = policy_kwargs()
    kwargs.update(changes)
    model = PPO(
        policy,
        env,
        n_steps=100,
        batch_size=10_000,
        n_epochs=3,
        gamma=0.99,
        policy_kwargs=kwargs,
        seed=seed,
        device="cpu",
    )
    env.seed(market_seed)
    return model


def arm_environment(arm):
    """Returns the vector environment of the arm on the development market.
    Arms A and C get the box [0, h], Arms B and D the latent box."""
    inner = build_inner_env(MARKET_SEED)
    if arm in ("A", "C"):
        return VecMonitor(inner)
    return VecMonitor(BoundedSpreadCentreVecWrapper(inner))


def wrappers_of(env):
    """Returns the bounded wrapper, or None, and the market environment below it, from a chain of vector wrappers."""
    wrapper = None
    current = env
    while hasattr(current, "venv"):
        if isinstance(current, BoundedSpreadCentreVecWrapper):
            wrapper = current
        current = current.venv
    return wrapper, current


def check_grid(grid):
    """Checks that the grid holds every pair of inventory -100 to 100 and decision time once, inventory first.
    Later code reshapes the grid to (201, 100), so the order matters as well."""
    check(grid.shape == (201 * N_STEPS, OBS_DIM), "The evaluation grid does not have 20,100 states.")
    inventories = grid[:, INVENTORY_INDEX].reshape(201, N_STEPS)
    times = grid[:, TIME_INDEX].reshape(201, N_STEPS)
    check(
        np.array_equal(inventories, np.repeat(np.arange(-100, 101), N_STEPS).reshape(201, N_STEPS)),
        "Wrong inventories.",
    )
    check(np.all(times == times[0]), "The decision times are not the same for every inventory.")
    check(np.array_equal(times[0], np.arange(N_STEPS) * 0.01), "The decision times are not 0.00 to 0.99.")
    check(np.all(np.diff(times[0]) > 0.0), "The decision times do not increase.")
    check(len(np.unique(grid, axis=0)) == len(grid), "The grid contains a state twice.")


def check_fresh_distributions(policy, arm):
    """Checks that two calls give two distribution objects and that the second call does not change the first."""
    first = torch.as_tensor(np.array([[3.0, 0.2]]))
    second = torch.as_tensor(np.array([[-5.0, 0.8]]))
    action = torch.tensor([[0.3, 1.1]])
    with torch.no_grad():
        distribution_1 = policy.get_distribution(first)
        mean_1 = distribution_1.distribution.mean.clone()
        log_prob_1 = distribution_1.log_prob(action).clone()
        distribution_2 = policy.get_distribution(second)
        mean_2 = distribution_2.distribution.mean.clone()
        mean_1_later = distribution_1.distribution.mean.clone()
        log_prob_1_later = distribution_1.log_prob(action).clone()
    check(
        not torch.equal(mean_1, mean_2),
        f"Arm {arm}: the two observations give the same mean, so the test shows nothing.",
    )
    check(distribution_1 is not distribution_2, f"Arm {arm}: the two calls returned the same object.")
    check(torch.equal(mean_1_later, mean_1), f"Arm {arm}: the second call changed the mean of the first distribution.")
    check(torch.equal(log_prob_1_later, log_prob_1), f"Arm {arm}: the second call changed the first log probability.")
    check(getattr(policy.action_dist, "distribution", None) is None, f"Arm {arm}: self.action_dist was used.")


def check_direct_prediction(policy, arm, obs):
    """Checks that predict(deterministic=True) gives the projected mean: clipped to [0, h] for Arm C, unchanged for D.
    Returns the predicted actions."""
    predicted = policy.predict(obs, deterministic=True)[0]
    means = means_of(policy, obs)
    if arm == "C":
        expected = np.clip(means, np.float32(0.0), np.float32(H))
    else:
        expected = means
    check(np.array_equal(predicted, expected), f"Arm {arm}: direct prediction does not give the projected mean.")
    return predicted


def test_observation_layout():
    env = arm_environment("C")
    market = core_market(env)
    from mbt_gym.gym.index_names import INVENTORY_INDEX as MARKET_INVENTORY_COLUMN
    from mbt_gym.gym.index_names import TIME_INDEX as MARKET_TIME_COLUMN
    print(
        f"  mbt_gym keeps the inventory in column {MARKET_INVENTORY_COLUMN} and the time in column {MARKET_TIME_COLUMN}"
    )
    check_observation_space(env.observation_space)
    print(f"  the observation space is {env.observation_space} with dtype {env.observation_space.dtype}")
    obs = env.reset()
    nonzero_q = int((obs[:, INVENTORY_INDEX] != 0.0).sum())
    check(nonzero_q > 0, "No market starts with a non zero inventory, so the layout test shows nothing.")
    inventory_column = market.state[:, MARKET_INVENTORY_COLUMN]
    time_column = market.state[:, MARKET_TIME_COLUMN]
    check(np.array_equal(obs[:, INVENTORY_INDEX], inventory_column), "Column 0 is not the inventory after reset.")
    check(np.array_equal(obs[:, TIME_INDEX], time_column), "Column 1 is not the time after reset.")
    depths = np.full((env.num_envs, ACTION_DIM), 0.5, dtype=np.float32)
    for step in range(3):
        obs, reward, done, info = env.step(depths)
    inventory_column = market.state[:, MARKET_INVENTORY_COLUMN]
    time_column = market.state[:, MARKET_TIME_COLUMN]
    check(np.all(obs[:, TIME_INDEX] > 0.0), "The time did not move after three steps.")
    nonzero_q = int((obs[:, INVENTORY_INDEX] != 0.0).sum())
    check(nonzero_q > 0, "No market has a non zero inventory after three steps.")
    check(np.array_equal(obs[:, INVENTORY_INDEX], inventory_column), "Column 0 is not the inventory after a step.")
    check(np.array_equal(obs[:, TIME_INDEX], time_column), "Column 1 is not the time after a step.")
    print(
        f"  after reset and after 3 steps column 0 is the inventory ({nonzero_q} of {env.num_envs} markets have q != 0)"
    )
    print(f"  and column 1 is the time {obs[0, TIME_INDEX]:.2f}")
    check(not np.array_equal(obs[:, INVENTORY_INDEX], time_column), "The swapped layout passed for the inventory.")
    check(not np.array_equal(obs[:, TIME_INDEX], inventory_column), "The swapped layout passed for the time.")
    print("  the swapped layout fails both comparisons, so the comparison can tell the two columns apart")


def test_counts_and_matched_start():
    models = {}
    models["A"] = build_model("MlpPolicy", arm_environment("A"))
    models["B"] = build_model("MlpPolicy", arm_environment("B"))
    models["C"] = build_model(BidAskReflectionPolicy, arm_environment("C"))
    models["D"] = build_model(SpreadCentreReflectionPolicy, arm_environment("D"))
    expected_std = {"A": 2, "B": 2, "C": 1, "D": 2}
    inert = {"A": 0, "B": 0, "C": 1, "D": 1}
    for arm, model in models.items():
        policy = model.policy
        actor = parameter_count(policy.mlp_extractor.policy_net) + parameter_count(policy.action_net)
        critic = parameter_count(policy.mlp_extractor.value_net) + parameter_count(policy.value_net)
        std = policy.log_std.numel()
        effective = actor + std - inert[arm]
        print(
            f"  Arm {arm}: {type(policy).__name__}, actor {actor:,}, "
            f"actor and log_std {actor + std:,}, critic {critic:,},"
        )
        print(f"    effective parameters after removing {inert[arm]} known redundant bias direction(s) {effective:,}")
        check(actor == ACTOR_WEIGHTS, f"Arm {arm} has {actor} actor weights instead of {ACTOR_WEIGHTS}.")
        check(critic == CRITIC_WEIGHTS, f"Arm {arm} has {critic} critic weights instead of {CRITIC_WEIGHTS}.")
        check(std == expected_std[arm], f"Arm {arm} has {std} log standard deviations instead of {expected_std[arm]}.")
        check(parameter_count(policy.features_extractor) == 0, f"The features extractor of Arm {arm} has parameters.")
        check_optimizer_holds_parameters(policy)
    print("  for Arm C only the sum of the two head biases matters, and for Arm D the v bias cancels")
    reference = dict(models["A"].policy.named_parameters())
    for arm in ["C", "D"]:
        for name, parameter in models[arm].policy.named_parameters():
            if name == "log_std":
                count = parameter.numel()
                check(
                    torch.equal(parameter, reference[name][:count]),
                    f"The initial log_std of Arm {arm} differs from A.",
                )
            else:
                check(torch.equal(parameter, reference[name]), f"The initial {name} of Arm {arm} differs from Arm A.")
    print("  with seed 0 every initial weight of Arms C and D is bitwise the one of Arm A")
    print("    and log_std of C is the first entry of A")
    policy_c = models["C"].policy
    groups = policy_c.optimizer.param_groups
    check(len(groups) == 1, "The optimizer of Arm C has more than one parameter group.")
    check(groups[0]["lr"] == LEARNING_RATE, "The optimizer of Arm C has a different learning rate.")
    check(groups[0]["eps"] == 1e-5, "The optimizer of Arm C has a different eps.")
    check(tuple(policy_c.log_std.shape) == (1,), "The log_std of Arm C is not a single number.")
    two_entry = [parameter for parameter in policy_c.parameters() if tuple(parameter.shape) == (2,)]
    only_bias = len(two_entry) == 1 and two_entry[0] is policy_c.action_net.bias
    check(only_bias, "Arm C still has a parameter of shape (2,) besides the head bias.")
    held = len(optimizer_ids(policy_c))
    print(f"  Arm C: the optimizer holds the {held} tensors of the policy, one scalar log_std")
    print("    and no left over tensor of shape (2,)")
    twin = asymmetric_twin(11)
    for arm in ["C", "D"]:
        policy = models[arm].policy
        ids_before = [id(parameter) for parameter in policy.parameters()]
        policy.copy_from_arm_a(twin)
        ids_after = [id(parameter) for parameter in policy.parameters()]
        check(ids_before == ids_after, f"copy_from_arm_a replaced parameter objects of Arm {arm}.")
        source = dict(twin.named_parameters())
        for name, parameter in policy.named_parameters():
            count = parameter.numel() if name == "log_std" else source[name].numel()
            copied = torch.equal(parameter.flatten(), source[name].flatten()[:count])
            check(copied, f"copy_from_arm_a did not copy {name} into Arm {arm}.")
        check_optimizer_holds_parameters(policy)
    print("  copy_from_arm_a copies every tensor of an Arm A policy in place, so the optimizers hold the same objects")
    untied = make_policy(ActorCriticPolicy, physical_space())
    with torch.no_grad():
        untied.log_std.copy_(torch.tensor([0.0, 0.2]))
    expect_error(ValueError, models["C"].policy.copy_from_arm_a, untied)
    models["D"].policy.copy_from_arm_a(untied)
    check(
        torch.equal(models["D"].policy.log_std, untied.log_std),
        "Arm D did not copy two different log standard deviations.",
    )
    expect_error(TypeError, models["D"].policy.copy_from_arm_a, models["C"].policy)
    print("  Arm C refuses a source with two different log standard deviations, Arm D takes it,")
    print("    and a symmetric source policy is refused")
    policy_d = models["D"].policy
    latent_source = make_policy(ActorCriticPolicy, latent_space())
    expect_error(ValueError, policy_d.copy_from_arm_a, latent_source)
    broken_source = asymmetric_twin(12)
    with torch.no_grad():
        broken_source.mlp_extractor.policy_net[0].weight[0, 0] = float("nan")
    before = snapshot(policy_d)
    expect_error(ValueError, policy_d.copy_from_arm_a, broken_source)
    check(not changed_names(policy_d, before, list(before)), "A refused copy changed Arm D.")
    print(
        "  copy_from_arm_a refuses the latent policy of Arm B and a source with a NaN weight, and changes nothing then"
    )
    relu_source = make_policy(ActorCriticPolicy, physical_space(), activation_fn=nn.ReLU)
    narrow_box = gym.spaces.Box(low=0.0, high=np.float32(3.0), shape=(ACTION_DIM,), dtype=np.float32)
    wrong_h_source = make_policy(ActorCriticPolicy, narrow_box)
    wide_source = asymmetric_twin(13).double()
    with torch.no_grad():
        wide_source.mlp_extractor.policy_net[0].weight[0, 0] = 1e100
    check(not np.isfinite(np.float32(1e100)), "1e100 is finite in float32, so the dtype test shows nothing.")
    bad_sources = [("a ReLU network", relu_source, "Tanh"), ("h = 3", wrong_h_source, "upper bound")]
    bad_sources.append(("a float64 source with a weight of 1e100", wide_source, "dtype"))
    for arm, policy in [("C", policy_c), ("D", policy_d)]:
        before = snapshot(policy)
        state_before = len(policy.optimizer.state)
        for label, bad_source, reason in bad_sources:
            error = expect_error(ValueError, policy.copy_from_arm_a, bad_source)
            check(reason in str(error), f"Arm {arm}: {label} was refused for another reason: {error}")
            changed = changed_names(policy, before, list(before))
            check(not changed, f"Arm {arm}: the refused copy of {label} changed {changed}.")
        check(len(policy.optimizer.state) == state_before, f"Arm {arm}: a refused copy touched the optimizer.")
        print(f"  Arm {arm}: copy_from_arm_a refuses a ReLU source, a source with h = 3 and a float64 source")
        print(f"    with a weight of 1e100, and all {len(before)} tensors of Arm {arm} stay bitwise unchanged")
    policy_c.set_output_bias([1.25, 1.25])
    check(policy_c.action_net.bias.tolist() == [1.25, 1.25], "set_output_bias did not set the bias of Arm C.")
    expect_error(ValueError, policy_c.set_output_bias, [1.0, 1.2])
    policy_d.set_output_bias([-0.75, 0.0])
    check(policy_d.action_net.bias.tolist() == [-0.75, 0.0], "set_output_bias did not set the bias of Arm D.")
    expect_error(ValueError, policy_d.set_output_bias, [-0.75, 0.1])
    expect_error(ValueError, policy_d.set_output_bias, [np.nan, 0.0])
    expect_error(ValueError, policy_c.set_output_bias, [1.0, 1.0, 1.0])
    expect_error(ValueError, policy_d.set_output_bias, [1e100, 0.0])
    expect_error(ValueError, policy_c.set_output_bias, [1e100, 1e100])
    check(policy_d.action_net.bias.tolist() == [-0.75, 0.0], "A refused bias changed the bias of Arm D.")
    check(policy_c.action_net.bias.tolist() == [1.25, 1.25], "A refused bias changed the bias of Arm C.")
    print("  set_output_bias takes equal biases for Arm C and a zero v bias for Arm D, and refuses anything else")
    print("    it refuses 1e100, which is finite in float64 but infinite in float32, and keeps the old bias")
    policy_c.set_log_std([-0.5, -0.5])
    check(policy_c.log_std.tolist() == [-0.5], "set_log_std did not set the single log_std of Arm C.")
    expect_error(ValueError, policy_c.set_log_std, [-0.5, -0.4])
    policy_d.set_log_std([-0.25, -0.75])
    check(
        policy_d.log_std.tolist() == [-0.25, -0.75],
        "set_log_std did not set the two log standard deviations of Arm D.",
    )
    bad_values = [[np.inf, 0.0], [100.0, 0.0], [-200.0, 0.0], [88.0, 0.0], [50.0, 0.0], [-60.0, 0.0], [1e300, 0.0]]
    for bad in bad_values:
        expect_error(ValueError, policy_d.set_log_std, bad)
    check(policy_d.log_std.tolist() == [-0.25, -0.75], "A refused log_std changed Arm D.")
    check(
        policy_c.log_std_vector().tolist() == [-0.5, -0.5],
        "log_std_vector of Arm C does not repeat the shared value.",
    )
    check(tuple(policy_c.log_std.shape) == (1,), "log_std_vector changed the parameter of Arm C.")
    check_optimizer_holds_parameters(policy_c)
    check_optimizer_holds_parameters(policy_d)
    print("  set_log_std ties Arm C and keeps two values for Arm D")
    print("    it refuses infinite values and values whose float32 exp or variance is 0 or infinite (88, 50, -60)")


def test_distribution_aliasing():
    twin = asymmetric_twin(21)
    first = torch.as_tensor(np.array([[3.0, 0.2]]))
    second = torch.as_tensor(np.array([[-5.0, 0.8]]))
    with torch.no_grad():
        distribution_1 = twin.get_distribution(first)
        mean_1 = distribution_1.distribution.mean.clone()
        distribution_2 = twin.get_distribution(second)
        mean_2 = distribution_2.distribution.mean.clone()
        mean_1_later = distribution_1.distribution.mean.clone()
    check(not torch.equal(mean_1, mean_2), "Arm A: the two observations give the same mean, so the test shows nothing.")
    check(distribution_1 is distribution_2, "Arm A: SB3 1.6.2 no longer reuses its distribution object.")
    check(torch.equal(mean_1_later, mean_2), "Arm A: the first distribution was not overwritten.")
    print("  Arm A (plain SB3 1.6.2): the second call returns the same object and overwrites the first mean")
    for arm in ["C", "D"]:
        check_fresh_distributions(policy_from_twin(arm, twin), arm)
        print(
            f"  Arm {arm}: each call returns a fresh object, and "
            "the first mean and log probability stay bitwise the same"
        )


def test_against_oracle():
    grid = physical_grid()
    check_grid(grid)
    print("  the grid holds every inventory -100 to 100 with every decision time 0.00 to 0.99 once, inventory first")
    pairs = {
        "1 row with q = 0": np.array([[0.0, 0.3]]),
        "2 rows with q = 0": np.array([[0.0, 0.3], [0.0, 0.7]]),
        "2 mixed rows": np.array([[0.0, 0.3], [3.0, 0.5]]),
        "5 mixed rows": np.array([[0.0, 0.3], [3.0, 0.5], [-2.0, 0.1], [0.0, 0.9], [7.0, 0.42]]),
    }
    batch = grid[9_600:10_600]
    check(np.any(batch[:, 0] == 0.0) and np.any(batch[:, 0] != 0.0), "The batch of 1,000 misses q = 0 or q != 0.")
    for arm, seed in [("C", 31), ("D", 41)]:
        twin = asymmetric_twin(seed)
        policy = policy_from_twin(arm, twin)
        gap = check_against_oracle(policy, twin, arm, grid)
        mean = means_of(policy, grid)
        skew = float(np.abs(mean[:, 0] - mean[:, 1]).max()) if arm == "C" else float(np.abs(mean[:, 1]).max())
        with torch.no_grad():
            raw = policy.raw_actor_output(grid).numpy()
            raw_mirror = policy.raw_actor_output(mirror(grid)).numpy()
        raw_error = float(np.abs(raw_mirror - expected_mirror(arm, raw)).max())
        print(f"  Arm {arm}: {len(grid):,} states against the unmasked two call oracle, largest difference {gap:.3e}")
        print(
            f"    reflection error of the raw test actor {raw_error:.3f}, "
            f"largest skew of the projected means {skew:.3f}"
        )
        check(
            raw_error > 0.05,
            f"Arm {arm}: the raw test actor is almost equivariant, so the oracle test shows nothing.",
        )
        check(skew > 0.05, f"Arm {arm}: the projected means have almost no skew.")
        rows = check_zero_symmetry(policy, arm, grid)
        single = check_zero_symmetry(policy, arm, grid[grid[:, 0] == 0.0][:1])
        in_batch = check_zero_symmetry(policy, arm, batch)
        print(f"  Arm {arm}: exact symmetry at q = 0 on the full grid ({rows} rows), on a batch of {single}")
        print(f"    and on a batch of 1,000 states with q = -4 to 5 ({in_batch} rows with q = 0)")
        for dtype in [np.float32, np.float64]:
            obs = grid.astype(dtype)
            from_raw = policy.features_of(mirror(obs))
            from_features = reflect_inventory(policy.features_of(obs))
            check(
                torch.equal(from_raw, from_features),
                f"Feature and observation reflection differ for {dtype.__name__}.",
            )
        print(f"  Arm {arm}: reflecting the features and reflecting the float32 or float64 observations agree bitwise")
        one = means_of(policy, torch.tensor([3.0, 0.5], dtype=torch.float64))
        check(
            np.array_equal(one, means_of(policy, np.array([3.0, 0.5]))),
            "One torch and one numpy observation differ.",
        )
        check(
            np.array_equal(one, means_of(policy, np.array([[3.0, 0.5]]))),
            "One observation differs from a batch of one.",
        )
        print(f"  Arm {arm}: one observation gives the same mean as torch, as numpy and as a batch of one row")
        for name, obs in pairs.items():
            worst, largest = gradient_gap(policy, twin, arm, obs)
            mean_gap = check_against_oracle(policy, twin, arm, obs)
            print(f"  Arm {arm}, {name}: mean difference {mean_gap:.2e},")
            print(
                f"    largest gradient difference relative to its tensor {worst:.2e} (largest gradient {largest:.2f})"
            )
        zero_rows = pairs["2 rows with q = 0"]
        policy.zero_grad()
        policy.projected_mean(zero_rows)[:, 0].sum().backward()
        bias_gradient = policy.action_net.bias.grad.tolist()
        if arm == "C":
            check(
                bias_gradient == [1.0, 1.0],
                f"Arm C: at q = 0 the bid does not take half of each output, {bias_gradient}.",
            )
            print(
                "  Arm C: at q = 0 the mean bid gets the gradient of "
                f"both outputs, bias gradient {bias_gradient} for 2 rows"
            )
        else:
            check(
                bias_gradient == [2.0, 0.0],
                f"Arm D: at q = 0 the mean u does not take the gradient of f_u, {bias_gradient}.",
            )
            policy.zero_grad()
            policy.projected_mean(zero_rows)[:, 1].sum().backward()
            with_gradient = [parameter for parameter in policy.parameters() if parameter.grad is not None]
            largest_v = max(float(parameter.grad.abs().max()) for parameter in with_gradient)
            check(largest_v == 0.0, f"Arm D: the mean of v at q = 0 has a parameter gradient of {largest_v}.")
            print(f"  Arm D: at q = 0 the mean u is differentiable, bias gradient {bias_gradient} for 2 rows,")
            print("    and the mean of v has exactly zero parameter gradient")
    sample = torch.tensor([[2.0, 0.25], [0.0, 0.5], [-0.0, 0.75]], dtype=torch.float64, requires_grad=True)
    kept = sample.detach().clone()
    reflected = reflect_inventory(sample)
    check(torch.equal(sample.detach(), kept), "reflect_inventory changed its input.")
    check(
        reflected.dtype == torch.float64 and reflected.requires_grad,
        "reflect_inventory lost the dtype or the graph.",
    )
    check(reflected.tolist() == [[-2.0, 0.25], [0.0, 0.5], [0.0, 0.75]], "reflect_inventory gave wrong values.")
    check(not bool(torch.signbit(reflected[1:, 0]).any()), "reflect_inventory turned q = 0 or q = -0.0 into -0.0.")
    single_obs = reflect_inventory(torch.tensor([4.0, 0.75]))
    check(single_obs.tolist() == [-4.0, 0.75], "reflect_inventory gave wrong values for one observation.")
    strided = torch.tensor([[2.0, 3.0], [0.25, 0.5]]).t()
    check(not strided.is_contiguous(), "The strided test tensor is contiguous, so the test shows nothing.")
    check(
        reflect_inventory(strided).tolist() == [[-2.0, 0.25], [-3.0, 0.5]],
        "reflect_inventory fails on a strided tensor.",
    )
    jacobian = torch.autograd.functional.jacobian(reflect_inventory, torch.tensor([1.5, 0.4], dtype=torch.float64))
    check(jacobian.tolist() == [[-1.0, 0.0], [0.0, 1.0]], f"The Jacobian of reflect_inventory is {jacobian.tolist()}.")
    print("  reflect_inventory does not change its input, keeps dtype and graph, gives +0.0 for q = 0 and q = -0.0,")
    print("    takes one observation and a strided tensor, and has the Jacobian diag(-1, 1)")


def test_full_grid_equivariance():
    grid = physical_grid()
    mirrored = mirror(grid)
    model_c = build_model(BidAskReflectionPolicy, arm_environment("C"))
    model_c.policy.copy_from_arm_a(asymmetric_twin(51, head_scale=0.3, head_bias=(1.6, 1.1)))
    model_d = build_model(SpreadCentreReflectionPolicy, arm_environment("D"))
    model_d.policy.copy_from_arm_a(asymmetric_twin(61, head_scale=0.3, head_bias=(-0.4, 0.5)))
    for arm, model in [("C", model_c), ("D", model_d)]:
        policy = model.policy
        gap = check_equivariance(policy, arm, grid)
        mean = means_of(policy, grid)
        by_state = mean.reshape(201, N_STEPS, ACTION_DIM)
        time_change = float(np.abs(by_state[:, 1:, :] - by_state[:, :-1, :]).max())
        if arm == "C":
            skew = float(np.abs(mean[:, 0] - mean[:, 1]).max())
        else:
            skew = float(np.abs(mean[:, 1]).max())
        print(f"  Arm {arm}: latent means on {len(grid):,} states, largest mirror difference {gap:.3e},")
        print(f"    largest skew {skew:.3f}, largest change between times {time_change:.3e}")
        check(skew > 0.05, f"Arm {arm}: the projected means have almost no skew.")
        check(time_change > 1e-3, f"Arm {arm}: the test actor does not depend on time.")
        quotes = deterministic_quotes(model, arm, grid)
        mirror_quotes = deterministic_quotes(model, arm, mirrored)
        quote_gap, inside = largest_gap(mirror_quotes, quotes[:, ::-1], H)
        check(inside, f"Arm {arm}: the executed quotes do not mirror, largest difference {quote_gap:.3e}.")
        zero = grid[:, INVENTORY_INDEX] == 0.0
        check(np.array_equal(quotes[zero, 0], quotes[zero, 1]), f"Arm {arm}: the executed bid and ask differ at q = 0.")
        interior = int(np.all((quotes > 0.0) & (quotes < np.float32(H)), axis=1).sum())
        quote_skew = float(np.abs(quotes[:, 0] - quotes[:, 1]).max())
        print(f"  Arm {arm}: executed quotes, largest mirror difference {quote_gap:.3e}, bid = ask exactly at q = 0,")
        print(f"    {interior:,} states strictly inside (0, h), largest |ask - bid| {quote_skew:.3f}")
        check(interior > 1000, f"Arm {arm}: almost all quotes are clipped, so the quote test shows little.")
        check(quote_skew > 0.05, f"Arm {arm}: the executed quotes are almost symmetric.")
        predicted = check_direct_prediction(policy, arm, grid)
        through_predict = predicted if arm == "C" else execution_quotes(predicted, H)
        check(
            np.array_equal(through_predict, quotes),
            f"Arm {arm}: predict and deterministic_quotes give other quotes.",
        )
        print(
            f"  Arm {arm}: predict gives the projected mean on the full grid, and its quotes are deterministic_quotes"
        )
    model_clip = build_model(BidAskReflectionPolicy, arm_environment("C"))
    model_clip.policy.copy_from_arm_a(asymmetric_twin(53, head_scale=1.0, head_bias=(2.3, 2.3)))
    clip_means = means_of(model_clip.policy, grid)
    clip_quotes = deterministic_quotes(model_clip, "C", grid)
    below = int((clip_means < 0.0).sum())
    above = int((clip_means > np.float32(H)).sum())
    check(below > 0 and above > 0, "Arm C: the means do not cross both 0 and h, so the clip is not exercised.")
    clip_gap, inside = largest_gap(deterministic_quotes(model_clip, "C", mirrored), clip_quotes[:, ::-1], H)
    check(inside, f"Arm C: the clipped quotes do not mirror, largest difference {clip_gap:.3e}.")
    zero = grid[:, INVENTORY_INDEX] == 0.0
    check(np.array_equal(clip_quotes[zero, 0], clip_quotes[zero, 1]), "Arm C: the clipped bid and ask differ at q = 0.")
    print(f"  Arm C with means beyond the box: {below:,} coordinates below 0 and {above:,} above h,")
    print(f"    the clipped quotes still mirror, largest difference {clip_gap:.3e}, and bid = ask exactly at q = 0")
    model_a = build_model("MlpPolicy", arm_environment("A"))
    model_b = build_model("MlpPolicy", arm_environment("B"))
    with torch.no_grad():
        mean_a = model_a.policy.get_distribution(torch.as_tensor(grid)).distribution.mean.numpy()
    expected_a = np.clip(mean_a, np.float32(0.0), np.float32(H))
    check(
        np.array_equal(deterministic_quotes(model_a, "A", grid), expected_a),
        "Arm A: deterministic_quotes is not the clip.",
    )
    expected_b = execution_quotes(model_b.predict(grid, deterministic=True)[0], H)
    check(
        np.array_equal(deterministic_quotes(model_b, "B", grid), expected_b),
        "Arm B: deterministic_quotes is not the map.",
    )
    for arm, model in [("A", model_a), ("C", model_c), ("C", model_clip)]:
        predicted = model.predict(grid, deterministic=True)[0]
        quotes = deterministic_quotes(model, arm, grid)
        same = predicted.dtype == quotes.dtype and np.array_equal(predicted, quotes)
        check(same, f"Arm {arm}: deterministic_quotes is not bitwise predict(deterministic=True).")
    print("  for Arms A and C deterministic_quotes is bitwise predict(deterministic=True) on the full grid,")
    print("    also for the Arm C model whose means cross 0 and h")
    expect_error(ValueError, deterministic_quotes, model_a, "B", grid)
    expect_error(ValueError, deterministic_quotes, model_b, "C", grid)
    print(
        "  deterministic_quotes clips the mean for Arm A, maps the latent mean once for Arm B and refuses a wrong arm"
    )
    big = torch.tensor([[3.0e38, 3.0e38]])
    policy_c = model_c.policy
    policy_d = model_d.policy
    with torch.no_grad():
        same = policy_c.project_mean(big, big)
        opposite = policy_d.project_mean(big, -big)
        naive_sum = (big + big) * 0.5
    check(
        bool(torch.isfinite(same).all()) and float(same[0, 0]) == float(big[0, 0]),
        "Arm C: outputs of 3e38 overflow.",
    )
    check(
        bool(torch.isfinite(opposite).all()) and float(opposite[0, 1]) == float(big[0, 1]),
        "Arm D: f_v = 3e38 overflows.",
    )
    check(
        not bool(torch.isfinite(naive_sum).all()),
        "The naive sum does not overflow, so the overflow test shows nothing.",
    )
    print(f"  0.5 * a + 0.5 * b stays finite for outputs of 3e38: Arm C mean {float(same[0, 0]):.3e},")
    print(f"    Arm D v {float(opposite[0, 1]):.3e}; (a + b) * 0.5 gives inf")
    with torch.no_grad():
        policy_c.action_net.weight.zero_()
        policy_d.action_net.weight.zero_()
    policy_c.set_output_bias([3.0e38, 3.0e38])
    policy_d.set_output_bias([3.0e38, 0.0])
    extreme_c = means_of(policy_c, grid)
    extreme_d = means_of(policy_d, grid)
    check(np.all(np.isfinite(extreme_c)) and np.all(extreme_c == np.float32(3.0e38)), "Arm C: outputs of 3e38 failed.")
    check(
        np.all(np.isfinite(extreme_d)) and np.all(extreme_d[:, 0] == np.float32(3.0e38)),
        "Arm D: an output of 3e38 failed.",
    )
    print("  a whole policy with outputs of 3e38 gives finite means of 3e38 on the full grid for Arms C and D")


def test_coupled_noise():
    grid = physical_grid()
    obs = grid[::7]
    check(np.any(obs[:, 0] == 0.0) and np.any(obs[:, 0] != 0.0), "The sample of states misses q = 0 or q != 0.")
    for arm, seed, log_std in [("C", 71, [-0.3, -0.3]), ("D", 81, [-0.2, -0.6])]:
        policy = policy_from_twin(arm, asymmetric_twin(seed, head_scale=0.3))
        policy.set_log_std(log_std)
        action_error, log_prob_error, quote_error = check_coupled_noise(policy, arm, obs, seed)
        print(f"  Arm {arm}: {len(obs):,} coupled samples, largest action error {action_error:.2e},")
        print(f"    largest log probability error {log_prob_error:.2e}, largest executed quote error {quote_error:.2e}")
    policy = policy_from_twin("D", asymmetric_twin(91, head_scale=0.3, head_bias=(-0.4, 0.5)))
    policy.set_log_std([-0.2, -0.6])
    repeats = 2000
    times = np.arange(N_STEPS) * 0.01
    zero_obs = np.array([[0.0, t] for t in times for repeat in range(repeats)])
    with torch.no_grad():
        distribution = policy.get_distribution(torch.as_tensor(zero_obs))
        torch.manual_seed(0)
        samples = distribution.get_actions(deterministic=False)
        mean_v = distribution.distribution.mean[:, 1]
    check(bool((mean_v == 0.0).all()), "Arm D: the mean of v is not exactly 0 at q = 0.")
    sample_v = samples[:, 1].double()
    variance = float(sample_v.var())
    expected = float(np.exp(2.0 * -0.6))
    relative = abs(variance / expected - 1.0)
    quotes = execution_quotes(samples.numpy(), H)
    centre = 0.5 * (quotes[:, 1].astype(np.float64) - quotes[:, 0].astype(np.float64))
    centre_variance = float(centre.var())
    above = float((centre > 0.0).mean())
    below = float((centre < 0.0).mean())
    print(f"  Arm D at q = 0: mean v exactly 0 on {len(zero_obs):,} draws,")
    print(f"    sample variance of v {variance:.4f} against exp(2 log_std_v) {expected:.4f}")
    print(
        f"    executed centre variance {centre_variance:.4f}, centre "
        f"> 0 in {above:.3f} and < 0 in {below:.3f} of the draws"
    )
    check(relative < 0.02, f"Arm D: the sample variance of v at q = 0 is {variance:.4f}, not {expected:.4f}.")
    check(centre_variance > 1e-3, "Arm D: the sampled quotes at q = 0 have almost no centre variation.")
    check(above > 0.0 and below > 0.0, "Arm D: the sampled centre at q = 0 does not explore both signs.")


def test_critic_isolation():
    grid = physical_grid()
    for arm, seed in [("C", 101), ("D", 111)]:
        twin = asymmetric_twin(seed)
        policy = policy_from_twin(arm, twin)
        tensor = torch.as_tensor(grid)
        actions = torch.zeros((len(grid), ACTION_DIM))
        with torch.no_grad():
            twin_values = twin.predict_values(tensor)
            forward_values = policy.forward(tensor, deterministic=True)[1]
            evaluated_values = policy.evaluate_actions(tensor, actions)[0]
            predicted_values = policy.predict_values(tensor)
            mirror_values = policy.predict_values(torch.as_tensor(mirror(grid)))
        check(torch.equal(forward_values, twin_values), f"Arm {arm}: the values of forward differ from Arm A.")
        check(
            torch.equal(evaluated_values, twin_values),
            f"Arm {arm}: the values of evaluate_actions differ from Arm A.",
        )
        check(torch.equal(predicted_values, twin_values), f"Arm {arm}: the values of predict_values differ from Arm A.")
        asymmetry = float((mirror_values - twin_values).abs().max())
        check(asymmetry > 1e-2, f"Arm {arm}: the test critic is almost symmetric, so the test shows nothing.")
        print(
            f"  Arm {arm}: forward, evaluate_actions and predict_values "
            f"equal the Arm A critic bitwise on {len(grid):,} states,"
        )
        print(f"    while V(q, t) and V(-q, t) differ by up to {asymmetry:.3f}")
        sizes = {"critic": [], "actor": []}
        hooks = [
            policy.mlp_extractor.value_net.register_forward_hook(
                lambda module, inputs, output: sizes["critic"].append(inputs[0].shape[0])
            ),
            policy.mlp_extractor.policy_net.register_forward_hook(
                lambda module, inputs, output: sizes["actor"].append(inputs[0].shape[0])
            ),
        ]
        batch = torch.as_tensor(grid[:37])
        with torch.no_grad():
            policy.forward(batch)
            policy.evaluate_actions(batch, torch.zeros((37, ACTION_DIM)))
        for hook in hooks:
            hook.remove()
        check(
            sizes["critic"] == [37, 37],
            f"Arm {arm}: the critic saw batches of {sizes['critic']} rows instead of 37.",
        )
        check(sizes["actor"] == [74, 74], f"Arm {arm}: the actor saw batches of {sizes['actor']} rows instead of 74.")
        print(
            f"  Arm {arm}: for 37 observations the critic saw "
            f"{sizes['critic']} rows and the actor saw {sizes['actor']} rows"
        )
        sample = torch.as_tensor(grid[::50])
        sampled_actions = torch.rand((len(sample), ACTION_DIM))
        policy.zero_grad()
        values, log_prob, entropy = policy.evaluate_actions(sample, sampled_actions)
        (-log_prob.mean()).backward()
        parameters = dict(policy.named_parameters())
        for name in critic_names(policy):
            gradient = parameters[name].grad
            untouched = gradient is None or float(gradient.abs().max()) == 0.0
            check(untouched, f"Arm {arm}: the actor loss reached the critic parameter {name}.")
        check(
            float(parameters["action_net.weight"].grad.abs().max()) > 0.0,
            f"Arm {arm}: the actor loss missed the actor.",
        )
        policy.zero_grad()
        values, log_prob, entropy = policy.evaluate_actions(sample, sampled_actions)
        values.pow(2).mean().backward()
        for name in actor_names(policy) + ["log_std"]:
            gradient = parameters[name].grad
            untouched = gradient is None or float(gradient.abs().max()) == 0.0
            check(untouched, f"Arm {arm}: the critic loss reached the actor parameter {name}.")
        check(
            float(parameters["value_net.weight"].grad.abs().max()) > 0.0,
            f"Arm {arm}: the critic loss missed the critic.",
        )
        print(
            f"  Arm {arm}: an actor loss gives no critic gradient and a critic loss gives no actor or log_std gradient"
        )


def rollout_model(arm):
    """Builds PPO for Arm C or D on the development market, with an asymmetric start.
    Returns the model, the twin and the recorders of the actions that reach the wrapper and the market."""
    inner = build_inner_env(MARKET_SEED)
    reaching_market = spy_on(inner)
    wrapper = None
    reaching_wrapper = None
    if arm == "C":
        env = VecMonitor(inner)
        model = build_model(BidAskReflectionPolicy, env)
        twin = asymmetric_twin(121, head_scale=0.3, head_bias=(1.0, 1.0))
        bias = [1.0, 1.0]
    else:
        wrapper = BoundedSpreadCentreVecWrapper(inner)
        reaching_wrapper = spy_on(wrapper)
        env = VecMonitor(wrapper)
        model = build_model(SpreadCentreReflectionPolicy, env)
        twin = asymmetric_twin(131, head_scale=0.1, head_bias=(-0.7, 0.0))
        bias = [-0.7, 0.0]
    same_streams = market_streams(inner) == streams_of_seed(MARKET_SEED)
    check(same_streams, f"Arm {arm}: the market streams are not the ones of the market seed after PPO was built.")
    with torch.no_grad():
        twin.action_net.bias.copy_(torch.tensor(bias))
    model.policy.copy_from_arm_a(twin)
    model.policy.set_output_bias(bias)
    return dict(
        model=model,
        twin=twin,
        wrapper=wrapper,
        reaching_market=reaching_market,
        reaching_wrapper=reaching_wrapper,
    )


def updates_per_cycle(model):
    return model.n_epochs * (model.n_steps * model.get_env().num_envs // model.batch_size)


def test_rollouts():
    grid = physical_grid()
    for arm in ["C", "D"]:
        setup = rollout_model(arm)
        model = setup["model"]
        twin = setup["twin"]
        policy = model.policy
        print(
            f"  Arm {arm}: after PPO is built and the market is "
            f"reseeded, the market has the streams of seed {MARKET_SEED:,}"
        )
        before_gap = check_equivariance(policy, arm, grid)
        bias_before = policy.action_net.bias.detach().clone()
        log_std_before = policy.log_std.detach().clone()
        collect_one_rollout(model, FiniteActionCallback())
        buffer = model.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, OBS_DIM))
        actions = torch.as_tensor(buffer.actions.reshape(-1, ACTION_DIM))
        old_log_prob = torch.as_tensor(buffer.log_probs.reshape(-1))
        policy.set_training_mode(False)
        with torch.no_grad():
            values, new_log_prob, entropy = policy.evaluate_actions(observations, actions)
            reference_mean = oracle_mean(twin, arm, twin_features(twin, observations))
            std = torch.exp(policy.log_std_vector())
            independent = torch.distributions.Normal(reference_mean, std).log_prob(actions).sum(dim=1)
        ratio = torch.exp(new_log_prob - old_log_prob)
        named = [("old log probabilities", old_log_prob), ("new log probabilities", new_log_prob)]
        named += [("values", values), ("entropy", entropy)]
        for name, tensor in named:
            check(bool(torch.isfinite(tensor).all()), f"Arm {arm}: the {name} are not finite.")
        evaluate_gap = float((new_log_prob - old_log_prob).abs().max())
        independent_gap = float((independent - old_log_prob).abs().max())
        ratio_gap = float((ratio - 1.0).abs().max())
        print(
            f"  Arm {arm}: {len(old_log_prob):,} samples, log probability "
            f"of the buffer against evaluate_actions {evaluate_gap:.2e},"
        )
        print(f"    against an independent Normal {independent_gap:.2e}, largest |ratio - 1| {ratio_gap:.2e}")
        check(
            evaluate_gap < RATIO_TOLERANCE,
            f"Arm {arm}: the log probabilities of the rollout and of evaluate_actions differ.",
        )
        check(independent_gap < RATIO_TOLERANCE, f"Arm {arm}: the rollout and the independent Normal differ.")
        check(ratio_gap < RATIO_TOLERANCE, f"Arm {arm}: the ratio before the first update is not 1.")
        market_depths = np.stack(setup["reaching_market"])
        if arm == "C":
            expected_depths = np.clip(buffer.actions, np.float32(0.0), np.float32(H))
            outside = float(((buffer.actions < 0.0) | (buffer.actions > np.float32(H))).mean())
            check(
                np.array_equal(market_depths, expected_depths),
                "Arm C: the market did not receive the clipped samples.",
            )
            check(outside > 0.0, "Arm C: no sample was outside [0, h], so the clip was not exercised.")
            print(
                "  Arm C: the market received the samples clipped to [0, "
                f"h] by SB3, {outside:.3f} of the coordinates were outside"
            )
        else:
            wrapper = setup["wrapper"]
            latent_received = np.stack(setup["reaching_wrapper"])
            check(latent_received.dtype == np.dtype(np.float32), "Arm D: the wrapper did not receive float32 actions.")
            check(
                np.array_equal(latent_received, buffer.actions),
                "Arm D: the latent actions changed before the wrapper.",
            )
            negative_u = float((buffer.actions[..., 0] < 0.0).mean())
            check(negative_u > 0.5, "Arm D: the controlled start does not give mostly negative u.")
            one_map = np.array_equal(market_depths, execution_quotes(buffer.actions, H))
            check(one_map, "Arm D: the market did not receive one application of the map.")
            check(
                wrapper.map_calls == model.n_steps,
                f"Arm D: the map ran {wrapper.map_calls} times for {model.n_steps} steps.",
            )
            double_gap = float(np.abs(execution_quotes(market_depths, H) - market_depths).max())
            check(double_gap > 1e-3, "Arm D: a double map cannot be told from a single map here.")
            print(
                "  Arm D: the wrapper received exactly the "
                f"{latent_received.size:,} latent numbers of the rollout buffer"
            )
            print(
                f"    {negative_u:.3f} of the sampled u are negative, "
                f"and the market got one map in {wrapper.map_calls} steps"
            )
        before = snapshot(policy)
        record, handles = watch_gradients(policy)
        model.train()
        expected_calls = updates_per_cycle(model)
        check_gradient_record(record, handles, arm, expected_calls)
        for name, parameter in policy.named_parameters():
            check(
                bool(torch.isfinite(parameter).all()),
                f"Arm {arm}: the parameter {name} is not finite after the update.",
            )
        check(
            tuple(policy.log_std.shape) == ((1,) if arm == "C" else (2,)),
            f"Arm {arm}: the shape of log_std changed.",
        )
        check(
            not torch.equal(policy.log_std.detach(), log_std_before),
            f"Arm {arm}: log_std did not change in training.",
        )
        actor_changed = changed_names(policy, before, actor_names(policy))
        critic_changed = changed_names(policy, before, critic_names(policy))
        check(len(actor_changed) > 0, f"Arm {arm}: no actor weight changed in training.")
        check(len(critic_changed) > 0, f"Arm {arm}: no critic weight changed in training.")
        print(f"  Arm {arm}: every parameter got {expected_calls} finite gradients in the cycle,")
        print(f"    {len(actor_changed)} of {len(actor_names(policy))} actor tensors and"
              f" {len(critic_changed)} of {len(critic_names(policy))} critic tensors changed")
        check_optimizer_holds_parameters(policy)
        after_gap = check_equivariance(policy, arm, grid)
        losses = {key: value for key, value in model.logger.name_to_value.items() if key.startswith("train/")}
        for key in ["train/loss", "train/policy_gradient_loss", "train/value_loss", "train/entropy_loss"]:
            check(key in losses and np.isfinite(losses[key]), f"Arm {arm}: {key} is missing or not finite.")
        print(f"  Arm {arm}: largest mirror difference on the grid before the update {before_gap:.2e},")
        print(f"    after one PPO training cycle {after_gap:.2e}, losses finite")
        TRAINED_MODELS[arm] = dict(model=model, bias_before=bias_before, log_std_before=log_std_before)


def trained_model(arm):
    """Returns the model of Test 8 after its training cycle.
    Tests 9 and 10 use it, and Test 10 trains it further.
    It runs the rollout and the cycle if Test 8 did not run before."""
    if arm not in TRAINED_MODELS:
        model = rollout_model(arm)["model"]
        bias_before = model.policy.action_net.bias.detach().clone()
        log_std_before = model.policy.log_std.detach().clone()
        collect_one_rollout(model, FiniteActionCallback())
        model.train()
        TRAINED_MODELS[arm] = dict(model=model, bias_before=bias_before, log_std_before=log_std_before)
    return TRAINED_MODELS[arm]


def test_gradients_after_update():
    for arm in ["C", "D"]:
        record = trained_model(arm)
        model = record["model"]
        policy = model.policy
        gradient = policy.log_std.grad
        check(
            gradient is not None and bool(torch.isfinite(gradient).all()),
            f"Arm {arm}: log_std has no finite gradient.",
        )
        check(bool((gradient != 0.0).all()), f"Arm {arm}: an entry of the log_std gradient is 0 after the update.")
        state = policy.optimizer.state[policy.log_std]
        check(
            tuple(state["exp_avg"].shape) == tuple(policy.log_std.shape),
            f"Arm {arm}: the Adam state of log_std has the wrong shape.",
        )
        print(
            f"  Arm {arm}: after the update log_std "
            f"{policy.log_std.detach().tolist()}, last gradient {gradient.tolist()},"
        )
        print(f"    Adam state shape {tuple(state['exp_avg'].shape)}, Adam steps {int(state['step'])}")
        buffer = model.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, OBS_DIM)[:10_000])
        actions = torch.as_tensor(buffer.actions.reshape(-1, ACTION_DIM)[:10_000])
        advantages = torch.as_tensor(buffer.advantages.reshape(-1)[:10_000])
        policy.zero_grad()
        values, log_prob, entropy = policy.evaluate_actions(observations, actions)
        loss = -(advantages * log_prob).mean() - 0.01 * entropy.mean()
        loss.backward()
        tied_gradient = policy.log_std.grad.detach().clone()
        bias_gradient = policy.action_net.bias.grad.detach().clone()
        with torch.no_grad():
            mean = policy.projected_mean(observations)
        separate = policy.log_std_vector().detach().clone().requires_grad_(True)
        normal = torch.distributions.Normal(mean, torch.exp(separate))
        log_prob_terms = normal.log_prob(actions).sum(dim=1)
        separate_loss = -(advantages * log_prob_terms).mean() - 0.01 * normal.entropy().sum(dim=1).mean()
        separate_loss.backward()
        separate_gradient = separate.grad.detach()
        if arm == "C":
            summed = float(separate_gradient.sum())
            tied = float(tied_gradient[0])
            check(
                abs(tied - summed) <= 1e-5 * (abs(summed) + 1e-3),
                f"Arm C: the shared gradient {tied} is not the sum {summed}.",
            )
            print(f"  Arm C: shared log_std gradient {tied:.6e}, bid gradient {float(separate_gradient[0]):.6e}")
            print(f"    plus ask gradient {float(separate_gradient[1]):.6e} = {summed:.6e}")
            bid_bias = float(bias_gradient[0])
            ask_bias = float(bias_gradient[1])
            agree = abs(bid_bias - ask_bias) <= 1e-5 * (abs(bid_bias) + abs(ask_bias)) + 1e-9
            check(agree, f"Arm C: the bid and ask bias gradients {bid_bias} and {ask_bias} differ.")
            print(f"  Arm C: bid bias gradient {bid_bias:.6e} and ask bias gradient {ask_bias:.6e} agree to rounding,")
            print("    because only the sum of the two biases has an effect")
        else:
            scale = float(separate_gradient.abs().max())
            gap, inside = largest_gap(tied_gradient.numpy(), separate_gradient.numpy(), scale)
            check(inside, f"Arm D: the log_std gradients differ from the separate computation by {gap:.3e}.")
            print(f"  Arm D: both log_std entries have their own finite gradient {tied_gradient.tolist()},")
            print(f"    equal to the separate computation within {gap:.1e}")
            mean = policy.projected_mean(observations)
            mean.retain_grad()
            policy.zero_grad()
            normal = torch.distributions.Normal(mean, torch.exp(policy.log_std_vector()))
            (-(advantages * normal.log_prob(actions).sum(dim=1)).mean()).backward()
            scale = 0.5 * float(mean.grad[:, 1].abs().sum())
            v_bias = float(policy.action_net.bias.grad[1])
            u_bias = float(policy.action_net.bias.grad[0])
            check(scale > 0.0, "Arm D: the mean of v gets no gradient, so the inertness test shows nothing.")
            check(
                abs(v_bias) <= 1e-5 * scale,
                f"Arm D: the v bias gradient {v_bias} is not small against its parts {scale}.",
            )
            drift = float((policy.action_net.bias.detach()[1] - record["bias_before"][1]).abs())
            print(
                f"  Arm D: v bias gradient {v_bias:.2e} against u bias "
                f"gradient {u_bias:.2e} and summed parts {scale:.2e},"
            )
            print(f"    v bias drift in training {drift:.2e}, so the v bias is inert up to float32 rounding")
        policy.zero_grad()
        before = snapshot(policy)
        good_bias = [1.0, 1.0] if arm == "C" else [-0.7, 0.0]
        refuses(RuntimeError, policy.set_output_bias, good_bias)
        refuses(RuntimeError, policy.set_log_std, [-0.5, -0.5])
        refuses(RuntimeError, policy.copy_from_arm_a, asymmetric_twin(151))
        check(
            not changed_names(policy, before, list(before)),
            f"Arm {arm}: a refused calibration call changed the policy.",
        )
        print(f"  Arm {arm}: after training the calibration helpers refuse to run and change nothing")


FRESH_PROCESS_CODE = """
import json
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

path = sys.argv[1]
arm = sys.argv[2]
output = sys.argv[3]
torch.set_num_threads(int(sys.argv[4]))
imported_before = "src.symmetric_policy" in sys.modules
plain = PPO.load(path, device="cpu")
imported_after = "src.symmetric_policy" in sys.modules
import src.symmetric_policy as module
module.validate_loaded_policy(plain, arm)
grid = module.physical_grid()
with_env = PPO.load(path, env=module.arm_environment(arm), device="cpu")
module.validate_loaded_policy(with_env, arm)
np.savez(
    output,
    plain_means=module.means_of(plain.policy, grid),
    plain_quotes=module.deterministic_quotes(plain, arm, grid),
    plain_predicted=plain.predict(grid, deterministic=True)[0],
    env_means=module.means_of(with_env.policy, grid),
    env_quotes=module.deterministic_quotes(with_env, arm, grid),
    env_predicted=with_env.predict(grid, deterministic=True)[0],
)
report = dict(
    imported_before=imported_before,
    imported_after=imported_after,
    module=type(plain.policy).__module__,
    name=type(plain.policy).__name__,
    threads=torch.get_num_threads(),
)
print(json.dumps(report))
"""


def run_fresh_process(path, arm, output):
    """Loads the saved model in a new Python process from the repo root and returns its report and arrays.
    The arrays are copied out and the file is closed, so Windows can delete the temporary folder."""
    arguments = [sys.executable, "-c", FRESH_PROCESS_CODE, path, arm, output, str(torch.get_num_threads())]
    finished = subprocess.run(
        arguments,
        cwd=str(ROOT),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    if finished.returncode != 0:
        raise AssertionError(f"The fresh process failed for Arm {arm}: {finished.stderr[-2000:]}")
    report = json.loads(finished.stdout.strip().splitlines()[-1])
    with np.load(output) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    return report, arrays


def check_same_optimizer_state(first_policy, second_policy, arm):
    """Checks that two optimizers have the same settings, the same parameter order and bitwise equal Adam states.
    Each Adam moment must also have the shape of the parameter it belongs to."""
    first_state = first_policy.optimizer.state_dict()
    second_state = second_policy.optimizer.state_dict()
    same_groups = first_state["param_groups"] == second_state["param_groups"]
    check(same_groups, f"Arm {arm}: the optimizer settings or the parameter order changed after loading.")
    held = [parameter for group in second_policy.optimizer.param_groups for parameter in group["params"]]
    own = list(second_policy.parameters())
    check(
        [id(parameter) for parameter in held] == [id(parameter) for parameter in own],
        f"Arm {arm}: the order differs.",
    )
    names = {id(parameter): name for name, parameter in second_policy.named_parameters()}
    check(
        sorted(first_state["state"]) == sorted(second_state["state"]),
        f"Arm {arm}: the Adam state has other entries.",
    )
    for index, entry in first_state["state"].items():
        parameter = held[index]
        for key, value in entry.items():
            other = second_state["state"][index][key]
            same = torch.equal(torch.as_tensor(value), torch.as_tensor(other))
            check(same, f"Arm {arm}: the Adam state {key} of {names[id(parameter)]} changed after loading.")
            if key in ("exp_avg", "exp_avg_sq"):
                fits = tuple(other.shape) == tuple(parameter.shape)
                check(fits, f"Arm {arm}: the Adam state {key} does not fit {names[id(parameter)]}.")


def check_continued_training(continued, arm, grid):
    """Trains a loaded model for one more PPO cycle and checks that every part is still connected.
    This is a test of compatibility, not of a bitwise resumption.
    For that the market and the generators would have to be restored as well.
    Returns the log_std before and after, the Adam steps before and after and the mirror difference."""
    env = continued.get_env()
    env.seed(MARKET_SEED)
    policy = continued.policy
    wrapper, inner = wrappers_of(env)
    check((wrapper is None) == (arm == "C"), f"Arm {arm}: the loaded environment has the wrong wrappers.")
    reaching_market = spy_on(inner)
    reaching_wrapper = spy_on(wrapper) if wrapper is not None else None
    calls_before = wrapper.map_calls if wrapper is not None else 0
    log_std_before = policy.log_std.detach().clone()
    steps_before = int(policy.optimizer.state[policy.log_std]["step"])
    before = snapshot(policy)
    total = continued.n_steps * env.num_envs
    continued.learn(total_timesteps=total, callback=FiniteActionCallback(), reset_num_timesteps=False)
    buffer = continued.rollout_buffer
    check(buffer.generator_ready, f"Arm {arm}: the rollout buffer was not flattened by the training.")
    # The training flattens the buffer to (n_envs * n_steps, 2), one environment after the other.
    # This puts the actions back into the order (n_steps, n_envs, 2) of the rollout.
    actions = buffer.actions.reshape(env.num_envs, continued.n_steps, ACTION_DIM).swapaxes(0, 1)
    market_depths = np.stack(reaching_market)
    if arm == "C":
        expected_depths = np.clip(actions, np.float32(0.0), np.float32(H))
        check(
            np.array_equal(market_depths, expected_depths),
            "Arm C: after loading the market missed the clipped samples.",
        )
    else:
        latent_received = np.stack(reaching_wrapper)
        check(np.array_equal(latent_received, actions), "Arm D: after loading the latent actions changed.")
        check(np.array_equal(market_depths, execution_quotes(actions, H)), "Arm D: after loading the map ran twice.")
        calls = wrapper.map_calls - calls_before
        check(
            calls == continued.n_steps,
            f"Arm D: after loading the map ran {calls} times for {continued.n_steps} steps.",
        )
    steps_after = int(policy.optimizer.state[policy.log_std]["step"])
    expected_steps = updates_per_cycle(continued)
    for name, parameter in policy.named_parameters():
        check(
            bool(torch.isfinite(parameter).all()),
            f"Arm {arm}: the parameter {name} is not finite after more training.",
        )
    check(tuple(policy.log_std.shape) == ((1,) if arm == "C" else (2,)), f"Arm {arm}: log_std changed its shape.")
    moved = bool((policy.log_std.detach() != log_std_before).all())
    check(moved, f"Arm {arm}: an entry of log_std did not change in the training after loading.")
    check(steps_after == steps_before + expected_steps, f"Arm {arm}: Adam made {steps_after - steps_before} steps.")
    check(changed_names(policy, before, actor_names(policy)), f"Arm {arm}: no actor weight changed after loading.")
    check(changed_names(policy, before, critic_names(policy)), f"Arm {arm}: no critic weight changed after loading.")
    check_optimizer_holds_parameters(policy)
    gap = check_equivariance(policy, arm, grid)
    return log_std_before.tolist(), policy.log_std.detach().tolist(), steps_before, steps_after, gap


def test_save_and_load():
    grid = physical_grid()
    for arm in ["C", "D"]:
        model = trained_model(arm)["model"]
        policy_class = ARM_POLICY_CLASSES[arm]
        other_arm = "D" if arm == "C" else "C"
        means = means_of(model.policy, grid)
        quotes = deterministic_quotes(model, arm, grid)
        predicted = check_direct_prediction(model.policy, arm, grid)
        through_predict = predicted if arm == "C" else execution_quotes(predicted, H)
        check(
            np.array_equal(through_predict, quotes),
            f"Arm {arm}: predict and deterministic_quotes give other quotes.",
        )
        if arm == "D":
            negative_u = int((means[:, 0] < 0.0).sum())
            check(negative_u > 0, "Arm D: no state of the grid has a negative mean u.")
            print(f"  Arm D: {negative_u:,} of {len(grid):,} grid states have a negative mean u before saving")
            env = arm_environment("D")
            obs = env.reset()
            wrapper, inner = wrappers_of(env)
            reaching_market = spy_on(inner)
            env.step(model.predict(obs, deterministic=True)[0])
            through_wrapper = np.array_equal(reaching_market[0], deterministic_quotes(model, "D", obs))
            check(
                through_wrapper,
                "Arm D: the wrapper and deterministic_quotes give other quotes for the predicted latents.",
            )
            print(f"  Arm D: the predicted latent means of {len(obs):,} markets reach the market through the wrapper")
            print("    as exactly the quotes of deterministic_quotes")
        print(f"  Arm {arm}: predict gives the projected mean and its quotes are deterministic_quotes, before saving")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / f"arm_{arm.lower()}")
            model.save(path)
            loaded = {}
            loaded["plain, no environment"] = PPO.load(path, device="cpu")
            loaded["plain, fresh environment"] = PPO.load(path, env=arm_environment(arm), device="cpu")
            loaded["custom_objects fallback"] = PPO.load(
                path,
                device="cpu",
                custom_objects={"policy_class": policy_class},
            )
            expect_error(ValueError, PPO.load, path, arm_environment(other_arm), "cpu")
            print(f"  Arm {arm}: loading with the environment of Arm {other_arm} is refused with ValueError")
            for name, other in loaded.items():
                validate_loaded_policy(other, arm)
                expect_error(ValueError, validate_loaded_policy, other, other_arm)
                check(
                    type(other.policy) is policy_class,
                    f"Arm {arm}, {name}: the loaded class is not {policy_class.__name__}.",
                )
                same_shape = tuple(other.policy.log_std.shape) == tuple(model.policy.log_std.shape)
                check(same_shape, f"Arm {arm}, {name}: log_std has the wrong shape.")
                check_optimizer_holds_parameters(other.policy)
                check_same_optimizer_state(model.policy, other.policy, arm)
                same_means = np.array_equal(means_of(other.policy, grid), means)
                same_quotes = np.array_equal(deterministic_quotes(other, arm, grid), quotes)
                same_predicted = np.array_equal(check_direct_prediction(other.policy, arm, grid), predicted)
                print(f"  Arm {arm}, {name}: class {type(other.policy).__module__}.{type(other.policy).__name__},")
                print(f"    grid means equal {same_means}, executed quotes equal {same_quotes},"
                      f" direct prediction equal {same_predicted}, Adam state and settings equal")
                check(
                    same_means and same_quotes and same_predicted,
                    f"Arm {arm}, {name}: the grid changed after loading.",
                )
            output = str(Path(folder) / f"fresh_{arm.lower()}.npz")
            report, arrays = run_fresh_process(path, arm, output)
            through_load = not report["imported_before"] and report["imported_after"]
            check(through_load, f"Arm {arm}: the fresh process did not import the class through PPO.load.")
            right_class = report["module"] == CANONICAL_MODULE and report["name"] == policy_class.__name__
            check(right_class, f"Arm {arm}: the fresh process loaded {report['module']}.{report['name']}.")
            references = [("plain_means", means), ("env_means", means)]
            references += [("plain_quotes", quotes), ("env_quotes", quotes)]
            references += [("plain_predicted", predicted), ("env_predicted", predicted)]
            for key, reference in references:
                check(np.array_equal(arrays[key], reference), f"Arm {arm}: {key} of the fresh process differ.")
            print(
                f"  Arm {arm}, fresh process with {report['threads']} "
                f"threads: plain PPO.load imported {report['module']},"
            )
            print("    grid means, quotes and direct predictions equal with and without environment")
            continued = loaded["plain, fresh environment"]
            result = check_continued_training(continued, arm, grid)
            log_std_before, log_std_after, steps_before, steps_after, gap = result
            print(f"  Arm {arm} after loading: one more PPO cycle with FiniteActionCallback, log_std {log_std_before}"
                  f" -> {log_std_after},")
            print(f"    Adam steps {steps_before} -> {steps_after}, actor and critic changed,"
                  f" actions reached the market unchanged, mirror difference {gap:.2e}")


class FlattenExtractorSubclass(FlattenExtractor):
    """A features extractor without parameters that is not exactly FlattenExtractor. The guard must refuse it."""


def test_guards():
    one = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
    for arm in ["C", "D"]:
        policy_class = ARM_POLICY_CLASSES[arm]
        space = space_of_arm(arm)
        refuses(ValueError, make_policy, policy_class, space, use_sde=True)
        refuses(ValueError, make_policy, policy_class, space, squash_output=True)
        expect_error(ValueError, make_policy, policy_class, space_of_arm("D" if arm == "C" else "C"))
        refuses(ValueError, make_policy, policy_class, space, net_arch=[64, dict(pi=[256, 256], vf=[256, 256])])
        refuses(ValueError, make_policy, policy_class, space, features_extractor_class=FlattenExtractorSubclass)
        bad_spaces = [
            gym.spaces.Box(low=-100.0, high=100.0, shape=(3,), dtype=np.float64),
            gym.spaces.Box(low=np.array([-50.0, 0.0]), high=np.array([50.0, 1.0]), dtype=np.float64),
            gym.spaces.Box(low=np.array([0.0, -100.0]), high=np.array([1.0, 100.0]), dtype=np.float64),
            gym.spaces.Box(
                low=np.array([-100.0, 0.0], dtype=np.float32),
                high=np.array([100.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            ),
            gym.spaces.Discrete(3),
        ]
        for bad in bad_spaces:
            error = None
            try:
                policy_class(bad, space, get_schedule_fn(LEARNING_RATE), **policy_kwargs())
            except (ValueError, AssertionError) as caught:
                error = caught
            check(error is not None, f"Arm {arm} accepted the observation space {bad}.")
        print(f"  Arm {arm}: refused use_sde, squash_output, the action space of the other arm, shared layers,")
        print(f"    a subclass of FlattenExtractor and {len(bad_spaces)} wrong observation spaces, one of them float32")
        policy = make_arm_policy(arm)
        for value in [np.nan, np.inf]:
            expect_error(ValueError, policy.projected_mean, np.array([[value, 0.5]]))
            expect_error(ValueError, policy.get_distribution, torch.tensor([[0.0, value]]))
        expect_error(ValueError, policy.projected_mean, torch.zeros((0, OBS_DIM)))
        with torch.no_grad():
            policy.action_net.bias[0] = float("inf")
        expect_error(FloatingPointError, policy.projected_mean, np.array([[1.0, 0.5]]))
        with torch.no_grad():
            policy.action_net.bias[0] = 0.0
            policy.action_net.weight[1, 3] = float("nan")
        expect_error(FloatingPointError, policy.projected_mean, np.array([[1.0, 0.5]]))
        with torch.no_grad():
            policy.action_net.weight[1, 3] = 0.0
        for bad_log_std in [float("inf"), 100.0, -200.0, 88.0, 50.0, -60.0, 44.1, -50.0]:
            with torch.no_grad():
                policy.log_std.fill_(bad_log_std)
            expect_error(FloatingPointError, policy.get_distribution, one)
        for bad_log_std in [44.1, -50.0]:
            problem = log_std_problem(torch.tensor([bad_log_std, 0.0]))
            check(problem is not None, f"log_std_problem accepted log_std = {bad_log_std}.")
            with torch.no_grad():
                policy.log_std.fill_(bad_log_std)
            expect_error(FloatingPointError, policy.forward, one)
            expect_error(FloatingPointError, policy.evaluate_actions, one, torch.zeros((1, ACTION_DIM)))
            expect_error(FloatingPointError, policy._predict, one)
            with torch.no_grad():
                policy.log_std.fill_(0.0)
            pair = [bad_log_std, bad_log_std] if arm == "C" else [bad_log_std, 0.0]
            expect_error(ValueError, policy.set_log_std, pair)
            check(policy.log_std.tolist() == [0.0] * policy.log_std.numel(), "A refused log_std changed the policy.")
            print(f"  Arm {arm}: log_std = {bad_log_std} is refused by log_std_problem, set_log_std, forward,")
            print("    evaluate_actions, get_distribution and _predict, with the reason")
            print(f"    {problem}")
        with torch.no_grad():
            policy.log_std.fill_(0.0)
        policy.get_distribution(one)
        print(f"  Arm {arm}: refused NaN and infinite observations, an empty batch, NaN and infinite outputs,")
        print("    and log_std of inf, 100, -200, 88, 50, -60, 44.1 and -50")
        infinite_obs = torch.tensor([[float("inf"), 0.1]], dtype=torch.float64)
        expect_error(ValueError, policy.predict_values, infinite_obs)
        plain_values = make_policy(ActorCriticPolicy, space_of_arm(arm))
        with torch.no_grad():
            plain_value = plain_values.predict_values(infinite_obs)
        check(bool(torch.isfinite(plain_value).all()), "Plain SB3 gave no finite value, so the test shows nothing.")
        two = torch.tensor([[1.0, 0.5], [-2.0, 0.25]], dtype=torch.float64)
        policy.evaluate_actions(two, torch.zeros((2, ACTION_DIM)))
        for shape in [(2,), (2, 1), (1, 2)]:
            error = expect_error(ValueError, policy.evaluate_actions, two, torch.zeros(shape))
            check("shape" in str(error), f"The refused action shape {shape} gave the wrong message.")
        with torch.no_grad():
            broadcast = plain_values.evaluate_actions(two, torch.zeros((1, ACTION_DIM)))[1]
        print(f"  Arm {arm}: predict_values refuses the observation [inf, 0.1], where plain SB3 gives the finite value")
        print(f"    {float(plain_value):.4f}; evaluate_actions on 2 observations refuses actions of the shapes")
        print("    (2,), (2, 1) and (1, 2),")
        print(f"    where plain SB3 broadcasts (1, 2) to {tuple(broadcast.shape)} log probabilities")
        error = expect_error(FloatingPointError, policy.evaluate_actions, one, torch.tensor([[1.0e30, 0.0]]))
        check("log probability" in str(error), "The refused log probability gave the wrong message.")
        expect_error(ValueError, policy.evaluate_actions, one, torch.tensor([[np.nan, 0.0]]))
        with torch.no_grad():
            policy.value_net.bias.fill_(float("inf"))
        expect_error(FloatingPointError, policy.forward, one)
        expect_error(FloatingPointError, policy.evaluate_actions, one, torch.zeros((1, ACTION_DIM)))
        expect_error(FloatingPointError, policy.predict_values, one)
        with torch.no_grad():
            policy.value_net.bias.fill_(0.0)
        print(f"  Arm {arm}: evaluate_actions refuses an action 1e30 from the mean, whose log probability is -inf,")
        print("    and a NaN action, and forward, evaluate_actions and predict_values refuse an infinite value")
        policy.check_log_std = lambda: None
        with torch.no_grad():
            policy.log_std.fill_(-60.0)
        error = expect_error(FloatingPointError, policy.forward, one, True)
        check(
            "log probability" in str(error),
            "Without the log_std check, forward did not stop at the log probability.",
        )
        with torch.no_grad():
            policy.log_std.fill_(0.0)
            policy.action_net.weight.zero_()
            policy.action_net.bias.zero_()
        bypassed = {}
        for value in [44.1, -50.0]:
            with torch.no_grad():
                policy.log_std.fill_(value)
            policy.zero_grad(set_to_none=True)
            distribution = policy.get_distribution(one)
            check(bool((distribution.distribution.mean == 0.0).all()), "The mean of the bypass test is not 0.")
            log_std = policy.log_std_vector()
            x = torch.exp(log_std).detach().unsqueeze(0)
            log_prob = distribution.log_prob(x)
            log_prob.sum().backward()
            log_std64 = log_std.detach().double()
            ratio = x.double() / torch.exp(log_std64)
            reference = (-0.5 * ratio**2 - log_std64 - 0.5 * math.log(2.0 * math.pi)).sum()
            gradient = policy.log_std.grad.detach().clone()
            bypassed[value] = (float(log_prob.sum().detach()), float(reference), gradient)
        policy.zero_grad(set_to_none=True)
        with torch.no_grad():
            policy.log_std.fill_(0.0)
        high32, high64, high_gradient = bypassed[44.1]
        check(math.isfinite(high32), "At log_std = 44.1 the float32 log probability is not finite.")
        check(abs(high32 - high64) > 0.4, "At log_std = 44.1 the float32 log probability is not wrong.")
        low32, low64, low_gradient = bypassed[-50.0]
        check(math.isfinite(low32), "At log_std = -50 the float32 log probability is not finite.")
        check(not bool(torch.isfinite(low_gradient).all()), "At log_std = -50 the gradient is finite.")
        print(f"  Arm {arm}: with the log_std check switched off, mean 0 and x = exp(log_std):")
        print(f"    log_std = 44.1 gives the finite float32 log probability {high32:.6f},")
        print(f"    but float64 gives {high64:.6f}, a difference of {abs(high32 - high64):.6f},")
        print("    because 2 * variance is inf and the quadratic term is lost")
        print(f"    log_std = -50 gives the finite log probability {low32:.6f},")
        print(f"    but the gradient with respect to log_std is {low_gradient.tolist()}")
        policy.set_output_bias([3.3e38, 3.3e38] if arm == "C" else [3.3e38, 0.0])
        with torch.no_grad():
            policy.log_std.fill_(88.0)
        batch = torch.as_tensor(physical_grid()[:200])
        torch.manual_seed(5)
        error = refuses(FloatingPointError, policy.forward, batch)
        check("action" in str(error), "Without the log_std check, forward did not stop at the action.")
        torch.manual_seed(5)
        refuses(FloatingPointError, policy._predict, batch, deterministic=False)
        del policy.check_log_std
        plain = make_policy(ActorCriticPolicy, space_of_arm(arm))
        with torch.no_grad():
            plain.action_net.weight.zero_()
            plain.action_net.bias.fill_(3.3e38)
            plain.log_std.fill_(88.0)
        torch.manual_seed(5)
        plain_actions = plain.forward(batch)[0]
        infinite = int((~torch.isfinite(plain_actions)).sum())
        check(infinite > 0, "The plain policy gave no infinite sample, so the test shows nothing.")
        with torch.no_grad():
            policy.log_std.fill_(0.0)
        policy.set_output_bias([0.0, 0.0])
        print(f"  Arm {arm}: with the log_std check switched off, std exp(-60) gives a NaN log probability")
        print(f"    and a mean of 3.3e38 with std exp(88) gives infinite samples; forward and _predict stop on both,")
        print(f"    while plain SB3 returned {infinite} infinite values")
        error = expect_error(RuntimeError, policy._get_action_dist_from_latent, torch.zeros((1, 256)))
        check("observations" in str(error), "The error of _get_action_dist_from_latent does not explain the reason.")
        print(f"  Arm {arm}: a direct _get_action_dist_from_latent call is refused")
    expect_error(TypeError, reflect_inventory, np.zeros((2, 2)))
    expect_error(TypeError, reflect_inventory, torch.zeros((2, 2), dtype=torch.int64))
    expect_error(ValueError, reflect_inventory, torch.zeros((2, 3)))
    expect_error(ValueError, reflect_inventory, torch.zeros((2, 2, 2)))
    print("  reflect_inventory refuses numpy arrays, integer tensors and wrong shapes")
    refuses(NotImplementedError, make_policy, ReflectionActorCriticPolicy, physical_space())
    print("  the shared base class cannot be built on its own")
    model_a = build_model("MlpPolicy", arm_environment("A"))
    model_c = build_model(BidAskReflectionPolicy, arm_environment("C"))
    validate_loaded_policy(model_a, "A")
    validate_loaded_policy(model_c, "C")
    expect_error(ValueError, validate_loaded_policy, model_a, "C")
    expect_error(ValueError, validate_loaded_policy, model_c, "A")
    expect_error(ValueError, validate_loaded_policy, model_c, "E")
    refuses(ValueError, PPO, BidAskReflectionPolicy, arm_environment("C"), use_sde=True, device="cpu")
    print("  validate_loaded_policy refuses an Arm A model as C, an Arm C model as A and an unknown arm,")
    print("    and PPO refuses Arm C with use_sde")
    small = build_model(BidAskReflectionPolicy, arm_environment("C"), net_arch=[dict(pi=[64, 64], vf=[64, 64])])
    relu = build_model("MlpPolicy", arm_environment("A"), activation_fn=nn.ReLU)
    expect_error(ValueError, validate_loaded_policy, small, "C")
    expect_error(ValueError, validate_loaded_policy, relu, "A")
    print(
        "  validate_loaded_policy refuses a network of 64 units and a ReLU network, which are not the Stage 2 network"
    )
    broken_a = build_model("MlpPolicy", arm_environment("A"))
    one_obs = np.array([[1.0, 0.5]])
    silent = {}
    for sign in [1.0, -1.0]:
        with torch.no_grad():
            broken_a.policy.action_net.bias[0] = sign * float("inf")
        silent[sign] = float(broken_a.predict(one_obs, deterministic=True)[0][0, 0])
        error = expect_error(ValueError, validate_loaded_policy, broken_a, "A")
        check("action_net.bias" in str(error), f"The infinite bias was refused for another reason: {error}")
        expect_error(ValueError, deterministic_quotes, broken_a, "A", one_obs)
    check(silent[1.0] == float(np.float32(H)) and silent[-1.0] == 0.0, "predict did not clip the infinite mean.")
    print(f"  Arm A with a head bias of +inf or -inf: predict quietly returns {silent[1.0]:.7f} or {silent[-1.0]:.1f},")
    print("    while validate_loaded_policy and deterministic_quotes refuse both models")
    obs_tensor = torch.as_tensor(one_obs)
    with torch.no_grad():
        features = broken_a.policy.extract_features(obs_tensor)
        latent = broken_a.policy.mlp_extractor.forward_actor(features)[0]
    unit = int(latent.abs().argmax())
    check(float(latent[unit].abs()) > 0.2, "The largest hidden unit is too small for the overflow test.")
    with torch.no_grad():
        broken_a.policy.action_net.weight[0].zero_()
        broken_a.policy.action_net.weight[0, unit] = 3.0e38 * float(torch.sign(latent[unit]))
        broken_a.policy.action_net.bias[0] = 3.0e38
    validate_loaded_policy(broken_a, "A")
    with torch.no_grad():
        raw_mean = broken_a.policy.get_distribution(obs_tensor).distribution.mean
    check(not bool(torch.isfinite(raw_mean[0, 0])), "The finite head does not overflow, so the test shows nothing.")
    clipped = float(broken_a.predict(one_obs, deterministic=True)[0][0, 0])
    check(clipped == float(np.float32(H)), "predict did not clip the overflowed mean to h.")
    error = expect_error(FloatingPointError, deterministic_quotes, broken_a, "A", one_obs)
    print(f"  Arm A with finite weights of 3e38: the mean overflows to {float(raw_mean[0, 0])}, predict returns")
    print(f"    {clipped:.7f}, validate_loaded_policy accepts the finite weights and deterministic_quotes refuses:")
    print(f"    {error}")


class PatchedGlobal:
    """Replaces a function of this module for the length of a with block, so a mutation test can break it."""

    def __init__(self, name, replacement):
        self.name = name
        self.replacement = replacement
        self.original = None

    def __enter__(self):
        self.original = globals()[self.name]
        globals()[self.name] = self.replacement

    def __exit__(self, *details):
        globals()[self.name] = self.original
        return False


def oracle_checks(policy, twin, arm, obs):
    pair = np.array([[0.0, 0.3], [3.0, 0.5]])
    check_against_oracle(policy, twin, arm, pair)
    check_against_oracle(policy, twin, arm, obs)


def equivariance_checks(policy, twin, arm, obs):
    check_equivariance(policy, arm, obs)


def coupled_noise_checks(policy, twin, arm, obs):
    check_coupled_noise(policy, arm, obs, 7)


SYMMETRY_CHECKS = [
    ("oracle", oracle_checks),
    ("equivariance", equivariance_checks),
    ("coupled noise", coupled_noise_checks),
]


def outcome_of(action):
    """Runs the action and returns "caught" for a failed check, "crashed (type)" for another error, else "missed"."""
    try:
        action()
    except AssertionError:
        return "caught"
    except Exception as error:
        return f"crashed ({type(error).__name__})"
    return "missed"


def outcome_under_mutation(arm, target, mutation, symmetry_check, obs):
    """Builds a fresh test policy, breaks it and runs one check. Returns the outcome of outcome_of."""
    twin = asymmetric_twin(141, head_scale=0.3)
    policy = policy_from_twin(arm, twin)

    def broken_run():
        if target == "project_mean":
            policy.project_mean = mutation
            symmetry_check(policy, twin, arm, obs)
        elif target == "log_std":
            mutation(policy)
            symmetry_check(policy, twin, arm, obs)
        else:
            with PatchedGlobal(target, mutation):
                symmetry_check(policy, twin, arm, obs)

    return outcome_of(broken_run)


def no_reflection(features):
    return features.clone()


def time_reflection(features):
    inventory = features[..., INVENTORY_INDEX]
    time = 0.0 - features[..., TIME_INDEX]
    return torch.stack([inventory, time], dim=-1)


def row_mask_of_wrong_shape(features):
    return features[:, INVENTORY_INDEX] == 0.0


def no_mask(features):
    return torch.zeros((features.shape[0], 1), dtype=torch.bool)


def projection_identity(raw_orig, raw_refl):
    return raw_orig


def projection_without_swap(raw_orig, raw_refl):
    bid = 0.5 * raw_orig[:, 0] + 0.5 * raw_refl[:, 0]
    ask = 0.5 * raw_orig[:, 1] + 0.5 * raw_refl[:, 1]
    return torch.stack([bid, ask], dim=1)


def projection_even_v(raw_orig, raw_refl):
    u = 0.5 * raw_orig[:, 0] + 0.5 * raw_refl[:, 0]
    v = 0.5 * raw_orig[:, 1] + 0.5 * raw_refl[:, 1]
    return torch.stack([u, v], dim=1)


def projection_odd_u(raw_orig, raw_refl):
    u = 0.5 * raw_orig[:, 0] - 0.5 * raw_refl[:, 0]
    v = 0.5 * raw_orig[:, 1] - 0.5 * raw_refl[:, 1]
    return torch.stack([u, v], dim=1)


def untie_log_std(policy):
    policy.log_std = nn.Parameter(torch.tensor([0.0, 0.3]))


def nudge_mirror_half(module, inputs, output):
    """A forward hook on the output head of a stacked call.
    It moves column 1 of the second half, the mirror states, up by one float32 step.
    At q = 0 the two halves then differ by one unit in the last place, as a matrix kernel might make them."""
    nudged = output.clone()
    half = output.shape[0] // 2
    nudged[half:, 1] = torch.nextafter(output[half:, 1], torch.tensor(float("inf")))
    return nudged


def mask_outcomes(arm, grid):
    """Returns the outcome of the exact q = 0 check with the one step nudge, first with the mask, then without it."""
    outcomes = []
    for patched in [False, True]:
        policy = policy_from_twin(arm, asymmetric_twin(141, head_scale=0.3))
        handle = policy.action_net.register_forward_hook(nudge_mirror_half)

        def run():
            if patched:
                with PatchedGlobal("zero_inventory_mask", no_mask):
                    check_zero_symmetry(policy, arm, grid)
            else:
                check_zero_symmetry(policy, arm, grid)

        outcomes.append(outcome_of(run))
        handle.remove()
    return outcomes


def shared_distribution(policy):
    """Makes the policy reuse self.action_dist, as plain SB3 does."""
    def broken(features):
        mean = policy._projected_mean_from_features(features)
        return policy.action_dist.proba_distribution(mean, policy.log_std)

    policy._distribution_from_features = broken


def unprojected_predict(policy):
    """Makes predict return the raw actor output instead of the projected mean."""
    def broken(observation, deterministic=False):
        features = policy.extract_features(observation)
        return policy.action_net(policy.mlp_extractor.forward_actor(features))

    policy._predict = broken


def obsolete_log_std_in_optimizer(policy):
    """Builds the optimizer of Arm C again with an extra left over log_std of shape (2,)."""
    left_over = nn.Parameter(torch.zeros(ACTION_DIM))
    parameters = list(policy.parameters()) + [left_over]
    policy.optimizer = policy.optimizer_class(parameters, lr=LEARNING_RATE, **policy.optimizer_kwargs)


def test_mutations():
    obs = physical_grid()[::13]
    obs = np.concatenate([obs, np.array([[0.0, 0.5], [4.0, 0.5], [-4.0, 0.5]])])
    mean_checks = ["oracle", "equivariance"]
    cases = [
        ("C", "the projection returns the original output", "project_mean", projection_identity, mean_checks),
        ("C", "the projection does not swap bid and ask", "project_mean", projection_without_swap, mean_checks),
        ("C", "the reflection does nothing", "reflect_inventory", no_reflection, mean_checks),
        ("C", "the reflection negates the time", "reflect_inventory", time_reflection, mean_checks),
        ("C", "the q = 0 mask has the shape (N,)", "zero_inventory_mask", row_mask_of_wrong_shape, ["oracle"]),
        ("C", "bid and ask have separate log standard deviations", "log_std", untie_log_std, ["coupled noise"]),
        ("D", "the projection returns the original output", "project_mean", projection_identity, mean_checks),
        ("D", "the mean of v is even", "project_mean", projection_even_v, mean_checks),
        ("D", "the mean of u is odd", "project_mean", projection_odd_u, mean_checks),
        ("D", "the reflection does nothing", "reflect_inventory", no_reflection, mean_checks),
        ("D", "the reflection negates the time", "reflect_inventory", time_reflection, mean_checks),
        ("D", "the q = 0 mask has the shape (N,)", "zero_inventory_mask", row_mask_of_wrong_shape, ["oracle"]),
    ]
    for arm in ["C", "D"]:
        twin = asymmetric_twin(141, head_scale=0.3)
        policy = policy_from_twin(arm, twin)
        for check_name, symmetry_check in SYMMETRY_CHECKS:
            symmetry_check(policy, twin, arm, obs)
        print(f"  Arm {arm}: the unbroken policy passes the oracle, equivariance and coupled noise checks")
    for arm, name, target, mutation, expected in cases:
        outcomes = {}
        for check_name, symmetry_check in SYMMETRY_CHECKS:
            outcomes[check_name] = outcome_under_mutation(arm, target, mutation, symmetry_check, obs)
        for check_name in expected:
            caught = outcomes[check_name] == "caught"
            check(
                caught,
                f"Arm {arm}: the {check_name} check did not catch that {name}, outcome {outcomes[check_name]}.",
            )
        summary = ", ".join(f"{check_name} {outcome}" for check_name, outcome in outcomes.items())
        print(f"  Arm {arm}, {name}: {summary}")
    check(globals()["reflect_inventory"].__name__ == "reflect_inventory", "A patched function was not restored.")
    check(globals()["zero_inventory_mask"].__name__ == "zero_inventory_mask", "A patched function was not restored.")
    print(
        f"  all {len(cases)} broken projections were caught by the "
        "checks meant for them, and the patched functions were restored"
    )
    print("    crashed means that torch raised another error, such as a shape error, which also stops a run")
    grid = physical_grid()
    for arm in ["C", "D"]:
        with_mask, without_mask = mask_outcomes(arm, grid)
        check(
            with_mask == "missed",
            f"Arm {arm}: with the mask the one step nudge broke the exact symmetry, {with_mask}.",
        )
        check(
            without_mask == "caught",
            f"Arm {arm}: without the mask the one step nudge was not caught, {without_mask}.",
        )
        print(f"  Arm {arm}: a one step float32 nudge of the mirror half keeps exact symmetry at q = 0 with the mask,")
        print("    and fails the exact check once the mask is removed, so the mask does its job on this CPU as well")
    integration_cases = [
        ("C", "the policy reuses self.action_dist", shared_distribution, "fresh distributions"),
        ("D", "the policy reuses self.action_dist", shared_distribution, "fresh distributions"),
        ("C", "predict returns the unprojected output", unprojected_predict, "direct prediction"),
        ("D", "predict returns the unprojected output", unprojected_predict, "direct prediction"),
        ("C", "the optimizer keeps a left over log_std", obsolete_log_std_in_optimizer, "optimizer ownership"),
    ]
    integration_checks = {
        "fresh distributions": lambda policy, arm: check_fresh_distributions(policy, arm),
        "direct prediction": lambda policy, arm: check_direct_prediction(policy, arm, obs),
        "optimizer ownership": lambda policy, arm: check_optimizer_holds_parameters(policy),
    }
    for arm, name, mutation, check_name in integration_cases:
        policy = policy_from_twin(arm, asymmetric_twin(141, head_scale=0.3))
        integration_checks[check_name](policy, arm)
        mutation(policy)
        outcome = outcome_of(lambda: integration_checks[check_name](policy, arm))
        check(outcome == "caught", f"Arm {arm}: the {check_name} check did not catch that {name}, outcome {outcome}.")
        print(f"  Arm {arm}, {name}: the {check_name} check passes before the break and catches it after")
    mask_checks = 2
    total = len(cases) + mask_checks + len(integration_cases)
    print(
        f"  {len(cases)} base projection breaks + {mask_checks} zero inventory mask checks"
        f" + {len(integration_cases)} integration breaks = {total} instances"
    )


def same_numpy_state(first, second):
    return first[0] == second[0] and np.array_equal(first[1], second[1]) and first[2:] == second[2:]


def test_common_random_numbers():
    models = {}
    torch_states = {}
    numpy_states = {}
    noise = {}
    for arm in ["A", "B", "C", "D"]:
        policy_class = "MlpPolicy" if arm in ("A", "B") else ARM_POLICY_CLASSES[arm]
        model = build_model(policy_class, arm_environment(arm))
        collect_one_rollout(model, FiniteActionCallback())
        torch_states[arm] = torch.get_rng_state().clone()
        numpy_states[arm] = np.random.get_state()
        buffer = model.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, OBS_DIM))
        actions = torch.as_tensor(buffer.actions.reshape(-1, ACTION_DIM))
        with torch.no_grad():
            distribution = model.policy.get_distribution(observations).distribution
            noise[arm] = ((actions - distribution.mean) / distribution.stddev).numpy()
        models[arm] = model
    for arm in ["B", "C", "D"]:
        check(
            torch.equal(torch_states[arm], torch_states["A"]),
            f"Arm {arm}: the torch generator state differs from Arm A.",
        )
        check(same_numpy_state(numpy_states[arm], numpy_states["A"]), f"Arm {arm}: the numpy generator state differs.")
        gap = float(np.abs(noise[arm] - noise["A"]).max())
        check(gap < 1e-4, f"Arm {arm}: the standard normal noise of the rollout differs from Arm A by {gap:.3e}.")
        print(f"  Arm {arm}: after one rollout from seed 0 the torch and numpy generators equal those of Arm A,")
        print(f"    and the standard normal noise of all {noise[arm].size:,} sampled numbers agrees within {gap:.1e}")
    obs = np.array([[q, t] for q in range(-4, 5) for t in (0.0, 0.33, 0.66, 0.99)])
    seed = 23_000_000
    for arm, model in models.items():
        policy = model.policy
        torch_before = torch.get_rng_state().clone()
        numpy_before = np.random.get_state()
        first = sample_actions(policy, obs, torch.Generator().manual_seed(seed))
        second = sample_actions(policy, obs, torch.Generator().manual_seed(seed))
        other = sample_actions(policy, obs, torch.Generator().manual_seed(seed + 1))
        drawn = torch.randn((len(obs), ACTION_DIM), generator=torch.Generator().manual_seed(seed))
        rebuilt = actions_from_noise(policy, obs, drawn)
        check(
            torch.equal(torch.get_rng_state(), torch_before),
            f"Arm {arm}: sample_actions used the global torch generator.",
        )
        check(same_numpy_state(np.random.get_state(), numpy_before), f"Arm {arm}: sample_actions used numpy.")
        check(torch.equal(first, second), f"Arm {arm}: the same generator seed gave other samples.")
        check(not torch.equal(first, other), f"Arm {arm}: another generator seed gave the same samples.")
        check(torch.equal(first, rebuilt), f"Arm {arm}: sample_actions is not mean + std * noise.")
        check(first.requires_grad, f"Arm {arm}: sample_actions lost the autograd graph.")
    expect_error(TypeError, sample_actions, models["D"].policy, obs, seed)
    torch_before = torch.get_rng_state().clone()
    expect_error(ValueError, sample_actions, models["D"].policy, obs, torch.default_generator)
    check(torch.equal(torch.get_rng_state(), torch_before), "The refused global generator was used.")
    print("  sample_actions refuses torch.default_generator and leaves its state unchanged")
    expect_error(ValueError, actions_from_noise, models["D"].policy, obs, torch.zeros((3, ACTION_DIM)))
    print(f"  sample_actions on {len(obs)} calibration states leaves the global torch and numpy generators unchanged")
    print("    for Arms A to D, repeats with the same generator seed, equals mean + std * noise and keeps the graph")


def main():
    if __name__ != CANONICAL_MODULE:
        raise RuntimeError(f"The tests must run in the module {CANONICAL_MODULE}, not in {__name__}.")
    version = stable_baselines3.__version__
    check(version == "1.6.2", f"These tests are written for stable-baselines3 1.6.2, not {version}.")
    print(f"stable-baselines3 {version}, torch {torch.__version__}, numpy {np.__version__}, gym {gym.__version__}")
    print(
        f"torch uses {torch.get_num_threads()} threads on {os.cpu_count()} "
        f"logical CPUs, development market seed {MARKET_SEED:,}"
    )
    print(f"the policy classes come from {BidAskReflectionPolicy.__module__}")
    tests = [
        ("Test 1: the observation layout of the live market", test_observation_layout),
        ("Test 2: parameter counts, matched start with Arm A, optimizer of Arm C and the calibration helpers",
         test_counts_and_matched_start),
        ("Test 3: each call returns a fresh distribution", test_distribution_aliasing),
        ("Test 4: the grid, projected means and gradients against an unmasked two call oracle", test_against_oracle),
        ("Test 5: deterministic equivariance, direct prediction and quotes of every arm, and overflow",
         test_full_grid_equivariance),
        ("Test 6: coupled noise equivariance of actions and quotes, and exploration of v at q = 0", test_coupled_noise),
        ("Test 7: the critic only sees the original observations", test_critic_isolation),
        ("Test 8: real rollouts, latent transport, log probabilities and one PPO training cycle", test_rollouts),
        ("Test 9: tied and separate log standard deviations, inert biases and the end of calibration",
         test_gradients_after_update),
        ("Test 10: save and load in this process and in a fresh process, then more training", test_save_and_load),
        ("Test 11: guards against wrong settings and bad numbers", test_guards),
        ("Test 12: broken versions of the policy fail the checks meant for them", test_mutations),
        ("Test 13: common random numbers across the arms and the generator only sampler", test_common_random_numbers),
    ]
    for name, test in tests:
        print(name)
        test()
        print("  passed")
    print("All symmetric policy tests passed.")


if __name__ == "__main__":
    import src.action_maps as imported_action_maps
    import src.symmetric_policy as canonical

    SCRIPT = Path(__file__).resolve()
    if Path(canonical.__file__).resolve() != SCRIPT:
        raise RuntimeError(f"src.symmetric_policy was imported from {canonical.__file__}, not from {SCRIPT}.")
    if Path(imported_action_maps.__file__).resolve() != SCRIPT.parent / "action_maps.py":
        raise RuntimeError(f"src.action_maps was imported from {imported_action_maps.__file__}, not from src.")
    print("src.symmetric_policy and src.action_maps are imported from the src folder of this file")
    canonical.main()
