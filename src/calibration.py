# This module fits the matched start of Arms B and D (Plan.md, line 38). Run its tests from the repo root:
#   python -B -m src.calibration
#   python -B src/calibration.py
# The tests write nothing into the repo, also when configs/stage3_calibration.json already exists.
# The frozen file is written once, on my Windows laptop, with
#   python -m src.calibration --write-config
# If a gap then misses the tolerance and I decide to freeze it as a confound, the same command needs
# --accept-confounds as well.
#
# What is matched. Arm A starts with the plain MlpPolicy of Stage 2 and clips its sampled depths to [0, h].
# Arms B and D sample latent actions (u, v), and the bounded map of src/action_maps.py turns them into depths.
# With the start of Arm A their quotes would sit at other depths with another spread, so I change three numbers of
# B and D: the output bias b_u of u and the two log standard deviations. The output bias of v stays 0.
# The odd projection of Arm D cancels any v bias, so a v bias could do nothing there, and B and D share the same
# three numbers. build_arm and apply_calibration of src/arm_factory.py set them. Nothing else changes.
#
# The target is the sampled quotes that Arm A really executes.
#   5 initialisations: the policies of the seeds 22,000,000 + 1000 i, i = 0..4 (registry role
#     stage3_calibration_initialisations). They are built by build_start_policy, without PPO and without a market.
#     No reward is used and no update is made.
#   900 states: q = -4..4 and t = k / 100, k = 0..99, in the order k outer and q inner.
#   1,024 Gaussian draws per state: 4 private torch generators with the seeds 23,000,000 + 1000 j, j = 0..3
#     (registry role stage3_probe_sampling). Each one draws float32 noise of the shape (900, 256, 2), and the
#     4 blocks are joined along the draw axis. The same table is used for every initialisation and every arm.
# The grid and the noise are checked against this specification wherever they are passed in, so a payload can
# only describe the states and the noise it was really measured on.
# A sampled action is mean + std * noise in float32, as SB3 samples it. Arms A and C clip it to [0, h] as SB3 does.
# Arms B and D map it with execution_quotes, the function of the wrapper.
# For each arm I pool all 5 x 900 x 1,024 quote pairs and compute 5 statistics in float64 with ddof = 0: the mean
# bid, the mean ask, the two standard deviations and the Pearson correlation from the pooled moments.
# A gap is the statistic of B (or D) minus the statistic of A. The tolerance is 0.05 for each gap.
# So there are 10 gaps, 5 for B and 5 for D, and each one is judged on its own.
# The same noise table is reused for the 5 initialisations, so the 4,608,000 pairs are not independent draws.
#
# The search. SciPy 1.15.3 Nelder-Mead minimises the sum of the squared tolerance-normalised gaps,
#   the sum over B and D and the 5 statistics of (gap / 0.05) ** 2.
# It starts at (logit(0.4 / h), 0, 0), and the other 3 points of the first simplex add 0.1 along one axis each.
# The bounds are [-8, 2] for b_u and [-4, 2] for each log standard deviation, with adaptive=False, xatol=1e-5,
# fatol=1e-8 and maxfev=600. To save time the search only uses the first 16 draws of each block, so 64 draws per
# state, and A is measured on the same 64 draws. Every candidate is applied to real policies with apply_calibration,
# so the bias sits inside the float32 output layer, as it will in training.
# I record whether the search converged, whether its returned point touches a bound (intermediate points are not
# recorded) and whether its objective is the best finite objective it evaluated. Two points with the same objective
# both count as the best. If the search fails, nothing is measured or written, and I do not switch to another
# solver.
#
# The check. The fitted numbers are applied to newly built policies of B and D, and all 1,024 draws decide whether
# each gap is within 0.05. The 64 search draws of these new policies must give back the objective of the search.
# The other 960 draws (other_960) alone give a sensitivity diagnostic. They hold no search draw, but the search
# fixed their states and generators, so I do not call them unseen data. Arm C keeps the Stage 2 start, and its
# gaps are a check of the target.
#
# Two kinds of outcome. A technical failure is never frozen: a search that did not converge, a touched bound, a
# value that is not finite, a search record that does not fit its own measurement, or a replay that differs.
# A missed tolerance is a result, not a failure. It is written down as a confound and not refitted, and freezing it
# needs --accept-confounds, so it only happens on purpose. The confounds stay in the payload of the file, and
# read_calibration shows them. load_calibration returns the StartCalibration that build_arm takes, and it accepts
# such a file too.
#
# The frozen file holds the three numbers, their float32 bits, the whole specification above, the search record,
# the tables of all four arms on all three draw sets (with integer counts at the bounds), the runtime, the
# LF-normalised SHA-256 of the source files, the git record (status, commit and clean flag), and a SHA-256 of its
# own payload.
# Three hashes, each for one thing:
#   raw_sha256 is the SHA-256 of the exact bytes of the file. It is source_sha256 of the StartCalibration.
#   lf_sha256 is the SHA-256 of the same bytes with CRLF read as LF, so a checkout with other line ends is
#     recognised as the same text.
#   payload_sha256 sits in the file and covers its canonical JSON. It catches accidents, not deliberate changes,
#     because anyone can compute it again. What ties a run to the frozen file is the hash kept outside it:
#     load_calibration(path, expected_sha256) refuses any other file, and the git commit records the code.
# read_calibration also compares the recorded source hashes with the current files and reports every change.
# It does not refuse a changed source, because arm_factory.py may still change. replay_calibration measures the
# frozen numbers again and shows whether they still give the recorded tables on the current code.
#
# Git. The record is "ok" when git gave the commit of HEAD and the state of the source files, "missing" when there
# is no git program, and "error" when git exists but a command failed (with the short reason). A read-only
# measurement may keep any of the three. A frozen file needs "ok" and clean source files, and git settings are never
# changed. The commit and the source hashes are taken before the fit starts. Right before the link they are read
# again and must be the same, so a commit or an edit during the fit stops the freeze.
#
# Writing. The candidate goes into a temporary file next to the target. It is read back with every check, replayed
# on this runtime and handed to build_arm for B and D with a development seed. Right before the link the commit, the
# source hashes and the bytes of the candidate are checked once more. Then it is published with os.link, which
# never replaces an existing file. On an error before the link this flow does not create or overwrite the target
# and attempts to remove the candidate file.
# After the link the target exists. If the cleanup or the read back then fails, the error names the target and its
# expected SHA-256, and the target is neither deleted nor changed.
#
# Random numbers. build_start_policy saves and puts back the global generators, and the noise has its own
# generators. The search, the measurement, the replay and the build_arm check of the write mode all leave the
# global generators of Python, numpy and torch as they found them, and this is checked. With one torch thread the
# calibration gives the same numbers, bit for bit, every time it runs.

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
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
    # As a script, Python puts the folder src itself first on sys.path, so the modules of src could be imported
    # twice. That folder is taken off the path.
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

import gym
import numpy as np
import scipy
import stable_baselines3
import torch
from scipy.optimize import minimize

import src.arm_factory as factory
from src.action_maps import H, execution_quotes, latent_space
from src.arm_factory import (
    CALIBRATION_ROLE,
    DEVELOPMENT_ROLE,
    LATENT_ARMS,
    PARITY_ROLE,
    StartCalibration,
    apply_calibration,
    build_arm,
    build_environment,
    build_start_policy,
    check_calibration,
    check_calibration_request,
    check_seed,
    configure_torch_threads,
    float32_bits,
    is_sha256,
    observation_space,
    physical_space,
    preserved_global_rng,
    registry_seeds,
    rng_fingerprint,
    same_bits,
    start_policy,
    state_hash,
)
from src.symmetric_policy import ARM_POLICY_CLASSES, actions_from_noise, gaussian_of

CONFIG_PATH = ROOT / "configs" / "stage3_calibration.json"
SCHEMA = "stage3_calibration_v2"
INIT_ROLE = "stage3_calibration_initialisations"
NOISE_ROLE = "stage3_probe_sampling"
INIT_SEEDS = tuple(22_000_000 + 1000 * i for i in range(5))
NOISE_SEEDS = tuple(23_000_000 + 1000 * j for j in range(4))
INVENTORIES = tuple(range(-4, 5))
TIME_STEPS = 100
STATES = len(INVENTORIES) * TIME_STEPS
BLOCK_DRAWS = 256
DRAWS = BLOCK_DRAWS * len(NOISE_SEEDS)
SEARCH_DRAWS_PER_BLOCK = 16


def read_only(values):
    """Returns the values as a read-only int64 array, so a draw set cannot be changed by accident."""
    array = np.array(values, dtype=np.int64)
    array.setflags(write=False)
    return array


# The 64 search draws are the first 16 of each block. The other 960 give the sensitivity diagnostic.
SEARCH_DRAWS = read_only(np.concatenate([block * BLOCK_DRAWS + np.arange(SEARCH_DRAWS_PER_BLOCK)
                                         for block in range(len(NOISE_SEEDS))]))
OTHER_DRAWS = read_only(np.setdiff1d(np.arange(DRAWS), SEARCH_DRAWS))
ALL_DRAWS = read_only(np.arange(DRAWS))
DRAW_SETS = MappingProxyType({"all_1024": ALL_DRAWS, "search_64": SEARCH_DRAWS, "other_960": OTHER_DRAWS})
# The number of quote pairs of each draw set: 5 initialisations x 900 states x the draws.
PAIRS = MappingProxyType({name: len(INIT_SEEDS) * STATES * len(draws) for name, draws in DRAW_SETS.items()})
STATISTICS = ("mean_bid", "mean_ask", "sd_bid", "sd_ask", "correlation")
PARAMETERS = ("b_u", "log_std_u", "log_std_v")
MEASURED_ARMS = ("A", "B", "C", "D")
COUNT_KEYS = ("exact_zero", "exact_h", "near_bound")
SUMMARY_KEYS = ("pairs", "statistics", "counts") + COUNT_KEYS
TOLERANCE = 0.05
START_DEPTH = 0.4
START = (math.log(START_DEPTH / H) - math.log(1.0 - START_DEPTH / H), 0.0, 0.0)
SIMPLEX_STEP = 0.1
BOUNDS = ((-8.0, 2.0), (-4.0, 2.0), (-4.0, 2.0))
SOLVER_OPTIONS = MappingProxyType({"xatol": 1e-5, "fatol": 1e-8, "maxfev": 600, "adaptive": False})
# A point closer than this to a bound counts as touching it.
BOUND_MARGIN = 1e-6
# A depth closer than this to 0 or h counts as near the bound in the report.
NEAR_BOUND = 1e-6
# Two objectives within this relative distance are the same objective, so a tie is not a failed search.
TIE_TOLERANCE = 1e-12
# The objective recorded by the search and the one of the rebuilt policies on the same 64 draws must agree within
# this relative distance. On one runtime they agree bit for bit.
OBJECTIVE_AGREEMENT = 1e-10
# Pooled variances may come out slightly below 0 by rounding, and a correlation slightly beyond 1. Anything larger
# is a real error.
ROUNDING = 1e-12
# A replay on the same runtime must give the same statistics within 1e-8 and the same counts exactly. On another
# runtime a difference above 1e-4 is only reported. The frozen numbers are never refitted there.
REPLAY_TOLERANCE = 1e-8
OTHER_RUNTIME_HINT = 1e-4
# The pinned runtime of the write mode (requirements.txt and the Stage 2 environment of my laptop).
PINNED = MappingProxyType({"python": "3.10.22", "numpy": "1.23.5", "torch": "2.14.1+cpu", "gym": "0.26.2",
                           "stable_baselines3": "1.6.2", "scipy": "1.15.3"})
SOURCE_FILES = ("src/calibration.py", "src/arm_factory.py", "src/action_maps.py", "src/symmetric_policy.py",
                "src/seed_registry.py", "configs/seed_registry.json", "scripts/check_env.py", "scripts/ppo_train.py",
                "requirements.txt")
TOP_KEYS = ("schema", "calibration", "float32_bits", "spec", "search", "measurement", "max_abs_gap",
            "all_within_tolerance", "confounds", "runtime", "source_lf_sha256", "git", "created_utc",
            "payload_sha256")
SEARCH_KEYS = ("parameters", "objective", "converged", "status", "message", "iterations", "evaluations",
               "touched_bounds", "best_finite_objective", "best_finite_point", "result_is_best_finite_point",
               "seconds", "target_search_64")
FINGERPRINT_KEYS = ("system", "release", "version", "machine", "processor", "python", "numpy", "torch", "gym",
                    "stable_baselines3", "scipy", "torch_threads", "torch_interop_threads", "thread_variables")
RUNTIME_KEYS = ("fingerprint", "platform", "cpu_count")
GIT_KEYS = ("status", "commit", "clean", "reason")
GIT_STATUSES = ("ok", "missing", "error")
GIT_TIMEOUT = 60
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class ConfoundsNotAccepted(RuntimeError):
    """A technically valid calibration misses the tolerance, and --accept-confounds was not given."""


class PublishedCalibrationError(RuntimeError):
    """The calibration file was linked into place, but a step after the link failed. The file exists."""


@dataclasses.dataclass(frozen=True)
class CalibrationFile:
    """A checked calibration file: the StartCalibration, the payload, the two hashes of the bytes that were checked
    and the source files that changed since the file was made."""

    calibration: StartCalibration
    payload: dict
    raw_sha256: str
    lf_sha256: str
    source_changes: tuple


def hex_bits(value):
    """Returns the float32 bits of a number as a hex string, so 0.0 and -0.0 differ."""
    return f"0x{int(float32_bits([value])[0]):08x}"


def specification():
    """Returns the frozen specification as plain JSON data. A file with any other specification is refused."""
    spec = {
        "arms_fitted": list(LATENT_ARMS),
        "parameters": list(PARAMETERS),
        "fixed": {"b_v": 0.0},
        "shared_by_b_and_d": True,
        "initialisation_role": INIT_ROLE,
        "initialisation_seeds": list(INIT_SEEDS),
        "initialisation_builder": "build_start_policy of src/arm_factory.py with the role " + CALIBRATION_ROLE,
        "noise_role": NOISE_ROLE,
        "noise_seeds": list(NOISE_SEEDS),
        "noise": "one CPU torch.Generator per seed, torch.randn float32 of the shape (900, 256, 2), "
                 "the blocks joined along the draw axis in the order of the seeds",
        "grid_inventories": list(INVENTORIES),
        "grid_times": "k / 100 for k = 0..99",
        "grid_order": "k outer, q inner",
        "states": STATES,
        "draws_per_state": DRAWS,
        "draw_sets": {name: len(draws) for name, draws in DRAW_SETS.items()},
        "decision_draw_set": "all_1024",
        "search_draws": "the first 16 draws of each block of 256",
        "sensitivity_draws": "the other 960 draws, not unseen data",
        "action": "mean + std * noise in float32",
        "execution_a_c": "clip to [0, h] in float32",
        "execution_b_d": "execution_quotes of src/action_maps.py",
        "h_float32_bits": hex_bits(H),
        "statistics": list(STATISTICS),
        "statistics_dtype": "float64",
        "ddof": 0,
        "correlation": "Pearson from the pooled moments",
        "gap": "statistic of the arm minus statistic of Arm A",
        "tolerance": TOLERANCE,
        "solver_package": "scipy",
        "solver_version": PINNED["scipy"],
        "solver_method": "Nelder-Mead",
        "objective": "sum over B and D and the 5 statistics of the squared tolerance-normalised gap (gap / 0.05) ** 2",
        "start": list(START),
        "start_rule": "(logit(0.4 / h), 0, 0)",
        "initial_simplex_step": SIMPLEX_STEP,
        "bounds": [list(bound) for bound in BOUNDS],
        "solver_options": dict(SOLVER_OPTIONS),
        "bound_margin": BOUND_MARGIN,
        "touched_bounds": "of the returned point only",
        "tie_tolerance": TIE_TOLERANCE,
        "objective_agreement": OBJECTIVE_AGREEMENT,
        "near_bound": NEAR_BOUND,
    }
    return json.loads(json.dumps(spec, allow_nan=False))


def canonical(data):
    """Returns the canonical bytes of JSON data: sorted keys, no spaces, ASCII and no NaN."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def payload_sha256(payload):
    """Returns the SHA-256 of a payload without its own payload_sha256 key."""
    return hashlib.sha256(canonical({key: value for key, value in payload.items()
                                     if key != "payload_sha256"})).hexdigest()


def byte_hashes(raw):
    """Returns the SHA-256 of the bytes and the SHA-256 of the same bytes with CRLF read as LF."""
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def source_hashes():
    """Returns the LF-normalised SHA-256 of every source file, so a checkout with CRLF gives the same hashes."""
    return {name: byte_hashes((ROOT / name).read_bytes())[1] for name in SOURCE_FILES}


def source_changes(payload):
    """Returns the source files whose current LF-normalised SHA-256 differs from the recorded one."""
    recorded = payload["source_lf_sha256"]
    changed = []
    for name in SOURCE_FILES:
        path = ROOT / name
        if not path.is_file() or byte_hashes(path.read_bytes())[1] != recorded[name]:
            changed.append(name)
    return tuple(changed)


def commit_from_files(root=ROOT):
    """Returns the commit of HEAD read from the .git folder, or None. This works without the git program."""
    folder = Path(root) / ".git"
    try:
        head = (folder / "HEAD").read_text(encoding="ascii").strip()
        if head.startswith("ref: "):
            reference = head[5:]
            loose = folder / reference
            if loose.is_file():
                head = loose.read_text(encoding="ascii").strip()
            else:
                head = None
                packed = folder / "packed-refs"
                for line in packed.read_text(encoding="ascii").splitlines() if packed.is_file() else []:
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == reference:
                        head = parts[0]
    except (OSError, UnicodeDecodeError):
        return None
    return head if isinstance(head, str) and re.fullmatch(r"[0-9a-f]{40}", head) else None


def git_record(status, commit, clean, reason):
    """Returns a git record. The reason is short ASCII text, so the frozen file stays ASCII."""
    if reason is not None:
        reason = reason.encode("ascii", "replace").decode("ascii")[:200]
    return {"status": status, "commit": commit, "clean": clean, "reason": reason}


def run_git(run, executable, root, arguments):
    """Runs one git command without optional locks, so a read-only git status does not touch the index.
    Returns its output and None, or None and the short reason why it failed."""
    name = "git " + arguments[0]
    try:
        done = run([executable, "-C", str(root), *arguments], capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=GIT_TIMEOUT, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))
    except subprocess.TimeoutExpired:
        return None, f"{name} timed out after {GIT_TIMEOUT} s"
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"{name} could not run ({type(error).__name__})"
    if done.returncode != 0:
        detail = " ".join(str(done.stderr).split())
        return None, f"{name} exited with {done.returncode}" + (f": {detail}" if detail else "")
    return done.stdout, None


def git_provenance(root=ROOT, which=shutil.which, run=subprocess.run):
    """Returns the git record of the source files with one of three states.
    "missing": there is no git program. "error": git exists but git rev-parse HEAD, git status or git ls-tree
    failed, or gave output that is not a commit. The reason says which command and why, and is never "not found".
    "ok": git gave a valid commit of HEAD, the status of the source files and the list of source files in that
    commit. Only then clean is True or False. clean is True only if status shows no changed or untracked source
    file and every source file is in HEAD. A source file that is not in HEAD makes clean False, also when it is
    untracked and ignored, and the reason names it. In the other two states clean is None and the commit is only
    what the .git folder says, if anything. status asks for all untracked files, so a setting that hides them does
    not hide an untracked source file. Nothing is written and no git setting is changed."""
    executable = which("git")
    if executable is None:
        return git_record("missing", commit_from_files(root), None, "the git program was not found")
    output, reason = run_git(run, executable, root, ["rev-parse", "HEAD"])
    commit = None
    if reason is None:
        commit = str(output).strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            reason = "git rev-parse HEAD gave output that is not a commit"
    status_text = ""
    if reason is None:
        output, reason = run_git(run, executable, root,
                                 ["status", "--porcelain", "--untracked-files=all", "--", *SOURCE_FILES])
        status_text = "" if output is None else str(output)
    if reason is None:
        output, reason = run_git(run, executable, root, ["ls-tree", "-r", "--name-only", "-z", commit, "--",
                                                        *SOURCE_FILES])
        if reason is not None:
            return git_record("error", None, None, reason)
    if reason is not None:
        return git_record("error", commit_from_files(root), None, reason)
    tracked = {name for name in str(output).split("\0") if name}
    uncommitted = [name for name in SOURCE_FILES if name not in tracked]
    if uncommitted:
        return git_record("ok", commit, False, "not committed in HEAD: " + ", ".join(uncommitted))
    return git_record("ok", commit, not status_text.strip(), None)


def provenance_snapshot():
    """Returns the git record and the LF-normalised hashes of the source files at this moment."""
    return {"git": git_provenance(), "source_lf_sha256": source_hashes()}


def write_git_problems(git):
    """Returns the reasons why a git record is not good enough for a frozen file. Only status ok with clean source
    files is good enough, a missing or failed git is never a reason to settle for less."""
    if git["status"] == "missing":
        return [f"git is missing ({git['reason']}), so the commit of the code cannot be recorded"]
    if git["status"] != "ok":
        return [f"git failed ({git['reason']}), so the commit of the code cannot be recorded"]
    if git["clean"] is not True:
        detail = f" ({git['reason']})" if git.get("reason") else ""
        return [f"a source file has uncommitted or untracked changes{detail}, and the frozen file needs committed "
                "code"]
    return []


def check_provenance(payload, moment):
    """Stops unless the payload and the repo right now both have git status ok with clean source files, HEAD is
    still the commit of the payload, and every source file still has the recorded SHA-256."""
    recorded = payload["git"]
    problems = write_git_problems(recorded)
    if problems:
        raise RuntimeError(f"The payload cannot be frozen: {problems[0]}.")
    now = git_provenance()
    problems = write_git_problems(now)
    if problems:
        raise RuntimeError(f"The calibration cannot be frozen {moment}: {problems[0]}.")
    if now["commit"] != recorded["commit"]:
        raise RuntimeError(f"HEAD moved from {recorded['commit']} to {now['commit']} {moment}.")
    changed = source_changes(payload)
    if changed:
        raise RuntimeError(f"The source files {list(changed)} changed since the payload was made ({moment}).")


# Seeds, the grid and the noise

def check_seed_roles():
    """Stops unless the registry holds exactly the seeds of the specification for the two calibration roles."""
    seeds = registry_seeds()
    if tuple(seeds[INIT_ROLE]) != INIT_SEEDS:
        raise ValueError(f"The registry role {INIT_ROLE} has the seeds {seeds[INIT_ROLE]}, not {INIT_SEEDS}.")
    if tuple(seeds[NOISE_ROLE]) != NOISE_SEEDS:
        raise ValueError(f"The registry role {NOISE_ROLE} has the seeds {seeds[NOISE_ROLE]}, not {NOISE_SEEDS}.")


def calibration_grid():
    """Returns the 900 states (q, t) in float64, k outer and q inner. Row 9 k + q + 4 is the state (q, k / 100).
    The noise is bound to the rows, so this order is part of the specification."""
    return np.array([[q, k / 100] for k in range(TIME_STEPS) for q in INVENTORIES], dtype=np.float64)


def noise_table(seeds=NOISE_SEEDS):
    """Returns the float32 noise of the shape (900, 1024, 2). Each seed has its own CPU generator, so the global
    generator of torch is not touched. Only the registered seeds of the specification are accepted."""
    seeds = tuple(seeds)
    registered = registry_seeds()[NOISE_ROLE]
    if seeds != NOISE_SEEDS or any(seed not in registered for seed in seeds):
        raise ValueError(f"The noise needs the seeds {NOISE_SEEDS} of the registry role {NOISE_ROLE}, not {seeds}.")
    blocks = []
    for seed in seeds:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        blocks.append(torch.randn((STATES, BLOCK_DRAWS, 2), generator=generator, dtype=torch.float32))
    return torch.cat(blocks, dim=1)


def check_inputs(grid, noise):
    """Stops unless the grid and the noise are exactly those of the specification.
    The payload describes the frozen grid and noise, so nothing else may be measured under that name."""
    if not isinstance(grid, np.ndarray) or grid.dtype != np.float64 or grid.shape != (STATES, 2) \
            or not np.array_equal(grid, calibration_grid()):
        raise ValueError("The grid is not the 900 states of the specification in the order k outer, q inner.")
    if not isinstance(noise, torch.Tensor) or noise.dtype != torch.float32 or noise.device.type != "cpu" \
            or tuple(noise.shape) != (STATES, DRAWS, 2):
        raise ValueError(f"The noise must be a float32 CPU tensor of the shape {(STATES, DRAWS, 2)}.")
    if not torch.equal(noise, noise_table()):
        raise ValueError("The noise is not the registered noise of the specification.")


def check_draws(draws, size):
    """Returns the draw indices as an int64 array after checking them: one dimension, whole numbers, inside the
    noise and without repeats. A repeated draw would weigh one noise row twice."""
    array = np.asarray(draws)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iu":
        raise ValueError("A draw set must be a non-empty one-dimensional array of whole numbers.")
    array = array.astype(np.int64)
    if array.min() < 0 or array.max() >= size:
        raise ValueError(f"A draw index is outside 0..{size - 1}.")
    if len(np.unique(array)) != len(array):
        raise ValueError("A draw set has a repeated index. Each draw must be unique.")
    return array


def start_policies(arm, seeds=INIT_SEEDS):
    """Returns the untrained start policies of an arm for the 5 calibration initialisations.
    build_start_policy checks every seed against the registry and keeps the global generators."""
    seeds = tuple(seeds)
    if seeds != INIT_SEEDS:
        raise ValueError(f"The calibration needs the initialisations {INIT_SEEDS} of the role {INIT_ROLE}, "
                         f"not {seeds}.")
    return [build_start_policy(arm, seed, CALIBRATION_ROLE) for seed in seeds]


# Quotes and statistics

def check_quotes(values, label):
    """Stops unless the quotes are finite float32 depths in [0, h]."""
    upper = np.float32(H)
    if values.dtype != np.float32 or not bool(np.all(np.isfinite(values))) \
            or values.min() < 0.0 or values.max() > upper:
        raise ValueError(f"{label}: a quote is not a finite float32 depth in [0, h].")


def sampled_quotes(policy, arm, grid, noise):
    """Returns the executed float32 quotes of the shape (states, draws, 2) and the deterministic quotes of the
    shape (states, 2). I let the policy itself compute the Gaussian once per state. Each action is then
    mean + std * noise, the same float32 operation as the sample of SB3."""
    if noise.dim() != 3 or noise.shape[0] != len(grid) or noise.shape[2] != 2:
        raise ValueError(f"The noise has the shape {tuple(noise.shape)}. It needs ({len(grid)}, draws, 2).")
    with torch.no_grad():
        distribution = gaussian_of(policy, grid)
        mean = distribution.mean
        std = distribution.stddev
        if tuple(mean.shape) != (len(grid), 2) or tuple(std.shape) != (len(grid), 2):
            raise ValueError(f"Arm {arm}: the Gaussian has the shapes {tuple(mean.shape)} and {tuple(std.shape)}.")
        if mean.dtype != torch.float32 or std.dtype != torch.float32:
            raise ValueError(f"Arm {arm}: the Gaussian is not float32.")
        if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()) or not bool((std > 0).all()):
            raise FloatingPointError(f"Arm {arm}: a Gaussian mean or standard deviation is not finite and positive.")
        actions = mean.unsqueeze(1) + std.unsqueeze(1) * noise
    if not bool(torch.isfinite(actions).all()):
        raise FloatingPointError(f"Arm {arm}: a sampled action is NaN or infinite.")
    actions = actions.numpy()
    mean = mean.numpy()
    if arm in ("A", "C"):
        upper = np.float32(H)
        quotes = np.clip(actions, np.float32(0.0), upper)
        deterministic = np.clip(mean, np.float32(0.0), upper)
    else:
        quotes = execution_quotes(actions, H)
        deterministic = execution_quotes(mean, H)
    check_quotes(quotes, f"Arm {arm}, sampled")
    check_quotes(deterministic, f"Arm {arm}, deterministic")
    return quotes, deterministic


class PooledQuotes:
    """Adds up the moments of quote pairs in float64. I use ddof = 0 for the statistics, and the correlation is the
    Pearson correlation from the pooled moments. It also counts the depths at and near 0 and h."""

    def __init__(self):
        self.count = 0
        self.sums = np.zeros(5, dtype=np.float64)
        self.at_zero = np.zeros(2, dtype=np.int64)
        self.at_h = np.zeros(2, dtype=np.int64)
        self.near = np.zeros(2, dtype=np.int64)

    def add(self, quotes):
        if not isinstance(quotes, np.ndarray) or quotes.ndim not in (2, 3) or quotes.shape[-1] != 2 \
                or quotes.size == 0:
            raise ValueError("The quotes must be a non-empty array of pairs, the last axis of size 2.")
        check_quotes(quotes, "Pooled quotes")
        pairs = quotes.reshape(-1, 2)
        wide = pairs.astype(np.float64)
        bid = wide[:, 0]
        ask = wide[:, 1]
        self.count += len(bid)
        self.sums += np.array([bid.sum(), ask.sum(), (bid * bid).sum(), (ask * ask).sum(), (bid * ask).sum()])
        upper = np.float32(H)
        self.at_zero += (pairs == 0.0).sum(axis=0)
        self.at_h += (pairs == upper).sum(axis=0)
        self.near += ((wide <= NEAR_BOUND) | (wide >= float(upper) - NEAR_BOUND)).sum(axis=0)

    def statistics(self):
        if self.count == 0:
            raise ValueError("No quote pairs were added, so there are no statistics.")
        mean_bid, mean_ask, square_bid, square_ask, product = self.sums / self.count
        deviations = []
        for square, mean in ((square_bid, mean_bid), (square_ask, mean_ask)):
            variance = square - mean ** 2
            if variance < -ROUNDING * max(1.0, square):
                raise FloatingPointError(f"A pooled variance is {variance}, below 0 by more than rounding.")
            deviations.append(math.sqrt(max(variance, 0.0)))
        sd_bid, sd_ask = deviations
        if sd_bid == 0.0 or sd_ask == 0.0:
            raise FloatingPointError("A pooled standard deviation is 0, so the correlation is not defined.")
        correlation = (product - mean_bid * mean_ask) / (sd_bid * sd_ask)
        values = [mean_bid, mean_ask, sd_bid, sd_ask, correlation]
        if not all(math.isfinite(value) for value in values) or abs(correlation) > 1.0 + ROUNDING:
            raise FloatingPointError(f"A pooled statistic is not finite or not possible: {values}.")
        return [float(value) for value in values]

    def summary(self):
        return {
            "pairs": int(self.count),
            "statistics": dict(zip(STATISTICS, self.statistics())),
            "counts": {"exact_zero": [int(value) for value in self.at_zero],
                       "exact_h": [int(value) for value in self.at_h],
                       "near_bound": [int(value) for value in self.near]},
            "exact_zero": [float(value) / self.count for value in self.at_zero],
            "exact_h": [float(value) / self.count for value in self.at_h],
            "near_bound": [float(value) / self.count for value in self.near],
        }


def measure_policies(policies, grid, noise, draw_sets=None):
    """Measures every arm of policies (a dict arm -> list of policies) on every draw set of the noise.
    Returns the tables, with the gaps of every arm except A against Arm A, and the deterministic depths.
    A draw set takes the whole noise only if it is exactly 0, 1, ..., draws - 1 in this order."""
    draw_sets = DRAW_SETS if draw_sets is None else draw_sets
    draw_sets = {name: check_draws(draws, noise.shape[1]) for name, draws in draw_sets.items()}
    whole = {name: np.array_equal(draws, np.arange(noise.shape[1])) for name, draws in draw_sets.items()}
    tables = {name: {} for name in draw_sets}
    deterministic = {}
    for arm, arm_policies in policies.items():
        pooled = {name: PooledQuotes() for name in draw_sets}
        depths = []
        for policy in arm_policies:
            quotes, fixed = sampled_quotes(policy, arm, grid, noise)
            for name, draws in draw_sets.items():
                pooled[name].add(quotes if whole[name] else quotes[:, draws])
            depths.append(fixed.astype(np.float64))
        for name in draw_sets:
            tables[name][arm] = pooled[name].summary()
        depths = np.concatenate(depths)
        deterministic[arm] = {"mean": depths.mean(axis=0).tolist(), "min": depths.min(axis=0).tolist(),
                              "max": depths.max(axis=0).tolist()}
    if "A" in policies:
        for name in draw_sets:
            target = tables[name]["A"]["statistics"]
            for arm in tables[name]:
                if arm != "A":
                    own = tables[name][arm]["statistics"]
                    tables[name][arm]["gaps"] = {key: own[key] - target[key] for key in STATISTICS}
    return {"draw_sets": tables, "deterministic": deterministic}


def largest_gap(table, arm):
    return max(abs(value) for value in table[arm]["gaps"].values())


def gap_vector(table):
    """Returns the 10 gaps of B and D divided by the tolerance, B first."""
    return np.array([table[arm]["gaps"][key] / TOLERANCE for arm in LATENT_ARMS for key in STATISTICS])


def search_objective(table):
    """Returns the objective of the search for a table: the sum of the squared tolerance-normalised gaps."""
    return float(np.sum(np.square(gap_vector(table))))


def close(first, second, relative):
    """True if two finite numbers agree within the relative distance (absolute below 1)."""
    return abs(first - second) <= relative * max(1.0, abs(first), abs(second))


# The search

def touched_bounds(point):
    """Returns the names of the values of a point that touch their bound, within BOUND_MARGIN."""
    return [name for name, (low, high) in zip(PARAMETERS, BOUNDS)
            if point[name] - low < BOUND_MARGIN or high - point[name] < BOUND_MARGIN]


def make_objective(grid, noise):
    """Returns the objective of the search, the list in which every evaluation is recorded as (objective, point),
    and the table of Arm A on the 64 search draws. The objective applies a point to real policies of B and D,
    measures all arms on the 64 draws and returns the sum of the squared tolerance-normalised gaps."""
    search_noise = noise[:, torch.tensor(SEARCH_DRAWS, dtype=torch.long)].contiguous()
    only_search = {"search_64": np.arange(len(SEARCH_DRAWS))}
    target = measure_policies({"A": start_policies("A")}, grid, search_noise, only_search)
    target_table = target["draw_sets"]["search_64"]
    policies = {arm: start_policies(arm) for arm in LATENT_ARMS}
    history = []

    def objective(point):
        calibration = StartCalibration(*(float(value) for value in point))
        for arm in LATENT_ARMS:
            for policy in policies[arm]:
                apply_calibration(policy, arm, calibration)
        measured = measure_policies(policies, grid, search_noise, only_search)["draw_sets"]["search_64"]
        measured["A"] = target_table["A"]
        for arm in LATENT_ARMS:
            own = measured[arm]["statistics"]
            measured[arm]["gaps"] = {key: own[key] - target_table["A"]["statistics"][key] for key in STATISTICS}
        value = search_objective(measured)
        history.append((value, [float(item) for item in point]))
        return value

    return objective, history, target_table


def fit_calibration(grid, noise):
    """Runs the Nelder-Mead search on the 64 search draws and returns its record.
    It builds its own start policies, so two calls are independent. It moves no global random number."""
    check_seed_roles()
    check_inputs(grid, noise)
    configure_torch_threads()
    fingerprint = rng_fingerprint()
    objective, history, target_table = make_objective(grid, noise)
    start = np.array(START, dtype=np.float64)
    simplex = np.array([start] + [start + SIMPLEX_STEP * np.eye(3)[axis] for axis in range(3)])
    started = time.perf_counter()
    result = minimize(objective, start, method="Nelder-Mead", bounds=BOUNDS,
                      options=dict(SOLVER_OPTIONS, initial_simplex=simplex))
    seconds = time.perf_counter() - started
    if rng_fingerprint() != fingerprint:
        raise RuntimeError("The search moved a global random generator.")
    finite = [entry for entry in history if math.isfinite(entry[0])]
    if not finite:
        raise FloatingPointError("The search found no finite point.")
    # min keeps the first of several equal objectives. On a tie the returned point may be another one, so I compare
    # the objectives, not the points.
    best_value, best_point = min(finite, key=lambda entry: entry[0])
    point = dict(zip(PARAMETERS, (float(value) for value in result.x)))
    returned = float(result.fun)
    return {
        "parameters": point,
        "objective": returned,
        "converged": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "evaluations": int(result.nfev),
        "touched_bounds": touched_bounds(point),
        "best_finite_objective": best_value,
        "best_finite_point": dict(zip(PARAMETERS, best_point)),
        "result_is_best_finite_point": bool(math.isfinite(returned) and close(returned, best_value, TIE_TOLERANCE)),
        "seconds": seconds,
        "history": history,
        "target_search_64": target_table["A"]["statistics"],
    }


def finite_float(value):
    return type(value) is float and math.isfinite(value)


def search_problems(search):
    """Returns the reasons why a search record cannot be frozen. An empty list means none.
    Everything that can be worked out from the record is worked out again, not taken from its flags."""
    problems = []
    if search.get("converged") is not True or search.get("status") != 0:
        problems.append(f"the search did not converge: {search.get('message')}")
    point = search.get("parameters")
    if not isinstance(point, dict) or set(point) != set(PARAMETERS) \
            or not all(finite_float(point[name]) for name in PARAMETERS):
        problems.append("a fitted value is missing or not finite")
    else:
        if any(not low <= point[name] <= high for name, (low, high) in zip(PARAMETERS, BOUNDS)):
            problems.append("a fitted value is outside its bounds")
        touched = touched_bounds(point)
        if touched:
            problems.append(f"the result touches the bounds of {touched}")
        if search.get("touched_bounds") != touched:
            problems.append("the recorded touched bounds are not those of the returned point")
    objective = search.get("objective")
    best = search.get("best_finite_objective")
    if not finite_float(objective) or not finite_float(best) or objective < 0.0 or best < 0.0:
        problems.append("the objective or the best finite objective is not a finite number >= 0")
    elif not close(objective, best, TIE_TOLERANCE):
        problems.append("the objective is not the best finite objective of the search")
    if search.get("result_is_best_finite_point") is not True:
        problems.append("the result is not marked as the best finite point of the search")
    best_point = search.get("best_finite_point")
    if not isinstance(best_point, dict) or set(best_point) != set(PARAMETERS) \
            or not all(finite_float(best_point[name]) for name in PARAMETERS):
        problems.append("the best finite point is missing or not finite")
    elif any(not low <= best_point[name] <= high for name, (low, high) in zip(PARAMETERS, BOUNDS)):
        problems.append("the best finite point is outside its bounds")
    evaluations = search.get("evaluations")
    if type(evaluations) is not int or not 1 <= evaluations <= SOLVER_OPTIONS["maxfev"]:
        problems.append(f"the search used {evaluations} evaluations, not 1..{SOLVER_OPTIONS['maxfev']}")
    return problems


def history_problems(search):
    """Returns the reasons why a search record does not fit the evaluations that the search really made. The
    history is a list of (objective, point). The number of evaluations, the best finite objective, the best finite
    point and the returned point must all follow from it. Several points may tie for the best objective."""
    history = search.get("history")
    if not isinstance(history, list) or not history \
            or any(not isinstance(entry, (list, tuple)) or len(entry) != 2 for entry in history):
        return ["the search history is missing or has the wrong form"]
    problems = []
    if search.get("evaluations") != len(history):
        problems.append(f"the record counts {search.get('evaluations')} evaluations and the history {len(history)}")
    finite = [(value, list(point)) for value, point in history if finite_float(value)]
    if not finite:
        return problems + ["the history holds no finite objective"]
    best = min(value for value, _ in finite)
    if search.get("best_finite_objective") != best:
        problems.append("the best finite objective is not the smallest finite objective of the history")
    best_point = search.get("best_finite_point")
    best_list = [best_point.get(name) for name in PARAMETERS] if isinstance(best_point, dict) else None
    if not any(point == best_list and close(value, best, TIE_TOLERANCE) for value, point in finite):
        problems.append("the best finite point is not a best entry of the history")
    returned = search.get("parameters")
    returned_list = [returned.get(name) for name in PARAMETERS] if isinstance(returned, dict) else None
    if not any(point == returned_list and value == search.get("objective") for value, point in finite):
        problems.append("the returned point and its objective are not an entry of the history")
    return problems


def check_search(search, values, measurement, name):
    """Stops unless the search record has the expected fields, has no problem, ended at the frozen values, and its
    objective and Arm A target are those of the search_64 table of the measurement of the rebuilt policies."""
    check_keys(search, SEARCH_KEYS, f"The search record of {name}")
    if type(search["message"]) is not str or type(search["iterations"]) is not int or search["iterations"] < 0 \
            or type(search["status"]) is not int or not finite_float(search["seconds"]) or search["seconds"] < 0:
        raise ValueError(f"The search record of {name} has a field of the wrong type.")
    problems = search_problems(search)
    if problems:
        raise ValueError(f"The search record of {name} cannot be frozen: " + "; ".join(problems) + ".")
    if any(search["parameters"][key] != values[key] for key in PARAMETERS):
        raise ValueError(f"The calibration of {name} is not the parameters of the search.")
    table = measurement["draw_sets"]["search_64"]
    target = search["target_search_64"]
    check_keys(target, STATISTICS, f"The search target of {name}")
    if any(not finite_float(target[key]) or not close(target[key], table["A"]["statistics"][key], OBJECTIVE_AGREEMENT)
           for key in STATISTICS):
        raise ValueError(f"The Arm A target of the search of {name} is not Arm A on the 64 search draws.")
    rebuilt = search_objective(table)
    if not close(search["objective"], rebuilt, OBJECTIVE_AGREEMENT):
        raise ValueError(f"The objective {search['objective']!r} of the search of {name} does not follow from the "
                         f"search_64 table of the rebuilt policies ({rebuilt!r}).")


# The check on new policies

def measure_calibration(calibration, grid, noise):
    """Applies the calibration to newly built policies of B and D and measures A, B, C and D on all draw sets.
    The output bias of v must be +0.0 bit for bit afterwards. No global random number moves."""
    calibration = check_calibration(calibration)
    check_inputs(grid, noise)
    fingerprint = rng_fingerprint()
    policies = {"A": start_policies("A")}
    for arm in LATENT_ARMS:
        policies[arm] = start_policies(arm)
        for policy in policies[arm]:
            apply_calibration(policy, arm, calibration)
            if hex_bits(policy.action_net.bias.detach()[1].item()) != "0x00000000":
                raise ValueError(f"Arm {arm}: the output bias of v is not +0.0 after the calibration.")
    policies["C"] = start_policies("C")
    ordered = {arm: policies[arm] for arm in MEASURED_ARMS}
    measurement = measure_policies(ordered, grid, noise)
    if rng_fingerprint() != fingerprint:
        raise RuntimeError("The measurement moved a global random generator.")
    return measurement


def summarise(measurement):
    """Returns the largest gaps, whether all 10 gaps of B and D are within the tolerance, and the confounds.
    The decision uses all 1,024 draws."""
    table = measurement["draw_sets"]["all_1024"]
    largest = {arm: largest_gap(table, arm) for arm in ("B", "C", "D")}
    confounds = [f"Arm {arm} {key}: gap {table[arm]['gaps'][key]:+.6f} is outside the tolerance {TOLERANCE}"
                 for arm in LATENT_ARMS for key in STATISTICS if abs(table[arm]["gaps"][key]) > TOLERANCE]
    return largest, not confounds, confounds


# The frozen file

def runtime_info():
    """Returns the runtime. replay_calibration compares the fingerprint: the system and its build, the processor,
    the versions and the threads, because each of them can change the numbers."""
    return {
        "fingerprint": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gym": gym.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "scipy": scipy.__version__,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "thread_variables": {variable: os.environ.get(variable) for variable in THREAD_VARIABLES},
        },
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


def build_payload(search, measurement, snapshot):
    """Returns the payload of the frozen file, with its own SHA-256 as the last key.
    The snapshot (git record and source hashes) was taken before the fit started. The payload goes through every
    check of a frozen file, and the search record is compared with the history of the search, before it is
    returned."""
    values = search["parameters"]
    calibration = check_calibration({name: values[name] for name in PARAMETERS})
    largest, within, confounds = summarise(measurement)
    record = {key: value for key, value in search.items() if key != "history"}
    payload = {
        "schema": SCHEMA,
        "calibration": {"b_u": calibration.b_u, "log_std_u": calibration.log_std_u,
                        "log_std_v": calibration.log_std_v, "b_v": 0.0},
        "float32_bits": {"b_u": hex_bits(calibration.b_u), "log_std_u": hex_bits(calibration.log_std_u),
                         "log_std_v": hex_bits(calibration.log_std_v), "b_v": hex_bits(0.0)},
        "spec": specification(),
        "search": record,
        "measurement": measurement,
        "max_abs_gap": largest,
        "all_within_tolerance": within,
        "confounds": confounds,
        "runtime": runtime_info(),
        "source_lf_sha256": dict(snapshot["source_lf_sha256"]),
        "git": dict(snapshot["git"]),
        "created_utc": time.strftime(TIME_FORMAT, time.gmtime()),
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    payload["payload_sha256"] = payload_sha256(payload)
    check_payload(payload, "the new payload")
    problems = history_problems(search)
    if problems:
        raise ValueError("The search record does not fit the history of the search: " + "; ".join(problems) + ".")
    return payload


def payload_text(payload):
    """Returns the text of the file: strict JSON with sorted keys, ASCII, LF and a final newline."""
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def write_candidate(text, folder, name):
    """Writes the text to a new temporary file in the folder, flushed to disk and closed. Returns its path."""
    handle, temporary = tempfile.mkstemp(prefix="." + name + ".", suffix=".candidate", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="ascii", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        os.remove(temporary)
        raise
    return Path(temporary)


def remove_candidate(candidate, quiet=False):
    """Removes the temporary candidate if it is still there. With quiet a failure is ignored, so it cannot hide the
    error that is being raised."""
    try:
        Path(candidate).unlink(missing_ok=True)
    except OSError:
        if not quiet:
            raise


def publish_file(source, path):
    """Publishes the checked file under its final name with os.link. A link is never made over an existing file,
    so even a file that appears at the last moment is not overwritten. Without hard links this stops."""
    try:
        os.link(source, path)
    except FileExistsError as error:
        raise FileExistsError(f"{path} already exists. A frozen calibration is never overwritten.") from error


def no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"The calibration file has a duplicate key among {keys}.")
    return dict(pairs)


def refuse_constant(name):
    raise ValueError(f"The calibration file holds {name}. It must be strict JSON.")


def check_keys(data, keys, where):
    if not isinstance(data, dict) or set(data) != set(keys):
        found = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"{where} has the keys {found}. It needs exactly {sorted(keys)}.")


def check_number(value, where, low, high):
    if not finite_float(value) or not low <= value <= high:
        raise ValueError(f"{where} is {value!r}. It must be a finite float in [{low}, {high}].")


def check_pair(values, where, kind, low, high):
    """Stops unless values is a list of 2 numbers of the kind (int or float) in [low, high]."""
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{where} must be a list of 2 values.")
    for value in values:
        if kind is int:
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{where} holds {value!r}. It must be a count in [{low}, {high}].")
        else:
            check_number(value, where, low, high)


def check_measurement(measurement, name):
    """Stops unless the measurement has every draw set and every arm, the right numbers of pairs, statistics that
    are possible, counts that fit their frequencies, gaps that are differences and deterministic depths in [0, h]."""
    where = f"The measurement of {name}"
    check_keys(measurement, ("draw_sets", "deterministic"), where)
    check_keys(measurement["draw_sets"], tuple(DRAW_SETS), f"{where}, draw_sets")
    upper = float(np.float32(H))
    for set_name, table in measurement["draw_sets"].items():
        check_keys(table, MEASURED_ARMS, f"{where}, {set_name}")
        for arm in MEASURED_ARMS:
            row = table[arm]
            label = f"{where}, {set_name}, Arm {arm}"
            check_keys(row, SUMMARY_KEYS + (() if arm == "A" else ("gaps",)), label)
            pairs = row["pairs"]
            if type(pairs) is not int or pairs != PAIRS[set_name]:
                raise ValueError(f"{label} has {pairs!r} pairs, not {PAIRS[set_name]}.")
            statistics = row["statistics"]
            check_keys(statistics, STATISTICS, f"{label}, statistics")
            for key in ("mean_bid", "mean_ask", "sd_bid", "sd_ask"):
                check_number(statistics[key], f"{label}, {key}", 0.0, upper)
            for key in ("sd_bid", "sd_ask"):
                if statistics[key] <= 0.0:
                    raise ValueError(f"{label}, {key} is {statistics[key]!r}. It must be above 0, because the "
                                     "correlation needs it.")
            check_number(statistics["correlation"], f"{label}, correlation", -1.0 - ROUNDING, 1.0 + ROUNDING)
            check_keys(row["counts"], COUNT_KEYS, f"{label}, counts")
            for key in COUNT_KEYS:
                check_pair(row["counts"][key], f"{label}, counts {key}", int, 0, pairs)
                check_pair(row[key], f"{label}, {key}", float, 0.0, 1.0)
                if row[key] != [count / pairs for count in row["counts"][key]]:
                    raise ValueError(f"{label}: the frequency {key} is not its count divided by the pairs.")
            for side in range(2):
                exact = row["counts"]["exact_zero"][side] + row["counts"]["exact_h"][side]
                if exact > row["counts"]["near_bound"][side]:
                    raise ValueError(f"{label}: more depths sit exactly at a bound than near it.")
            if arm != "A":
                check_keys(row["gaps"], STATISTICS, f"{label}, gaps")
                for key in STATISTICS:
                    if not finite_float(row["gaps"][key]) \
                            or row["gaps"][key] != statistics[key] - table["A"]["statistics"][key]:
                        raise ValueError(f"The gap {key} of Arm {arm} in {set_name} of {name} is not the difference "
                                         "of the statistics.")
    for arm in MEASURED_ARMS:
        parts = [measurement["draw_sets"][set_name][arm] for set_name in ("search_64", "other_960")]
        whole = measurement["draw_sets"]["all_1024"][arm]
        if parts[0]["pairs"] + parts[1]["pairs"] != whole["pairs"] or any(
                parts[0]["counts"][key][side] + parts[1]["counts"][key][side] != whole["counts"][key][side]
                for key in COUNT_KEYS for side in range(2)):
            raise ValueError(f"{where}, Arm {arm}: the pairs and counts of search_64 and other_960 do not add up "
                             "to those of all_1024.")
    check_keys(measurement["deterministic"], MEASURED_ARMS, f"{where}, deterministic")
    for arm in MEASURED_ARMS:
        row = measurement["deterministic"][arm]
        label = f"{where}, deterministic, Arm {arm}"
        check_keys(row, ("mean", "min", "max"), label)
        for key in ("mean", "min", "max"):
            check_pair(row[key], f"{label}, {key}", float, 0.0, upper)
        if any(not row["min"][side] <= row["mean"][side] <= row["max"][side] for side in range(2)):
            raise ValueError(f"{label}: the mean is not between the min and the max.")


def check_runtime(runtime, name):
    """Stops unless the runtime record has exactly the expected fields with exact types: strings for the versions,
    whole numbers (not bool, not str) of at least 1 for the thread counts."""
    check_keys(runtime, RUNTIME_KEYS, f"The runtime of {name}")
    fingerprint = runtime["fingerprint"]
    check_keys(fingerprint, FINGERPRINT_KEYS, f"The runtime fingerprint of {name}")
    for key in FINGERPRINT_KEYS:
        value = fingerprint[key]
        if key in ("torch_threads", "torch_interop_threads"):
            if type(value) is not int or value < 1:
                raise ValueError(f"The runtime of {name} has {key} {value!r}. It must be an int of at least 1.")
        elif key == "thread_variables":
            check_keys(value, THREAD_VARIABLES, f"The thread variables of {name}")
            if any(not (item is None or type(item) is str) for item in value.values()):
                raise ValueError(f"A thread variable of {name} is neither a string nor None.")
        elif type(value) is not str:
            raise ValueError(f"The runtime of {name} has {key} {value!r}. It must be a string.")
    count = runtime["cpu_count"]
    if type(runtime["platform"]) is not str or not (count is None or (type(count) is int and count >= 1)):
        raise ValueError(f"The platform or the CPU count of {name} has the wrong type.")


def check_git_record(git, name):
    """Stops unless the git record is valid. Status ok has a 40 digit commit and a clean flag that is a real bool.
    Its reason is None, or a short ASCII text when clean is False because a source file is not in HEAD. Status
    missing or error has clean None and a short ASCII reason."""
    check_keys(git, GIT_KEYS, f"The git record of {name}")
    status, commit, clean, reason = (git[key] for key in GIT_KEYS)
    commit_fits = commit is None or (type(commit) is str and re.fullmatch(r"[0-9a-f]{40}", commit) is not None)
    if status == "ok":
        reason_fits = reason is None or (clean is False and type(reason) is str and 0 < len(reason) <= 200
                                         and reason.isascii())
        valid = commit_fits and commit is not None and type(clean) is bool and reason_fits
    else:
        valid = status in GIT_STATUSES and commit_fits and clean is None and type(reason) is str \
            and 0 < len(reason) <= 200 and reason.isascii()
    if not valid:
        raise ValueError(f"The git record of {name} is not valid.")


def check_timestamp(value, name):
    """Stops unless the value is a real UTC time written exactly as YYYY-MM-DDTHH:MM:SSZ."""
    try:
        parsed = datetime.datetime.strptime(value, TIME_FORMAT) if type(value) is str else None
    except ValueError:
        parsed = None
    if parsed is None or parsed.strftime(TIME_FORMAT) != value:
        raise ValueError(f"The creation time of {name} is not a UTC time.")


def check_payload(payload, name):
    """Checks a payload as a frozen file: exactly the expected keys, the schema, the specification of this module,
    the SHA-256 of the payload, finite values with the recorded float32 bits, b_v exactly +0.0, the whole
    measurement, the search record against the measurement, a verdict that follows from the gaps, and the runtime,
    source, git and time records. Returns the StartCalibration without source_sha256."""
    check_keys(payload, TOP_KEYS, name)
    if payload["schema"] != SCHEMA:
        raise ValueError(f"{name} has the schema {payload['schema']!r}, not {SCHEMA!r}.")
    if canonical(payload["spec"]) != canonical(specification()):
        raise ValueError(f"{name} was made with another specification than this module.")
    if payload["payload_sha256"] != payload_sha256(payload):
        raise ValueError(f"The payload of {name} does not match its SHA-256. The file was changed.")
    values = payload["calibration"]
    if not isinstance(values, dict) or set(values) != set(PARAMETERS) | {"b_v"}:
        raise ValueError(f"The calibration of {name} must have exactly {list(PARAMETERS) + ['b_v']}.")
    for key in PARAMETERS:
        if type(values[key]) is not float:
            raise TypeError(f"The value {key} of {name} is a {type(values[key]).__name__}, not a float.")
    # 1e-50 is +0.0 in float32 too, so the value itself must be 0.0 as well as its bits.
    if type(values["b_v"]) is not float or values["b_v"] != 0.0 or hex_bits(values["b_v"]) != "0x00000000":
        raise ValueError(f"b_v in {name} is {values['b_v']!r}. It must be +0.0.")
    calibration = check_calibration({key: values[key] for key in PARAMETERS})
    bits = {key: hex_bits(values[key]) for key in PARAMETERS + ("b_v",)}
    if payload["float32_bits"] != bits:
        raise ValueError(f"The float32 bits of {name} are not the bits of its values.")
    check_measurement(payload["measurement"], name)
    check_search(payload["search"], values, payload["measurement"], name)
    largest, within, confounds = summarise(payload["measurement"])
    if canonical(payload["max_abs_gap"]) != canonical(largest) or payload["all_within_tolerance"] is not within \
            or canonical(payload["confounds"]) != canonical(confounds):
        raise ValueError(f"The verdict of {name} does not follow from its gaps.")
    check_runtime(payload["runtime"], name)
    check_keys(payload["source_lf_sha256"], SOURCE_FILES, f"The source hashes of {name}")
    if not all(isinstance(value, str) and is_sha256(value) for value in payload["source_lf_sha256"].values()):
        raise ValueError(f"A source hash of {name} is not a SHA-256.")
    check_git_record(payload["git"], name)
    check_timestamp(payload["created_utc"], name)
    return calibration


def read_calibration(path=CONFIG_PATH):
    """Reads and checks a calibration file and returns a CalibrationFile.
    The bytes are read once. They are checked as strict ASCII JSON without duplicate keys, then as a payload
    (check_payload), and the raw and LF hashes come from the same bytes. Changed source files are reported in
    source_changes, not refused."""
    path = Path(path)
    raw = path.read_bytes()
    raw_sha256, lf_sha256 = byte_hashes(raw)
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name} is not ASCII text.") from error
    payload = json.loads(text, object_pairs_hook=no_duplicate_keys, parse_constant=refuse_constant)
    calibration = check_payload(payload, path.name)
    calibration = StartCalibration(calibration.b_u, calibration.log_std_u, calibration.log_std_v,
                                   source_sha256=raw_sha256)
    return CalibrationFile(calibration, payload, raw_sha256, lf_sha256, source_changes(payload))


def load_calibration(path=CONFIG_PATH, expected_sha256=None):
    """Returns the checked StartCalibration of a frozen file, with the raw SHA-256 of the file in source_sha256.
    With expected_sha256 the file must be that file: its raw SHA-256 or its LF-normalised SHA-256 must be the
    expected one (the second allows a checkout with CRLF of the same LF file). Otherwise this stops.
    A file that honestly misses the tolerance is accepted, and its confounds stay in the payload."""
    if expected_sha256 is not None and not (isinstance(expected_sha256, str) and is_sha256(expected_sha256)):
        raise ValueError(f"expected_sha256 {expected_sha256!r} is not a lower case SHA-256.")
    record = read_calibration(path)
    if expected_sha256 is not None and expected_sha256 not in (record.raw_sha256, record.lf_sha256):
        raise ValueError(f"{Path(path).name} has the SHA-256 {record.raw_sha256} (LF {record.lf_sha256}), not the "
                         f"expected {expected_sha256}.")
    return record.calibration


def frozen_calibration(expected_sha256):
    """Returns the StartCalibration of configs/stage3_calibration.json, and only of the file with the expected
    SHA-256 of the freeze record. The main runs of B and D take their calibration from here."""
    if expected_sha256 is None:
        raise ValueError("The frozen calibration needs the expected SHA-256 of the freeze record.")
    return load_calibration(CONFIG_PATH, expected_sha256=expected_sha256)


def compare_measurements(found, recorded):
    """Returns the largest difference of any number in the tables and deterministic depths, and the number of
    counts that differ."""
    largest = 0.0
    counts = 0
    for name in DRAW_SETS:
        for arm in MEASURED_ARMS:
            mine = found["draw_sets"][name][arm]
            theirs = recorded["draw_sets"][name][arm]
            groups = [("statistics", STATISTICS)] + ([("gaps", STATISTICS)] if arm != "A" else [])
            for group, keys in groups:
                for key in keys:
                    largest = max(largest, abs(mine[group][key] - theirs[group][key]))
            for key in COUNT_KEYS:
                counts += sum(int(a != b) for a, b in zip(mine["counts"][key], theirs["counts"][key]))
                largest = max(largest, max(abs(a - b) for a, b in zip(mine[key], theirs[key])))
    for arm in MEASURED_ARMS:
        for key in ("mean", "min", "max"):
            pairs = zip(found["deterministic"][arm][key], recorded["deterministic"][arm][key])
            largest = max(largest, max(abs(a - b) for a, b in pairs))
    return largest, counts


def replay_calibration(path=CONFIG_PATH, require_same_runtime=False):
    """Measures the frozen numbers again on all three draw sets and compares every statistic, gap, count,
    frequency and deterministic depth of A, B, C and D with the file. On the same runtime the numbers must agree
    within 1e-8 and the counts exactly, otherwise this stops. On another runtime the difference is returned, and a
    difference above 1e-4 is flagged. With require_same_runtime another runtime stops it. Nothing is refitted."""
    record = read_calibration(path)
    configure_torch_threads()
    fingerprint = rng_fingerprint()
    measurement = measure_calibration(record.calibration, calibration_grid(), noise_table())
    if rng_fingerprint() != fingerprint:
        raise RuntimeError("The replay moved a global random generator.")
    difference, count_differences = compare_measurements(measurement, record.payload["measurement"])
    same_runtime = record.payload["runtime"]["fingerprint"] == runtime_info()["fingerprint"]
    if require_same_runtime and not same_runtime:
        raise RuntimeError(f"The replay of {Path(path).name} must run on the runtime that made it.")
    if same_runtime and (difference > REPLAY_TOLERANCE or count_differences):
        raise ValueError(f"The replay of {Path(path).name} differs by {difference:.3e} and in {count_differences} "
                         f"counts on the same runtime. It must agree within {REPLAY_TOLERANCE} and exactly.")
    return {"same_runtime": same_runtime, "largest_difference": difference, "count_differences": count_differences,
            "flagged": (not same_runtime) and (difference > OTHER_RUNTIME_HINT or count_differences > 0),
            "source_changes": record.source_changes, "calibration": record.calibration}


def check_handoff(record, seed=None):
    """Builds B and D with build_arm on a development seed and the calibration of the record, and checks that the
    stored float32 bits are those of the file. The global generators are put back afterwards."""
    seed = factory.DEV_SEED if seed is None else seed
    for arm in LATENT_ARMS:
        check_seed(arm, seed, DEVELOPMENT_ROLE)
    bits = record.payload["float32_bits"]
    fingerprint = rng_fingerprint()
    with preserved_global_rng():
        for arm in LATENT_ARMS:
            bundle = build_arm(arm, seed, DEVELOPMENT_ROLE, record.calibration)
            policy = bundle.model.policy
            if not bundle.calibration_applied or bundle.calibration != record.calibration:
                raise RuntimeError(f"Arm {arm} was not built with the calibration of the file.")
            if [hex_bits(value) for value in policy.action_net.bias.detach().tolist()] != [bits["b_u"], bits["b_v"]] \
                    or [hex_bits(value) for value in policy.log_std.detach().tolist()] \
                    != [bits["log_std_u"], bits["log_std_v"]]:
                raise RuntimeError(f"Arm {arm}: the stored bits are not the bits of the file.")
            bundle.env.close()
    if rng_fingerprint() != fingerprint:
        raise RuntimeError("The build_arm check moved a global random generator.")


def publish_calibration(payload, path, accept_confounds=False):
    """Writes a frozen calibration file only after every check passed on a temporary candidate:
    read_calibration, git status ok with clean source files and an unchanged HEAD and unchanged source files, the
    tolerance decision, a strict replay on this runtime, and build_arm for B and D on a development seed. Right
    before the link the commit, the source hashes and the bytes of the candidate are checked once more. Then the
    candidate is linked to path, which never replaces a file. A missed tolerance needs accept_confounds.
    On an error before the link this flow does not create or overwrite path and attempts to remove the candidate
    file. An error after the link raises
    PublishedCalibrationError, because path then exists and is neither deleted nor changed.
    Returns the CalibrationFile of path and the replay."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists. A frozen calibration is never overwritten.")
    text = payload_text(payload)
    candidate = write_candidate(text, path.parent, path.name)
    linked = False
    try:
        record = read_calibration(candidate)
        if canonical(record.payload) != canonical(payload):
            raise ValueError("The candidate file does not read back as the payload.")
        check_provenance(record.payload, "before the checks")
        if not record.payload["all_within_tolerance"] and not accept_confounds:
            raise ConfoundsNotAccepted("A gap is outside the tolerance: " + "; ".join(record.payload["confounds"])
                                       + ". It is frozen as a confound only with --accept-confounds.")
        replay = replay_calibration(candidate, require_same_runtime=True)
        check_handoff(record)
        check_provenance(record.payload, "right before the link")
        if byte_hashes(candidate.read_bytes())[0] != record.raw_sha256:
            raise RuntimeError("The candidate file changed after it was checked.")
        publish_file(candidate, path)
        linked = True
    except BaseException:
        if not linked:
            remove_candidate(candidate, quiet=True)
        raise
    try:
        remove_candidate(candidate)
        published = read_calibration(path)
        if published.raw_sha256 != record.raw_sha256:
            raise RuntimeError(f"{path} is not the checked candidate.")
    except Exception as error:
        raise PublishedCalibrationError(
            f"{path} WAS PUBLISHED with the raw SHA-256 {record.raw_sha256}, but a step after the link failed "
            f"({type(error).__name__}: {error}). The file was not deleted or changed. Check it against that "
            f"SHA-256 before use, and remove {candidate.name} by hand if it is still there.") from error
    return published, replay


def run_calibration(snapshot=None):
    """Runs the whole calibration: the search, then (only if the search has no problem) the check on new policies
    with all draw sets, and the payload, which build_payload checks completely. Nothing is written here.
    The git record and the source hashes are taken before the search, unless the caller took them earlier.
    No global random number moves."""
    check_seed_roles()
    fingerprint = rng_fingerprint()
    snapshot = provenance_snapshot() if snapshot is None else snapshot
    grid = calibration_grid()
    noise = noise_table()
    search = fit_calibration(grid, noise)
    problems = search_problems(search)
    if problems:
        raise RuntimeError("The search failed, so nothing is measured or written: " + "; ".join(problems) + ".")
    values = search["parameters"]
    measurement = measure_calibration(StartCalibration(*(values[name] for name in PARAMETERS)), grid, noise)
    payload = build_payload(search, measurement, snapshot)
    if rng_fingerprint() != fingerprint:
        raise RuntimeError("The calibration moved a global random generator.")
    return search, measurement, payload


def write_runtime_problems(found=None):
    """Returns the reasons why this runtime may not write the frozen file: not Windows, a version that is not
    pinned, a thread variable that is not 1, or more than one torch thread."""
    found = runtime_info()["fingerprint"] if found is None else found
    problems = []
    if found["system"] != "Windows":
        problems.append(f"the frozen calibration is written on the Windows laptop only, not on {found['system']}")
    for name, wanted in PINNED.items():
        if found[name] != wanted:
            problems.append(f"{name} is {found[name]}, not {wanted}")
    for variable in THREAD_VARIABLES:
        if found["thread_variables"].get(variable) != "1":
            problems.append(f"{variable} is {found['thread_variables'].get(variable)!r}, not '1'")
    if found["torch_threads"] != 1:
        problems.append(f"torch uses {found['torch_threads']} threads, not 1")
    return problems


def check_laptop_start():
    """Stops unless this machine builds the recorded Stage 2 step 0 policy (seed 1000), the policy of Arm A on my
    laptop. The hash shows that the numerical initialisation is the same as in Stage 2. It does not identify the
    physical machine. Returns the hash."""
    found = state_hash(build_start_policy("A", factory.LAPTOP_PARITY_SEED, PARITY_ROLE))
    if found != factory.LAPTOP_STEP0_HASH:
        raise RuntimeError(f"This machine builds the step 0 policy {found[:16]}..., not the recorded laptop policy "
                           f"{factory.LAPTOP_STEP0_HASH[:16]}.... The frozen calibration needs the numerical start "
                           "of Stage 2.")
    return found


def check_write_runtime():
    """Stops unless this process may write the frozen file: the pinned runtime on Windows, one thread, the Stage 2
    step 0 policy, and git status ok with committed source files without changes. A missing or failed git stops
    it as well. Returns the step 0 hash and the snapshot (git record and source hashes), which is taken before
    anything is fitted."""
    configure_torch_threads()
    problems = write_runtime_problems()
    if problems:
        raise RuntimeError("The write mode refuses to run: " + "; ".join(problems) + ".")
    laptop = check_laptop_start()
    snapshot = provenance_snapshot()
    problems = write_git_problems(snapshot["git"])
    if problems:
        raise RuntimeError("The write mode refuses to run: " + "; ".join(problems) + ".")
    return laptop, snapshot


def print_tables(measurement, names=("all_1024",)):
    for name in names:
        table = measurement["draw_sets"][name]
        print(f"    {name}: " + ", ".join(f"{key} {table['A']['statistics'][key]:.6f}" for key in STATISTICS)
              + " (Arm A)")
        for arm in ("B", "C", "D"):
            gaps = table[arm]["gaps"]
            print(f"      Arm {arm} gaps " + ", ".join(f"{gaps[key]:+.6f}" for key in STATISTICS)
                  + f", largest {largest_gap(table, arm):.6f}")


def write_frozen_config(accept_confounds=False):
    """The --write-config mode. Checks the runtime, fits, checks, replays and publishes
    configs/stage3_calibration.json."""
    if CONFIG_PATH.exists():
        raise FileExistsError(f"{CONFIG_PATH} already exists. A frozen calibration is never overwritten.")
    started = time.perf_counter()
    laptop, snapshot = check_write_runtime()
    git = snapshot["git"]
    print(f"runtime: {runtime_info()['platform']}, laptop step 0 {laptop[:16]}..., git {git['status']}, "
          f"commit {git['commit']}, clean {git['clean']}")
    search, measurement, payload = run_calibration(snapshot)
    values = payload["calibration"]
    print("search: " + ", ".join(f"{name} {values[name]:.6f} ({float(values[name]).hex()})" for name in PARAMETERS)
          + f", {search['evaluations']} evaluations, converged {search['converged']}")
    print_tables(measurement, ("all_1024", "other_960", "search_64"))
    if not payload["all_within_tolerance"]:
        print("A gap is outside the tolerance. It is a confound, not refitted:")
        for line in payload["confounds"]:
            print("  " + line)
    published, replay = publish_calibration(payload, CONFIG_PATH, accept_confounds)
    print(f"wrote {CONFIG_PATH.relative_to(ROOT)}: raw SHA-256 {published.raw_sha256}")
    print(f"  LF SHA-256 {published.lf_sha256}, payload SHA-256 {payload['payload_sha256']}")
    print(f"  replay difference {replay['largest_difference']:.3e}, B and D build with it, "
          f"{time.perf_counter() - started:.1f} s")


# Everything below is the test code. I only use temporary folders here, so the tests never write into configs.

PROBE_VALUES = (-2.80296, 0.09124, 0.42357)
FAR_VALUES = (-1.0, 0.0, 0.0)
GUARDED_FOLDERS = ("configs", "src/__pycache__", "scripts/__pycache__")


def check(condition, message):
    """Stops the test with the message if the condition is false. A NaN comparison counts as false."""
    if not bool(condition):
        raise AssertionError(message)


def expect_error(error_type, function, *arguments, match=None, **keywords):
    """Checks that the call raises the given error type for the reason in match, and returns the error."""
    try:
        function(*arguments, **keywords)
    except error_type as error:
        check(match is None or match in str(error), f"{function.__name__} failed for another reason: {error}")
        return error
    raise AssertionError(f"{function.__name__} did not raise {error_type.__name__}.")


def folder_state(folder):
    """Returns the names and SHA-256 of every file below a folder of the repo, or None if it does not exist."""
    folder = ROOT / folder
    if not folder.is_dir():
        return None
    return {item.relative_to(folder).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
            for item in sorted(folder.rglob("*")) if item.is_file()}


def guarded_state():
    """Returns the state of configs and the bytecode folders, so the tests can show that they changed nothing.
    A frozen configs/stage3_calibration.json, if there is one, is part of it."""
    return {folder: folder_state(folder) for folder in GUARDED_FOLDERS}


def result_fingerprint(search, measurement):
    """Returns a SHA-256 of the fitted bits, the full measurement and the search history (not of the timestamped
    payload), so two runs can be compared bit for bit."""
    values = [float(search["parameters"][name]).hex() for name in PARAMETERS]
    return hashlib.sha256(canonical({"values": values, "measurement": measurement,
                                     "history": search["history"]})).hexdigest()


def resealed(payload, change):
    """Returns a copy of the payload after the change, with a new payload SHA-256."""
    copy_of = json.loads(json.dumps(payload))
    change(copy_of)
    copy_of["payload_sha256"] = payload_sha256(copy_of)
    return copy_of


def set_in(keys, value):
    def change(data):
        target = data
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return change


def coherent_search(search, values, measurement):
    """Returns a search record that fits other values and their measurement, as if the search had ended there.
    It lets the tests build a technically valid file that misses the tolerance."""
    table = measurement["draw_sets"]["search_64"]
    objective = search_objective(table)
    return dict(search, parameters=dict(values), objective=objective, best_finite_objective=objective,
                best_finite_point=dict(values), result_is_best_finite_point=True, touched_bounds=touched_bounds(values),
                target_search_64=table["A"]["statistics"], evaluations=1,
                history=[(objective, [values[name] for name in PARAMETERS])])


def at_bound(data):
    """Moves the values, their bits and the search record to the bound b_u = -8, as a search that ended there."""
    data["calibration"]["b_u"] = -8.0
    data["float32_bits"]["b_u"] = hex_bits(-8.0)
    data["search"]["parameters"]["b_u"] = -8.0
    data["search"]["touched_bounds"] = ["b_u"]


def folder_files(folder):
    return sorted(item.name for item in Path(folder).iterdir())


FAKE_COMMIT = "a" * 40
REAL_GIT = git_provenance


@contextlib.contextmanager
def patched(**replacements):
    """Replaces functions of this module for a moment. The module functions look their helpers up by name when they
    run, so the replacement is what they call."""
    saved = {name: globals()[name] for name in replacements}
    globals().update(replacements)
    try:
        yield
    finally:
        globals().update(saved)


def fake_record(status="ok", clean=True, commit=FAKE_COMMIT):
    """Returns a made-up git record, so the tests can freeze in a temporary folder that is no git repository."""
    if status == "ok":
        return git_record("ok", commit, clean, None)
    return git_record(status, None, None, f"a made-up {status} state of git for the test")


def constant_git(record):
    return lambda *arguments, **keywords: dict(record)


def use_git(record):
    globals()["git_provenance"] = constant_git(record)


def restore_git():
    globals()["git_provenance"] = REAL_GIT


TRACKED_ALL = "\0".join(SOURCE_FILES) + "\0"


def scripted_git(rev=(0, FAKE_COMMIT + "\n", ""), status=(0, "", ""), tree=(0, TRACKED_ALL, "")):
    """Returns a stand-in for subprocess.run that answers rev-parse, status and ls-tree as told. An answer that is
    an exception is raised. The calls and their keyword arguments are kept in the attributes calls and options."""
    answers = {"rev-parse": rev, "status": status, "ls-tree": tree}
    calls = []
    options = []

    def run(command, **keywords):
        calls.append(command)
        options.append(keywords)
        answer = answers[command[3]]
        if isinstance(answer, BaseException):
            raise answer
        return subprocess.CompletedProcess(command, answer[0], answer[1], answer[2])

    run.calls = calls
    run.options = options
    return run


def git_found(name):
    return "/fake/git"


def git_absent(name):
    return None


RESULTS = {}


def test_inputs():
    check_seed_roles()
    grid = calibration_grid()
    check(grid.shape == (STATES, 2) and grid.dtype == np.float64, f"The grid has the shape {grid.shape}.")
    for k in (0, 1, 57, 99):
        for q in (-4, 0, 3):
            check(np.array_equal(grid[9 * k + q + 4], [q, k / 100]), f"Row {9 * k + q + 4} is not ({q}, {k / 100}).")
    print("  registry roles hold the seeds 22,000,000..22,004,000 and 23,000,000..23,003,000; the 900 states are")
    print("    in the order k outer, q inner")

    # I step a real development market, because its times, as float32 like the policy sees them, must be the grid.
    market, _, env = build_environment("A", factory.DEV_SEED)
    observation = env.reset()
    action = np.full((env.num_envs, 2), np.float32(1.0), dtype=np.float32)
    for k in range(TIME_STEPS):
        times = np.float32(observation[:, 1])
        check(np.all(times == np.float32(k / 100)), f"The market time at step {k} is not float32({k} / 100).")
        check(np.all(observation[:, 0] == np.round(observation[:, 0])), "An inventory is not a whole number.")
        observation, _, _, _ = env.step(action)
    env.close()
    del market
    print(f"  the market times of all 100 steps of a development episode (seed {factory.DEV_SEED:,}) equal "
          "float32(k / 100)")

    fingerprint = rng_fingerprint()
    noise = noise_table()
    check(rng_fingerprint() == fingerprint, "The noise moved a global random generator.")
    check(tuple(noise.shape) == (STATES, DRAWS, 2) and noise.dtype == torch.float32, "The noise has a wrong shape.")
    check(torch.equal(noise, noise_table()), "Two noise tables differ.")
    for block, seed in enumerate(NOISE_SEEDS):
        generator = torch.Generator().manual_seed(seed)
        alone = torch.randn((STATES, BLOCK_DRAWS, 2), generator=generator, dtype=torch.float32)
        check(torch.equal(noise[:, block * BLOCK_DRAWS:(block + 1) * BLOCK_DRAWS], alone),
              f"Block {block} is not the noise of the seed {seed}.")
    for seeds in [INIT_SEEDS[:4], NOISE_SEEDS[:3], NOISE_SEEDS[::-1], NOISE_SEEDS[:3] + (23_004_000,)]:
        expect_error(ValueError, noise_table, seeds, match="needs the seeds")
    print("  the noise is 4 private blocks of float32 (900, 256, 2), the same twice, and moves no global generator;")
    print("    refused: initialisation seeds, missing, reordered or unregistered noise seeds")

    # Only the frozen grid and noise can be measured.
    check_inputs(grid, noise)
    changed = noise.clone()
    changed[5, 7, 1] += 1.0
    bad_inputs = [(grid[::-1].copy(), noise, "grid"), (grid.astype(np.float32), noise, "grid"),
                  (grid[:-9], noise, "grid"), (grid, noise.double(), "float32 CPU"),
                  (grid, noise[:, :512], "float32 CPU"), (grid, changed, "registered noise")]
    for bad_grid, bad_noise, match in bad_inputs:
        expect_error(ValueError, check_inputs, bad_grid, bad_noise, match=match)
    expect_error(ValueError, fit_calibration, grid[::-1].copy(), noise, match="grid")
    expect_error(ValueError, measure_calibration, StartCalibration(*PROBE_VALUES), grid, changed,
                 match="registered noise")
    print("  refused as inputs: a reordered, float32 or shorter grid, float64 or cut noise, and noise with one changed")
    print("    value, also by fit_calibration and measure_calibration")

    # Draw sets: only unique whole indices inside the noise, and the whole noise only for 0..draws - 1 in order.
    for bad, match in [(np.zeros(DRAWS, dtype=np.int64), "repeated"), (np.array([0, DRAWS]), "outside"),
                       (np.array([-1, 3]), "outside"), (np.array([0.0, 1.0]), "whole numbers"),
                       (np.array([], dtype=np.int64), "non-empty"), (np.arange(4).reshape(2, 2), "one-dimensional")]:
        expect_error(ValueError, check_draws, bad, DRAWS, match=match)
    policy = start_policies("A")[0]
    both = measure_policies({"A": [policy]}, grid, noise, {"forward": ALL_DRAWS, "backward": ALL_DRAWS[::-1].copy(),
                                                          "first": np.arange(64)})["draw_sets"]
    forward, backward = both["forward"]["A"], both["backward"]["A"]
    check(forward["counts"] == backward["counts"] and all(
        close(forward["statistics"][key], backward["statistics"][key], 1e-12) for key in STATISTICS),
        "A reversed full draw set gives other statistics.")
    check(both["first"]["A"]["pairs"] == STATES * 64 and forward["pairs"] == STATES * DRAWS, "Wrong pair counts.")
    print("  draw sets: repeated, outside, fractional, empty and two-dimensional indices are refused; a reversed full")
    print("    set is indexed explicitly and gives the same statistics within 1e-12")

    for seeds in [NOISE_SEEDS + (23_000_000,), INIT_SEEDS[:4], (factory.DEV_SEED,) + INIT_SEEDS[1:]]:
        expect_error(ValueError, start_policies, "B", seeds, match="needs the initialisations")
    expect_error(ValueError, build_start_policy, "B", 23_000_000, CALIBRATION_ROLE, match="not registered")
    expect_error(ValueError, build_start_policy, "D", factory.DEV_SEED, CALIBRATION_ROLE, match="not registered")
    expect_error(ValueError, build_start_policy, "A", 22_000_000, "stage3_probe_sampling", match="cannot be used")
    print("  refused: noise seeds, a development seed or a partial list as initialisations, and a wrong role")

    # The start policy of build_start_policy must be the policy that PPO(seed) builds in build_arm.
    for arm in ("A", "B", "D"):
        direct = build_start_policy(arm, factory.DEV_SEED, DEVELOPMENT_ROLE)
        built = build_arm(arm, factory.DEV_SEED, DEVELOPMENT_ROLE)
        check(state_hash(direct) == state_hash(built.model.policy), f"Arm {arm}: build_start_policy differs.")
        built.env.close()
    print(f"  build_start_policy gives bit for bit the policy of build_arm for A, B and D (development seed "
          f"{factory.DEV_SEED:,})")

    # The raw networks of the 5 calibration initialisations, before any copy, are those of Arm A.
    fingerprint = rng_fingerprint()
    for seed in INIT_SEEDS:
        with preserved_global_rng():
            reference = start_policy(observation_space(), physical_space(), seed).state_dict()
            for arm in ("B", "C", "D"):
                action = latent_space() if arm in LATENT_ARMS else physical_space()
                raw = start_policy(observation_space(), action, seed, ARM_POLICY_CLASSES[arm]).state_dict()
                check(list(raw) == list(reference), f"Arm {arm}, seed {seed}: other tensor names.")
                for name, tensor in reference.items():
                    if arm == "C" and name == "log_std":
                        same = tuple(raw[name].shape) == (1,) and same_bits(raw[name][0], tensor[0]) \
                            and same_bits(raw[name][0], tensor[1])
                    else:
                        same = same_bits(raw[name], tensor)
                    check(same, f"Arm {arm}, seed {seed}: the raw tensor {name} differs from Arm A.")
        start_a = state_hash(build_start_policy("A", seed, CALIBRATION_ROLE))
        for arm in LATENT_ARMS:
            check(state_hash(build_start_policy(arm, seed, CALIBRATION_ROLE)) == start_a,
                  f"Arm {arm}, seed {seed}: the start differs from Arm A.")
    check(rng_fingerprint() == fingerprint, "The parity check moved a global random generator.")
    print("  the raw networks of B, C and D equal Arm A bit for bit for all 5 calibration seeds (C: tied log_std),")
    print("    and the start policies of B and D have the hash of Arm A")

    # The broadcast mean + std * noise must equal the noisy actions of Module 3 row by row.
    rows = np.arange(0, STATES, 37)
    for arm in MEASURED_ARMS:
        policy = start_policies(arm)[1]
        if arm in LATENT_ARMS:
            apply_calibration(policy, arm, StartCalibration(*PROBE_VALUES))
        with torch.no_grad():
            distribution = gaussian_of(policy, grid[rows])
            broadcast = distribution.mean.unsqueeze(1) + distribution.stddev.unsqueeze(1) * noise[rows, :8]
            for draw in range(8):
                single = actions_from_noise(policy, grid[rows], noise[rows, draw].clone())
                check(torch.equal(single, broadcast[:, draw]), f"Arm {arm}: the broadcast actions differ.")
    print("  the broadcast actions equal actions_from_noise of Module 3 bit for bit for all four arms")
    RESULTS["grid"] = grid
    RESULTS["noise"] = noise


def test_search():
    grid, noise = RESULTS["grid"], RESULTS["noise"]
    fingerprint = rng_fingerprint()
    first = fit_calibration(grid, noise)
    second = fit_calibration(grid, noise)
    check(rng_fingerprint() == fingerprint, "The searches moved a global random generator.")
    for name in PARAMETERS:
        check(float(first["parameters"][name]).hex() == float(second["parameters"][name]).hex(),
              f"The two searches give different values of {name}.")
    check(first["history"] == second["history"], "The two searches evaluated different points.")
    check(first["objective"] == second["objective"] and first["evaluations"] == second["evaluations"],
          "The two searches differ.")
    check(not search_problems(first), f"The search has problems: {search_problems(first)}.")
    check(first["status"] == 0 and first["result_is_best_finite_point"], "The search did not end at its best point.")
    values = first["parameters"]
    print("  two independent searches give the same values bit for bit: "
          + ", ".join(f"{name} {values[name]:.6f} ({float(values[name]).hex()})" for name in PARAMETERS))
    print(f"    converged, {first['iterations']} iterations, {first['evaluations']} evaluations of at most "
          f"{SOLVER_OPTIONS['maxfev']}, objective {first['objective']:.3e}, no bound touched, "
          f"{first['seconds']:.1f} s and {second['seconds']:.1f} s")
    # A real tie: the next float64 number of each value has the same float32 bits, so the policies are the same and
    # the objective is the same bit for bit. Both points count as best, and the history must hold the one named.
    evaluate, trial, _ = make_objective(grid, noise)
    twin = {name: float(np.nextafter(value, np.inf)) for name, value in values.items()}
    check(all(twin[name] != values[name] and hex_bits(twin[name]) == hex_bits(values[name]) for name in PARAMETERS),
          "The twin point is not another float64 point with the same float32 bits.")
    same = evaluate([values[name] for name in PARAMETERS])
    tied = evaluate([twin[name] for name in PARAMETERS])
    check(same == tied == first["objective"], "Two float64 points with the same float32 bits gave other objectives.")
    longer = first["history"] + [trial[1]]
    check(longer[-1][1] == [twin[name] for name in PARAMETERS], "The history entry of the twin is wrong.")
    twin_record = dict(first, best_finite_point=twin, history=longer, evaluations=len(longer))
    check(not search_problems(twin_record) and not history_problems(twin_record), "A tied best point was refused.")
    check(not history_problems(first), f"The history of the real search does not fit: {history_problems(first)}.")
    check(search_problems(dict(first, best_finite_objective=first["objective"] * 0.5)),
          "A better unreturned objective was not refused.")
    elsewhere = {name: value + 1e-3 for name, value in values.items()}
    without_returned = [entry for entry in first["history"]
                        if entry[1] != [values[name] for name in PARAMETERS]]
    broken = [
        ("a best point that is not in the history", dict(twin_record, best_finite_point=elsewhere), "best entry"),
        ("another number of evaluations", dict(first, evaluations=first["evaluations"] - 1), "counts"),
        ("a best objective that is not the smallest", dict(first, best_finite_objective=first["objective"] * 2.0),
         "smallest"),
        ("a returned point that is not in the history",
         dict(first, history=without_returned, evaluations=len(without_returned)), "returned point"),
        ("no history", {key: value for key, value in first.items() if key != "history"}, "missing"),
    ]
    for label, record, match in broken:
        found = history_problems(record)
        check(any(match in problem for problem in found), f"{label}: the history check said {found}.")
    print("    two float64 points with the same float32 bits give the same objective bit for bit; a tied best point")
    print("    is accepted when the history holds it; a better objective that was not returned, a best or returned")
    print("    point that is not in the history, and a wrong number of evaluations are not")
    probe = dict(zip(PARAMETERS, PROBE_VALUES))
    print("    the earlier feasibility probe gave "
          + ", ".join(f"{name} {probe[name]}" for name in PARAMETERS))
    RESULTS["search"] = first


def test_check_on_new_policies():
    grid, noise, search = RESULTS["grid"], RESULTS["noise"], RESULTS["search"]
    values = search["parameters"]
    calibration = StartCalibration(*(values[name] for name in PARAMETERS))
    fingerprint = rng_fingerprint()
    measurement = measure_calibration(calibration, grid, noise)
    again = measure_calibration(calibration, grid, noise)
    check(rng_fingerprint() == fingerprint, "The measurements moved a global random generator.")
    check(canonical(measurement) == canonical(again), "Two measurements of the same calibration differ.")
    check_measurement(measurement, "the measurement")
    table = measurement["draw_sets"]["all_1024"]
    largest, within, confounds = summarise(measurement)
    # The tolerance verdict is an outcome, not a technical check. I check that it follows from the gaps.
    outside = [(arm, key) for arm in LATENT_ARMS for key in STATISTICS if abs(table[arm]["gaps"][key]) > TOLERANCE]
    check(within == (not outside) and len(confounds) == len(outside), "The verdict does not follow from the gaps.")
    for name, pairs in PAIRS.items():
        check(all(measurement["draw_sets"][name][arm]["pairs"] == pairs for arm in MEASURED_ARMS),
              f"The draw set {name} has a wrong number of pairs.")
    # The search saw exactly these 64 draws, so the objective must come back. On one runtime it is bit for bit.
    search_table = measurement["draw_sets"]["search_64"]
    check(search_objective(search_table) == search["objective"],
          "The 64 draw objective of the new policies is not the objective of the search.")
    check(search_table["A"]["statistics"] == search["target_search_64"], "The 64 draw target of Arm A differs.")
    check_search({key: value for key, value in search.items() if key != "history"}, values, measurement, "the search")
    print("  rebuilt B and D on all 1,024 draws (4,608,000 pairs per arm), largest gaps "
          + ", ".join(f"{arm} {largest[arm]:.6f}" for arm in ("B", "C", "D")) + f" (tolerance {TOLERANCE})")
    print_tables(measurement)
    print(f"    outcome: all 10 gaps within the tolerance {within}, {len(confounds)} confounds (a development result,")
    print("    not a technical check); the verdict follows from the gaps")
    # b_v stays +0.0, and Arm D keeps v = 0 exactly at q = 0.
    zero_rows = grid[:, 0] == 0.0
    for arm in LATENT_ARMS:
        policy = start_policies(arm)[0]
        apply_calibration(policy, arm, calibration)
        check(hex_bits(policy.action_net.bias.detach()[1].item()) == "0x00000000", f"Arm {arm}: b_v is not +0.0.")
        check(float32_bits(policy.action_net.bias.detach().numpy()).tolist()
              == float32_bits([values["b_u"], 0.0]).tolist(), f"Arm {arm}: the stored bias is not the calibration.")
        if arm == "D":
            with torch.no_grad():
                mean = gaussian_of(policy, grid).mean.numpy()
            check(np.all(mean[zero_rows, 1] == 0.0), "Arm D: the mean of v is not 0 at q = 0.")
    print("  b_v is +0.0 bit for bit in B and D, the stored bias is float32 (b_u, 0), and Arm D has v = 0 at q = 0;")
    print("    the 64 draw objective and Arm A target of the new policies are those of the search bit for bit")
    for arm in MEASURED_ARMS:
        row = table[arm]
        fixed = measurement["deterministic"][arm]
        print(f"    Arm {arm}: exact 0 {row['exact_zero'][0]:.6f}/{row['exact_zero'][1]:.6f}, exact h "
              f"{row['exact_h'][0]:.2e}/{row['exact_h'][1]:.2e}, near a bound {row['near_bound'][0]:.6f}/"
              f"{row['near_bound'][1]:.6f}, deterministic depth {fixed['mean'][0]:.4f}/{fixed['mean'][1]:.4f}")
    RESULTS["measurement"] = measurement


def test_sensitivity():
    measurement = RESULTS["measurement"]
    check(len(np.intersect1d(SEARCH_DRAWS, OTHER_DRAWS)) == 0, "The search draws and the other draws overlap.")
    check(np.array_equal(np.union1d(SEARCH_DRAWS, OTHER_DRAWS), np.arange(DRAWS)), "The draw sets miss a draw.")
    check(len(SEARCH_DRAWS) == 64 and len(OTHER_DRAWS) == 960, "The draw sets have wrong sizes.")
    check(not SEARCH_DRAWS.flags.writeable and not OTHER_DRAWS.flags.writeable, "A draw set can be changed.")
    tables = measurement["draw_sets"]
    shift = max(abs(tables["other_960"][arm]["gaps"][key] - tables["all_1024"][arm]["gaps"][key])
                for arm in LATENT_ARMS for key in STATISTICS)
    other = {arm: largest_gap(tables["other_960"], arm) for arm in LATENT_ARMS}
    search = {arm: largest_gap(tables["search_64"], arm) for arm in LATENT_ARMS}
    print("  the 960 draws without the search draws: largest gaps "
          + ", ".join(f"{arm} {other[arm]:.6f}" for arm in LATENT_ARMS)
          + "; on the 64 search draws " + ", ".join(f"{arm} {search[arm]:.6f}" for arm in LATENT_ARMS))
    print(f"    largest change of a gap from 1,024 to 960 draws {shift:.6f} (a diagnostic, not unseen data)")
    print_tables(measurement, ("other_960",))


def test_publication():
    search, measurement = RESULTS["search"], RESULTS["measurement"]
    use_git(fake_record())
    payload = build_payload(search, measurement, provenance_snapshot())
    text = payload_text(payload)
    check("\r" not in text and text.endswith("\n") and text.isascii(), "The file text is not ASCII with LF.")
    check(json.loads(text) == payload, "The file text does not read back as the payload.")
    check(payload["source_lf_sha256"] == source_hashes(), "The source hashes are not those of the files.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stage3_calibration.json"
        fingerprint = rng_fingerprint()
        published, replay = publish_calibration(payload, path)
        check(rng_fingerprint() == fingerprint, "The publication moved a global random generator.")
        check(folder_files(folder) == ["stage3_calibration.json"], "The publication left another file.")
        check(replay["same_runtime"] and replay["largest_difference"] <= REPLAY_TOLERANCE
              and replay["count_differences"] == 0, f"The replay differs by {replay['largest_difference']}.")
        expect_error(FileExistsError, publish_calibration, payload, path, match="never overwritten")
        # The link itself refuses a file that appears at the last moment, and its bytes stay.
        late = Path(folder) / "late.json"
        late.write_bytes(b"late\n")
        candidate = write_candidate(text, folder, "late.json")
        expect_error(FileExistsError, publish_file, candidate, late, match="never overwritten")
        check(late.read_bytes() == b"late\n", "An existing file was changed.")
        candidate.unlink()
        late.unlink()

        record = read_calibration(path)
        check(record.payload == payload and not record.source_changes, "The payload read back differs.")
        raw_sha256 = hashlib.sha256(text.encode("ascii")).hexdigest()
        check(record.raw_sha256 == raw_sha256 == record.lf_sha256 == record.calibration.source_sha256,
              "source_sha256 is not the raw SHA-256 of the LF file.")
        values = search["parameters"]
        calibration = record.calibration
        check([calibration.b_u, calibration.log_std_u, calibration.log_std_v] == [values[n] for n in PARAMETERS],
              "The values read back differ.")
        crlf = Path(folder) / "crlf.json"
        crlf.write_bytes(text.replace("\n", "\r\n").encode("ascii"))
        crlf_record = read_calibration(crlf)
        check(crlf_record.raw_sha256 != raw_sha256 and crlf_record.lf_sha256 == raw_sha256
              and crlf_record.payload == payload, "CRLF does not keep the LF hash and change the raw hash.")
        check(load_calibration(path, expected_sha256=raw_sha256) == calibration, "The anchored load failed.")
        check(load_calibration(crlf, expected_sha256=raw_sha256).source_sha256 == crlf_record.raw_sha256,
              "The anchored load of the CRLF checkout failed.")
        for wrong in ["0" * 64, crlf_record.raw_sha256]:
            expect_error(ValueError, load_calibration, path, expected_sha256=wrong, match="not the expected")
        for malformed in ["abc", raw_sha256.upper(), 5]:
            expect_error(ValueError, load_calibration, path, expected_sha256=malformed, match="not a lower case")
        expect_error(ValueError, frozen_calibration, None, match="needs the expected")
        print(f"  publish_calibration: payload {len(text):,} bytes (ASCII, LF), checked, replayed (difference "
              f"{replay['largest_difference']:.1e}, 0 counts),")
        print("    built for B and D, then linked; the candidate is gone;")
        print("    a second publication and a file that appears before the link are refused, with its bytes kept")
        print("  raw SHA-256 = LF SHA-256 = source_sha256 for the LF file; a CRLF copy keeps the LF SHA-256 and the")
        print("    payload but not the raw SHA-256; expected_sha256 accepts the frozen file and its CRLF checkout and")
        print("    refuses another hash or a malformed one; frozen_calibration needs the expected hash")

        bundles = {arm: build_arm(arm, factory.DEV_SEED, DEVELOPMENT_ROLE, calibration) for arm in LATENT_ARMS}
        for arm, bundle in bundles.items():
            policy = bundle.model.policy
            check(bundle.calibration_applied and bundle.calibration == calibration, f"Arm {arm} was not calibrated.")
            check([hex_bits(value) for value in policy.action_net.bias.detach().tolist()]
                  == [payload["float32_bits"]["b_u"], payload["float32_bits"]["b_v"]], f"Arm {arm}: wrong bias bits.")
            check([hex_bits(value) for value in policy.log_std.detach().tolist()]
                  == [payload["float32_bits"]["log_std_u"], payload["float32_bits"]["log_std_v"]],
                  f"Arm {arm}: wrong log_std bits.")
            bundle.env.close()
        for arm in LATENT_ARMS:
            check(check_calibration_request(arm, "stage3_training", calibration) == calibration,
                  f"A main run of Arm {arm} refuses the loaded calibration.")
        print(f"  build_arm takes it for B and D on the development seed {factory.DEV_SEED:,} with the bits of the")
        print("    file, and the main run request accepts it (no main seed is built here)")

        # A changed source file is reported, not refused by load_calibration, and it stops a publication.
        moved = resealed(payload, set_in(("source_lf_sha256", "src/arm_factory.py"), "0" * 64))
        changed_path = Path(folder) / "changed.json"
        changed_path.write_text(payload_text(moved), encoding="ascii", newline="\n")
        check(read_calibration(changed_path).source_changes == ("src/arm_factory.py",), "The change is not reported.")
        load_calibration(changed_path)
        target = Path(folder) / "changed_target.json"
        expect_error(RuntimeError, publish_calibration, moved, target, match="changed since")
        check(not target.exists() and folder_files(folder) == ["changed.json", "crlf.json", "stage3_calibration.json"],
              "A refused publication left a file.")
    print("  a recorded source hash that differs from the file is reported by read_calibration, load_calibration still")
    print("    works, and publish_calibration refuses it")
    restore_git()
    here = git_provenance()
    print(f"  git of this checkout: status {here['status']}, commit {here['commit']}, clean {here['clean']}"
          + (f", reason: {here['reason']}" if here["reason"] else ""))
    RESULTS["payload"] = payload
    RESULTS["text"] = text


def test_refusals():
    payload = RESULTS["payload"]
    text = RESULTS["text"]
    measurement = RESULTS["measurement"]
    old = payload["measurement"]["draw_sets"]["all_1024"]["B"]["statistics"]["mean_bid"]
    b_u = payload["calibration"]["b_u"]
    table = ("measurement", "draw_sets")
    gap_path = table + ("all_1024", "B", "gaps", "mean_bid")
    objective = payload["search"]["objective"]

    def both_objectives(value):
        def change(data):
            data["search"]["objective"] = value
            data["search"]["best_finite_objective"] = value
        return change

    def text_of(change):
        return payload_text(resealed(payload, change))

    def unbalanced(data):
        row = data["measurement"]["draw_sets"]["search_64"]["B"]
        row["counts"]["near_bound"][0] += 1
        row["near_bound"][0] = row["counts"]["near_bound"][0] / row["pairs"]

    cases = [
        ("a changed value", text.replace(repr(b_u), repr(b_u + 1e-3), 1), "does not match its SHA-256"),
        ("a changed value, resealed", text_of(set_in(("calibration", "b_u"), -2.5)), "float32 bits"),
        ("changed bits", text_of(set_in(("float32_bits", "log_std_v"), "0x3f000000")), "float32 bits"),
        ("b_v = 0.1", text_of(set_in(("calibration", "b_v"), 0.1)), "must be +0.0"),
        ("b_v = -0.0", text_of(set_in(("calibration", "b_v"), -0.0)), "must be +0.0"),
        ("b_v = 1e-50", text_of(set_in(("calibration", "b_v"), 1e-50)), "must be +0.0"),
        ("an int value", text_of(set_in(("calibration", "log_std_u"), 0)), "not a float"),
        ("another maxfev", text_of(set_in(("spec", "solver_options", "maxfev"), 601)), "another specification"),
        ("other noise seeds", text_of(set_in(("spec", "noise_seeds"), [23_001_000])), "another specification"),
        ("another schema", text_of(set_in(("schema",), "stage3_calibration_v1")), "schema"),
        ("an extra key", text_of(set_in(("note",), "x")), "needs exactly"),
        ("a missing key", text_of(lambda data: data.pop("confounds")), "needs exactly"),
        ("a gap that is not a difference", text_of(set_in(gap_path, payload["measurement"]["draw_sets"]["all_1024"]
                                                          ["B"]["gaps"]["mean_bid"] + 1e-9)), "not the difference"),
        ("a 960 gap that is not a difference", text_of(set_in(table + ("other_960", "D", "gaps", "sd_ask"), 0.5)),
         "not the difference"),
        ("a wrong verdict", text_of(set_in(("all_within_tolerance",), False)), "does not follow"),
        ("a missing draw set", text_of(lambda data: data["measurement"]["draw_sets"].pop("other_960")),
         "needs exactly"),
        ("wrong pairs", text_of(set_in(table + ("search_64", "C", "pairs"), 288_001)), "pairs"),
        ("a frequency of 1.5", text_of(set_in(table + ("all_1024", "A", "exact_zero"), [1.5, 0.0])),
         "finite float"),
        ("a negative sd", text_of(set_in(table + ("other_960", "A", "statistics", "sd_bid"), -0.1)), "finite float"),
        ("a correlation of 1.5", text_of(set_in(table + ("all_1024", "C", "statistics", "correlation"), 1.5)),
         "finite float"),
        ("a count without its frequency", text_of(set_in(table + ("all_1024", "A", "counts", "exact_h"), [99, 0])),
         "divided by the pairs"),
        ("a missing deterministic arm", text_of(lambda data: data["measurement"]["deterministic"].pop("C")),
         "needs exactly"),
        ("a deterministic min above the mean", text_of(set_in(("measurement", "deterministic", "B", "min"),
                                                              [4.0, 0.0])), "between"),
        ("a search that did not converge", text_of(set_in(("search", "converged"), False)), "did not converge"),
        ("a search with the status 1", text_of(set_in(("search", "status"), 1)), "did not converge"),
        ("a touched bound", text_of(set_in(("search", "touched_bounds"), ["b_u"])), "touched bounds"),
        ("601 evaluations", text_of(set_in(("search", "evaluations"), 601)), "evaluations"),
        ("0 evaluations", text_of(set_in(("search", "evaluations"), 0)), "evaluations"),
        ("an objective that is not the best", text_of(set_in(("search", "objective"), objective * 1.01)),
         "not the best finite objective"),
        ("a not best flag", text_of(set_in(("search", "result_is_best_finite_point"), False)), "best finite point"),
        ("another objective of the search", text_of(both_objectives(objective * 1.01)), "does not follow"),
        ("other search parameters", text_of(set_in(("search", "parameters", "b_u"), b_u + 1e-3)),
         "not the parameters of the search"),
        ("another Arm A target", text_of(set_in(("search", "target_search_64", "mean_bid"), 0.5)), "Arm A target"),
        ("a missing search field", text_of(lambda data: data["search"].pop("seconds")), "needs exactly"),
        ("a missing runtime field", text_of(lambda data: data["runtime"]["fingerprint"].pop("gym")),
         "needs exactly"),
        ("a missing source file", text_of(lambda data: data["source_lf_sha256"].pop("requirements.txt")),
         "needs exactly"),
        ("a source hash that is no hash", text_of(set_in(("source_lf_sha256", "requirements.txt"), "x")),
         "not a SHA-256"),
        ("a wrong commit", text_of(set_in(("git", "commit"), "abc")), "git record"),
        ("a wrong time", text_of(set_in(("created_utc",), "yesterday")), "UTC time"),
        ("an impossible time", text_of(set_in(("created_utc",), "2026-99-99T88:99:98Z")), "UTC time"),
        ("a time without zero padding", text_of(set_in(("created_utc",), "2026-1-2T03:04:05Z")), "UTC time"),
        ("git clean as an int", text_of(set_in(("git", "clean"), 1)), "git record"),
        ("git clean without status ok", text_of(set_in(("git",), git_record("error", None, True, "x"))),
         "git record"),
        ("git status ok without a commit", text_of(set_in(("git",), git_record("ok", None, True, None))),
         "git record"),
        ("git status unknown", text_of(set_in(("git", "status"), "fine")), "git record"),
        ("torch threads as a string", text_of(set_in(("runtime", "fingerprint", "torch_threads"), "1")),
         "must be an int"),
        ("torch threads as a bool", text_of(set_in(("runtime", "fingerprint", "torch_threads"), True)),
         "must be an int"),
        ("interop threads as a float", text_of(set_in(("runtime", "fingerprint", "torch_interop_threads"), 1.0)),
         "must be an int"),
        ("a version that is not a string", text_of(set_in(("runtime", "fingerprint", "numpy"), 1.23)),
         "must be a string"),
        ("sd_bid = 0", text_of(set_in(table + ("other_960", "A", "statistics", "sd_bid"), 0.0)), "above 0"),
        ("sd_ask = 0", text_of(set_in(table + ("all_1024", "D", "statistics", "sd_ask"), 0.0)), "above 0"),
        ("counts that do not add up", text_of(unbalanced), "do not add up"),
        ("a best finite point outside the bounds", text_of(set_in(("search", "best_finite_point", "b_u"), 999.0)),
         "best finite point is outside its bounds"),
        ("NaN", text.replace(repr(old), "NaN", 1), "strict JSON"),
        ("Infinity", text.replace(repr(old), "Infinity", 1), "strict JSON"),
        ("a duplicate key", text.replace('"schema":', '"schema": "x",\n "schema":', 1), "duplicate key"),
        ("a list", "[]\n", "needs exactly"),
        ("non ASCII", text.replace('"schema"', '"sch\u00e9ma"', 1), "not ASCII"),
    ]
    # A real bound hit: the values, their bits and the record all at b_u = -8.
    cases.append(("a result at the bound of b_u", text_of(at_bound), "touches the bounds"))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stage3_calibration.json"
        for label, changed, match in cases:
            path.write_bytes(changed.encode("utf-8"))
            error_type = TypeError if match == "not a float" else ValueError
            try:
                expect_error(error_type, load_calibration, path, match=match)
            except AssertionError as error:
                raise AssertionError(f"{label}: {error}") from error
    print(f"  refused {len(cases)} changed files: values, bits, b_v (0.1, -0.0, 1e-50), types, specification,")
    print("    schema, keys, gaps of every draw set, verdict, pairs, frequencies, sd, correlation, counts,")
    print("    deterministic depths, an unsuccessful or inconsistent search (convergence, status, bounds, evaluations,")
    print("    objective, best flag, best point outside its bounds, parameters, target, a real bound hit), a zero sd,")
    print("    counts of the draw sets that do not add up, runtime types (str or bool for an int), git records,")
    print("    impossible or unpadded times, source records, NaN, Infinity, duplicate keys and non ASCII")

    # Non-finite values never reach a payload or a policy.
    for bad in [float("nan"), float("inf"), 1e39]:
        broken = dict(RESULTS["search"], parameters=dict(RESULTS["search"]["parameters"], b_u=bad))
        expect_error(ValueError, build_payload, broken, measurement, provenance_snapshot(), match="not finite")
        expect_error(ValueError, measure_calibration, StartCalibration(bad, 0.0, 0.0), RESULTS["grid"],
                     RESULTS["noise"], match="not finite")
    expect_error(ValueError, measure_calibration, StartCalibration(-2.8, 0.0, 100.0), RESULTS["grid"],
                 RESULTS["noise"], match="cannot be used")
    expect_error(ValueError, apply_calibration, start_policies("A")[0], "A", StartCalibration(*PROBE_VALUES),
                 match="refuses")
    expect_error(ValueError, apply_calibration, start_policies("C")[0], "C", StartCalibration(*PROBE_VALUES),
                 match="refuses")
    print("  refused: NaN, infinite and float32 overflowing values, an unusable log_std, and a calibration of A or C")

    # Pooled statistics refuse bad input.
    pooled = PooledQuotes()
    expect_error(ValueError, pooled.statistics, match="No quote pairs")
    for bad, match in [(np.zeros((4, 3), dtype=np.float32), "pairs"), (np.zeros((0, 2), dtype=np.float32), "pairs"),
                       (np.full((4, 2), np.nan, dtype=np.float32), "finite"),
                       (np.full((4, 2), 5.0, dtype=np.float32), "finite"),
                       (np.full((4, 2), -0.5, dtype=np.float32), "finite"), (np.zeros((4, 2)), "finite")]:
        expect_error(ValueError, pooled.add, bad, match=match)
    pooled.add(np.full((4, 2), 0.5, dtype=np.float32))
    expect_error(FloatingPointError, pooled.statistics, match="standard deviation is 0")
    print("  PooledQuotes refuses no pairs, wrong shapes, NaN, depths outside [0, h], float64 and a zero sd")


def test_outcomes():
    grid, noise, search, payload = RESULTS["grid"], RESULTS["noise"], RESULTS["search"], RESULTS["payload"]
    # An honest miss: a start far from the target, with a search record that fits it.
    use_git(fake_record())
    far_values = dict(zip(PARAMETERS, FAR_VALUES))
    far = measure_calibration(StartCalibration(*FAR_VALUES), grid, noise)
    largest, within, confounds = summarise(far)
    check(not within and confounds, "A start far from the target passed the tolerance.")
    stale = dict(search, parameters=dict(far_values))
    expect_error(ValueError, build_payload, stale, far, provenance_snapshot(), match="does not follow")
    far_payload = build_payload(coherent_search(search, far_values, far), far, provenance_snapshot())
    check(far_payload["all_within_tolerance"] is False and far_payload["confounds"] == confounds,
          "The payload of a missed tolerance does not say so.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "far.json"
        expect_error(ConfoundsNotAccepted, publish_calibration, far_payload, path, match="--accept-confounds")
        check(folder_files(folder) == [], "A refused honest miss left a file.")
        published, _ = publish_calibration(far_payload, path, accept_confounds=True)
        check(published.payload["all_within_tolerance"] is False and published.payload["confounds"] == confounds,
              "The missed tolerance was lost.")
        calibration = load_calibration(path, expected_sha256=published.raw_sha256)
        for arm in LATENT_ARMS:
            bundle = build_arm(arm, factory.DEV_SEED, DEVELOPMENT_ROLE, calibration)
            check(bundle.calibration_applied, f"Arm {arm} refused the honest miss.")
            bundle.env.close()
            check(check_calibration_request(arm, "stage3_training", calibration) == calibration,
                  f"A main run of Arm {arm} refuses the honest miss.")
        claim = Path(folder) / "claim.json"
        claim.write_text(payload_text(resealed(far_payload, set_in(("all_within_tolerance",), True))),
                         encoding="ascii", newline="\n")
        expect_error(ValueError, load_calibration, claim, match="does not follow")
    print(f"  honest miss b_u = -1, log_std = (0, 0) (largest gap B {largest['B']:.3f}, D {largest['D']:.3f}, "
          f"{len(confounds)} confounds):")
    print("    a stale search record is refused; with a fitting record the file is technically valid, is not published")
    print("    without --accept-confounds, is published with it; the file keeps its confounds, and load_calibration")
    print("    returns the values to build B and D;")
    print("    a file that claims a pass is refused")

    # Technical failures are never published, also with accept_confounds.
    def move_statistic(data):
        cell = data["measurement"]["draw_sets"]["all_1024"]
        cell["B"]["statistics"]["mean_bid"] += 1e-6
        cell["B"]["gaps"]["mean_bid"] = cell["B"]["statistics"]["mean_bid"] - cell["A"]["statistics"]["mean_bid"]
        data["max_abs_gap"] = summarise(data["measurement"])[0]

    failures = [
        ("no convergence", resealed(payload, set_in(("search", "converged"), False)), ValueError, "did not converge"),
        ("a bound hit", resealed(payload, at_bound), ValueError, "touches the bounds"),
        ("a NaN value", dict(payload, calibration=dict(payload["calibration"], b_u=float("nan"))), ValueError,
         "Out of range"),
        ("a changed search objective", resealed(payload, set_in(("search", "objective"), 0.5)), ValueError,
         "not the best finite objective"),
        ("a replay mismatch", resealed(payload, move_statistic), ValueError, "on the same runtime"),
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stage3_calibration.json"
        for label, broken, error_type, match in failures:
            try:
                expect_error(error_type, publish_calibration, broken, path, accept_confounds=True, match=match)
            except AssertionError as error:
                raise AssertionError(f"{label}: {error}") from error
            check(folder_files(folder) == [], f"{label}: a refused publication left a file.")
        # A failing build of Arm D, after the replay passed, also leaves nothing.
        original = globals()["build_arm"]

        def failing_build(arm, *arguments, **keywords):
            if arm == "D":
                raise RuntimeError("the build of Arm D failed on purpose")
            return original(arm, *arguments, **keywords)

        globals()["build_arm"] = failing_build
        try:
            fingerprint = rng_fingerprint()
            expect_error(RuntimeError, publish_calibration, payload, path, accept_confounds=True, match="on purpose")
            check(rng_fingerprint() == fingerprint, "The failed build moved a global random generator.")
        finally:
            globals()["build_arm"] = original
        check(folder_files(folder) == [], "A failed build of Arm D left a file.")
    print("  refused with --accept-confounds too, and nothing left behind: " + ", ".join(f[0] for f in failures[:3]))
    print("    " + ", ".join(f[0] for f in failures[3:]) + ", and a build of Arm D that fails after the replay")

    # A failed search is diagnosed before anything is measured.
    saved = globals()["fit_calibration"], globals()["measure_calibration"]

    def failed_search(grid, noise):
        return dict(search, converged=False, status=2, message="Maximum number of function evaluations exceeded.")

    def no_measurement(*arguments):
        raise AssertionError("A failed search was measured.")

    globals()["fit_calibration"], globals()["measure_calibration"] = failed_search, no_measurement
    try:
        expect_error(RuntimeError, run_calibration, match="nothing is measured")
    finally:
        globals()["fit_calibration"], globals()["measure_calibration"] = saved
    print("  run_calibration stops on a failed search before the measurement")

    restore_git()

    # The write mode.
    found = runtime_info()["fingerprint"]
    problems = write_runtime_problems()
    fake = dict(found, system="Windows", torch="2.0.0", numpy="1.26.0", torch_threads=2,
                thread_variables={variable: "4" for variable in THREAD_VARIABLES})
    check(len(write_runtime_problems(fake)) == 6, f"The pins missed a problem: {write_runtime_problems(fake)}.")
    check(write_runtime_problems(dict(found, system="Windows")) == [], "The pinned runtime of this test is refused.")
    try:
        laptop = check_laptop_start()
        laptop_note = f"this machine builds the laptop step 0 policy {laptop[:16]}..."
    except RuntimeError as error:
        check("laptop" in str(error), f"The laptop check failed for another reason: {error}")
        laptop_note = "the laptop step 0 check refuses this machine"
    if platform.system() == "Windows":
        print(f"  this is Windows, and {laptop_note};")
        print("    Windows and the step 0 policy hash are necessary for the write mode, and freezing still depends on")
        print("    the git and runtime checks")
    else:
        expect_error(RuntimeError, check_write_runtime, match="Windows laptop only")
        check(problems == [f"the frozen calibration is written on the Windows laptop only, not on {platform.system()}"],
              f"Other problems than the system: {problems}.")
        print(f"  the write mode refuses to run on {platform.system()} (all versions, threads and variables are the")
        print(f"    pinned ones); {laptop_note};")
        print("    a wrong torch, numpy, thread count and thread variables give 6 problems")


def real_git_note():
    """Runs git_provenance against a real temporary repository, if the git program works on temporary folders here.
    The scripted answers of test_provenance cover the logic. This only shows that the real program agrees."""
    executable = shutil.which("git")
    if executable is None:
        return "no git program here, so the real repository check is skipped"
    names = {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.com",
             "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.com"}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)

        def git(*arguments):
            return subprocess.run([executable, "-C", folder, "-c", "commit.gpgsign=false", *arguments],
                                  capture_output=True, text=True, check=True, env=dict(os.environ, **names)).stdout

        for name in SOURCE_FILES:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text("text of " + name + "\n", encoding="ascii", newline="\n")
        outside = git_provenance(root)
        if outside["status"] != "error":
            return f"the temporary folder is inside a repository ({outside['status']}), so the real check is skipped"
        check("exited with" in outside["reason"] and "not found" not in outside["reason"],
              f"A folder that is no repository gave the reason {outside['reason']!r}.")
        try:
            git("init", "-q")
            git("add", "--all")
            git("commit", "-q", "-m", "test")
            first = git_provenance(root)
        except (OSError, subprocess.SubprocessError) as error:
            return f"git could not make a temporary repository here ({type(error).__name__}), so it is skipped"
        if first["status"] != "ok":
            return f"git refuses the temporary repository here ({first['reason']}), so the real check is skipped"
        check(first["clean"] is True and first["commit"] == git("rev-parse", "HEAD").strip(),
              f"A committed temporary repository gave {first}.")
        changed = root / SOURCE_FILES[1]
        original = changed.read_bytes()
        changed.write_bytes(original + b"more\n")
        check(git_provenance(root)["clean"] is False, "A changed source file did not make the record dirty.")
        changed.write_bytes(original)
        check(git_provenance(root)["clean"] is True, "A restored source file did not make the record clean.")
        git("rm", "-q", "--cached", "--", SOURCE_FILES[2])
        check(git_provenance(root)["clean"] is False, "An untracked source file did not make the record dirty.")
        # The file is taken out of HEAD and ignored, so status shows nothing, even with all untracked files.
        git("commit", "-q", "-m", "remove one source file")
        (root / ".git" / "info" / "exclude").write_text(SOURCE_FILES[2] + "\n", encoding="ascii", newline="\n")
        hidden = git("status", "--porcelain", "--untracked-files=all", "--", *SOURCE_FILES)
        check(hidden.strip() == "", f"The ignored source file still shows in git status: {hidden!r}.")
        ignored = git_provenance(root)
        check(ignored["status"] == "ok" and ignored["clean"] is False and SOURCE_FILES[2] in (ignored["reason"] or ""),
              f"An ignored source file that is not in HEAD gave {ignored}.")
        git("add", "-f", "--", SOURCE_FILES[2])
        git("commit", "-q", "-m", "commit it again")
        (root / ".git" / "info" / "exclude").unlink()
        check(git_provenance(root)["clean"] is True, "The repository is not clean again after the file came back.")
        # A local setting that hides untracked files must not hide an untracked source file.
        git("config", "status.showUntrackedFiles", "no")
        git("rm", "-q", "--cached", "--", SOURCE_FILES[3])
        shown = git("status", "--porcelain", "--", *SOURCE_FILES)
        untracked = git_provenance(root)
        check(untracked["status"] == "ok" and untracked["clean"] is False,
              f"With status.showUntrackedFiles=no an untracked source file gave {untracked} (plain status {shown!r}).")
    return ("the real git program agrees on a temporary repository (outside, clean, changed, restored, untracked, "
            "ignored and not in HEAD, untracked with status.showUntrackedFiles=no)")


def test_provenance():
    search, measurement, payload = RESULTS["search"], RESULTS["measurement"], RESULTS["payload"]
    ok = fake_record()

    # 1. The three states of git, with scripted answers.
    missing = git_provenance(ROOT, git_absent, scripted_git())
    check(missing["status"] == "missing" and missing["clean"] is None and "not found" in missing["reason"],
          f"A missing git program was recorded as {missing}.")
    check_git_record(missing, "the missing record")
    failures = [
        ("rev-parse exit 128", scripted_git(rev=(128, "", "fatal: detected dubious ownership in repository\n")),
         "git rev-parse exited with 128", "dubious ownership", 1),
        ("rev-parse junk", scripted_git(rev=(0, "not a commit\n", "")), "not a commit", "git rev-parse HEAD", 1),
        ("rev-parse timeout", scripted_git(rev=subprocess.TimeoutExpired("git", 60)), "git rev-parse timed out",
         "60 s", 1),
        ("rev-parse OSError", scripted_git(rev=OSError("gone")), "could not run", "OSError", 1),
        ("status exit 1", scripted_git(status=(1, "", "fatal: index file corrupt\n")), "git status exited with 1",
         "index file corrupt", 2),
        ("status timeout", scripted_git(status=subprocess.TimeoutExpired("git", 60)), "git status timed out",
         "60 s", 2),
        ("ls-tree exit 128", scripted_git(tree=(128, "", "fatal: not a tree object\n")), "git ls-tree exited with 128",
         "not a tree object", 3),
        ("ls-tree timeout", scripted_git(tree=subprocess.TimeoutExpired("git", 60)), "git ls-tree timed out",
         "60 s", 3),
        ("ls-tree OSError", scripted_git(tree=OSError("gone")), "git ls-tree could not run", "OSError", 3),
    ]
    for label, run, first, second, calls in failures:
        found = git_provenance(ROOT, git_found, run)
        check(found["status"] == "error" and found["clean"] is None and first in found["reason"]
              and second in found["reason"] and "program was not found" not in found["reason"],
              f"{label}: the record is {found}.")
        check(not label.startswith("ls-tree") or found["commit"] is None,
              f"{label}: a failed ls-tree kept a commit: {found}.")
        check(len(run.calls) == calls, f"{label}: git was called {len(run.calls)} times, not {calls}.")
        check_git_record(found, label)
    states = [("a modified source file", " M src/arm_factory.py\n", False), ("an untracked source file",
              "?? src/calibration.py\n", False), ("a deleted source file", " D requirements.txt\n", False),
              ("committed source files", "", True)]
    for label, output, clean in states:
        run = scripted_git(status=(0, output, ""))
        found = git_provenance(ROOT, git_found, run)
        check(found == git_record("ok", FAKE_COMMIT, clean, None), f"{label}: the record is {found}.")
        check(run.calls[0][3:] == ["rev-parse", "HEAD"], "The first command is not rev-parse HEAD.")
        check(run.calls[1][3:] == ["status", "--porcelain", "--untracked-files=all", "--", *SOURCE_FILES],
              f"The status command is {run.calls[1][3:]}, not --porcelain --untracked-files=all with the sources.")
        check(len(run.calls) == 3 and run.calls[2][3:] == ["ls-tree", "-r", "--name-only", "-z", FAKE_COMMIT, "--",
                                                          *SOURCE_FILES],
              f"The third command is not ls-tree -r --name-only -z of the commit with the sources: {run.calls}.")
        check(all(options.get("env", {}).get("GIT_OPTIONAL_LOCKS") == "0" for options in run.options),
              "A git command was run without GIT_OPTIONAL_LOCKS=0.")
        check_git_record(found, label)
    # status shows nothing, but HEAD does not hold src/calibration.py (for example an ignored untracked file).
    without = "\0".join(name for name in SOURCE_FILES if name != "src/calibration.py") + "\0"
    run = scripted_git(tree=(0, without, ""))
    not_committed = git_provenance(ROOT, git_found, run)
    check(not_committed["status"] == "ok" and not_committed["clean"] is False
          and not_committed["reason"] == "not committed in HEAD: src/calibration.py",
          f"A source file missing from HEAD gave {not_committed}.")
    check_git_record(not_committed, "a source file missing from HEAD")
    for bad in [git_record("ok", FAKE_COMMIT, True, "not committed in HEAD: src/calibration.py"),
                git_record("ok", FAKE_COMMIT, False, "")]:
        expect_error(ValueError, check_git_record, bad, "a bad ok record", match="not valid")
    note = real_git_note()
    print("  git_provenance: missing (no program), error (rev-parse exit 128 with dubious ownership, junk output,")
    print("    timeout, OSError; status exit 1, timeout; ls-tree exit 128, timeout, OSError; the reason is never")
    print("    'not found' when git exists), ok with clean False (modified, untracked, deleted, or not in HEAD while")
    print("    status is empty) and clean True; status asks for all untracked files, git runs without optional locks,")
    print("    and every record passes the schema check")
    print("    " + note)

    # 2. The snapshot goes into the payload as it is, and the payload needs the records to be valid.
    other = fake_record(commit="c" * 40)
    snapshot = {"git": other, "source_lf_sha256": source_hashes()}
    made = build_payload(search, measurement, snapshot)
    check(made["git"] == other and made["source_lf_sha256"] == snapshot["source_lf_sha256"],
          "The payload does not hold the snapshot taken before the fit.")
    for label, record in [("missing", fake_record("missing")), ("error", fake_record("error")),
                          ("dirty", fake_record(clean=False))]:
        recorded = build_payload(search, measurement, {"git": record, "source_lf_sha256": source_hashes()})
        check(recorded["git"] == record, f"A {label} git record was not kept by a read-only measurement.")
    expect_error(ValueError, build_payload, dict(search, evaluations=search["evaluations"] - 1), measurement,
                 snapshot, match="history")
    expect_error(ValueError, build_payload, dict(search, history=search["history"][:-1]), measurement, snapshot,
                 match="history")
    print("  build_payload keeps the snapshot of the start and any git state (missing, error, dirty), and refuses a")
    print("    search record that does not fit its history (evaluations, returned point)")

    # 3. The gates of the freeze.
    for label, record, match in [("missing", fake_record("missing"), "git is missing"),
                                 ("error", fake_record("error"), "git failed"),
                                 ("dirty", fake_record(clean=False), "uncommitted or untracked")]:
        found = write_git_problems(record)
        check(len(found) == 1 and match in found[0], f"{label}: the freeze problems are {found}.")
        with patched(write_runtime_problems=lambda found=None: [], check_laptop_start=lambda: "0" * 64,
                     git_provenance=constant_git(record)):
            expect_error(RuntimeError, check_write_runtime, match=match)
    check(write_git_problems(ok) == [], "A committed and clean git state was refused.")
    check(write_git_problems(not_committed) == ["a source file has uncommitted or untracked changes (not committed "
                                                "in HEAD: src/calibration.py), and the frozen file needs committed "
                                                "code"],
          f"A source file missing from HEAD gave {write_git_problems(not_committed)}.")
    with patched(write_runtime_problems=lambda found=None: [], check_laptop_start=lambda: "0" * 64,
                 git_provenance=constant_git(not_committed)):
        expect_error(RuntimeError, check_write_runtime, match="not committed in HEAD: src/calibration.py")
    with patched(write_runtime_problems=lambda found=None: [], check_laptop_start=lambda: "0" * 64,
                 git_provenance=constant_git(ok)):
        laptop, start = check_write_runtime()
    check(laptop == "0" * 64 and start["git"] == ok and start["source_lf_sha256"] == source_hashes(),
          "check_write_runtime did not return the snapshot of a clean state.")
    print("  the write mode stops on missing git, failed git, a dirty source file and a source file that is not in")
    print("    HEAD, and returns the snapshot of the start for a clean one")

    def quick_replay(path, require_same_runtime=False):
        return {"same_runtime": True, "largest_difference": 0.0, "count_differences": 0}

    def no_handoff(record, seed=None):
        return None

    quick = {"replay_calibration": quick_replay, "check_handoff": no_handoff}
    state = {"changed": False}
    real_changes = source_changes

    def edit_during_checks(path, require_same_runtime=False):
        state["changed"] = True
        return quick_replay(path)

    def moving_git(*arguments, **keywords):
        return fake_record(commit="b" * 40) if state["changed"] else dict(ok)

    def moving_changes(recorded):
        return ("src/arm_factory.py",) if state["changed"] else real_changes(recorded)

    def tamper(path, require_same_runtime=False):
        Path(path).write_bytes(Path(path).read_bytes() + b" ")
        return quick_replay(path)

    def appear(path, require_same_runtime=False):
        target_file.write_bytes(b"late\n")
        return quick_replay(path)

    with tempfile.TemporaryDirectory() as folder:
        target_file = Path(folder) / "stage3_calibration.json"
        expected = hashlib.sha256(payload_text(payload).encode("ascii")).hexdigest()

        def refused(label, changed, replacements, error_type, match):
            state["changed"] = False
            with patched(**replacements):
                expect_error(error_type, publish_calibration, changed, target_file, match=match)
            check(not target_file.exists() and folder_files(folder) == [], f"{label}: a file is left behind.")

        for label, record, match in [("missing", fake_record("missing"), "git is missing"),
                                     ("error", fake_record("error"), "git failed"),
                                     ("dirty", fake_record(clean=False), "uncommitted or untracked")]:
            sealed = resealed(payload, set_in(("git",), record))
            refused(f"the payload has git {label}", sealed, dict(git_provenance=constant_git(ok), **quick),
                    RuntimeError, match)
            refused(f"git is {label} when publishing", payload, dict(git_provenance=constant_git(record), **quick),
                    RuntimeError, match)
        refused("a source file is not in HEAD", resealed(payload, set_in(("git",), not_committed)),
                dict(git_provenance=constant_git(ok), **quick), RuntimeError, "not committed in HEAD")
        refused("a source file is not in HEAD when publishing", payload,
                dict(git_provenance=constant_git(not_committed), **quick), RuntimeError, "not committed in HEAD")
        refused("HEAD moves during the checks", payload,
                dict(git_provenance=moving_git, replay_calibration=edit_during_checks, check_handoff=no_handoff),
                RuntimeError, "HEAD moved")
        refused("a source file changes during the checks", payload,
                dict(git_provenance=constant_git(ok), source_changes=moving_changes,
                     replay_calibration=edit_during_checks, check_handoff=no_handoff),
                RuntimeError, "changed since")
        refused("the candidate changes during the checks", payload,
                dict(git_provenance=constant_git(ok), replay_calibration=tamper, check_handoff=no_handoff),
                RuntimeError, "changed after it was checked")
        print("  publication is refused before the link, and no target is created, on: git missing, failed,")
        print("    dirty or with a source file not in HEAD (in the payload and at publication), a moved HEAD, a")
        print("    changed source file and a changed")
        print("    candidate (the last three during the replay and the build check)")

        # A file that appears at the last moment is not replaced, and the candidate is removed.
        state["changed"] = False
        with patched(git_provenance=constant_git(ok), replay_calibration=appear, check_handoff=no_handoff):
            expect_error(FileExistsError, publish_calibration, payload, target_file, match="never overwritten")
        check(target_file.read_bytes() == b"late\n" and folder_files(folder) == [target_file.name],
              "A file that appeared at the last moment was changed, or the candidate was left.")
        target_file.unlink()

        # After the link: the target exists, the error names it and its hash, and it is never deleted.
        def failing_cleanup(candidate, quiet=False):
            if not quiet:
                raise OSError("the cleanup failed on purpose")

        real_read = read_calibration

        def failing_read(path=CONFIG_PATH):
            if Path(path) == target_file:
                raise OSError("the read back failed on purpose")
            return real_read(path)

        for label, replacements in [("cleanup", {"remove_candidate": failing_cleanup}),
                                    ("read back", {"read_calibration": failing_read})]:
            with patched(git_provenance=constant_git(ok), **quick, **replacements):
                error = expect_error(PublishedCalibrationError, publish_calibration, payload, target_file,
                                     match="WAS PUBLISHED")
            check(str(target_file) in str(error) and expected in str(error) and "on purpose" in str(error)
                  and "not deleted or changed" in str(error), f"The {label} error does not name the file: {error}")
            check(target_file.read_bytes() == payload_text(payload).encode("ascii"),
                  f"The published file changed after the failed {label}.")
            for leftover in Path(folder).glob("*.candidate"):
                leftover.unlink()
            target_file.unlink()
        print("  after the link the target stays: a failing cleanup and a failing read back raise")
        print("    PublishedCalibrationError with the path and the expected SHA-256, and the file keeps its bytes")

        with patched(git_provenance=constant_git(ok), **quick):
            published, _ = publish_calibration(payload, target_file)
        check(published.raw_sha256 == expected and folder_files(folder) == [target_file.name],
              "A publication with every check passing failed.")
        print("  a publication with every check passing links the file and leaves nothing else")


def main():
    version = stable_baselines3.__version__
    check(version == PINNED["stable_baselines3"], f"These tests are written for stable-baselines3 1.6.2, "
          f"not {version}.")
    check(scipy.__version__ == PINNED["scipy"], f"These tests need scipy 1.15.3, not {scipy.__version__}.")
    configure_torch_threads()
    print(f"stable-baselines3 {version}, scipy {scipy.__version__}, torch {torch.__version__}, numpy "
          f"{np.__version__}, gym {gym.__version__}, Python {platform.python_version()} on {platform.system()}")
    print(f"thread variables {[os.environ.get(variable) for variable in THREAD_VARIABLES]}, "
          f"{os.cpu_count()} logical CPUs, torch threads {torch.get_num_threads()}")
    before = guarded_state()
    frozen = CONFIG_PATH.read_bytes() if CONFIG_PATH.is_file() else None
    tests = [
        ("Test 1: seeds, grid, noise, draw sets and start policies", test_inputs),
        ("Test 2: two independent Nelder-Mead searches on the 64 search draws", test_search),
        ("Test 3: the check on rebuilt policies with all 1,024 draws", test_check_on_new_policies),
        ("Test 4: the 960 draw sensitivity diagnostic", test_sensitivity),
        ("Test 5: publication in a temporary folder, hashes, load_calibration and build_arm", test_publication),
        ("Test 6: refused files and values", test_refusals),
        ("Test 7: honest miss, technical failures and the write mode", test_outcomes),
        ("Test 8: git records, the freeze gates and the checks right before the link", test_provenance),
    ]
    start = time.perf_counter()
    for name, test in tests:
        print(name)
        test_start = time.perf_counter()
        test()
        print(f"  passed ({time.perf_counter() - test_start:.1f} s)")
    check(guarded_state() == before, "The tests changed configs or a bytecode folder.")
    check((CONFIG_PATH.read_bytes() if CONFIG_PATH.is_file() else None) == frozen, "The tests changed the frozen file.")
    print("configs and the bytecode folders are unchanged"
          + (" (the frozen file is there and kept its bytes)" if frozen is not None else ""))
    search = RESULTS["search"]
    print("fitted values: " + ", ".join(f"{name} {float(search['parameters'][name]).hex()}" for name in PARAMETERS))
    print(f"result fingerprint {result_fingerprint(search, RESULTS['measurement'])}")
    print(f"All calibration tests passed in {time.perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    SCRIPT = Path(__file__).resolve()
    if Path(factory.__file__).resolve().parent != SCRIPT.parent:
        raise RuntimeError(f"src.arm_factory was imported from {factory.__file__}, not from {SCRIPT.parent}.")
    parser = argparse.ArgumentParser(description="Calibration of the matched start of Arms B and D.")
    parser.add_argument("--write-config", action="store_true",
                        help="fit on this machine and write configs/stage3_calibration.json (Windows laptop only)")
    parser.add_argument("--accept-confounds", action="store_true",
                        help="with --write-config: freeze a calibration that misses the tolerance as a confound")
    arguments = parser.parse_args()
    if arguments.accept_confounds and not arguments.write_config:
        parser.error("--accept-confounds only works with --write-config")
    if arguments.write_config:
        write_frozen_config(arguments.accept_confounds)
    else:
        main()
