# Stage 3 gate: one command that checks the whole Stage 3 start before the long runs. Run it from the repo root:
#   python -B scripts/check_stage3.py --fast       the cheap contract checks, the frozen calibration, the 4 arms, a
#                                                  short guarded training smoke run of every arm and a time projection
#   python -B scripts/check_stage3.py              --fast plus the 100,000 step parity of Arm A with Stage 2
#   python -B scripts/check_stage3.py --all        the default plus the market path and random draw checks across the
#                                                  arms, save and reload, guarded training after a reload, chunked
#                                                  training of all 4 arms and the calibration replay
#   python -B scripts/check_stage3.py --require-laptop-hashes    on the laptop: the pinned runtime and the recorded
#                                                  Stage 2 hashes are required
#   python -B scripts/check_stage3.py --write-receipt [PATH]     also write one JSON receipt of the run
#
# Read-only. Without --write-receipt this script writes nothing into configs/, results/ or __pycache__. It sets
# sys.dont_write_bytecode and PYTHONDONTWRITEBYTECODE before it imports anything of the repo, its temporary files live
# in tempfile folders that are removed, and the last check compares the state before the imports with the state after
# the run. What this proves: every file in configs/ and in the bytecode folders keeps its SHA-256, and every file in
# results/ keeps its path, size and modification time. It does not see a file that is created and removed in between.
#
# Seeds. A market is only built on the development seeds 20,000,000 and 21,000,000 and on the Stage 2 parity seed
# 1000, always through build(). The offline calibration helpers use their registered calibration seeds (policies and
# noise tables, no market), and a few unit tests use small local generator seeds. Every seed is recorded under its
# category in the receipt. The main seeds 6000..15000, the extension seeds and every test seed are never used, and the
# last check looks up the registry role of each seed that was used.
#
# Receipt. "passed" says that every selected check passed and none was skipped. "production_authorised" is true only
# if, in addition, the mode is all, --require-laptop-hashes was given, the 17 checks of --all ran once each and
# passed, the pinned runtime matches, mbt_gym was at the full pinned commit with a clean working tree both at the start
# and at the end of the run, the frozen calibration file is the pinned one, the required files had the same hashes
# before and after the checks (the first hashes are taken before the repo modules are imported), and git has the
# same HEAD at the start and at the end and shows the required files as committed and unchanged. A laptop run
# before Commit 5 can pass every check and still report production_authorised false. The receipt is written as a
# new file and never over an existing one: the text goes into a temporary file next to the target, which is linked
# under its final name with os.link (the pattern of src/calibration.py). A failed run writes a receipt as well.
#
# Chunks. One rollout of Stage 3 is 1000 environments x 100 steps = 100,000 steps, so learn_checked takes whole
# multiples of 100,000. A chunk test with 2048 + 2048 against 4096 steps is not possible. SB3 itself rounds every
# call of learn up to a full rollout, which the chunk check measures. The equivalent test here is 2 x 100,000 against
# 1 x 200,000 steps.

import argparse
import datetime
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
GUARDED_FOLDERS = ("configs", "results", "src/__pycache__", "scripts/__pycache__")
GATE_FILES = ("scripts/check_stage3.py", "src/calibration.py", "src/arm_factory.py", "src/action_maps.py",
              "src/symmetric_policy.py", "src/numerical_guards.py", "src/seed_registry.py",
              "configs/seed_registry.json", "configs/stage3_calibration.json", "scripts/check_env.py",
              "scripts/ppo_train.py", "scripts/dp_reference.py", "requirements.txt", "Plan.md")
UNREADABLE = "unreadable: "


def folder_state(folder):
    """Names with the SHA-256 of the files of configs and the bytecode folders, and names with size and time of the
    files of results, which can be large. A file that cannot be read gets an entry that starts with UNREADABLE."""
    base = ROOT / folder
    if not base.is_dir():
        return None
    state = {}
    try:
        items = sorted(base.rglob("*"))
    except OSError as error:
        return {"": UNREADABLE + type(error).__name__}
    for item in items:
        name = item.relative_to(base).as_posix()
        try:
            if not item.is_file():
                continue
            if folder == "results":
                info = item.stat()
                state[name] = [info.st_size, info.st_mtime_ns]
            else:
                state[name] = hashlib.sha256(item.read_bytes()).hexdigest()
        except OSError as error:
            state[name] = UNREADABLE + type(error).__name__
    return state


def unreadable_entries(state):
    return sorted(name for name, value in (state or {}).items()
                  if isinstance(value, str) and value.startswith(UNREADABLE))


def guarded_state():
    return {folder: folder_state(folder) for folder in GUARDED_FOLDERS}


def folders_changed(before, after):
    """The folders whose state differs. A folder with an unreadable file counts as changed, because two equal read
    errors say nothing about the content."""
    return [folder for folder in GUARDED_FOLDERS
            if before.get(folder) != after.get(folder) or unreadable_entries(before.get(folder))
            or unreadable_entries(after.get(folder))]


def source_hashes():
    """The raw and the LF-normalised SHA-256 of every required file. A file that cannot be read gets an error entry.
    It uses only hashlib, so that it can run before the repo modules are imported."""
    found = {}
    for name in GATE_FILES:
        try:
            raw = (ROOT / name).read_bytes()
        except OSError as error:
            found[name] = {"error": f"{type(error).__name__}: {error}"}
            continue
        found[name] = {"raw_sha256": hashlib.sha256(raw).hexdigest(),
                       "lf_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}
    return found


def source_readable(entry):
    return isinstance(entry, dict) and "raw_sha256" in entry and "lf_sha256" in entry


def unreadable_sources(found):
    return [name for name in GATE_FILES if not source_readable((found or {}).get(name))]


def source_same(first, second):
    """True only if the file was read both times and has the same hashes. Two read errors never count."""
    return source_readable(first) and first == second


def sources_unchanged(before, after):
    return bool(before) and bool(after) and all(source_same(before.get(name), after.get(name)) for name in GATE_FILES)


EARLY_STATE = None
EARLY_SOURCES = None

if __name__ == "__main__":
    # No bytecode may be written, also not by the child processes. The thread variables must be set before numpy and
    # torch are imported. As a script, Python puts the folder scripts first on sys.path, which is taken off, because
    # load_check_env puts it back where it is needed. The first snapshot is taken before the imports of the repo.
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    EARLY_STATE = guarded_state()
    EARLY_SOURCES = source_hashes()

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

import src.arm_factory as factory
import src.calibration as calib
import src.numerical_guards as guards
import src.seed_registry as seed_registry
from src.action_maps import (
    H,
    BoundedSpreadCentreVecWrapper,
    check_latent_space,
    execution_quotes,
    has_vec_normalize,
    latent_space,
    latent_to_quotes,
    physical_grid,
    quotes_to_latent,
)
from src.arm_factory import (
    ARMS,
    CALIBRATED_NAMES,
    DEV_SEED,
    DEVELOPMENT_ROLE,
    LAPTOP_100K_HASH,
    LAPTOP_PARITY_SEED,
    LAPTOP_STEP0_HASH,
    LATENT_ARMS,
    OTHER_DEV_SEED,
    PARITY_ROLE,
    PARITY_STEPS,
    PARITY_TIMEOUT,
    fresh_streams,
    market_streams,
    parameter_hash,
    preserved_global_rng,
    rng_fingerprint,
    run_jobs,
)
from src.numerical_guards import (
    LEARN_LOCK,
    ORIGINAL_CLIP,
    RATIO_TOLERANCE,
    guard_hook_counts,
    learn_checked,
)
from src.symmetric_policy import (
    actor_names,
    asymmetric_twin,
    check_against_oracle,
    check_coupled_noise,
    check_equivariance,
    critic_names,
    deterministic_quotes,
    largest_gap,
    means_of,
    mirror,
    validate_loaded_policy,
)

# The SHA-256 of configs/stage3_calibration.json as it was frozen on my laptop. Any other file stops the gate.
FROZEN_CALIBRATION_SHA256 = "d4e483328db2c977e6aa39b87ba3990ed253817614796c3e31ff2242c3f534a2"
# The Adam state hash of the recorded laptop run (Lab_Notebook.md, Module 4 Commit 2).
LAPTOP_ADAM_HASH = "0ae0ee973c36f884e3a8bf3c625430470a89f1cff66e1ea528a6f6e1d77468bd"
MBT_GYM_COMMIT = "1e1aa38ca35c4fa472777e3574f9c907f89bb5b0"
# Markets are only built on these seeds, each with the registry role of its factory role.
GATE_SEEDS = {DEV_SEED: DEVELOPMENT_ROLE, OTHER_DEV_SEED: DEVELOPMENT_ROLE, LAPTOP_PARITY_SEED: PARITY_ROLE}
SEED_CATEGORIES = ("dev_market", "stage2_parity", "calibration_offline", "unit_test_local")
# The registry roles that a seed of each category may belong to. unit_test_local seeds are small generator seeds.
ALLOWED_ROLES = {
    "dev_market": {"stage3_development"},
    "stage2_parity": {"stage2_training"},
    "calibration_offline": {"stage3_calibration_initialisations", "stage3_probe_sampling"},
}
# Registry roles that a check must never use: the main runs, their extension and every test or random quote role.
FORBIDDEN_ROLE_PARTS = ("stage3_training", "stage3_extension", "test", "random_quotes", "sampled_action_noise")
RECEIPT_SCHEMA = "stage3_gate_receipt"
RECEIPT_VERSION = 3
RECEIPT_FOLDER = ROOT / "results" / "raw" / "stage3-gate"
PROTECTED_FOLDERS = ("src", "configs", "scripts", ".git")
# The 17 checks of --all, once each and in this order. Only a run of all of them can authorise production.
ALL_CHECK_NAMES = (
    "source_snapshot", "environment", "seed_registry", "action_maps_and_wrapper", "reflection_policies",
    "frozen_calibration_and_handoff", "four_arm_factory", "numerical_guards_smoke", "projection_and_disk",
    "stage2_parity_100k", "market_path_equivalence", "crn_draw_check", "save_and_reload",
    "post_reload_guarded_training", "chunk_equivalence", "calibration_replay", "final_verification")
EXPECTED_MODULES = (("src.arm_factory", "src"), ("src.calibration", "src"), ("src.action_maps", "src"),
                    ("src.symmetric_policy", "src"), ("src.numerical_guards", "src"),
                    ("src.seed_registry", "src"), ("ppo_train", "scripts"), ("check_env", "scripts"))
GUARDED_STEPS = 100_000
EPISODE_STEPS = 100
# A replay on another runtime only warns above the hint of src/calibration.py and fails above this limit, which is
# far below the calibration tolerance of 0.05. A refit that differs by more than the tolerance only warns.
CROSS_RUNTIME_LIMIT = 1e-3
REFIT_TOLERANCE = 1e-4
# The projection of check 6 of the plan: 100 rollouts per run, 10 seeds per arm, up to 4 single thread workers, and
# one checkpoint per rollout plus the start as an estimate of the disk need.
MAIN_RUN_STEPS = 10_000_000
SEEDS_PER_ARM = 10
PLANNED_WORKERS = 4
CHECKPOINTS_PER_RUN = 101
MIN_FREE_BYTES = 1 << 30


class RunState:
    """Everything one run of the gate keeps. main() makes a new one, so nothing is left over from an earlier run."""

    def __init__(self, args):
        self.args = args
        self.record = None
        self.trained = {}
        self.built = []
        self.seeds = {category: set() for category in SEED_CATEGORIES}
        self.timings = {}
        self.model_bytes = {}
        self.pinned_ok = None
        self.before = None
        self.sources_before = None
        self.sources_after = None
        self.git_start = None
        self.simulator_start = None
        self.simulator_final = None

    def close_built(self):
        """Closes every environment that a check built, except the trained bundles that later checks still use."""
        kept = {id(bundle) for bundle in self.trained.values()}
        remaining = []
        for bundle in self.built:
            if id(bundle) in kept:
                remaining.append(bundle)
            else:
                close_quietly(bundle)
        self.built = remaining

    def close_all(self):
        self.trained = {}
        self.close_built()


def close_quietly(bundle):
    try:
        bundle.env.close()
    except Exception:
        pass


RUN = RunState(argparse.Namespace(mode="all", require_laptop_hashes=False))


def need(condition, message):
    """Stops the check with the message if the condition is false. A NaN comparison counts as false."""
    if not bool(condition):
        raise AssertionError(message)


def note_seed(category, *seeds):
    RUN.seeds[category].update(int(seed) for seed in seeds)


# Helpers shared by the checks

def frozen_record():
    """Reads the frozen calibration file once, and checks its SHA-256 against the pinned one."""
    if RUN.record is None:
        record = calib.read_calibration()
        need(FROZEN_CALIBRATION_SHA256 in (record.raw_sha256, record.lf_sha256),
             f"configs/stage3_calibration.json has the SHA-256 {record.raw_sha256} (LF {record.lf_sha256}), not the "
             f"frozen {FROZEN_CALIBRATION_SHA256}.")
        RUN.record = record
    return RUN.record


def build(arm, seed=DEV_SEED, calibrated=True):
    """Builds one arm on one of the gate seeds. B and D get the frozen calibration, if calibrated is True."""
    need(seed in GATE_SEEDS, f"The seed {seed:,} is not one of the gate seeds {sorted(GATE_SEEDS)}.")
    calibration = frozen_record().calibration if calibrated and arm in LATENT_ARMS else None
    note_seed("stage2_parity" if GATE_SEEDS[seed] == PARITY_ROLE else "dev_market", seed)
    bundle = factory.build_arm(arm, seed, GATE_SEEDS[seed], calibration)
    RUN.built.append(bundle)
    return bundle


def release(*bundles):
    for bundle in bundles:
        close_quietly(bundle)
        RUN.built = [other for other in RUN.built if other is not bundle]


def adam_state_hash(model):
    """A SHA-256 of the step and both moments of every policy tensor, as the report of the parity children."""
    digest = hashlib.sha256()
    for name, parameter in model.policy.named_parameters():
        entry = model.policy.optimizer.state[parameter]
        digest.update(name.encode())
        digest.update(repr(float(entry["step"])).encode())
        digest.update(entry["exp_avg"].numpy().tobytes())
        digest.update(entry["exp_avg_sq"].numpy().tobytes())
    return digest.hexdigest()


def run_summary(bundle):
    """What two runs of the same training must share: both hashes, the market generators and the global ones.
    The global generators belong to the process, so this must be called right after the run it describes."""
    model = bundle.model
    return {"policy": parameter_hash(model), "adam": adam_state_hash(model),
            "market": repr(market_streams(bundle.market)), "global": rng_fingerprint()}


def check_clean(model, counts, label):
    """Stops unless learn_checked left no hook, no patched clipping and no held lock behind."""
    need(guard_hook_counts(model) == counts, f"{label}: a hook was left on the policy or the optimizer.")
    need(torch.nn.utils.clip_grad_norm_ is ORIGINAL_CLIP, f"{label}: clip_grad_norm_ was not put back.")
    need(not LEARN_LOCK.locked(), f"{label}: the lock of learn_checked is still held.")


def refuses(error_type, function, *arguments, match=None, **keywords):
    """Checks that the call raises the error type (and the text, if given), and returns the message."""
    try:
        function(*arguments, **keywords)
    except error_type as error:
        need(match is None or match in str(error), f"{getattr(function, '__name__', 'call')} failed for another "
                                                   f"reason: {error}")
        return str(error)
    raise AssertionError(f"{getattr(function, '__name__', 'call')} did not raise {error_type.__name__}.")


def guarded(bundle_or_model, steps=GUARDED_STEPS, *arguments, **keywords):
    """learn_checked with the continuation of the frozen protocol written out: no reset of the step counter."""
    return learn_checked(bundle_or_model, steps, *arguments, reset_num_timesteps=False, **keywords)


def save_bytes(model):
    stream = io.BytesIO()
    model.save(stream)
    return stream.getvalue()


def trained_bundle(arm):
    """Returns the calibrated bundle of the arm after one guarded chunk of 100,000 steps, and keeps it."""
    if arm not in RUN.trained:
        bundle = build(arm)
        guarded(bundle)
        RUN.trained[arm] = bundle
    return RUN.trained[arm]


def raw_means(policy, grid):
    """The deterministic raw means of the policy on the grid: the projected means of Arms C and D, the Gaussian means
    of Arms A and B."""
    if hasattr(policy, "projected_mean"):
        return means_of(policy, grid)
    with torch.no_grad():
        return policy.get_distribution(policy.obs_to_tensor(grid)[0]).distribution.mean.cpu().numpy()


def expected_grid():
    """The evaluation grid written out: the inventories -100..100 times the 100 decision times k / 100."""
    times = np.arange(EPISODE_STEPS) * 0.01
    return np.array([[inventory, t] for inventory in range(-100, 101) for t in times])


def git_state(folder, files=()):
    """Returns the git record of a folder: status ok, missing or error, the commit of HEAD, the files that are
    changed, untracked or not in HEAD, and clean (True only if the status is ok and nothing is dirty; every failure
    gives False, never a clean tree). Nothing is written. If git refuses a folder because of its owner, the call is
    repeated once with a safe.directory option for that folder alone, so no git config is changed."""
    problem = {"status": "error", "commit": None, "clean": False, "dirty": []}
    executable = shutil.which("git")
    if executable is None:
        return dict(problem, status="missing", reason="git was not found")
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0")

    def run(arguments):
        options = []
        while True:
            try:
                done = subprocess.run([executable, *options, "-C", str(folder), *arguments], capture_output=True,
                                      text=True, encoding="utf-8", errors="replace", timeout=60, env=environment)
            except (OSError, subprocess.TimeoutExpired) as error:
                return None, f"git {arguments[0]} failed: {error}"
            if done.returncode == 0:
                return done.stdout, None
            if options or "dubious ownership" not in done.stderr:
                return None, f"git {arguments[0]} exited with {done.returncode}: {done.stderr.strip()[:160]}"
            options = ["-c", f"safe.directory={Path(folder).resolve()}"]

    commit, reason = run(["rev-parse", "HEAD"])
    if reason is not None:
        return dict(problem, reason=reason)
    commit = commit.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return dict(problem, reason="git rev-parse HEAD gave output that is not a commit")
    path_arguments = ["--", *files] if files else []
    status, reason = run(["status", "--porcelain", "--untracked-files=all", *path_arguments])
    if reason is not None:
        return dict(problem, commit=commit, reason=reason)
    dirty = [line[3:] for line in status.splitlines()]
    if files:
        tracked, reason = run(["ls-tree", "-r", "--name-only", commit, *path_arguments])
        if reason is not None:
            return dict(problem, commit=commit, reason=reason)
        names = set(tracked.splitlines())
        dirty += [name for name in files if name not in names and name not in dirty]
    return {"status": "ok", "commit": commit, "clean": not dirty, "dirty": sorted(dirty), "reason": None}


def simulator_folder():
    return ROOT.parent / "mbt_gym"


def simulator_pinned(record):
    """True only for a git record with status ok, a clean working tree and exactly the full pinned commit."""
    return (isinstance(record, dict) and record.get("status") == "ok" and record.get("clean") is True
            and record.get("commit") == MBT_GYM_COMMIT)


def simulator_same(first, second):
    return (isinstance(first, dict) and isinstance(second, dict)
            and all(first.get(key) == second.get(key) for key in ("status", "commit", "clean", "dirty")))


def describe_git(record):
    if not isinstance(record, dict):
        return "no git record"
    return f"status {record.get('status')}, commit {record.get('commit')}, clean {record.get('clean')}"



def module_path_problems():
    problems = []
    for name, folder in EXPECTED_MODULES:
        module = sys.modules.get(name)
        found = None if module is None else Path(module.__file__).resolve().parent
        if found != (ROOT / folder).resolve():
            problems.append(f"{name} is imported from {found}, not from {ROOT / folder}")
    simulator = sys.modules.get("mbt_gym")
    base = (ROOT.parent / "mbt_gym").resolve()
    if simulator is None or base not in Path(simulator.__file__).resolve().parents:
        problems.append(f"mbt_gym is not imported from {base}")
    return problems


# The checks of --fast

def check_source_snapshot():
    missing = unreadable_sources(RUN.sources_before)
    need(not missing, f"These required files are missing or unreadable: {missing}.")
    unreadable = {folder: unreadable_entries(state) for folder, state in (RUN.before or {}).items()
                  if unreadable_entries(state)}
    need(not unreadable, f"These files in the guarded folders cannot be read: {unreadable}.")
    record = RUN.git_start or {}
    return {"files": len(RUN.sources_before),
            "taken": "before the repo modules were imported; raw and LF SHA-256 of each file",
            "git_status_at_start": record.get("status"), "head_at_start": record.get("commit")}


def check_environment():
    # The threads are set before the runtime is read, because the fingerprint holds the thread counts.
    need(factory.configure_torch_threads() == 1 and torch.get_num_threads() == 1, "torch does not use 1 thread.")
    found = calib.runtime_info()["fingerprint"]
    strict = RUN.args.require_laptop_hashes
    need(found["stable_baselines3"] == calib.PINNED["stable_baselines3"] and found["gym"] == calib.PINNED["gym"],
         f"stable-baselines3 {found['stable_baselines3']} and gym {found['gym']} are not the pinned "
         f"{calib.PINNED['stable_baselines3']} and {calib.PINNED['gym']}.")
    need(torch.version.cuda is None, f"torch {torch.__version__} is a CUDA build. Stage 3 trains on the CPU.")
    need(all(os.environ.get(name) == "1" for name in THREAD_VARIABLES), "A thread variable is not 1.")
    simulator = simulator_folder()
    need(simulator.is_dir(), f"The folder {simulator} is missing.")
    problems = module_path_problems()
    need(not problems, "Modules come from other places than the checkout: " + "; ".join(problems) + ".")
    differences = {name: f"{found[name]} (pinned {wanted})" for name, wanted in calib.PINNED.items()
                   if found[name] != wanted}
    simulator_git = git_state(simulator)
    RUN.simulator_start = simulator_git
    simulator_ok = simulator_pinned(simulator_git)
    simulator_text = (f"mbt_gym has {describe_git(simulator_git)}, not a clean tree at the full pinned commit "
                      f"{MBT_GYM_COMMIT}")
    warnings = []
    if strict:
        need(not differences, f"The pinned runtime is required and these versions differ: {differences}.")
        need(simulator_ok, simulator_text + ".")
    else:
        if differences:
            warnings.append(f"versions differ from the pinned runtime: {differences}")
        if not simulator_ok:
            warnings.append(simulator_text)
    RUN.pinned_ok = not differences and simulator_ok
    # One thread must give the same bits every time: the start policy of a seed twice, and one forward pass twice.
    note_seed("dev_market", DEV_SEED)
    first = factory.build_start_policy("A", DEV_SEED, DEVELOPMENT_ROLE)
    second = factory.build_start_policy("A", DEV_SEED, DEVELOPMENT_ROLE)
    need(factory.state_hash(first) == factory.state_hash(second), "The start policy of a seed is not repeatable.")
    batch = torch.as_tensor(physical_grid()[:2000])
    with torch.no_grad():
        values = [first.predict_values(batch).numpy().tobytes() for _ in range(2)]
    need(values[0] == values[1], "One forward pass twice gives other bits.")
    return {"warnings": warnings, "python": found["python"], "numpy": found["numpy"], "torch": found["torch"],
            "gym": found["gym"], "stable_baselines3": found["stable_baselines3"], "scipy": found["scipy"],
            "system": found["system"], "torch_threads": found["torch_threads"],
            "interop_threads": found["torch_interop_threads"], "pinned_runtime_exact": RUN.pinned_ok,
            "differs_from_pinned": differences, "mbt_gym_commit": simulator_git["commit"],
            "mbt_gym_git_status": simulator_git["status"], "mbt_gym_clean": simulator_git["clean"],
            "module_paths": "all imported from the checkout",
            "start_policy_hash": factory.state_hash(first)}


def check_seed_registry():
    seeds = factory.registry_seeds()
    roles = seed_registry.build_registry()
    # registry_seeds checked the overlaps once already. This is the same check again on a fresh build of the roles.
    seed_registry.check_registry(roles, factory.check_env.market_seeds)
    data = json.loads(factory.REGISTRY_FILE.read_text(encoding="utf-8"))
    for key, path in (("check_env_sha256", seed_registry.CHECK_ENV_PATH),
                      ("dp_reference_sha256", seed_registry.DP_REFERENCE_PATH)):
        need(data[key] in calib.byte_hashes(path.read_bytes()), f"{key} of the registry file is not the hash of "
                                                                f"{path.name}.")
    tests = seed_registry.run_self_tests(roles, factory.check_env.market_seeds)
    forbidden = {name: values for name, values in seeds.items()
                 if any(part in name for part in FORBIDDEN_ROLE_PARTS)}
    need(forbidden, "The registry has no main or test role. The gate cannot check its seeds against them.")
    # The overlap of whole market blocks (s, s + 1, s + 2, s + 3) is the job of check_registry above. Here I only
    # need that each gate seed is registered for its role and is in no main or test role.
    for seed, role in GATE_SEEDS.items():
        name = factory.registry_role_of("A", role)
        need(seed in seeds[name], f"The gate seed {seed:,} is not in the registry role {name}.")
        for other, values in forbidden.items():
            need(seed not in values, f"The gate seed {seed:,} is in the role {other}.")
    mains = [value for name, values in forbidden.items() if "stage3_training" in name for value in values]
    base_seeds = {value for values in seeds.values() for value in values}
    expanded = {number for value in base_seeds for number in factory.check_env.market_seeds(value).values()}
    return {"roles": len(seeds), "distinct_base_seeds": len(base_seeds), "expanded_market_seeds": len(expanded),
            "self_tests_passed": len(tests), "gate_seeds": {f"{seed:,}": role for seed, role in GATE_SEEDS.items()},
            "main_training_range": [min(mains), max(mains)], "forbidden_roles_checked": len(forbidden)}


def check_action_maps():
    axis = np.linspace(-30.0, 30.0, 121)
    latent = np.array([[u, v] for u in axis for v in axis])
    quotes = execution_quotes(latent, H)
    need(quotes.dtype == np.float32 and quotes.shape == (len(latent), 2), "execution_quotes has the wrong type.")
    need(np.all(np.isfinite(quotes)) and quotes.min() >= 0.0 and quotes.max() <= np.float32(H),
         "execution_quotes left [0, h].")
    swapped = execution_quotes(latent * np.array([1.0, -1.0]), H)
    mirror_gap = float(np.abs(swapped.astype(np.float64) - quotes[:, ::-1]).max())
    need(mirror_gap <= 1e-6 * float(H), f"v -> -v does not swap bid and ask, difference {mirror_gap:.3e}.")
    inside = np.linspace(0.02 * float(H), 0.98 * float(H), 25)
    pairs = np.array([[bid, ask] for bid in inside for ask in inside])
    round_trip = float(np.abs(latent_to_quotes(quotes_to_latent(pairs, H), H) - pairs).max() / float(H))
    need(round_trip <= 1e-9, f"The map and its inverse differ by {round_trip:.3e} h.")
    refuses(ValueError, execution_quotes, np.array([[np.nan, 0.0]]), H)
    refuses(ValueError, quotes_to_latent, np.array([[0.0, 1.0]]), H)
    check_latent_space(latent_space())
    plain_bundle, bounded = build("A", calibrated=False), build("B", calibrated=False)
    wrapper = bounded.wrapper
    need(plain_bundle.wrapper is None and isinstance(wrapper, BoundedSpreadCentreVecWrapper),
         "The chains have the wrong wrappers.")
    need(factory.same_box(plain_bundle.env.action_space, factory.physical_space()), "Arm A has not the box [0, h]^2.")
    check_latent_space(bounded.env.action_space)
    need(not has_vec_normalize(bounded.env), "A VecNormalize is in the chain of Arm B.")
    size = bounded.env.num_envs
    bounded.env.reset()
    refuses(TypeError, wrapper.step_async, np.zeros((size, 2), dtype=np.float64))
    refuses(ValueError, wrapper.step_async, np.zeros((size, 3), dtype=np.float32))
    refuses(ValueError, wrapper.step_async, np.full((size, 2), np.nan, dtype=np.float32))
    need(wrapper.map_calls == 0, "A refused action reached the map.")
    bounded.env.step(np.zeros((size, 2), dtype=np.float32))
    expected = np.repeat(execution_quotes(np.zeros((1, 2), dtype=np.float32), H), size, axis=0)
    need(wrapper.map_calls == 1 and np.array_equal(wrapper.last_quotes, expected), "The wrapper sent other depths.")
    release(plain_bundle, bounded)
    return {"latent_points": len(latent), "mirror_gap": mirror_gap, "round_trip_gap_in_h": round_trip,
            "depth_at_latent_zero": float(expected[0, 0]), "h": float(H)}


def check_reflection_policies():
    grid = physical_grid()
    need(grid.shape == (201 * EPISODE_STEPS, 2) and np.array_equal(grid, expected_grid()),
         "The evaluation grid is not the 201 inventories times the 100 times, in order.")
    need(int((grid[:, 0] == 0.0).sum()) == EPISODE_STEPS, "The grid has not exactly 100 rows with q = 0.")
    tensor = torch.as_tensor(grid)
    facts = {"states": len(grid), "grid": "201 inventories x 100 times, in order, 100 rows with q = 0"}
    note_seed("unit_test_local", 51, 52, 61, 62, 7)
    for arm, seed, scale, bias in (("C", 51, 0.3, (1.6, 1.1)), ("D", 61, 0.3, (-0.4, 0.5))):
        # The policy of a real PPO model of the arm gets the random asymmetric weights of a plain Arm A twin.
        bundle = build(arm, calibrated=False)
        twin = asymmetric_twin(seed, head_scale=scale, head_bias=bias)
        policy = bundle.model.policy
        policy.copy_from_arm_a(twin)
        oracle = check_against_oracle(policy, twin, arm, grid)
        mirror_gap = check_equivariance(policy, arm, grid)
        noise = check_coupled_noise(policy, arm, grid, 7)
        quotes = deterministic_quotes(bundle.model, arm, grid)
        quote_gap, inside = largest_gap(deterministic_quotes(bundle.model, arm, mirror(grid)), quotes[:, ::-1], H)
        need(inside, f"Arm {arm}: the executed quotes do not mirror, largest difference {quote_gap:.3e}.")
        zero = grid[:, 0] == 0.0
        need(np.array_equal(quotes[zero, 0], quotes[zero, 1]), f"Arm {arm}: bid and ask differ at q = 0.")
        need(float(np.abs(quotes[:, 0] - quotes[:, 1]).max()) > 0.05, f"Arm {arm}: the quotes are almost symmetric.")
        # The critic is not reflected: it equals the Arm A critic bit for bit and is not symmetric in q.
        with torch.no_grad():
            twin_values = twin.predict_values(tensor)
            values = policy.predict_values(tensor)
            mirrored = policy.predict_values(torch.as_tensor(mirror(grid)))
        need(torch.equal(values, twin_values), f"Arm {arm}: the critic differs from the Arm A critic.")
        asymmetry = float((mirrored - values).abs().max())
        need(asymmetry > 1e-2, f"Arm {arm}: the test critic is almost symmetric, so the check shows nothing.")
        means = means_of(policy, grid)
        skew = float(np.abs(means[:, 0] - means[:, 1]).max()) if arm == "C" else float(np.abs(means[:, 1]).max())
        need(skew > 0.05, f"Arm {arm}: the test actor has almost no skew.")
        facts[arm] = {"oracle_gap": oracle, "mirror_gap": mirror_gap, "coupled_noise_gaps": list(noise),
                      "quote_mirror_gap": quote_gap, "critic_asymmetry": asymmetry,
                      "actor_tensors": len(actor_names(policy)), "critic_tensors": len(critic_names(policy)),
                      "skew": skew}
        release(bundle)
    return facts


def check_frozen_calibration():
    record = frozen_record()
    loaded = calib.load_calibration(calib.CONFIG_PATH, expected_sha256=FROZEN_CALIBRATION_SHA256)
    payload = record.payload
    need(loaded == record.calibration, "load_calibration and read_calibration give other numbers.")
    need(payload["schema"] == calib.SCHEMA, f"The schema is {payload['schema']}, not {calib.SCHEMA}.")
    warnings = []
    # A gap that misses the tolerance is a confound to report, not a reason to refuse the frozen file.
    if payload["all_within_tolerance"] is not True or payload["confounds"]:
        warnings.append(f"the frozen calibration records confounds: {payload['confounds']}, "
                        f"all_within_tolerance {payload['all_within_tolerance']}")
    git = payload["git"]
    need(git["status"] == "ok" and git["clean"] is True, f"The freeze record has the git record {git}.")
    if record.source_changes:
        message = f"These source files differ from the hashes recorded in the freeze: {list(record.source_changes)}."
        # On the laptop, with the recorded hashes required, this is the last check before a main run.
        need(not RUN.args.require_laptop_hashes, message)
        warnings.append(message)
    note_seed("dev_market", DEV_SEED)
    start = time.perf_counter()
    calib.check_handoff(record)
    return {"warnings": warnings, "raw_sha256": record.raw_sha256,
            "calibration": {"b_u": record.calibration.b_u, "b_v": 0.0, "log_std_u": record.calibration.log_std_u,
                            "log_std_v": record.calibration.log_std_v},
            "max_abs_gap": payload["max_abs_gap"], "confounds": payload["confounds"],
            "frozen_on": payload["runtime"]["platform"], "frozen_commit": git["commit"],
            "created_utc": payload["created_utc"], "handoff_seconds": round(time.perf_counter() - start, 2)}


def check_four_arms():
    plain_bundles = {arm: build(arm, calibrated=False) for arm in ARMS}
    frozen = {arm: build(arm) for arm in ARMS}
    reference = plain_bundles["A"].model.policy
    calibration = frozen_record().calibration
    wanted_bias = np.array([calibration.b_u, 0.0], dtype=np.float32)
    wanted_log_std = np.array([calibration.log_std_u, calibration.log_std_v], dtype=np.float32)
    facts = {}
    for arm in ARMS:
        bundle = frozen[arm]
        policy = bundle.model.policy
        if arm != "A":
            factory.compare_start_tensors(plain_bundles[arm].model.policy, reference, arm)
            factory.compare_start_tensors(policy, reference, arm, CALIBRATED_NAMES if arm in LATENT_ARMS else ())
        need(bundle.calibration_applied == (arm in LATENT_ARMS), f"Arm {arm}: wrong calibration flag.")
        need(bundle.torch_threads == 1, f"Arm {arm}: torch does not use 1 thread.")
        need(market_streams(bundle.market) == fresh_streams(DEV_SEED), f"Arm {arm}: the market is not fresh.")
        need(bundle.rng_fingerprint == frozen["A"].rng_fingerprint, f"Arm {arm}: other global generators.")
        need(len(policy.optimizer.state) == 0 and bundle.model.num_timesteps == 0,
             f"Arm {arm}: the model is not fresh.")
        bias = policy.action_net.bias.detach().numpy()
        log_std = policy.log_std.detach().numpy()
        if arm in LATENT_ARMS:
            # The tensors that may change must have exactly the frozen float32 values.
            need(np.array_equal(bias, wanted_bias) and np.array_equal(log_std, wanted_log_std),
                 f"Arm {arm}: the applied bias {bias.tolist()} and log_std {log_std.tolist()} are not the frozen "
                 f"values.")
        else:
            need(not bias.any() and not log_std.any(), f"Arm {arm}: the Stage 2 start of the bias or log_std changed.")
        facts[arm] = {"step0_hash": bundle.step0_hash, "calibrated": bundle.calibration_applied,
                      "parameters": bundle.parameter_counts["total"], "parameter_counts": bundle.parameter_counts,
                      "log_std": log_std.tolist(), "action_bias": bias.tolist()}
    need(frozen["A"].step0_hash == plain_bundles["A"].step0_hash, "The Arm A start changed.")
    need(frozen["B"].step0_hash == frozen["D"].step0_hash, "B and D do not share the frozen start values.")
    facts["start_tensors"] = ("every tensor that B, C and D share with Arm A (Arm C has 1 log_std weight, not 2) "
                              "equals Arm A bit for bit; B and D differ from it only in "
                              + ", ".join(CALIBRATED_NAMES))
    release(*plain_bundles.values(), *frozen.values())
    return facts


def check_guards_smoke():
    facts = {}
    for arm in ARMS:
        bundle = build(arm)
        model = bundle.model
        counts = guard_hook_counts(model)
        report = guarded(bundle)
        need(report.checked_clip_count == report.optimizer_step_count == report.post_step_checks == 30,
             f"Arm {arm}: wrong clip or step counts.")
        need(report.adam_step_after == 30 and report.n_updates_after == 3 and report.timesteps_after == GUARDED_STEPS,
             f"Arm {arm}: wrong counts after the chunk.")
        need(report.forward_checks == report.finite_action_checks == 100, f"Arm {arm}: wrong hook counts.")
        need(report.rollouts_completed == report.rollouts_checked == report.rollouts_rechecked == 1,
             f"Arm {arm}: wrong rollout counts.")
        need(report.first_rollout_checked and report.ratio_rows == GUARDED_STEPS, f"Arm {arm}: ratio check skipped.")
        need(report.max_abs_ratio_diff <= RATIO_TOLERANCE and report.max_abs_log_prob_diff <= RATIO_TOLERANCE,
             f"Arm {arm}: the first rollout ratio differs by {report.max_abs_ratio_diff}.")
        need(report.ratio_check_rng_unchanged is True and report.ratio_check_buffer_unchanged is True,
             f"Arm {arm}: the ratio check changed state.")
        json.loads(report.to_json())
        check_clean(model, counts, f"Arm {arm}")
        RUN.trained[arm] = bundle
        RUN.timings[arm] = report.seconds
        RUN.model_bytes[arm] = len(save_bytes(model))
        facts[arm] = {"max_abs_log_prob_diff": report.max_abs_log_prob_diff, "max_abs_ratio_diff":
                      report.max_abs_ratio_diff, "max_gradient_norm": report.max_gradient_norm,
                      "adam_steps": report.adam_step_after, "seconds": round(report.seconds, 2),
                      "policy_hash": report.parameter_hash_after}
    # A NaN gradient must stop the run before the first Adam step and leave the model as it was.
    bundle = build("A")
    model = bundle.model
    counts = guard_hook_counts(model)
    before = parameter_hash(model)
    weight = model.policy.mlp_extractor.policy_net[0].weight
    handle = weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    try:
        refuses(FloatingPointError, guarded, bundle, match="gradient norm is not finite")
    finally:
        handle.remove()
    need(parameter_hash(model) == before and len(model.policy.optimizer.state) == 0,
         "A NaN gradient changed the model or started Adam.")
    check_clean(model, counts, "NaN gradient")
    release(bundle)
    unaligned = build("B")
    try:
        refuses(ValueError, guarded, unaligned, 2048, match="whole number of rollouts")
    finally:
        release(unaligned)
    facts["nan_gradient"] = "stopped with FloatingPointError, no parameter and no Adam state changed"
    facts["chunk_size"] = "2048 steps refused: whole rollouts of 100,000 steps only"
    return facts


def check_projection():
    need(set(RUN.timings) == set(ARMS), "The guarded smoke run did not time every arm.")
    rollouts = MAIN_RUN_STEPS // GUARDED_STEPS
    per_run = {arm: RUN.timings[arm] * rollouts for arm in ARMS}
    serial = SEEDS_PER_ARM * sum(per_run.values())
    workers = max(1, min(PLANNED_WORKERS, os.cpu_count() or 1))
    parallel = serial / workers
    usage = shutil.disk_usage(ROOT)
    largest = max(RUN.model_bytes.values())
    needed = len(ARMS) * SEEDS_PER_ARM * CHECKPOINTS_PER_RUN * largest
    warnings = []
    need(usage.free >= MIN_FREE_BYTES, f"Only {usage.free / 2**30:.2f} GiB are free in {ROOT}.")
    if usage.free < needed:
        warnings.append(f"the free disk space {usage.free / 2**30:.1f} GiB is below the {needed / 2**30:.1f} GiB "
                        f"that {CHECKPOINTS_PER_RUN} checkpoints in each of the {len(ARMS) * SEEDS_PER_ARM} runs "
                        "would need")
    return {"warnings": warnings,
            "basis": "the measured time of the first guarded chunk of 100,000 steps of each arm, times "
                     f"{rollouts} rollouts; without evaluation, checkpoints and the machine under other load",
            "seconds_per_chunk": {arm: round(RUN.timings[arm], 2) for arm in ARMS},
            "hours_per_run": {arm: round(per_run[arm] / 3600, 2) for arm in ARMS},
            f"hours_serial_{len(ARMS) * SEEDS_PER_ARM}_runs": round(serial / 3600, 2),
            f"hours_ideal_{workers}_workers": round(parallel / 3600, 2), "cpu_count": os.cpu_count(),
            "free_disk_gib": round(usage.free / 2**30, 1), "checkpoint_mib": round(largest / 2**20, 2),
            "disk_need_gib_estimate": round(needed / 2**30, 1)}


# The parity of the default mode

def tagged_line(output, tag):
    lines = [line[len(tag) + 1:] for line in output.splitlines() if line.startswith(tag + " ")]
    need(len(lines) == 1, f"The child printed {len(lines)} lines with the tag {tag}, not one.")
    return json.loads(lines[0])


def check_stage2_parity():
    reports = factory.CHILD_REPORT
    need(reports.count(guards.LEARN_LINE) == 1 and reports.count(guards.REPORT_LINE) == 1,
         "The child report of src/arm_factory.py no longer has its learn line and its report line.")
    stage2_child = factory.STAGE2_CHILD.replace(guards.REPORT_LINE, guards.TAGGED_REPORT_LINE)
    guarded_report = reports.replace(guards.LEARN_LINE, guards.GUARDED_LEARN).replace(
        guards.REPORT_LINE, guards.TAGGED_REPORT_LINE)
    guarded_child = guards.GUARDED_HEAD + guarded_report + guards.GUARDED_TAIL
    seed = LAPTOP_PARITY_SEED
    note_seed("stage2_parity", seed)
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
    need(set(old) == set(new), "The two reports have different keys.")
    differing = [key for key in old if old[key] != new[key]]
    need(not differing, f"The guarded {PARITY_STEPS:,} step run differs from Stage 2 in {differing}.")
    equal = set(old) == set(new) and not differing
    need(old["num_timesteps"] == PARITY_STEPS and old["n_updates"] == 3 and old["adam_steps"] == [30],
         f"The run made {old['num_timesteps']} steps, {old['n_updates']} updates and Adam steps {old['adam_steps']}.")
    need(old["adam_parameters"] == factory.POLICY_TENSORS and old["threads"] == 1, "Adam state or threads differ.")
    need(guard["checked_clip_count"] == guard["optimizer_step_count"] == guard["adam_step_after"] == 30
         and guard["first_rollout_checked"] and guard["parameter_hash_after"] == old["final"],
         "The guard report does not match the run.")
    recorded = {"step0": LAPTOP_STEP0_HASH, "final": LAPTOP_100K_HASH, "adam_hash": LAPTOP_ADAM_HASH}
    if RUN.args.require_laptop_hashes or old["step0"] == LAPTOP_STEP0_HASH:
        wrong = [key for key, value in recorded.items() if old[key] != value]
        need(not wrong, f"These hashes are not the recorded laptop hashes: {wrong}.")
        laptop = "matched: step 0, 100,000 steps and the Adam state, all as full SHA-256"
    else:
        laptop = "not applicable on this runtime: its step 0 hash is not the recorded laptop hash"
    return {"seed": seed, "steps": PARITY_STEPS, "seconds": round(seconds, 1), "step0_hash": old["step0"],
            "final_hash": old["final"], "adam_hash": old["adam_hash"], "adam_steps": old["adam_steps"][0],
            "stage2_equals_guarded_run": equal, "reports_compared_keys": sorted(old),
            "stage2_report": old, "guarded_report": new, "guard_report": guard, "laptop_hashes": laptop}


# The checks of --all

def info_summary(infos, dones):
    """The parts of the step infos that must not depend on the arm. The wall clock time of VecMonitor is left out.
    A terminal observation is only read where the environment is done. A leftover one on another step (mbt_gym
    hands out a shallow copy of one info dictionary) is only counted."""
    flags = [bool(done) for done in dones]
    return {
        "keys": [tuple(sorted(info)) for info in infos],
        "terminal": np.stack([info["terminal_observation"] if done and "terminal_observation" in info
                              else np.full(2, np.nan) for info, done in zip(infos, flags)]),
        "leftover": sum(1 for info, done in zip(infos, flags) if not done and "terminal_observation" in info),
        "returns": np.array([info["episode"]["r"] if "episode" in info else np.nan for info in infos]),
        "lengths": np.array([info["episode"]["l"] if "episode" in info else np.nan for info in infos]),
        "truncated": [info.get("TimeLimit.truncated") for info in infos],
    }


def compare_info_summaries(found, wanted, label):
    need(found["keys"] == wanted["keys"], f"{label}: the keys of the infos differ.")
    for name in ("terminal", "returns", "lengths"):
        need(np.array_equal(found[name], wanted[name], equal_nan=True), f"{label}: the {name} of the infos differ.")
    need(found["truncated"] == wanted["truncated"], f"{label}: TimeLimit.truncated differs.")
    need(found["leftover"] == wanted["leftover"], f"{label}: the leftover terminal observations differ.")


def check_market_path_equivalence():
    seed = OTHER_DEV_SEED
    bundles = {arm: build(arm, seed) for arm in ARMS}
    control = build("A", seed)
    elsewhere = build("A", DEV_SEED)
    size = control.env.num_envs
    start = {arm: bundle.env.reset() for arm, bundle in bundles.items()}
    control.env.reset()
    other_start = elsewhere.env.reset()
    for arm in ARMS[1:]:
        need(np.array_equal(start[arm], start["A"]), f"Arm {arm}: other start states than Arm A.")
    need(not np.array_equal(other_start, start["A"]), "Another seed gave the same start states.")
    # One private generator draws the latent numbers. The four arms get the same depths: B and D the latent
    # numbers, A and C their float32 image, which the wrapper of B and D hands to the market as well.
    note_seed("unit_test_local", 2026)
    generator = np.random.default_rng(2026)
    digest = hashlib.sha256()
    reward_gap = 0.0
    steps = EPISODE_STEPS + 20
    resets = {arm: 0 for arm in ARMS}
    terminal_checked = False
    leftover = 0
    manual = np.zeros(size, dtype=np.float32)
    return_gap = 0.0
    for step in range(steps):
        latent = generator.normal(0.0, 1.5, (size, 2)).astype(np.float32)
        depths = execution_quotes(latent, H)
        results = {arm: bundles[arm].env.step(latent if arm in LATENT_ARMS else depths) for arm in ARMS}
        shifted = np.clip(depths + np.float32(0.5), np.float32(0.0), np.float32(H)).astype(np.float32)
        wrong = control.env.step(shifted)
        first = results["A"]
        summaries = {arm: info_summary(results[arm][3], results[arm][2]) for arm in ARMS}
        leftover += summaries["A"]["leftover"]
        manual += first[1].astype(np.float32)
        for arm in ARMS:
            resets[arm] += int(results[arm][2].sum())
        # The episode ends exactly at the 100th decision. Before it no environment ends, and none ends after it.
        ends = int(first[2].sum())
        need(ends == (size if step == EPISODE_STEPS - 1 else 0), f"Step {step}: {ends} of {size} environments ended.")
        if step == EPISODE_STEPS - 1:
            need(all("terminal_observation" in info and "episode" in info for info in first[3]),
                 "An environment ended without its terminal observation or its episode record.")
            need(bool(np.all(summaries["A"]["lengths"] == EPISODE_STEPS)), "An episode is not 100 steps long.")
            need(not any(summaries["A"]["truncated"]), "An episode ended by TimeLimit.truncated, not naturally.")
            need(bool(np.isfinite(summaries["A"]["terminal"]).all()), "A terminal observation is not finite.")
            need(bool(np.isfinite(summaries["A"]["returns"]).all()), "An episode return is not finite.")
            need(all(bool(np.all(results[arm][0][:, 1] == 0.0)) for arm in ARMS),
                 "The observation that follows the end of an episode is not at t = 0.")
            return_gap = float(np.abs(manual - summaries["A"]["returns"].astype(np.float32)).max())
            need(return_gap <= 1e-4, f"The episode returns differ from the sum of the rewards by {return_gap:.3e}.")
            need(bool(np.all(np.abs(summaries["A"]["terminal"][:, 1] - 1.0) < 1e-9)),
                 "The terminal observation is not at t = 1.")
            broken = dict(summaries["A"], terminal=summaries["A"]["terminal"] + 1.0)
            refuses(AssertionError, compare_info_summaries, broken, summaries["A"], "control")
            terminal_checked = True
        for arm in ARMS[1:]:
            for name, found, wanted in zip(("observation", "reward", "done"), results[arm][:3], first[:3]):
                need(np.array_equal(found, wanted), f"Step {step}, Arm {arm}: the {name} differs from Arm A.")
            compare_info_summaries(summaries[arm], summaries["A"], f"Step {step}, Arm {arm}")
            need(market_streams(bundles[arm].market) == market_streams(bundles["A"].market),
                 f"Step {step}, Arm {arm}: the market generators differ from Arm A.")
        need(market_streams(control.market) == market_streams(bundles["A"].market),
             f"Step {step}: other depths changed the number of random draws.")
        reward_gap = max(reward_gap, float(np.abs(wrong[1] - first[1]).max()))
        digest.update(first[0].tobytes())
        digest.update(first[1].tobytes())
    need(terminal_checked, "The terminal step was not checked.")
    need(set(resets.values()) == {size}, f"The environments were reset {resets} times, not {size} times each.")
    need(reward_gap > 0.0, "Other depths gave the same rewards, so the comparison would not see a difference.")
    release(*bundles.values(), control, elsewhere)
    return {"seed": seed, "steps": steps, "environments": size,
            "arms_equal": "observations, rewards, dones, terminal observations (read only where done), episode "
                          "returns and lengths, TimeLimit.truncated and all 4 market generators are equal in A, B, "
                          "C and D at every step",
            "episode_ends_at_step": EPISODE_STEPS, "resets_per_arm": resets["A"], "path_hash": digest.hexdigest(),
            "time_limit_truncated": 0, "reset_observation_time": 0.0, "episode_return_vs_reward_sum_gap": return_gap,
            "steps_with_a_leftover_terminal_observation": leftover,
            "control_rewards_differ": True, "other_seed_start": "differs"}


class DrawRecorder:
    """Stands in for a numpy generator of the market and logs every draw: the stream, the method, its arguments,
    the shape and the SHA-256 of the result. Everything else (such as bit_generator) is passed through."""

    def __init__(self, generator, name, log):
        self._generator = generator
        self._name = name
        self._log = log

    @property
    def bit_generator(self):
        return self._generator.bit_generator

    def __getattr__(self, method):
        function = getattr(self._generator, method)
        if not callable(function):
            return function

        def recorded(*arguments, **keywords):
            result = function(*arguments, **keywords)
            array = np.ascontiguousarray(result)
            self._log.append({"stream": self._name, "method": method, "arguments": arguments,
                              "keywords": dict(keywords), "shape": array.shape,
                              "sha256": hashlib.sha256(array.tobytes()).hexdigest()})
            return result

        return recorded


def install_recorders(bundle):
    """Puts a recorder on the four generators of the market of a fresh bundle. Returns the log."""
    log = []
    bundle.market.rng = DrawRecorder(bundle.market.rng, "initial_inventory", log)
    for name, process in bundle.market.stochastic_processes.items():
        process.rng = DrawRecorder(process.rng, name, log)
    return log


def stream_sequences(log):
    sequences = {}
    for entry in log:
        sequences.setdefault(entry["stream"], []).append((entry["method"], repr(entry["arguments"]),
                                                          repr(entry["keywords"]), entry["shape"], entry["sha256"]))
    return sequences


def compare_draw_logs(logs):
    """Stops unless every log has the same draws in every stream: the same methods, arguments, shapes and values."""
    names = list(logs)
    first = stream_sequences(logs[names[0]])
    for name in names[1:]:
        other = stream_sequences(logs[name])
        need(set(other) == set(first), f"{name} draws from the streams {sorted(other)}, not {sorted(first)}.")
        for stream in first:
            need(other[stream] == first[stream], f"{name}: the draws of {stream} differ from {names[0]}.")


def replay_log(log, seed):
    """Replays every logged draw on independent generators of the registered seed. Returns the draws that differ."""
    note_seed("dev_market", seed)
    references = {name: np.random.default_rng(value) for name, value in factory.check_env.market_seeds(seed).items()}
    problems = []
    for index, entry in enumerate(log):
        result = getattr(references[entry["stream"]], entry["method"])(*entry["arguments"], **entry["keywords"])
        if hashlib.sha256(np.ascontiguousarray(result).tobytes()).hexdigest() != entry["sha256"]:
            problems.append((index, entry["stream"]))
    return problems


class RolloutMarks(BaseCallback):
    """Records the market generator states at the start and at the end of every rollout. The end of a rollout is
    right before the PPO update and the start of the next one is right after it."""

    def __init__(self, bundle, marks, actions):
        super().__init__()
        self.market = bundle.market
        self.marks = marks
        self.actions = actions

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.marks.append(("start", market_streams(self.market)))

    def _on_rollout_end(self):
        self.marks.append(("end", market_streams(self.market)))
        self.actions.append(hashlib.sha256(self.model.rollout_buffer.actions.tobytes()).hexdigest())


EXPECTED_DRAWS = {"initial_inventory": 3, "midprice_model": 200, "arrival_model": 200, "fill_probability_model": 200}


def check_crn_draws():
    seed = DEV_SEED
    logs = {}
    marks = {arm: [] for arm in ARMS}
    actions = {arm: [] for arm in ARMS}
    after_update = {arm: [] for arm in ARMS}
    for arm in ARMS:
        # One arm at a time: build_arm seeds the global generators, and learn_checked wants them unchanged.
        bundle = build(arm, seed)
        logs[arm] = install_recorders(bundle)
        for _ in range(2):
            guarded(bundle, GUARDED_STEPS, callback=RolloutMarks(bundle, marks[arm], actions[arm]))
            after_update[arm].append(market_streams(bundle.market))
        release(bundle)
    for arm in ARMS[1:]:
        need(marks[arm] == marks["A"], f"Arm {arm}: the market generators differ from Arm A before or after an update.")
    first = marks["A"]
    need([kind for kind, _ in first] == ["start", "end", "start", "end"], f"The rollout marks are {first}.")
    need(first[1][1] == first[2][1], "A PPO update moved a market generator.")
    need(first[1][1] != first[0][1] and first[3][1] != first[2][1], "A rollout did not move the market generators.")
    for arm in ARMS:
        ends = [mark for kind, mark in marks[arm] if kind == "end"]
        need(after_update[arm] == ends, f"Arm {arm}: the market generators after a guarded chunk are not those of "
                                        "the end of its last rollout, so the last PPO update moved them.")
    compare_draw_logs(logs)
    counts = {stream: len(values) for stream, values in stream_sequences(logs["A"]).items()}
    need(counts == EXPECTED_DRAWS, f"The draws per stream are {counts}, not {EXPECTED_DRAWS}.")
    for arm in ARMS:
        problems = replay_log(logs[arm], seed)
        need(not problems, f"Arm {arm}: draws that differ from the independent generators: {problems[:3]}.")
    # The comparison must see a draw too many, swapped streams and another seed.
    refuses(AssertionError, compare_draw_logs, {"A": logs["A"], "X": list(logs["A"]) + [logs["A"][-1]]})
    names = {"midprice_model": "arrival_model", "arrival_model": "midprice_model"}
    swapped = [dict(entry, stream=names.get(entry["stream"], entry["stream"])) for entry in logs["A"]]
    refuses(AssertionError, compare_draw_logs, {"A": logs["A"], "X": swapped})
    need(replay_log(logs["A"], OTHER_DEV_SEED), "The draws of one seed replayed on another seed without a difference.")
    distinct = len({tuple(values) for values in actions.values()})
    need(distinct >= 2, "All four arms sampled the same actions, so the policies did not act differently.")
    return {"seed": seed, "rollouts_per_arm": 2, "draws_per_stream": counts, "draws_equal_in_all_arms": True,
            "replayed_on_independent_generators": "all draws of all 4 arms", "update_leaves_market_generators": True,
            "market_after_each_chunk_equals_rollout_end": "all 4 arms, both chunks",
            "arms_with_distinct_actions": distinct,
            "controls": "an extra draw, swapped streams and another seed are all detected"}


# A fresh Python process loads the saved model with plain PPO.load, without any environment.
FRESH_LOAD = """
import hashlib
import json
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

path, arm, output = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_num_threads(1)
with open(path, "rb") as stream:
    model = PPO.load(stream, device="cpu")
import src.symmetric_policy as module
from src.action_maps import physical_grid
from src.arm_factory import parameter_hash
module.validate_loaded_policy(model, arm)
grid = physical_grid()
policy = model.policy
if hasattr(policy, "projected_mean"):
    means = module.means_of(policy, grid)
else:
    with torch.no_grad():
        means = policy.get_distribution(policy.obs_to_tensor(grid)[0]).distribution.mean.cpu().numpy()
digest = hashlib.sha256()
for name, parameter in policy.named_parameters():
    entry = policy.optimizer.state[parameter]
    digest.update(name.encode())
    digest.update(repr(float(entry["step"])).encode())
    digest.update(entry["exp_avg"].numpy().tobytes())
    digest.update(entry["exp_avg_sq"].numpy().tobytes())
np.savez(output, quotes=module.deterministic_quotes(model, arm, grid), means=means)
print(json.dumps({"module": type(policy).__module__, "name": type(policy).__name__, "file": module.__file__,
                  "threads": torch.get_num_threads(), "policy_hash": parameter_hash(model),
                  "adam_hash": digest.hexdigest(), "log_std": policy.log_std.detach().tolist(),
                  "env_is_none": model.get_env() is None}))
"""


def deterministic_episode(loaded, arm):
    """One full deterministic episode of the reloaded model on its own fresh development environment: 100 steps in
    1,000 trajectories, with loaded.predict(obs, deterministic=True) handed straight to the VecEnv of the arm. Arms A
    and C hand physical depths to the market, Arms B and D hand latent numbers that their wrapper maps once. A spy on
    the market adapter records the depths that the market really got, and they must equal deterministic_quotes at
    every step. Only counts and finiteness are reported, never the returns of a development episode."""
    evaluation = build(arm, OTHER_DEV_SEED)
    inner = evaluation.env.venv.venv if arm in LATENT_ARMS else evaluation.env.venv
    executed = []
    original = inner.step_async

    def spy(actions):
        executed.append(np.array(actions, copy=True))
        return original(actions)

    inner.step_async = spy
    try:
        env = evaluation.env
        size = env.num_envs
        need(size == factory.N_EPISODES == 1000, f"Arm {arm}: the evaluation has {size} environments, not 1,000.")
        obs = env.reset()
        for step in range(EPISODE_STEPS):
            quotes = deterministic_quotes(loaded, arm, obs)
            actions, _ = loaded.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(actions)
            need(len(executed) == step + 1, f"Arm {arm}, step {step}: the market adapter got {len(executed)} actions.")
            need(executed[-1].dtype == np.float32 and np.array_equal(executed[-1], quotes),
                 f"Arm {arm}, step {step}: the depths that the market got differ from deterministic_quotes.")
            need(bool(np.isfinite(obs).all()) and bool(np.isfinite(rewards).all()),
                 f"Arm {arm}, step {step}: an observation or a reward is not finite.")
            ended = int(np.sum(dones))
            need(ended == (size if step == EPISODE_STEPS - 1 else 0),
                 f"Arm {arm}, step {step}: {ended} of {size} trajectories ended.")
        need(all("episode" in info and info["episode"]["l"] == EPISODE_STEPS and math.isfinite(info["episode"]["r"])
                 for info in infos), f"Arm {arm}: a trajectory has no finite episode record of 100 steps.")
        if arm in LATENT_ARMS:
            need(evaluation.wrapper.map_calls == EPISODE_STEPS, f"Arm {arm}: the wrapper did not map once per step.")
        return {"steps": EPISODE_STEPS, "trajectories": size, "ended_at_step": EPISODE_STEPS,
                "executed_depths_equal_deterministic_quotes": True, "all_finite": True,
                "action_path": "latent numbers mapped once by the wrapper" if arm in LATENT_ARMS
                else "physical depths straight to the market"}
    finally:
        inner.__dict__.pop("step_async", None)
        release(evaluation)


def check_save_and_reload():
    grid = physical_grid()
    facts = {}
    with tempfile.TemporaryDirectory() as folder:
        for arm in ARMS:
            bundle = trained_bundle(arm)
            started = time.perf_counter()
            data = save_bytes(bundle.model)
            save_seconds = time.perf_counter() - started
            market_before, global_before = market_streams(bundle.market), rng_fingerprint()
            # No environment is given, as in the evaluation. PPO.load reseeds the global generators, so they are
            # put back, and the market of the trained bundle must not move.
            started = time.perf_counter()
            with preserved_global_rng():
                loaded = PPO.load(io.BytesIO(data), env=None, device="cpu")
            reload_seconds = time.perf_counter() - started
            need(market_streams(bundle.market) == market_before, f"Arm {arm}: loading moved the market generators.")
            need(rng_fingerprint() == global_before, f"Arm {arm}: loading moved a global generator.")
            need(loaded.get_env() is None, f"Arm {arm}: the loaded model has an environment.")
            need(parameter_hash(loaded) == parameter_hash(bundle.model), f"Arm {arm}: the reloaded policy differs.")
            need(adam_state_hash(loaded) == adam_state_hash(bundle.model), f"Arm {arm}: the Adam state differs.")
            need(type(loaded.policy) is type(bundle.model.policy), f"Arm {arm}: the policy class differs.")
            need(guard_hook_counts(loaded) == (0, 0, 0, 0), f"Arm {arm}: the reloaded model has hooks.")
            validate_loaded_policy(loaded, arm)
            quotes = deterministic_quotes(bundle.model, arm, grid)
            means = raw_means(bundle.model.policy, grid)
            need(np.array_equal(deterministic_quotes(loaded, arm, grid), quotes), f"Arm {arm}: other quotes.")
            need(np.array_equal(raw_means(loaded.policy, grid), means), f"Arm {arm}: other raw means.")
            path = Path(folder) / f"arm_{arm}.zip"
            path.write_bytes(data)
            output = Path(folder) / f"arm_{arm}.npz"
            command = [sys.executable, "-B", "-c", FRESH_LOAD, str(path), arm, str(output)]
            report = json.loads(run_jobs({"fresh": command}, PARITY_TIMEOUT)["fresh"].strip().splitlines()[-1])
            with np.load(output) as archive:
                child_quotes, child_means = archive["quotes"].copy(), archive["means"].copy()
            need(np.array_equal(child_quotes, quotes), f"Arm {arm}: a fresh process gives other quotes.")
            need(np.array_equal(child_means, means), f"Arm {arm}: a fresh process gives other raw means.")
            need(report["policy_hash"] == parameter_hash(bundle.model), f"Arm {arm}: the fresh policy hash differs.")
            need(report["adam_hash"] == adam_state_hash(bundle.model), f"Arm {arm}: the fresh Adam hash differs.")
            need(report["log_std"] == bundle.model.policy.log_std.detach().tolist(), f"Arm {arm}: log_std differs.")
            need(report["env_is_none"] is True and report["threads"] == 1, f"Arm {arm}: bad fresh report {report}.")
            need(report["module"] == type(bundle.model.policy).__module__
                 and report["name"] == type(bundle.model.policy).__name__, f"Arm {arm}: the policy class differs.")
            need(Path(report["file"]).resolve() == (ROOT / "src" / "symmetric_policy.py").resolve(),
                 f"Arm {arm}: the fresh process imported {report['file']}.")
            facts[arm] = {"policy_hash": report["policy_hash"], "adam_hash": report["adam_hash"],
                          "quotes_hash": hashlib.sha256(quotes.tobytes()).hexdigest(),
                          "means_hash": hashlib.sha256(means.tobytes()).hexdigest(), "states": len(grid),
                          "policy_class": report["name"], "log_std": report["log_std"]}
            started = time.perf_counter()
            episode = deterministic_episode(loaded, arm)
            evaluation_seconds = time.perf_counter() - started
            timings = {"train_100k_steps": round(RUN.timings[arm], 2), "save": round(save_seconds, 2),
                       "reload": round(reload_seconds, 2), "evaluation": round(evaluation_seconds, 2)}
            timings["total"] = round(sum(timings.values()), 2)
            facts[arm]["timings_seconds"] = timings
            facts[arm]["deterministic_episode"] = episode
            facts["evaluation_" + arm] = (
                f"{episode['steps']} steps x {episode['trajectories']} trajectories, all ended at step "
                f"{episode['steps']}, quotes equal, finite | s: train {timings['train_100k_steps']}, "
                f"save {timings['save']}, reload {timings['reload']}, eval {timings['evaluation']}, "
                f"total {timings['total']}")
    return facts


def check_post_reload_training():
    """A model loaded into a separate fresh development environment must go on with learn_checked: this is a check
    of the guards after a reload, not a way to resume main runs."""
    grid = physical_grid()
    facts = {}
    for arm in ARMS:
        source = trained_bundle(arm)
        data = save_bytes(source.model)
        fresh = build(arm)
        wrong = build("B" if arm in ("A", "C") else "A")
        with preserved_global_rng():
            # An environment with the other action space must be refused.
            refuses(ValueError, PPO.load, io.BytesIO(data), env=wrong.env, device="cpu")
            loaded = PPO.load(io.BytesIO(data), env=fresh.env, device="cpu")
        factory.check_optimizer(loaded.policy)
        validate_loaded_policy(loaded, arm)
        need(loaded.policy.log_std.numel() == factory.LOG_STD_WEIGHTS[arm], f"Arm {arm}: log_std has another size.")
        counts = guard_hook_counts(loaded)
        need(counts == (0, 0, 0, 0), f"Arm {arm}: the reloaded model has hooks.")
        # The reload drops the last observation, so learn_checked must refuse to go on. A reset of the fresh
        # environment gives the last observation that a new chunk starts from.
        refuses(ValueError, guarded, loaded, GUARDED_STEPS, arm, seed=DEV_SEED, match="no last observation")
        check_clean(loaded, counts, f"Arm {arm} refused")
        loaded._last_obs = fresh.env.reset()
        loaded._last_episode_starts = np.ones((fresh.env.num_envs,), dtype=bool)
        report = guarded(loaded, GUARDED_STEPS, arm, seed=DEV_SEED)
        need(report.optimizer_step_count == report.checked_clip_count == report.post_step_checks == 30
             and report.adam_step_after == 60 and report.n_updates_after == 6
             and report.timesteps_after == 2 * GUARDED_STEPS and not report.first_rollout_checked,
             f"Arm {arm}: the guarded chunk after the reload has wrong counts.")
        check_clean(loaded, counts, f"Arm {arm} reloaded")
        factory.check_optimizer(loaded.policy)
        need(all(bool(torch.isfinite(parameter).all()) for parameter in loaded.policy.parameters()),
             f"Arm {arm}: a parameter is not finite after the chunk.")
        need(loaded.policy.log_std.numel() == factory.LOG_STD_WEIGHTS[arm], f"Arm {arm}: log_std changed size.")
        symmetry = None
        if arm in ("C", "D"):
            symmetry = check_equivariance(loaded.policy, arm, grid)
        # A poisoned gradient after the reload must stop the run and change nothing.
        before = (parameter_hash(loaded), adam_state_hash(loaded))
        weight = loaded.policy.mlp_extractor.policy_net[0].weight
        handle = weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        try:
            refuses(FloatingPointError, guarded, loaded, GUARDED_STEPS, arm, seed=DEV_SEED,
                    match="gradient norm is not finite")
        finally:
            handle.remove()
        need((parameter_hash(loaded), adam_state_hash(loaded)) == before,
             f"Arm {arm}: after the poisoned gradient the parameters and Adam are not unchanged.")
        check_clean(loaded, counts, f"Arm {arm} poisoned")
        facts[arm] = {"adam_step_after": report.adam_step_after, "policy_hash": report.parameter_hash_after,
                      "mirror_gap_after": symmetry, "log_std": loaded.policy.log_std.detach().tolist(),
                      "wrong_action_space": "refused", "poisoned_gradient": "refused, parameters and Adam unchanged"}
        release(fresh, wrong)
    return facts


def counts_of(bundle):
    model = bundle.model
    steps = sorted({int(float(entry["step"])) for entry in model.policy.optimizer.state.values()})
    return {"timesteps": model.num_timesteps, "updates": model._n_updates, "adam_steps": steps}


def run_chunk_pair(arm, after_chunked=None):
    """Trains 2 x 100,000 steps and 1 x 200,000 steps from the same start and returns both summaries and counts.
    Each summary is taken right after its own run, because it holds the global generators of the process.
    after_chunked, if given, runs between the end of the chunked run and its summary (for the negative test)."""
    chunked = build(arm)
    whole = None
    try:
        guarded(chunked)
        second = guarded(chunked)
        if after_chunked is not None:
            after_chunked()
        one = run_summary(chunked)
        one_counts = counts_of(chunked)
        need(second.timesteps_after == 2 * GUARDED_STEPS and second.adam_step_after == 60,
             f"Arm {arm}: the second chunk ended with wrong counts.")
        whole = build(arm)
        report = guarded(whole, 2 * GUARDED_STEPS)
        other = run_summary(whole)
        other_counts = counts_of(whole)
        need(report.rollouts_completed == 2 and report.optimizer_step_count == 60,
             f"Arm {arm}: the continuous run has wrong counts.")
        return one, other, {"chunked": one_counts, "continuous": other_counts}
    finally:
        release(*[bundle for bundle in (chunked, whole) if bundle is not None])


def check_chunk_equivalence():
    facts = {}
    for arm in ARMS:
        one, other, counts = run_chunk_pair(arm)
        for name in one:
            need(one[name] == other[name], f"Arm {arm}: 2 x 100,000 and 1 x 200,000 steps differ in {name}.")
        wanted = {"timesteps": 2 * GUARDED_STEPS, "updates": 6, "adam_steps": [60]}
        need(counts["chunked"] == counts["continuous"] == wanted, f"Arm {arm}: the counts are {counts}.")
        facts[arm] = {"policy_hash": one["policy"], "adam_hash": one["adam"], "same": sorted(one), "counts": wanted}
    # What SB3 itself does with a chunk of 2048 steps, measured and not assumed.
    probe = build("A")
    probe.model.learn(total_timesteps=2048, reset_num_timesteps=False)
    facts["learn_2048"] = f"SB3 learn(2048) ran {probe.model.num_timesteps:,} steps, one full rollout"
    need(probe.model.num_timesteps == GUARDED_STEPS, f"learn(2048) ran {probe.model.num_timesteps} steps.")
    release(probe)
    return facts


def check_calibration_replay():
    record = frozen_record()
    strict = RUN.args.require_laptop_hashes
    note_seed("calibration_offline", *calib.INIT_SEEDS, *calib.NOISE_SEEDS)
    # With the laptop hashes required this stops on another runtime. Otherwise another runtime only reports.
    result = calib.replay_calibration(calib.CONFIG_PATH, require_same_runtime=strict)
    need(result["calibration"] == record.calibration, "The replay used other numbers than the file.")
    facts = {"warnings": [], "same_runtime": result["same_runtime"], "largest_difference": result["largest_difference"],
             "count_differences": result["count_differences"], "flagged": result["flagged"],
             "source_changes": list(result["source_changes"])}
    if result["same_runtime"]:
        need(result["largest_difference"] <= calib.REPLAY_TOLERANCE and result["count_differences"] == 0,
             "The replay on the runtime of the freeze is not exact.")
        facts["verdict"] = ("exact on the runtime of the freeze" if result["largest_difference"] == 0.0
                            else f"within the replay tolerance {calib.REPLAY_TOLERANCE} on the runtime of the freeze, "
                                 f"largest difference {result['largest_difference']:.3e}")
        return facts
    need(result["largest_difference"] <= CROSS_RUNTIME_LIMIT,
         f"The replay differs by {result['largest_difference']:.3e}, more than {CROSS_RUNTIME_LIMIT} on another "
         "runtime.")
    if result["flagged"]:
        facts["warnings"].append(f"the replay on another runtime differs by {result['largest_difference']:.2e} "
                                 f"(hint {calib.OTHER_RUNTIME_HINT}) and in {result['count_differences']} counts")
    # A refit is only a diagnostic here. Another runtime may take another path to a very close point.
    found = calib.fit_calibration(calib.calibration_grid(), calib.noise_table())
    recorded = record.payload["search"]["parameters"]
    deltas = {name: abs(found["parameters"][name] - recorded[name]) for name in calib.PARAMETERS}
    facts["refit_deltas"] = deltas
    if max(deltas.values()) > REFIT_TOLERANCE:
        facts["warnings"].append(f"the refit differs from the file by {max(deltas.values()):.2e}, "
                                 f"more than {REFIT_TOLERANCE}")
    facts["verdict"] = "the frozen numbers replay within the cross-runtime limit; the refit is a diagnostic only"
    return facts


def check_final_verification():
    """Always the last check: nothing changed on disk, the required files are the ones that were hashed first, mbt_gym
    is still at the pinned commit with a clean tree, and every seed that was used belongs to an allowed role."""
    now = guarded_state()
    before = EARLY_STATE if EARLY_STATE is not None else RUN.before
    changed = folders_changed(before, now)
    need(not changed, f"These folders changed or hold a file that cannot be read: {changed}.")
    RUN.sources_after = source_hashes()
    moved = [name for name in GATE_FILES
             if not source_same((RUN.sources_before or {}).get(name), RUN.sources_after.get(name))]
    need(not moved, f"These required files changed, disappeared or cannot be read: {moved}.")
    warnings = []
    final, _ = attempt(lambda: git_state(simulator_folder()))
    RUN.simulator_final = final
    message = (f"mbt_gym ends with {describe_git(final)} and started with {describe_git(RUN.simulator_start)}; it must "
               f"be a clean tree at the full pinned commit {MBT_GYM_COMMIT} both times")
    if not (simulator_pinned(final) and simulator_same(RUN.simulator_start, final)):
        need(not RUN.args.require_laptop_hashes, message + ".")
        warnings.append(message)
    seeds = factory.registry_seeds()
    for category, used in RUN.seeds.items():
        if category == "unit_test_local":
            need(all(0 < seed < 1000 or seed == 2026 for seed in used), f"unit_test_local seeds {sorted(used)}.")
            continue
        for seed in used:
            roles = {name for name, values in seeds.items() if seed in values}
            need(roles and roles <= ALLOWED_ROLES[category], f"The seed {seed:,} of {category} is in the registry "
                                                             f"roles {sorted(roles)}.")
    return {"warnings": warnings, "folders_unchanged": list(GUARDED_FOLDERS),
            "files_seen": sum(len(v or {}) for v in now.values()), "required_files_unchanged": len(GATE_FILES),
            "mbt_gym_at_end": describe_git(final),
            "seeds": {category: sorted(used) for category, used in RUN.seeds.items()}}


ALL_MODES = ("fast", "default", "all")
LONG_MODES = ("default", "all")
BASE = ("environment", "seed_registry")
BUILT = BASE + ("frozen_calibration_and_handoff",)
# (name, the modes it runs in, the check, the checks that it needs). A check whose prerequisite failed or was skipped
# is skipped as well, and a skipped check keeps the gate from passing.
CHECKS = (
    ("source_snapshot", ALL_MODES, check_source_snapshot, ()),
    ("environment", ALL_MODES, check_environment, ("source_snapshot",)),
    ("seed_registry", ALL_MODES, check_seed_registry, ("environment",)),
    ("action_maps_and_wrapper", ALL_MODES, check_action_maps, BASE),
    ("reflection_policies", ALL_MODES, check_reflection_policies, BASE),
    ("frozen_calibration_and_handoff", ALL_MODES, check_frozen_calibration, BASE),
    ("four_arm_factory", ALL_MODES, check_four_arms, BUILT),
    ("numerical_guards_smoke", ALL_MODES, check_guards_smoke, BUILT),
    ("projection_and_disk", ALL_MODES, check_projection, ("numerical_guards_smoke",)),
    ("stage2_parity_100k", LONG_MODES, check_stage2_parity, BASE + ("numerical_guards_smoke",)),
    ("market_path_equivalence", ("all",), check_market_path_equivalence, BUILT),
    ("crn_draw_check", ("all",), check_crn_draws, BUILT + ("numerical_guards_smoke",)),
    ("save_and_reload", ("all",), check_save_and_reload, BUILT + ("numerical_guards_smoke",)),
    ("post_reload_guarded_training", ("all",), check_post_reload_training, BUILT + ("numerical_guards_smoke",)),
    ("chunk_equivalence", ("all",), check_chunk_equivalence, BUILT + ("numerical_guards_smoke",)),
    ("calibration_replay", ("all",), check_calibration_replay, BUILT),
    ("final_verification", ALL_MODES, check_final_verification, ()),
)


def plain(value):
    """Turns numpy values and paths into plain JSON values. A NaN, an infinite number or a type that has no JSON
    form stops here, inside the check that made it."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, set):
        return [plain(item) for item in sorted(value)]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"The value {value} is not finite.")
        return value
    raise TypeError(f"A value of the type {type(value).__name__} cannot be written as JSON.")


def short(text):
    return re.sub(r"\b([0-9a-f]{16})[0-9a-f]{48}\b", r"\1...", text)


def show(facts):
    for key, value in facts.items():
        if key == "warnings":
            continue
        text = value if isinstance(value, str) else json.dumps(plain(value), sort_keys=True)
        text = short(text)
        print(f"      {key}: {text[:170]}{'...' if len(text) > 170 else ''}")


def where(error):
    frames = traceback.extract_tb(error.__traceback__)
    return f"{Path(frames[-1].filename).name}:{frames[-1].lineno} in {frames[-1].name}" if frames else "unknown"


def run_checks(mode):
    chosen = [entry for entry in CHECKS if mode in entry[1]]
    results = []
    unfinished = set()
    for index, (name, _, function, needs) in enumerate(chosen, 1):
        print(f"[{index}/{len(chosen)}] {name}", flush=True)
        blocked = [other for other in needs if other in unfinished]
        if blocked:
            record = {"name": name, "status": "SKIPPED", "seconds": 0.0,
                      "reason": f"prerequisite {', '.join(blocked)} did not pass"}
            print(f"    SKIPPED: {record['reason']}")
        else:
            start = time.perf_counter()
            try:
                facts = plain(function())
                json.dumps(facts, allow_nan=False)
                record = {"name": name, "status": "PASS", "seconds": round(time.perf_counter() - start, 2),
                          "facts": facts}
            except Exception as error:
                record = {"name": name, "status": "FAIL", "seconds": round(time.perf_counter() - start, 2),
                          "error": f"{type(error).__name__}: {error}", "where": where(error),
                          "traceback": traceback.format_exc()[-2500:]}
            finally:
                RUN.close_built()
            print(f"    {record['status']} in {record['seconds']:.1f} s")
            if record["status"] == "PASS":
                show(record["facts"])
                for warning in record["facts"].get("warnings", []):
                    print(f"    WARNING: {warning}")
            else:
                print("      " + short(record["error"])[:600])
                print(f"      at {record['where']}")
        if record["status"] != "PASS":
            unfinished.add(name)
        results.append(record)
    return results


def attempt(function):
    """Returns the value and no error, or no value and the error text, so a report never stops on one failure."""
    try:
        return function(), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def frozen_section():
    try:
        raw, lf = calib.byte_hashes(calib.CONFIG_PATH.read_bytes())
    except OSError as error:
        return {"read_status": "unavailable", "path": "configs/stage3_calibration.json", "raw_sha256": None,
                "lf_sha256": None, "pinned_sha256": FROZEN_CALIBRATION_SHA256, "matches_pinned": False,
                "error": f"{type(error).__name__}: {error}"}
    return {"read_status": "ok", "path": "configs/stage3_calibration.json", "raw_sha256": raw, "lf_sha256": lf,
            "pinned_sha256": FROZEN_CALIBRATION_SHA256, "matches_pinned": FROZEN_CALIBRATION_SHA256 in (raw, lf),
            "error": None}


def git_clean(record):
    return isinstance(record, dict) and record.get("status") == "ok" and record.get("clean") is True


def check_contract(results):
    """Compares the results with the exact contract of --all: the 17 names once each and in order, all PASS, none
    SKIPPED. Returns the counts and the list of problems, which is empty only for a complete run."""
    names = [entry["name"] for entry in results]
    problems = []
    if [name for name, modes, _, _ in CHECKS if "all" in modes] != list(ALL_CHECK_NAMES):
        problems.append("the list CHECKS no longer holds the 17 checks of the contract")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        problems.append(f"checks that ran more than once: {repeated}")
    missing = [name for name in ALL_CHECK_NAMES if name not in names]
    unknown = [name for name in names if name not in ALL_CHECK_NAMES]
    if missing:
        problems.append(f"checks that did not run: {missing}")
    if unknown:
        problems.append(f"checks that are not in the contract: {unknown}")
    if not (repeated or missing or unknown) and names != list(ALL_CHECK_NAMES):
        problems.append("the checks ran in another order than the contract")
    skipped = sum(entry["status"] == "SKIPPED" for entry in results)
    if skipped:
        problems.append(f"{skipped} checks were skipped")
    failed = [entry["name"] for entry in results if entry["status"] == "FAIL"]
    if failed:
        problems.append(f"checks that failed: {failed}")
    return {"expected": len(ALL_CHECK_NAMES), "found": len(names), "skipped": skipped, "problems": problems}


def build_receipt(mode, results, started, seconds):
    """Builds the receipt. Every part that can fail is read inside attempt, so a run that failed because something
    is missing still gives a receipt, with passed and production_authorised false. The git records of the repo and of
    mbt_gym are read again here, right before the receipt, and compared with those of the start."""
    runtime, runtime_error = attempt(calib.runtime_info)
    git, git_error = attempt(calib.git_provenance)
    gate_git, gate_git_error = attempt(lambda: git_state(ROOT, GATE_FILES))
    simulator_end, simulator_error = attempt(lambda: git_state(simulator_folder()))
    frozen = frozen_section()
    before = RUN.sources_before or {}
    after = RUN.sources_after if RUN.sources_after is not None else source_hashes()
    passed = bool(results) and all(entry["status"] == "PASS" for entry in results)
    contract = check_contract(results)
    start_git = RUN.git_start
    commits = (start_git or {}).get("commit"), (gate_git or {}).get("commit")
    conditions = {
        "mode_is_all": mode == "all",
        "laptop_hashes_required": bool(RUN.args.require_laptop_hashes),
        "all_selected_checks_passed": passed,
        "all_17_checks_ran_and_passed": not contract["problems"],
        "pinned_runtime_and_mbt_gym": RUN.pinned_ok is True,
        "mbt_gym_pinned_and_clean_at_start": simulator_pinned(RUN.simulator_start),
        "mbt_gym_pinned_and_clean_at_end": simulator_pinned(simulator_end),
        "mbt_gym_same_at_start_and_end": simulator_same(RUN.simulator_start, simulator_end),
        "frozen_calibration_is_pinned": frozen["matches_pinned"],
        "required_files_unchanged": sources_unchanged(before, after),
        "git_clean_on_required_files": git_clean(start_git) and git_clean(gate_git),
        "git_head_recorded": bool(commits[0]) and commits[0] == commits[1],
    }
    warnings = [f"{entry['name']}: {text}" for entry in results for text in entry.get("facts", {}).get("warnings", [])]
    return plain({
        "schema": RECEIPT_SCHEMA, "version": RECEIPT_VERSION, "mode": mode,
        "require_laptop_hashes": bool(RUN.args.require_laptop_hashes),
        "started_utc": started.strftime(calib.TIME_FORMAT), "seconds": round(seconds, 1),
        "passed": passed, "production_authorised": all(conditions.values()),
        "authorisation_conditions": conditions, "check_contract": contract, "warnings": warnings,
        "runtime": runtime, "runtime_error": runtime_error, "git": git, "git_error": git_error,
        "git_required_files_at_start": start_git, "git_required_files": gate_git,
        "git_required_files_error": gate_git_error,
        "mbt_gym_at_start": RUN.simulator_start, "mbt_gym_at_end": simulator_end,
        "mbt_gym_at_end_error": simulator_error, "mbt_gym_after_the_checks": RUN.simulator_final,
        "frozen_calibration": frozen, "required_files_before": before, "required_files_after": after,
        "seeds": {category: sorted(used) for category, used in RUN.seeds.items()},
        "checks": [{key: value for key, value in entry.items() if key != "traceback"} for entry in results],
    })


def receipt_problem(path):
    """Returns why a receipt must not be written to this path, or None. It must not exist, must not lie in a folder
    of the code (src, configs, scripts) or in .git, and must not be a required file such as Plan.md."""
    resolved = Path(path).resolve()
    if resolved.exists():
        return f"The receipt {path} already exists. A receipt is never overwritten."
    for folder in PROTECTED_FOLDERS:
        base = (ROOT / folder).resolve()
        if resolved == base or base in resolved.parents:
            return f"The receipt {path} would lie in {folder}, which must not receive a receipt."
    if any(resolved == (ROOT / name).resolve() for name in GATE_FILES):
        return f"The receipt {path} would replace a required file."
    return None


class ReceiptNotWritten(Exception):
    """Nothing exists under the final name of the receipt."""


def write_receipt(receipt, path):
    """Writes the receipt as a new file. It goes into a temporary file next to the target, is flushed to disk and is
    linked under its final name, so a file that exists is never replaced. A failure before the link raises
    ReceiptNotWritten. After the link the receipt is published and stays, whatever else goes wrong: then the result
    lists the problems (the temporary file, the read back) with the path and the expected SHA-256. The file is read
    back once, for the comparison and for the SHA-256."""
    text = json.dumps(receipt, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    data = text.encode("ascii")
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate = calib.write_candidate(text, path.parent, path.name)
    except OSError as error:
        raise ReceiptNotWritten(f"The temporary file for {path} could not be written: {error}") from None
    try:
        os.link(candidate, path)
    except FileExistsError:
        calib.remove_candidate(candidate, quiet=True)
        raise ReceiptNotWritten(f"{path} already exists. A receipt is never overwritten.") from None
    except OSError as error:
        calib.remove_candidate(candidate, quiet=True)
        raise ReceiptNotWritten(f"The folder {path.parent} does not support hard links ({error}), which the receipt "
                                "needs to be written without a chance of overwriting a file.") from None
    problems = []
    try:
        calib.remove_candidate(candidate)
    except OSError as error:
        problems.append(f"the temporary file {candidate} could not be removed: {error}")
    actual = None
    try:
        found = path.read_bytes()
    except OSError as error:
        problems.append(f"the receipt could not be read back: {error}")
    else:
        actual = hashlib.sha256(found).hexdigest()
        if found != data:
            problems.append("the receipt on disk differs from what was written")
    return {"path": str(path), "expected_sha256": hashlib.sha256(data).hexdigest(), "actual_sha256": actual,
            "problems": problems}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Stage 3 gate. Read-only unless --write-receipt is given.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast", action="store_true", help="contract checks, frozen calibration, 4 arms, guard smoke")
    modes.add_argument("--all", action="store_true", help="default plus the market and draw checks, reload, chunks")
    parser.add_argument("--require-laptop-hashes", action="store_true",
                        help="require the pinned runtime and the recorded Stage 2 hashes")
    parser.add_argument("--write-receipt", nargs="?", const="", default=None, metavar="PATH",
                        help="write one JSON receipt, by default below results/raw/stage3-gate")
    arguments = parser.parse_args(argv)
    arguments.mode = "fast" if arguments.fast else "all" if arguments.all else "default"
    if arguments.require_laptop_hashes and arguments.mode == "fast":
        parser.error("--require-laptop-hashes needs the parity, so it cannot be used with --fast.")
    return arguments


def main(argv=None):
    global RUN
    arguments = parse_arguments(argv)
    RUN = RunState(arguments)
    started = datetime.datetime.now(datetime.timezone.utc)
    target = None
    if arguments.write_receipt is not None:
        name = f"stage3-gate-{arguments.mode}-{started.strftime('%Y%m%dT%H%M%SZ')}.json"
        target = Path(arguments.write_receipt) if arguments.write_receipt else RECEIPT_FOLDER / name
        problem = receipt_problem(target)
        if problem is not None:
            print(problem)
            return 2
    factory.configure_torch_threads()
    RUN.before = EARLY_STATE if EARLY_STATE is not None else guarded_state()
    RUN.sources_before = EARLY_SOURCES if EARLY_SOURCES is not None else source_hashes()
    RUN.git_start, _ = attempt(lambda: git_state(ROOT, GATE_FILES))
    print(f"Stage 3 gate, mode {arguments.mode}, {calib.runtime_info()['platform']}, torch {torch.__version__}")
    begin = time.perf_counter()
    try:
        results = run_checks(arguments.mode)
    finally:
        RUN.close_all()
    seconds = time.perf_counter() - begin
    passed = all(entry["status"] == "PASS" for entry in results)
    print("\nSummary")
    for entry in results:
        notes = len(entry.get("facts", {}).get("warnings", []))
        extra = f"  ({notes} warning)" if notes else ""
        print(f"  {entry['status']:7} {entry['seconds']:7.1f} s  {entry['name']}{extra}")
    failed = sum(entry["status"] == "FAIL" for entry in results)
    skipped = sum(entry["status"] == "SKIPPED" for entry in results)
    print(f"{'ALL CHECKS PASSED' if passed else f'THE GATE FAILED ({failed} failed, {skipped} skipped)'} "
          f"in {seconds:.1f} s (mode {arguments.mode})")
    receipt = build_receipt(arguments.mode, results, started, seconds)
    unmet = [name for name, value in receipt["authorisation_conditions"].items() if not value]
    print(f"production_authorised: {receipt['production_authorised']}"
          + (f" (not met: {', '.join(unmet)})" if unmet else ""))
    print("Before the long batch: set the Windows sleep and hibernate to Never and plug in the laptop. "
          "Code cannot check this.")
    code = 0 if passed else 1
    if target is not None:
        try:
            published = write_receipt(receipt, target)
        except ReceiptNotWritten as error:
            print(f"The receipt was not written: {error}")
            code = code or 3
        else:
            if published["problems"]:
                print(f"The receipt {published['path']} is published with the expected SHA-256 "
                      f"{published['expected_sha256']} (found {published['actual_sha256']}), but: "
                      + "; ".join(published["problems"]))
                code = code or 3
            else:
                print(f"receipt {published['path']} written, SHA-256 {published['actual_sha256']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
