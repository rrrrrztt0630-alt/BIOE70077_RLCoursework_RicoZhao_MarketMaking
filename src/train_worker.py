"""One training attempt of the four-arm Stage 3 batches: one arm, one seed, one attempt folder.

scripts/train_arms.py starts it from the repository root, after it has taken the batch lock, scanned the batch and
created the attempt folder. Its command, which only runs with the token and the thread variables that the
orchestrator sets (a copy typed by hand is refused):

    python -B -m src.train_worker --mode main --batch-id b01 --task s06000_D --attempt a01

The worker takes no hyperparameter, seed or budget from the command line. Everything comes from the frozen
batch.json, and the task key only picks one of its tasks. The order of the steps is fixed:

    1. check the launch (thread variables, no PYTHONPATH or PYTHONHOME, -B, the working directory)
    2. verify_against_batch: receipt, frozen files, Module 5 code, git, mbt_gym and the seed scripts, as frozen
    3. import the training code, then check the import closure, the pinned runtime and the thread variables
    4. write started.json
    5. build the arm, check the matched start and the frozen calibration, save ckpt_0.zip
    6. train in learn_checked chunks, check each GuardReport and save a checkpoint after each chunk
    7. copy the last checkpoint to model_final.zip and load it again in a fresh process
    8. check that no temp file is left, repeat the step 2 and 3 checks, check the record, publish train_ok.json

A refusal or an unexpected error in steps 1 to 3 leaves the attempt folder without started.json. Right before
started.json the worker checks once more that the live orchestrator which reserved the folder still holds the batch
lock (its token comes in STAGE3_BATCH_LOCK_TOKEN), so a worker started by hand is refused. An error after step 4
writes failed.json, which stops the batch until I have looked at it (review_ok.json). The worker never prints a
return.

Exit codes: 0 train_ok.json, 2 refused (nothing written), 3 failed.json, 4 a failure without failed.json (the
orchestrator then writes failed.json for it), 5 train_ok.json may or may not be complete: check it by hand.

Other uses:
    python -B -m src.train_worker --self-test      fast checks of the worker helpers, with two short chunks
    python -B -m src.train_worker --reload-check   used by the worker itself for step 7
"""

import argparse
import hashlib
import json
import io
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path

import src.run_ledger as ledger

ROOT = Path(__file__).resolve().parents[1]
MBT_GYM_DIR = ROOT.parent / "mbt_gym"
# Where each module of the training code must come from. src has no __init__.py, so it is a namespace package
# and a package called src somewhere else on sys.path could shadow it; this list catches that.
EXPECTED_MODULES = {"src.action_maps": "src/action_maps.py", "src.arm_factory": "src/arm_factory.py",
                    "src.calibration": "src/calibration.py", "src.numerical_guards": "src/numerical_guards.py",
                    "src.run_ledger": "src/run_ledger.py", "src.seed_registry": "src/seed_registry.py",
                    "src.symmetric_policy": "src/symmetric_policy.py", "check_env": "scripts/check_env.py",
                    "ppo_train": "scripts/ppo_train.py"}
# Packages of the pinned environment. None of them may be loaded from the checkout or from the simulator folder.
OUTSIDE_PACKAGES = ("gym", "numpy", "scipy", "stable_baselines3", "torch")
RELOAD_TIMEOUT = 1800
EXIT_REFUSED, EXIT_FAILED, EXIT_NO_MARKER, EXIT_CHECK_BY_HAND = 2, 3, 4, 5
# The orchestrator passes the token of its batch lock to each worker it starts.
LOCK_TOKEN_VARIABLE = "STAGE3_BATCH_LOCK_TOKEN"
# seed_registry reads seed constants from these two scripts with ast. They never run during training, so they are
# no executable input of a batch; with git they must stay as they were at the commit the batch was frozen at.
SEED_SOURCES = ("scripts/ppo_pilot.py", "scripts/reproduce_cj.py")


class LaunchRefused(RuntimeError):
    """The worker refuses to start. Nothing has been written into the attempt folder."""


def say(text):
    print(f"[{ledger.utc_now()}] {text}", flush=True)


def say_safely(text):
    """say() on the failure path: a log that cannot be written must not stop failed.json."""
    try:
        say(text)
    except Exception:
        pass


def marker_state(folder, name):
    """The one marker lookup of the worker and the orchestrator: "absent" only if lstat raises
    FileNotFoundError, "present" for a plain file, "unknown" for anything else (another error such as
    PermissionError, a link or a folder). os.path.lexists would turn every error into "absent"."""
    try:
        info = os.lstat(Path(folder) / name)
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unknown"
    return "present" if stat.S_ISREG(info.st_mode) else "unknown"


def seed_source_problems(root, commit):
    """With git: the two seed scripts must be tracked and clean in the checkout (git_state) and unchanged between
    commit and HEAD. git diff-tree compares two commits inside the repository, so it also works where git only
    trusts the folder through the safe.directory retry of the ledger."""
    found = ledger.git_state(root, list(SEED_SOURCES))
    if found["status"] != "ok" or not found["clean"]:
        return [f"the seed scripts {list(SEED_SOURCES)} are not committed and clean: "
                f"{found['reason'] or found['dirty']}"]
    code, _, err = ledger._git(root, ["diff-tree", "-r", "--quiet", commit, found["commit"], "--", *SEED_SOURCES])
    if code == 1:
        return [f"the seed scripts changed since the commit {commit[:12]} the batch was frozen at"]
    if code != 0:
        return [f"git could not compare the seed scripts with {commit[:12]}: {err.strip()[:200]}"]
    return []


# ---------------------------------------------------------------------------------------------------------------
# Launch, import and runtime checks

def launch_problems(environ, cwd, path0, dont_write_bytecode, root=ROOT):
    """Why this process was not started the way worker_command and worker_environment start it, or []."""
    found = []
    for name, want in sorted(ledger.WORKER_ENV.items()):
        if environ.get(name) != want:
            found.append(f"{name} is {environ.get(name)!r}, the worker needs {want!r}")
    stripped = sorted(name for name in environ if name.upper() in ledger.STRIPPED_WORKER_VARIABLES)
    if stripped:
        found.append(f"{stripped} must not be set for a worker")
    if not dont_write_bytecode:
        found.append("the worker must run with python -B")
    if not ledger._same_path(cwd, root):
        found.append(f"the working directory is {cwd}, not the repository root {root}")
    if not ledger._same_path(Path(path0 or cwd).resolve(), root):
        found.append(f"sys.path starts with {path0!r}, not the repository root")
    return found


def _under(path, folder):
    """True if path lies in folder. torch gives a few modules a bare relative __file__ (torch.ops: "_ops.py");
    such a name only counts if a file of that name really exists in folder."""
    if not Path(path).is_absolute() and not (Path(folder) / path).exists():
        return False
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


def import_closure_problems(modules, allowed, root=ROOT, mbt_gym_dir=MBT_GYM_DIR):
    """Every module of the process whose file lies in the checkout must be a frozen file or an executable input
    of the batch, every module of EXPECTED_MODULES must come from its own file, mbt_gym must come from the pinned
    checkout next to the repository, and no pinned package may come from either folder. modules is sys.modules
    or a copy of it."""
    found = []
    for name, module in sorted(modules.items()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        if (name == "mbt_gym" or name.startswith("mbt_gym.")) and not _under(file, mbt_gym_dir):
            found.append(f"{name} is not loaded from {mbt_gym_dir}")
        if _under(file, root):
            relative = Path(file).resolve().relative_to(root.resolve()).as_posix()
            if relative not in allowed:
                found.append(f"{name} runs from {relative}, which is neither frozen nor an executable input")
        elif _under(file, mbt_gym_dir) and not (name == "mbt_gym" or name.startswith("mbt_gym.")):
            found.append(f"{name} is loaded from the simulator folder")
    for name, relative in sorted(EXPECTED_MODULES.items()):
        module = modules.get(name)
        file = getattr(module, "__file__", None) if module is not None else None
        if file is None or not ledger._same_path(Path(file).resolve(), (root / relative).resolve()):
            found.append(f"{name} is not loaded from {relative}")
    package = modules.get("src")
    paths = [str(Path(entry).resolve()) for entry in getattr(package, "__path__", [])] if package else []
    if paths != [str((root / "src").resolve())]:
        found.append(f"the package src resolves to {paths}, not only to {root / 'src'}")
    simulator = modules.get("mbt_gym")
    if simulator is None or not _under(getattr(simulator, "__file__", "") or "", mbt_gym_dir):
        found.append(f"mbt_gym is not loaded from {mbt_gym_dir}")
    for name in OUTSIDE_PACKAGES:
        module = modules.get(name)
        file = getattr(module, "__file__", None) if module is not None else None
        if file is None:
            found.append(f"{name} is not loaded")
        elif _under(file, root) or _under(file, mbt_gym_dir):
            found.append(f"{name} is loaded from {file}, inside the checkout or the simulator folder")
    return found


def load_training_modules():
    """Imports numpy, torch, SB3 and the training code of the repository. Only called after the launch checks,
    so the thread variables are already in place when numpy and torch start."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    import src.action_maps as action_maps
    import src.arm_factory as factory
    import src.calibration as calib
    import src.numerical_guards as guards
    import src.symmetric_policy as symmetric
    return argparse.Namespace(np=np, torch=torch, PPO=PPO, configure=configure, action_maps=action_maps,
                              factory=factory, calib=calib, guards=guards, symmetric=symmetric)


def runtime_fingerprint(lib):
    """The runtime fingerprint of the gate (calibration.runtime_info), taken after torch was set to one thread."""
    lib.factory.configure_torch_threads()
    return lib.calib.runtime_info()["fingerprint"]


def thread_env():
    return {name: os.environ.get(name) for name in sorted(ledger.WORKER_ENV)}


# ---------------------------------------------------------------------------------------------------------------
# Hashes of a model and of its generators

def adam_hash(model):
    """The Adam hash of the gate (name, repr(float(step)), exp_avg bytes, exp_avg_sq bytes, in named_parameters
    order), so the parity run can reproduce the recorded laptop hash. At step 0 the optimizer has no state and
    the hash is None. Reading state[parameter] would add empty entries, so an empty state is never indexed."""
    state = model.policy.optimizer.state
    if len(state) == 0:
        return None
    digest = hashlib.sha256()
    for name, parameter in model.policy.named_parameters():
        if parameter not in state:
            raise RuntimeError(f"Adam has state for some parameters, but not for {name}")
        entry = state[parameter]
        digest.update(name.encode())
        digest.update(repr(float(entry["step"])).encode())
        digest.update(entry["exp_avg"].numpy().tobytes())
        digest.update(entry["exp_avg_sq"].numpy().tobytes())
    return digest.hexdigest()


def market_fingerprint(lib, market):
    """SHA-256 of the states of the start-inventory generator and the three stochastic processes of the market."""
    states = lib.factory.market_streams(market)
    return hashlib.sha256(repr(sorted(states.items())).encode()).hexdigest()


def grid_quote_hash(lib, model, arm):
    """SHA-256 of the float32 depths that the deterministic policy executes on the grid of 201 inventories times
    100 decision times (deterministic_quotes, the one function the evaluators use for all four arms)."""
    grid = lib.action_maps.physical_grid()
    if len(grid) != ledger.GRID_STATES:
        raise RuntimeError(f"the grid has {len(grid)} states, not {ledger.GRID_STATES}")
    quotes = lib.np.ascontiguousarray(lib.symmetric.deterministic_quotes(model, arm, grid))
    if quotes.shape != (ledger.GRID_STATES, 2):
        raise RuntimeError(f"the grid quotes have the shape {quotes.shape}, not ({ledger.GRID_STATES}, 2)")
    if quotes.dtype != lib.np.float32 or not bool(lib.np.isfinite(quotes).all()):
        raise FloatingPointError("the grid quotes are not finite float32 depths")
    return hashlib.sha256(quotes.tobytes()).hexdigest()


def calibration_problems(lib, bundle, task):
    """The start of the arm against the batch: B and D carry the frozen calibration, with the pinned file hash
    and with exactly the float32 bits that the frozen file records for the output bias and the log standard
    deviations; A and C carry none. This reads the file again, independently of build_arm."""
    found = []
    calibrated = task["arm"] in ledger.CALIBRATED_ARMS
    source = bundle.calibration.source_sha256 if bundle.calibration is not None else None
    if bundle.calibration_applied is not calibrated:
        found.append(f"Arm {task['arm']}: calibration_applied is {bundle.calibration_applied}")
    if source != task["calibration_sha256"]:
        found.append(f"Arm {task['arm']}: the calibration hash is {source}, the batch has {task['calibration_sha256']}")
    if not calibrated:
        return found
    record = lib.calib.read_calibration()
    if task["calibration_sha256"] not in (record.raw_sha256, record.lf_sha256):
        found.append("configs/stage3_calibration.json is not the file of the batch")
    bits = record.payload["float32_bits"]
    tensors = bundle.model.policy.state_dict()
    applied = {"b_u": tensors["action_net.bias"][0], "b_v": tensors["action_net.bias"][1],
               "log_std_u": tensors["log_std"][0], "log_std_v": tensors["log_std"][1]}
    for name, tensor in sorted(applied.items()):
        got = lib.calib.hex_bits(float(tensor))
        if got != bits[name]:
            found.append(f"Arm {task['arm']}: {name} has the float32 bits {got}, the frozen file has {bits[name]}")
    return found


# ---------------------------------------------------------------------------------------------------------------
# Checkpoints

def _drop_temp(error):
    """A published file whose temp name stayed behind: try once more to remove the temp name."""
    for _ in range(ledger.PUBLISH_RETRIES):
        try:
            os.remove(error.temp)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.25)
    raise error


def publish(temp, target):
    try:
        return ledger.publish_file_exclusive(temp, target)
    except ledger.TempNameLeftError as error:
        _drop_temp(error)
        return error.published


def save_checkpoint(lib, model, folder, step):
    """Saves the model as ckpt_<step>.zip through a reserved temp name and returns its checkpoint record."""
    name = f"ckpt_{step}.zip"
    temp = ledger.reserve_temp_zip(Path(folder) / name)
    model.save(str(temp))
    info = publish(temp, Path(folder) / name)
    problem = ledger.zip_problem(Path(folder) / name)
    if problem:
        raise RuntimeError(problem)
    return {"adam_hash": adam_hash(model), "bytes": info["bytes"], "file": name,
            "param_hash": lib.factory.parameter_hash(model), "sha256": info["sha256"], "timesteps": step}


def generator_states(lib, bundle):
    """SHA-256 of the global generators (Python, NumPy, torch) and of the market generators."""
    return {"global_sha256": lib.factory.rng_fingerprint(), "market_sha256": market_fingerprint(lib, bundle.market)}


def save_checked(lib, bundle, folder, step):
    """save_checkpoint, and a check that saving drew nothing from any generator, so the next chunk continues
    exactly as one long learn call would. Returns the checkpoint record and the generator states."""
    before = generator_states(lib, bundle)
    entry = save_checkpoint(lib, bundle.model, folder, step)
    if generator_states(lib, bundle) != before:
        raise RuntimeError(f"saving ckpt_{step}.zip changed the generator states")
    return entry, before


def copy_final_model(folder, last):
    """model_final.zip is a byte copy of the last scheduled checkpoint."""
    target = Path(folder) / ledger.FINAL_MODEL_FILE
    temp = ledger.reserve_temp_zip(target)
    shutil.copyfile(Path(folder) / last["file"], temp)
    info = publish(temp, target)
    if (info["sha256"], info["bytes"]) != (last["sha256"], last["bytes"]):
        raise RuntimeError(f"{ledger.FINAL_MODEL_FILE} is not a byte copy of {last['file']}")
    return info


# ---------------------------------------------------------------------------------------------------------------
# Reload in a fresh process

def reload_report(path, arm, seed, sha256):
    """Runs in the fresh process: reads the file once, checks the hash of exactly those bytes before loading
    anything, loads the model from the same bytes without an environment, validates it as a model of the arm and
    the seed, and reports its hashes, its grid quotes and the runtime of this process."""
    path = Path(path)
    data = path.read_bytes()
    found = ledger.sha256_bytes(data)
    if found != sha256:
        raise RuntimeError(f"{path.name} has the SHA-256 {found}, expected {sha256}")
    lib = load_training_modules()
    allowed = set(ledger.EXPECTED_REQUIRED_FILES) | set(ledger.REQUIRED_MAIN_INPUTS)
    runtime = runtime_fingerprint(lib)
    problems = import_closure_problems(dict(sys.modules), allowed)
    if problems:
        raise RuntimeError("; ".join(problems))
    model = lib.PPO.load(io.BytesIO(data), env=None, device="cpu")
    # Again, for the modules that the load itself imported.
    problems = import_closure_problems(dict(sys.modules), allowed)
    if problems:
        raise RuntimeError("; ".join(problems))
    lib.factory.validate_arm_model(model, arm, seed)
    return {"adam_hash": adam_hash(model), "file": path.name, "grid_quote_sha256": grid_quote_hash(lib, model, arm),
            "grid_states": ledger.GRID_STATES, "num_timesteps": int(model.num_timesteps),
            "param_hash": lib.factory.parameter_hash(model), "policy_validated": True, "runtime_fingerprint": runtime,
            "sha256": sha256, "torch_threads": lib.torch.get_num_threads()}


def reload_in_fresh_process(folder, task, info, python=None):
    """Starts "python -B -m src.train_worker --reload-check" with the worker environment (without the lock
    token, which it does not need) and returns its report."""
    command = ledger.worker_command(python or sys.executable, "--reload-check", Path(folder) / info["file"],
                                    "--arm", task["arm"], "--seed", task["seed"], "--sha256", info["sha256"])
    environment = ledger.worker_environment()
    environment.pop(LOCK_TOKEN_VARIABLE, None)
    done = subprocess.run(command, cwd=str(ROOT), env=environment, capture_output=True, text=True,
                          timeout=RELOAD_TIMEOUT)
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        raise RuntimeError(f"the reload process failed with code {done.returncode}: {done.stderr[-800:]}")
    return ledger.loads_json_strict(lines[-1])


def reload_check_record(report, expected, runtime=None):
    """The reload_check of train_ok.json: passed only if the fresh process found exactly the hashes, the step
    count and the grid quotes of the worker, validated the policy, ran one torch thread and, if runtime is
    given, measured the same runtime fingerprint as the worker."""
    record = {"adam_hash": report.get("adam_hash"), "file": report.get("file"), "fresh_process": True,
              "grid_quote_sha256": report.get("grid_quote_sha256"), "grid_states": report.get("grid_states"),
              "num_timesteps": report.get("num_timesteps"), "param_hash": report.get("param_hash"),
              "passed": False, "policy_validated": report.get("policy_validated") is True,
              "sha256": report.get("sha256")}
    differ = sorted(key for key, value in expected.items() if record.get(key) != value)
    if report.get("torch_threads") != 1:
        differ.append("torch_threads")
    if not record["policy_validated"]:
        differ.append("policy_validated")
    if runtime is not None and not ledger._same_json(report.get("runtime_fingerprint"), runtime):
        differ.append("runtime_fingerprint")
    record["passed"] = not differ
    return record, differ


# ---------------------------------------------------------------------------------------------------------------
# One attempt

def wave_run_problem(batch_spec, wave_run_id):
    wave = batch_spec["mode"] == "parallel_proof" and batch_spec["proof_phase"] == "wave"
    if wave and not (isinstance(wave_run_id, str) and ledger.WAVE_RUN_RE.match(wave_run_id)):
        return "a worker of a parallel-proof wave needs the wave run id of 32 hex digits"
    if not wave and wave_run_id is not None:
        return "only a worker of a parallel-proof wave takes a wave run id"
    return None


def verify_live(batch_spec, pins, root=ROOT):
    """verify_against_batch with the checks the batch was frozen with, and with git the seed scripts as well.
    main and parallel_proof batches always run every check; smoke and parity batches skip git or mbt_gym only if
    their provenance says so. The orchestrator uses the same function."""
    provenance = batch_spec["provenance"]
    if batch_spec["mode"] in ("main", "parallel_proof"):
        live = ledger.verify_against_batch(root, batch_spec, pins=pins)
    else:
        live = ledger.verify_against_batch(root, batch_spec, check_git=provenance["git_checked"],
                                           check_mbt_gym=provenance["mbt_gym_checked"], pins=pins)
    problems = seed_source_problems(root, provenance["head_commit"]) if provenance["git_checked"] else []
    if problems:
        raise ledger.VerificationError(problems)
    return live


def attempt_folder_problem(batch_root, task, name):
    """The attempt folder must be the newest folder of the task, a plain folder inside the batch with no link or
    junction on the way (seed, arm and attempt folder), and hold nothing yet except worker.log, the plain file
    that the orchestrator opened for this worker."""
    if not (isinstance(name, str) and ledger.ATTEMPT_RE.match(name)):
        return f"{name!r} is not an attempt folder name"
    for relative in (ledger.seed_dir_name(task["seed"]), task["dir"], f"{task['dir']}/{name}"):
        problem = ledger._inside_problem(batch_root, relative)
        if problem:
            return problem
    folder = ledger.attempt_dir(batch_root, task, int(name[1:]))
    if not folder.is_dir() or folder.is_symlink():
        return f"{folder} is not an attempt folder"
    attempts = [path.name for path in ledger.list_attempts(batch_root, task)]
    if not attempts or attempts[-1] != name:
        return f"{name} is not the newest attempt of {task['key']}"
    extra = sorted(path.name for path in folder.iterdir() if path.name != "worker.log")
    if extra:
        return f"{folder} is not fresh: it holds {extra}"
    log = folder / "worker.log"
    if not log.is_file() or log.is_symlink() \
            or not ledger._same_path(os.path.realpath(log), Path(os.path.realpath(folder)) / "worker.log"):
        return f"{log} is not the plain log file that the orchestrator opens for its worker"
    return None


def lock_problem(batch_root, environ):
    """A worker only runs for the orchestrator that reserved its folder: batch.lock must exist, belong to a live
    process on this machine and carry the token that the orchestrator passed in STAGE3_BATCH_LOCK_TOKEN. This
    stops a worker that was started by hand; it is not meant as a security barrier."""
    record, problem = ledger._read_lock(Path(batch_root) / ledger.LOCK_FILE)
    if problem:
        return f"no orchestrator holds the batch ({problem}); workers are started by scripts/train_arms.py"
    token = environ.get(LOCK_TOKEN_VARIABLE)
    if record["host"] != platform.node() or not token or record["token"] != token:
        return "the batch lock belongs to another orchestrator; workers are started by scripts/train_arms.py"
    if ledger._pid_alive(record["pid"]) is not True:
        return f"the orchestrator pid {record['pid']} of the batch lock is not running"
    return None


def prepare(mode, batch_id, key, attempt, wave_run_id, pins):
    """Steps 1 to 3. Returns everything the training needs, or raises LaunchRefused."""
    problems = launch_problems(os.environ, os.getcwd(), sys.path[0] if sys.path else "",
                               sys.flags.dont_write_bytecode)
    if problems:
        raise LaunchRefused(problems)
    spec, sha, batch_root = ledger.load_batch_spec(ROOT, mode, batch_id, pins=pins)
    task = next((item for item in spec["tasks"] if item["key"] == key), None)
    if task is None:
        raise LaunchRefused(f"{key} is not a task of the batch {batch_id}")
    task = ledger.task_of_batch(spec, task)
    problem = attempt_folder_problem(batch_root, task, attempt) or wave_run_problem(spec, wave_run_id) \
        or lock_problem(batch_root, os.environ)
    if problem:
        raise LaunchRefused(problem)
    live = verify_live(spec, pins)
    lib = load_training_modules()
    allowed = set(spec["provenance"]["frozen_files"]) | set(spec["provenance"]["executable_inputs"])
    problems = import_closure_problems(dict(sys.modules), allowed)
    runtime = runtime_fingerprint(lib)
    problems += ledger._runtime_problems(runtime, spec["provenance"]["runtime_pins"])
    if thread_env() != ledger.WORKER_ENV:
        problems.append(f"the thread variables are {thread_env()}, not {ledger.WORKER_ENV}")
    if problems:
        raise LaunchRefused(problems)
    folder = ledger.attempt_dir(batch_root, task, int(attempt[1:]))
    return argparse.Namespace(spec=spec, sha=sha, task=task, folder=folder, live=live, lib=lib, runtime=runtime,
                              wave_run_id=wave_run_id, pins=pins, allowed=allowed, batch_root=batch_root,
                              last_step=None, record=None)


def train(run, started):
    """Steps 5 to 8 after started.json. Returns the published train_ok record.

    The training window (train_started_utc to train_finished_utc) runs from just before the first chunk to the
    end of the last learn call. It includes the checkpoint saves between chunks, but not the last save, the final
    copy or the reload. The pure guarded learning time is the sum of the GuardReport seconds, and the whole
    attempt runs from started_utc to finished_utc."""
    lib, task, folder = run.lib, run.task, run.folder
    calibration = None
    if task["arm"] in ledger.CALIBRATED_ARMS:
        calibration = lib.calib.frozen_calibration(task["calibration_sha256"])
    bundle = lib.factory.build_arm(task["arm"], task["seed"], task["role"], calibration)
    logger = None
    try:
        problems = calibration_problems(lib, bundle, task)
        wanted = (task["arm"], task["seed"], task["role"], 1)
        if (bundle.arm, bundle.seed, bundle.role, bundle.torch_threads) != wanted:
            problems.append("build_arm returned a bundle of another arm, seed, role or thread count")
        if len(bundle.model.policy.optimizer.state) != 0:
            problems.append("the optimizer has Adam state before the first update")
        if problems:
            raise RuntimeError("; ".join(problems))
        logger = lib.configure(str(folder), ["csv"])
        bundle.model.set_logger(logger)
        first, _ = save_checked(lib, bundle, folder, 0)
        checkpoints = [first]
        run.last_step = 0
        if first["param_hash"] != bundle.step0_hash:
            raise RuntimeError("ckpt_0.zip does not hold the step 0 parameters of the bundle")
        steps, chunks = task["checkpoint_steps"], []
        train_started = ledger.utc_now()
        for index in range(len(steps) - 1):
            begun = time.perf_counter()
            report = lib.guards.learn_checked(bundle, steps[index + 1] - steps[index], reset_num_timesteps=False,
                                              check_first_rollout_ratio="auto")
            last = index == len(steps) - 2
            if last:
                train_finished = ledger.utc_now()
            guard = ledger.loads_json_strict(report.to_json())
            problems = ledger.guard_problems(guard, task, index)
            if problems:
                raise RuntimeError("; ".join(problems))
            entry, states = save_checked(lib, bundle, folder, steps[index + 1])
            if last:
                rng = states
            run.last_step = steps[index + 1]
            if entry["param_hash"] != guard["parameter_hash_after"]:
                raise RuntimeError(f"ckpt_{steps[index + 1]}.zip differs from the parameters after the chunk")
            checkpoints.append(entry)
            chunks.append({"guard_report": guard, "index": index, "timesteps_after": steps[index + 1],
                           "timesteps_before": steps[index]})
            say(f"{task['key']} chunk {index + 1}/{len(steps) - 1}: {steps[index + 1]:,} steps, "
                f"{time.perf_counter() - begun:.1f} s with its checks and checkpoint")
        grid_hash = grid_quote_hash(lib, bundle.model, task["arm"])
    except BaseException:
        # After a training error the cleanup must not replace that error, and the env is closed in any case.
        for thing in (logger, bundle.env):
            try:
                if thing is not None:
                    thing.close()
            except Exception:
                pass
        raise
    try:
        logger.close()
    finally:
        bundle.env.close()
    final = copy_final_model(folder, checkpoints[-1])
    report = reload_in_fresh_process(folder, task, final)
    expected = {"adam_hash": checkpoints[-1]["adam_hash"], "file": ledger.FINAL_MODEL_FILE,
                "grid_quote_sha256": grid_hash, "grid_states": ledger.GRID_STATES,
                "num_timesteps": task["total_timesteps"], "param_hash": checkpoints[-1]["param_hash"],
                "sha256": final["sha256"]}
    reload_check, differ = reload_check_record(report, expected, run.runtime)
    if differ:
        raise RuntimeError(f"the fresh process found other values for {differ}")
    left = ledger.leftover_temp_files(folder)
    if left:
        raise RuntimeError(f"temp files are left in the attempt folder: {left}")
    # Modules imported lazily during training must pass the import closure check as well.
    problems = import_closure_problems(dict(sys.modules), run.allowed)
    if problems:
        raise RuntimeError("; ".join(problems))
    verify_live(run.spec, run.pins)
    record = ledger.new_train_ok_record(
        run.spec, task, started, checkpoints=checkpoints, chunks=chunks, model_final=final,
        calibration_applied=bundle.calibration_applied,
        calibration_sha256=bundle.calibration.source_sha256 if bundle.calibration is not None else None,
        raw_step0_hash=bundle.raw_step0_hash, step0_hash=bundle.step0_hash, runtime_fingerprint=run.runtime,
        thread_env=thread_env(), grid_quote_sha256=grid_hash, reload_check=reload_check, rng_fingerprint=rng,
        train_started_utc=train_started, train_finished_utc=train_finished, wave_run_id=run.wave_run_id)
    problems = ledger.train_ok_problems(record, started, run.spec, run.sha, task, folder, verify_zip_hashes=True)
    if problems:
        raise RuntimeError("; ".join(problems))
    return publish_train_ok(run, record)


def publish_train_ok(run, record):
    """Publishes train_ok.json. run.record tells the failure path which train_ok.json would be its own."""
    run.record = record
    try:
        ledger.write_json_exclusive(run.folder / ledger.TRAIN_OK_FILE, record)
    except ledger.TempNameLeftError as error:
        _drop_temp(error)
    return record


def _remove_quietly(paths):
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _own_temp_files(folder):
    prefix = f"{ledger.TEMP_PREFIX}{os.getpid()}_"
    return [Path(folder) / name for name in ledger.leftover_temp_files(folder) if name.startswith(prefix)]


def write_failure(run, error, trace):
    """failed.json after an error that came after started.json. Temp files of this process are removed first, so
    nothing of this process is left in the folder (only a temp file next to train_ok.json makes an attempt a
    conflict; next to failed.json the ledger allows it)."""
    _remove_quietly(_own_temp_files(run.folder))
    record = ledger.new_failed_record(run.sha, run.task, run.folder.name, type(error).__name__, error,
                                      last_checkpoint_timesteps=run.last_step, traceback=trace)
    try:
        ledger.write_json_exclusive(run.folder / ledger.FAILED_FILE, record)
    except ledger.TempNameLeftError as left:
        try:
            _drop_temp(left)
        except ledger.TempNameLeftError:
            say_safely(f"failed.json is published, but its temp name {left.temp.name} stays")


def finish_after_error(run, error, trace):
    """The failure path after started.json. Whatever the step, failed.json is written only if marker_state says
    that train_ok.json is absent, so an attempt never gets two markers. Returns the exit code."""
    label = f"{run.task['key']} {run.folder.name}"
    say_safely(f"{label} failed: {type(error).__name__}: {error}")
    state = marker_state(run.folder, ledger.TRAIN_OK_FILE)
    if state == "present" and run.record is not None:
        try:
            ours = ledger._same_json(ledger.load_json_strict(run.folder / ledger.TRAIN_OK_FILE), run.record)
        except (OSError, ValueError, UnicodeDecodeError):
            ours = False
        if ours:
            # The JSON temp name has no pid in it, so the one named by the error goes as well.
            _remove_quietly(_own_temp_files(run.folder) + ([error.temp] if isinstance(
                error, ledger.TempNameLeftError) else []))
            left = ledger.leftover_temp_files(run.folder)
            if left:
                say_safely(f"{label}: train_ok.json is complete, but the temp files {left} stay next to it; remove "
                           f"them by hand, then run the batch again")
                return EXIT_CHECK_BY_HAND
            say_safely(f"{label}: train_ok.json was published completely after all")
            return 0
    if state != "absent":
        say_safely(f"{label}: train_ok.json is {state} and may be incomplete or not ours; check this attempt by hand")
        return EXIT_CHECK_BY_HAND
    try:
        write_failure(run, error, trace)
    except Exception as second:
        say_safely(f"{label}: failed.json could not be written either: {second!r}")
        return EXIT_NO_MARKER
    return EXIT_FAILED


def run_attempt(mode, batch_id, key, attempt, wave_run_id=None, pins=ledger.PINS):
    """The whole attempt. Returns the exit code (see the top of this file)."""
    try:
        run = prepare(mode, batch_id, key, attempt, wave_run_id, pins)
        started = ledger.new_started_record(run.spec, run.task, int(attempt[1:]),
                                            live_head_commit=run.live["live_head_commit"])
        problems = ledger.started_problems(started, run.spec, run.sha, run.task, attempt)
        # The imports take a while, so the folder and the lock are checked once more right before started.json.
        problems += [problem for problem in (attempt_folder_problem(run.batch_root, run.task, attempt),
                                             lock_problem(run.batch_root, os.environ)) if problem]
        if problems:
            raise LaunchRefused(problems)
    except (LaunchRefused, ledger.VerificationError) as error:
        say_safely(f"refused, nothing was written: {error}")
        return EXIT_REFUSED
    except Exception as error:
        say_safely(f"refused after an unexpected error, nothing was written: {error!r}")
        return EXIT_REFUSED
    left = None
    try:
        ledger.write_json_exclusive(run.folder / ledger.STARTED_FILE, started)
    except ledger.TempNameLeftError as error:
        left = error
    except Exception as error:
        say_safely(f"started.json could not be written, so nothing started: {error!r}")
        return EXIT_REFUSED
    try:
        if left is not None:
            _drop_temp(left)
        say(f"{key} {attempt} started: Arm {run.task['arm']}, seed {run.task['seed']:,}, "
            f"{run.task['total_timesteps']:,} steps in chunks of {run.task['chunk_timesteps']:,}")
        record = train(run, started)
    except Exception as error:
        return finish_after_error(run, error, traceback.format_exc())
    say_safely(f"{key} {attempt} finished: final parameter hash {record['final_param_hash'][:16]}")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Self-test

class _Checks:
    def __init__(self):
        self.passed, self.failed = 0, []

    def check(self, name, condition, detail=""):
        if condition:
            self.passed += 1
            print(f"ok    {name}")
        else:
            self.failed.append(name)
            print(f"FAIL  {name}  {detail}"[:1500])


def _dev_task(arm, steps):
    seed = ledger.DEV_TRAIN_SEED
    return {"arm": arm, "calibration_sha256": ledger.EXPECTED_CALIBRATION_SHA256 if arm in ledger.CALIBRATED_ARMS
            else None, "checkpoint_steps": list(steps), "chunk_timesteps": steps[1] - steps[0],
            "dir": f"{ledger.seed_dir_name(seed)}/{arm}", "key": ledger.task_key(seed, arm),
            "role": "stage3_development", "seed": seed, "total_timesteps": steps[-1]}


def _launch_tests(checks):
    good = dict(ledger.WORKER_ENV)
    checks.check("a worker started by worker_command and worker_environment passes the launch check",
                 not launch_problems(good, ROOT, str(ROOT), True), launch_problems(good, ROOT, str(ROOT), True))
    for name in ("PYTHONPATH", "PythonPath", "pythonhome"):
        checks.check(f"{name} in any letter case is refused",
                     any("must not be set" in line for line in launch_problems(dict(good, **{name: "x"}), ROOT,
                                                                             str(ROOT), True)))
    missing = dict(good)
    missing.pop("OMP_NUM_THREADS")
    checks.check("a missing thread variable is refused", launch_problems(missing, ROOT, str(ROOT), True))
    checks.check("a worker without -B is refused", launch_problems(good, ROOT, str(ROOT), False))
    checks.check("another working directory is refused", launch_problems(good, ROOT / "src", str(ROOT), True))
    checks.check("worker_environment strips PYTHONPATH and sets the thread variables",
                 not launch_problems(ledger.worker_environment({"PythonPath": "x", "OMP_NUM_THREADS": "8"}), ROOT,
                                     str(ROOT), True))


def _closure_tests(checks):
    import types
    allowed = set(ledger.EXPECTED_REQUIRED_FILES) | set(ledger.REQUIRED_MAIN_INPUTS)
    modules = dict(sys.modules)
    found = import_closure_problems(modules, allowed)
    checks.check("every module of this process comes from a frozen file or a Module 5 file", not found, found)
    extra = types.ModuleType("src.extra")
    extra.__file__ = str(ROOT / "src" / "extra.py")
    checks.check("a module of the checkout that is not frozen is refused",
                 any("src/extra.py" in line for line in import_closure_problems(dict(modules, **{"src.extra": extra}),
                                                                               allowed)))
    checks.check("a frozen file missing from the batch provenance is refused",
                 import_closure_problems(modules, allowed - {"src/arm_factory.py"}))
    shadow = types.ModuleType("numpy")
    shadow.__file__ = str(ROOT / "numpy" / "__init__.py")
    checks.check("numpy loaded from the checkout is refused",
                 any("numpy" in line for line in import_closure_problems(dict(modules, numpy=shadow), allowed)))
    package = types.SimpleNamespace(__path__=[str(ROOT / "src"), str(ROOT.parent / "src")])
    checks.check("a second src folder on the path is refused",
                 any("package src" in line for line in import_closure_problems(dict(modules, src=package), allowed)))
    stray = types.ModuleType("mbt_gym.fake")
    stray.__file__ = str(ROOT.parent / "elsewhere" / "fake.py")
    checks.check("an mbt_gym submodule from another folder is refused",
                 any("mbt_gym.fake" in line for line in
                     import_closure_problems(dict(modules, **{"mbt_gym.fake": stray}), allowed)))
    other = types.ModuleType("mbt_gym")
    other.__file__ = str(ROOT / "mbt_gym" / "__init__.py")
    checks.check("mbt_gym from another folder is refused",
                 any("mbt_gym is not loaded" in line for line in
                     import_closure_problems(dict(modules, mbt_gym=other), allowed | {"mbt_gym/__init__.py"})))


def _runtime_tests(checks, lib):
    runtime = runtime_fingerprint(lib)
    pinned = {key: runtime[key] for key in ledger.PINNED_RUNTIME}
    checks.check("the runtime fingerprint holds every pinned key", set(ledger.PINNED_RUNTIME) <= set(runtime))
    checks.check("a runtime matches itself", not ledger._runtime_problems(runtime, pinned))
    changed = dict(runtime, torch_interop_threads=runtime["torch_interop_threads"] + 1)
    checks.check("another torch_interop_threads is refused", ledger._runtime_problems(changed, pinned))
    differ = ledger._runtime_problems(runtime, ledger.PINNED_RUNTIME)
    print("NOTE  this runtime " + ("is the runtime of the gate" if not differ else
                                   f"differs from the gate in {len(differ)} pinned fields, so no batch would run "
                                   f"here: {differ[:2]}"))


def _calibration_tests(checks, lib):
    calibration = lib.calib.frozen_calibration(ledger.EXPECTED_CALIBRATION_SHA256)
    bundle = lib.factory.build_arm("D", ledger.DEV_TRAIN_SEED, "stage3_development", calibration)
    task = _dev_task("D", (0, 100_000))
    found = calibration_problems(lib, bundle, task)
    checks.check("Arm D carries the frozen calibration bit for bit", not found, found)
    checks.check("Arm D with a batch that names no calibration is refused",
                 calibration_problems(lib, bundle, dict(task, calibration_sha256=None)))
    with lib.torch.no_grad():
        log_std = bundle.model.policy.log_std
        log_std[0] = lib.torch.nextafter(log_std[0], log_std[0] + 1)
    checks.check("a log_std that is one float32 step away from the frozen file is refused",
                 any("log_std_u" in line for line in calibration_problems(lib, bundle, task)))
    bundle.env.close()


def _training_tests(checks, lib):
    import tempfile
    task = _dev_task("A", (0, 100_000, 200_000))
    bundle = lib.factory.build_arm("A", task["seed"], task["role"])
    model = bundle.model
    checks.check("Arm A has no calibration", not calibration_problems(lib, bundle, task))
    checks.check("the Adam hash is None at step 0 and the optimizer state stays empty",
                 adam_hash(model) is None and len(model.policy.optimizer.state) == 0)
    with tempfile.TemporaryDirectory(prefix="train_worker_test_") as name:
        folder = Path(name)
        logger = lib.configure(str(folder), ["csv"])
        model.set_logger(logger)
        first, _ = save_checked(lib, bundle, folder, 0)
        checks.check("ckpt_0.zip holds the step 0 parameters and no Adam hash",
                     first["param_hash"] == bundle.step0_hash and first["adam_hash"] is None
                     and len(model.policy.optimizer.state) == 0)
        entries, guards = [first], []
        for index in range(2):
            report = lib.guards.learn_checked(bundle, 100_000, reset_num_timesteps=False,
                                              check_first_rollout_ratio="auto")
            guard = json.loads(report.to_json())
            guards.append(guard)
            found = ledger.guard_problems(guard, task, index)
            checks.check(f"the real GuardReport of chunk {index + 1} passes guard_problems", not found, found)
            states = generator_states(lib, bundle)
            entry, before = save_checked(lib, bundle, folder, task["checkpoint_steps"][index + 1])
            checks.check(f"saving checkpoint {index + 1} leaves the global and market generator states unchanged",
                         before == states == generator_states(lib, bundle))
            entries.append(entry)
            checks.check(f"checkpoint {index + 1} has the parameter hash of its GuardReport",
                         entry["param_hash"] == guard["parameter_hash_after"])
            checks.check(f"the Adam hash after chunk {index + 1} is the recipe of the gate",
                         entry["adam_hash"] == lib.guards.adam_state_hash(model))
        broken = dict(guards[1], n_updates_after=guards[1]["n_updates_after"] - 1)
        checks.check("a real GuardReport with one update missing is refused", ledger.guard_problems(broken, task, 1))
        logger.close()
        checks.check("the market and global fingerprints are SHA-256 values and repeat",
                     market_fingerprint(lib, bundle.market) == market_fingerprint(lib, bundle.market)
                     and ledger._is_hex64(market_fingerprint(lib, bundle.market))
                     and ledger._is_hex64(lib.factory.rng_fingerprint()))
        grid = grid_quote_hash(lib, model, "A")
        final = copy_final_model(folder, entries[-1])
        checks.check("model_final.zip is a byte copy of the last checkpoint",
                     (final["sha256"], final["bytes"]) == (entries[-1]["sha256"], entries[-1]["bytes"]))
        expected = {"adam_hash": entries[-1]["adam_hash"], "file": ledger.FINAL_MODEL_FILE,
                    "grid_quote_sha256": grid, "grid_states": ledger.GRID_STATES, "num_timesteps": 200_000,
                    "param_hash": entries[-1]["param_hash"], "sha256": final["sha256"]}
        report = reload_in_fresh_process(folder, task, final)
        runtime = runtime_fingerprint(lib)
        record, differ = reload_check_record(report, expected, runtime)
        checks.check("a fresh process loads model_final.zip with the same hashes, steps, grid quotes and runtime",
                     record["passed"] and not differ, differ)
        record, differ = reload_check_record(report, expected, dict(runtime, release="other"))
        checks.check("a reload that measures another runtime does not pass",
                     not record["passed"] and differ == ["runtime_fingerprint"], differ)
        record, differ = reload_check_record(report, dict(expected, param_hash="0" * 64))
        checks.check("a reload with another parameter hash does not pass", not record["passed"] and differ)
        checks.check("no temp file is left in the attempt folder", not ledger.leftover_temp_files(folder))
        (folder / f"{ledger.TEMP_PREFIX}9_x_ckpt_0.zip").write_bytes(b"")
        checks.check("a left temp file is seen", ledger.leftover_temp_files(folder))
    bundle.env.close()


def _folder_tests(checks):
    import tempfile
    task = _dev_task("A", (0, 100_000))
    wave = {"mode": "parallel_proof", "proof_phase": "wave"}
    checks.check("a wave worker needs a wave run id", wave_run_problem(wave, None))
    checks.check("a wave worker takes a 32 hex digit run id", wave_run_problem(wave, "ab" * 16) is None)
    checks.check("a smoke worker refuses a wave run id",
                 wave_run_problem({"mode": "smoke", "proof_phase": None}, "ab" * 16))
    with tempfile.TemporaryDirectory(prefix="train_worker_test_") as name:
        root = Path(name)
        ledger.attempt_dir(root, task, 1).mkdir(parents=True)
        checks.check("an attempt folder without the log of the orchestrator is refused",
                     attempt_folder_problem(root, task, "a01"))
        (ledger.attempt_dir(root, task, 1) / "worker.log").mkdir()
        checks.check("a worker.log that is a folder is refused", attempt_folder_problem(root, task, "a01"))
        (ledger.attempt_dir(root, task, 1) / "worker.log").rmdir()
        (ledger.attempt_dir(root, task, 1) / "worker.log").write_text("x\n")
        checks.check("a fresh newest attempt folder with its log is accepted",
                     attempt_folder_problem(root, task, "a01") is None)
        try:
            (root / "elsewhere").mkdir()
            (root / ledger.seed_dir_name(task["seed"]) / "B").symlink_to(root / "elsewhere", target_is_directory=True)
            linked = dict(task, arm="B", dir=f"{ledger.seed_dir_name(task['seed'])}/B", key=task["key"][:-1] + "B")
            (root / "elsewhere" / "a01").mkdir()
            (root / "elsewhere" / "a01" / "worker.log").write_text("x\n")
            checks.check("an arm folder that is a link is refused",
                         "link" in (attempt_folder_problem(root, linked, "a01") or ""))
        except (OSError, NotImplementedError):
            print("NOTE  links cannot be made here, so the link check was skipped")
        checks.check("no batch lock refuses the worker", lock_problem(root, {LOCK_TOKEN_VARIABLE: "ab" * 16}))
        lock = {"host": platform.node(), "pid": os.getpid(), "schema": "stage3_batch_lock",
                "started_utc": ledger.utc_now(), "token": "ab" * 16, "version": 1}
        (root / ledger.LOCK_FILE).write_bytes(ledger.canonical_bytes(lock))
        checks.check("the token of the batch lock lets the worker run",
                     lock_problem(root, {LOCK_TOKEN_VARIABLE: "ab" * 16}) is None)
        checks.check("a worker started by hand without the token is refused", lock_problem(root, {}))
        checks.check("another token is refused", lock_problem(root, {LOCK_TOKEN_VARIABLE: "cd" * 16}))
        (root / ledger.LOCK_FILE).write_bytes(ledger.canonical_bytes(dict(lock, pid=ledger._dead_pid())))
        checks.check("the token of a lock whose orchestrator is gone is refused",
                     "not running" in (lock_problem(root, {LOCK_TOKEN_VARIABLE: "ab" * 16}) or ""))
        ledger.attempt_dir(root, task, 2).mkdir()
        checks.check("an older attempt folder is refused", attempt_folder_problem(root, task, "a01"))
        (ledger.attempt_dir(root, task, 2) / ledger.STARTED_FILE).write_text("{}\n")
        checks.check("an attempt folder that already has started.json is refused",
                     attempt_folder_problem(root, task, "a02"))


class _BrokenStream:
    """A console that cannot be written, as on a full disk."""

    def write(self, text):
        raise OSError("injected: the log cannot be written")

    def flush(self):
        raise OSError("injected: the log cannot be written")


def _failure_tests(checks):
    import tempfile
    task = _dev_task("A", (0, 100_000))
    error = FloatingPointError("injected non-finite gradient")
    with tempfile.TemporaryDirectory(prefix="train_worker_test_") as name:
        def fresh(label, record=None, on_disk=None):
            folder = Path(name) / label
            folder.mkdir()
            if on_disk is not None:
                ledger.write_json_exclusive(folder / ledger.TRAIN_OK_FILE, on_disk)
            return argparse.Namespace(folder=folder, task=task, sha="0" * 64, last_step=100_000, record=record)

        run = fresh("plain")
        saved = sys.stdout
        sys.stdout = _BrokenStream()
        try:
            code = finish_after_error(run, error, "trace")
        finally:
            sys.stdout = saved
        failed = run.folder / ledger.FAILED_FILE
        checks.check("failed.json is written even if the log cannot be written", code == EXIT_FAILED
                     and failed.is_file())
        record = ledger.load_json_strict(failed) if failed.is_file() else {}
        checks.check("failed.json keeps the original error and the last checkpoint",
                     (record.get("error_type"), record.get("error"), record.get("last_checkpoint_timesteps"))
                     == ("FloatingPointError", "injected non-finite gradient", 100_000), record)
        run = fresh("unpublished", record={"n": 1})
        code = finish_after_error(run, error, "trace")
        checks.check("an error before train_ok.json exists writes failed.json",
                     code == EXIT_FAILED and (run.folder / ledger.FAILED_FILE).is_file())
        run = fresh("published", record={"n": 1}, on_disk={"n": 1})
        temp = run.folder / f"{ledger.TEMP_PREFIX}k3j9x2.json"
        temp.write_bytes(ledger.canonical_bytes({"n": 1}))
        code = finish_after_error(run, ledger.TempNameLeftError(run.folder / ledger.TRAIN_OK_FILE, temp), "trace")
        checks.check("a published train_ok.json whose temp name stayed is kept: the temp name goes, no failed.json",
                     code == 0 and not (run.folder / ledger.FAILED_FILE).exists()
                     and not ledger.leftover_temp_files(run.folder))
        run = fresh("other", record={"n": 1}, on_disk={"n": 2})
        code = finish_after_error(run, error, "trace")
        checks.check("a train_ok.json that is not the record of this worker asks for a check by hand",
                     code == EXIT_CHECK_BY_HAND and not (run.folder / ledger.FAILED_FILE).exists())
        run = fresh("blocked")
        (run.folder / ledger.FAILED_FILE).write_text("{}\n")
        code = finish_after_error(run, error, "trace")
        checks.check("a failed.json that cannot be written gives exit code 4 for the orchestrator",
                     code == EXIT_NO_MARKER)
        run = fresh("hidden")
        real_lstat = os.lstat

        def denied(path, *arguments, **options):
            if str(path).endswith(ledger.TRAIN_OK_FILE):
                raise PermissionError("injected: access denied")
            return real_lstat(path, *arguments, **options)

        os.lstat = denied
        try:
            code = finish_after_error(run, error, "trace")
            state = marker_state(run.folder, ledger.TRAIN_OK_FILE)
        finally:
            os.lstat = real_lstat
        checks.check("a train_ok.json that lstat cannot read (PermissionError) is unknown: no failed.json",
                     state == "unknown" and code == EXIT_CHECK_BY_HAND
                     and not (run.folder / ledger.FAILED_FILE).exists())


def run_self_test():
    checks = _Checks()
    _launch_tests(checks)
    _folder_tests(checks)
    _failure_tests(checks)
    lib = load_training_modules()
    _closure_tests(checks)
    _runtime_tests(checks, lib)
    _calibration_tests(checks, lib)
    _training_tests(checks, lib)
    print(f"\n{checks.passed} passed, {len(checks.failed)} failed")
    for name in checks.failed:
        print("FAILED: " + name)
    return not checks.failed


def main(argv=None, pins=ledger.PINS):
    parser = argparse.ArgumentParser(description="One training attempt of a Stage 3 batch.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--task", help="task key of the batch, such as s06000_D")
    action.add_argument("--self-test", action="store_true", help="fast checks of the worker helpers")
    action.add_argument("--reload-check", metavar="ZIP", help="load a model in this fresh process and report it")
    parser.add_argument("--mode", choices=sorted(ledger.MODES))
    parser.add_argument("--batch-id")
    parser.add_argument("--attempt", help="attempt folder created by scripts/train_arms.py, such as a01")
    parser.add_argument("--wave-run-id", help="the shared run id of the four workers of a parallel-proof wave")
    parser.add_argument("--arm", choices=ledger.ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sha256")
    arguments = parser.parse_args(argv)
    if arguments.self_test:
        return 0 if run_self_test() else 1
    if arguments.reload_check:
        problems = launch_problems(os.environ, os.getcwd(), sys.path[0] if sys.path else "",
                                   sys.flags.dont_write_bytecode)
        if problems or arguments.arm is None or arguments.seed is None or not ledger._is_hex64(arguments.sha256):
            print(f"refused: {problems or 'needs --arm, --seed and --sha256'}", file=sys.stderr)
            return EXIT_REFUSED
        report = reload_report(arguments.reload_check, arguments.arm, arguments.seed, arguments.sha256)
        print(json.dumps(report, sort_keys=True), flush=True)
        return 0
    if not (arguments.mode and arguments.batch_id and arguments.attempt):
        parser.error("--task needs --mode, --batch-id and --attempt")
    return run_attempt(arguments.mode, arguments.batch_id, arguments.task, arguments.attempt,
                       arguments.wave_run_id, pins)


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        # The self-test is started by hand, so it sets the worker variables itself before numpy and torch load.
        os.environ.update(ledger.WORKER_ENV)
    sys.exit(main())
