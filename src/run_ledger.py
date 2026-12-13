"""Run ledger for the four-arm training batches, standard library only.

This module decides, before and after training, whether a batch of runs can be trusted: the pinned gate receipt,
the frozen source files and the Module 5 code, git and mbt_gym state, the frozen batch.json, the attempt folders,
the started and finished records of every attempt, and the scan that turns the folders into one verdict per task.
It never imports numpy, torch, stable-baselines3, gym or mbt_gym, so the tests run in seconds and the orchestrator
stays free of thread-count side effects.

On-disk layout (one folder per attempt, nothing is ever overwritten):

    results/raw/stage3/main/b01/batch.json                  frozen once, hashed by every attempt
    results/raw/stage3/main/b01/batch.lock                  held by the one running orchestrator
    results/raw/stage3/main/b01/index.json                  rebuilt by the orchestrator only
    results/raw/stage3/main/b01/s06000/A/a01/started.json   written by the worker before training
    .../a01/ckpt_0.zip ... ckpt_10000000.zip, model_final.zip
    .../a01/train_ok.json  or  failed.json                  exactly one of them, or neither after a crash
    .../a01/review_ok.json                                  written by hand after a failure was investigated

Workers must start as "python -B -m src.train_worker ..." with PYTHONDONTWRITEBYTECODE=1 and the three thread
variables at 1 (worker_command and worker_environment build the two). Without -B, importing mbt_gym can
write __pycache__ folders into the pinned simulator checkout.

batch.json and the attempt records are written with LF line ends. A clone that turns them into CRLF still loads,
because the hash of batch.json and of every JSON record is taken over its canonical LF text. Checkpoint ZIPs are
hashed over their raw bytes. A .gitattributes line "results/raw/** -text" keeps all of these bytes as they are.

Run it as "python -B -m src.run_ledger --self-test", or "--verify REPO" to check a real checkout.
"""

import argparse
import ast
import copy
import datetime
import errno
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
import uuid
import warnings
import zipfile
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import NamedTuple

# ---------------------------------------------------------------------------------------------------------------
# Pinned constants, copied from the committed gate receipt and the frozen plan

RECEIPT_REL_PATH = "results/raw/stage3-gate/receipt_1f6ff4e.json"
EXPECTED_RECEIPT_SHA256 = "5a89b36c6b844a14689965ebde709c62f38f56159fb33abcad45daed7ad31b6c"
EXPECTED_GATE_COMMIT = "1f6ff4e62a0028b84656b89b669c6c395baa33d3"
EXPECTED_MBT_GYM_COMMIT = "1e1aa38ca35c4fa472777e3574f9c907f89bb5b0"
EXPECTED_CALIBRATION_SHA256 = "d4e483328db2c977e6aa39b87ba3990ed253817614796c3e31ff2242c3f534a2"
CALIBRATION_REL_PATH = "configs/stage3_calibration.json"

EXPECTED_CONDITION_NAMES = (
    "all_17_checks_ran_and_passed", "all_selected_checks_passed", "frozen_calibration_is_pinned",
    "git_clean_on_required_files", "git_head_recorded", "laptop_hashes_required",
    "mbt_gym_pinned_and_clean_at_end", "mbt_gym_pinned_and_clean_at_start", "mbt_gym_same_at_start_and_end",
    "mode_is_all", "pinned_runtime_and_mbt_gym", "required_files_unchanged",
)
EXPECTED_CHECK_NAMES = (
    "source_snapshot", "environment", "seed_registry", "action_maps_and_wrapper", "reflection_policies",
    "frozen_calibration_and_handoff", "four_arm_factory", "numerical_guards_smoke", "projection_and_disk",
    "stage2_parity_100k", "market_path_equivalence", "crn_draw_check", "save_and_reload",
    "post_reload_guarded_training", "chunk_equivalence", "calibration_replay", "final_verification",
)
EXPECTED_REQUIRED_FILES = (
    "Plan.md", "configs/seed_registry.json", "configs/stage3_calibration.json", "requirements.txt",
    "scripts/check_env.py", "scripts/check_stage3.py", "scripts/dp_reference.py", "scripts/ppo_train.py",
    "src/action_maps.py", "src/arm_factory.py", "src/calibration.py", "src/numerical_guards.py",
    "src/seed_registry.py", "src/symmetric_policy.py",
)

# The Module 5 code. A main or parallel_proof batch freezes exactly the three files that run during training;
# scripts/eval_dev.py runs later on finished batches and records its own hash in its own outputs.
MODULE5_INPUTS = ("src/run_ledger.py", "src/train_worker.py", "scripts/train_arms.py", "scripts/eval_dev.py")
REQUIRED_MAIN_INPUTS = MODULE5_INPUTS[:3]

# The runtime the gate approved (runtime.fingerprint of the receipt). Every worker reports these fields, and all
# pinned fields must match exactly. The receipt also records the OS release and version (the Windows build); a
# worker records them too, but they are not pinned, so a Windows update during the batch does not invalidate a run.
PINNED_RUNTIME = {
    "gym": "0.26.2", "machine": "AMD64", "numpy": "1.23.5",
    "processor": "Intel64 Family 6 Model 198 Stepping 2, GenuineIntel", "python": "3.10.22", "scipy": "1.15.3",
    "stable_baselines3": "1.6.2", "system": "Windows",
    "thread_variables": {"MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    "torch": "2.14.1+cpu", "torch_interop_threads": 24, "torch_threads": 1,
}
# The Stage 2 parity run of Arm A, seed 1000, 100k steps on the laptop (check stage2_parity_100k of the receipt):
# step 0 parameter hash, parameter hash at 100k and Adam hash at 100k.
PARITY_HASHES = ("9ccdedd938a8ef00f44e9611c21ac6433b2a97ff24d46b4cdff509fca67d6a00",
                 "55d7643bcb8053ac71451a9a67bba0984abbe552e547a334f6ea064ba7817eb8",
                 "0ae0ee973c36f884e3a8bf3c625430470a89f1cff66e1ea528a6f6e1d77468bd")

ARMS = ("A", "B", "C", "D")
CALIBRATED_ARMS = ("B", "D")
MATCHED_START_ARMS = ("A", "B", "D")
SCHEDULING_ORDER = ("D", "C", "A", "B")
MAIN_SEEDS = tuple(range(6000, 16000, 1000))
PARITY_SEED = 1000
DEV_TRAIN_SEED = 20_000_000
DEV_CURVE_SEED = 21_000_000
MAX_WORKERS = 4

# PPO settings of Stage 2 (scripts/ppo_train.py and scripts/check_env.py), from which every guard count follows.
# One rollout is 100 steps of 1,000 episodes. Each rollout gives 3 epochs (3 updates) of 10 minibatches of 10,000
# rows, so 30 Adam steps, 30 checked clips, 30 post-step checks, 100 forward checks and one loss check.
PPO_N_STEPS = 100
N_EPISODES = 1000
PPO_BATCH_SIZE = 10_000
PPO_N_EPOCHS = 3
ROLLOUT_STEPS = PPO_N_STEPS * N_EPISODES
UPDATES_PER_ROLLOUT = PPO_N_EPOCHS
ADAM_STEPS_PER_ROLLOUT = PPO_N_EPOCHS * math.ceil(ROLLOUT_STEPS / PPO_BATCH_SIZE)
FORWARD_CHECKS_PER_ROLLOUT = PPO_N_STEPS
RATIO_TOLERANCE = 1e-5
GRID_STATES = 201 * PPO_N_STEPS

MAIN_TOTAL_TIMESTEPS = 10_000_000
MAIN_CHUNK_TIMESTEPS = 1_000_000
PARITY_TIMESTEPS = 100_000
CHECKPOINT_STEPS = tuple(range(0, MAIN_TOTAL_TIMESTEPS + 1, MAIN_CHUNK_TIMESTEPS))

MAIN_ROOT_REL = "results/raw/stage3/main"
SMOKE_ROOT_REL = "results/raw/stage3/smoke"
PROOF_ROOT_REL = "results/raw/stage3/parallel_proof"
PARITY_ROOT_REL = "results/raw/stage3/parity"
PROOF_PHASES = ("wave", "solo")

BATCH_FILE = "batch.json"
INDEX_FILE = "index.json"
LOCK_FILE = "batch.lock"
# A short-lived file that keeps taking the batch lock and removing a stale lock apart (see _MaintenanceGuard).
MAINTENANCE_FILE = "batch.lock.maint"
STARTED_FILE = "started.json"
TRAIN_OK_FILE = "train_ok.json"
FAILED_FILE = "failed.json"
REVIEW_FILE = "review_ok.json"
FINAL_MODEL_FILE = "model_final.zip"
# Files a worker may leave next to the records: the CSV of the silent SB3 logger and its own log.
ATTEMPT_EXTRA_FILES = ("progress.csv", "worker.log")
BATCH_ROOT_FILES = (BATCH_FILE, INDEX_FILE, LOCK_FILE, MAINTENANCE_FILE)
# Entries that an SB3 1.6.2 model ZIP always holds.
SB3_ZIP_ENTRIES = ("_stable_baselines3_version", "data", "policy.optimizer.pth", "policy.pth")

# GuardReport of src/numerical_guards.py, field by field in declaration order. to_json() is
# dataclasses.asdict, so these are exactly the keys of every guard_report in train_ok.json.
GUARD_FIELDS = (
    "arm", "seed", "total_timesteps", "timesteps_before", "n_updates_before", "adam_step_before",
    "expected_rollouts", "timesteps_after", "n_updates_after", "adam_step_after", "rollouts_completed",
    "rollouts_checked", "rollouts_rechecked", "checked_clip_count", "optimizer_step_count", "post_step_checks",
    "max_gradient_norm", "forward_checks", "finite_action_checks", "loss_checks", "first_rollout_checked",
    "ratio_rows", "max_abs_log_prob_diff", "max_abs_ratio_diff", "ratio_check_rng_unchanged",
    "ratio_check_buffer_unchanged", "parameter_hash_after", "seconds",
)
GUARD_RATIO_FIELDS = ("max_abs_log_prob_diff", "max_abs_ratio_diff", "ratio_check_rng_unchanged",
                      "ratio_check_buffer_unchanged")

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
WORKER_ENV = {"MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "PYTHONDONTWRITEBYTECODE": "1"}
RUNTIME_KEYS = tuple(sorted(PINNED_RUNTIME))
# Variables that would let a worker import code from somewhere other than the checkout.
STRIPPED_WORKER_VARIABLES = ("PYTHONHOME", "PYTHONPATH")

# Windows refuses most paths of 260 characters or more. I keep the longest temp checkpoint path below 240 UTF-16
# code units, which is how Windows counts.
MAX_PATH_CHARS = 240
# Every temp file this module creates starts with this prefix, and only such a file may ever be published or
# removed by the publication code.
TEMP_PREFIX = ".tmp_"
# Attempts to link, rename or remove a file that Windows reports as busy (a virus scanner or the indexer).
PUBLISH_RETRIES = 8
# An attempt folder without started.json that is younger than this may belong to a worker that is still starting.
RESERVATION_GRACE_SECONDS = 900
# Crashed attempts (the worker is known to be gone, no marker) of one task that may be rerun without a person.
MAX_CRASH_RERUNS = 2
# How often an attempt is read again when it changed while it was being read (a worker that finished just then).
# An attempt that keeps changing is treated as still in flight.
CLASSIFY_RETRIES = 3
# How long taking the batch lock or removing a stale lock waits for another holder of batch.lock.maint.
MAINTENANCE_WAIT_SECONDS = 10

HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
UTC_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
BATCH_ID_RE = re.compile(r"[a-z][0-9a-z_]{1,15}\Z")
SEED_DIR_RE = re.compile(r"s\d{5,8}\Z")
ATTEMPT_RE = re.compile(r"a(0[1-9]|[1-9]\d)\Z")
CKPT_RE = re.compile(r"ckpt_(0|[1-9]\d*)\.zip\Z")
INDEX_TEMP_RE = re.compile(r"\.tmp_[0-9A-Za-z_]+\.json\Z")
WAVE_RUN_RE = re.compile(r"[0-9a-f]{32}\Z")
WINDOWS_RESERVED_NAMES = frozenset(["con", "prn", "aux", "nul"] + [f"com{digit}" for digit in range(10)]
                                   + [f"lpt{digit}" for digit in range(10)])
MAX_ATTEMPTS = 99
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class Pins(NamedTuple):
    """Everything the receipt check compares against. The tests swap in a small synthetic set."""
    receipt_sha256: str
    gate_commit: str
    mbt_gym_commit: str
    calibration_sha256: str
    condition_names: tuple
    check_names: tuple
    required_files: tuple
    runtime: dict = PINNED_RUNTIME
    parity: tuple = PARITY_HASHES


PINS = Pins(EXPECTED_RECEIPT_SHA256, EXPECTED_GATE_COMMIT, EXPECTED_MBT_GYM_COMMIT, EXPECTED_CALIBRATION_SHA256,
            EXPECTED_CONDITION_NAMES, EXPECTED_CHECK_NAMES, EXPECTED_REQUIRED_FILES)


class Mode(NamedTuple):
    schema: str
    root_rel: str
    role: str


MODES = {
    "main": Mode("stage3_main_batch", MAIN_ROOT_REL, "stage3_training"),
    "smoke": Mode("stage3_smoke_batch", SMOKE_ROOT_REL, "stage3_development"),
    "parallel_proof": Mode("stage3_parallel_proof_batch", PROOF_ROOT_REL, "stage3_development"),
    "parity": Mode("stage3_parity_batch", PARITY_ROOT_REL, "stage2_parity"),
}


class VerificationError(RuntimeError):
    """Raised with every problem found, one per line, so nobody has to fix them one at a time."""

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


class BatchLockedError(VerificationError):
    """Another orchestrator holds the batch, or a dead one left its lock behind."""


class TempNameLeftError(VerificationError):
    """The target was published completely, but its temp name could not be removed afterwards. The target is
    valid. The temp file must be removed before the attempt is finished (leftover_temp_files lists it), because a
    finished attempt with a temp file in it is a conflict."""

    def __init__(self, target, temp, published=None):
        self.target, self.temp, self.published = Path(target), Path(temp), published
        super().__init__(f"{self.target} is published, but its temp name {self.temp.name} could not be removed; "
                         f"remove it before the attempt is finished")


# ---------------------------------------------------------------------------------------------------------------
# Small type helpers

def _is_int(value):
    return type(value) is int


def _is_hex64(value):
    return isinstance(value, str) and bool(HEX64.match(value))


def _is_hex40(value):
    return isinstance(value, str) and bool(HEX40.match(value))


def _is_number(value):
    """A finite JSON number. An integer too large for a float (10**400) is not a number here, and never raises."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _parse_utc(value):
    """The datetime of a time such as 2026-12-13T16:00:00Z, or None. The calendar is checked, so a month 98 or a
    second 99 is refused, not only the shape."""
    if not isinstance(value, str) or not UTC_RE.match(value):
        return None
    try:
        return datetime.datetime.strptime(value, TIME_FORMAT)
    except ValueError:
        return None


def _is_utc(value):
    return _parse_utc(value) is not None


def _in_order(*values):
    """True if every value is a valid UTC time and each is no earlier than the one before."""
    times = [_parse_utc(value) for value in values]
    return None not in times and all(first <= second for first, second in zip(times, times[1:]))


def _windows_reserved(part):
    """True for CON, PRN, AUX, NUL, COM0 to COM9 and LPT0 to LPT9 in any case, bare or with an extension."""
    return isinstance(part, str) and part.split(".", 1)[0].rstrip(" ").lower() in WINDOWS_RESERVED_NAMES


def _batch_id_problem(batch_id, label="batch_id"):
    if not isinstance(batch_id, str) or not BATCH_ID_RE.match(batch_id):
        return f"{label} {batch_id!r} must match {BATCH_ID_RE.pattern}"
    if _windows_reserved(batch_id):
        return f"{label} {batch_id!r} is a reserved device name on Windows"
    return None


def _path_units(text):
    """The length of a path as Windows counts it: UTF-16 code units, so a character outside the BMP counts 2."""
    return len(str(text).encode("utf-16-le")) // 2


def _keys_problem(label, record, keys):
    """None if record is a dict with exactly keys, else one sentence naming the missing and the extra keys."""
    if not isinstance(record, dict):
        return f"{label} is not a JSON object"
    missing, extra = sorted(set(keys) - set(record)), sorted(set(record) - set(keys))
    if missing or extra:
        return f"{label} has missing keys {missing} and unexpected keys {extra}"
    return None


def utc_now():
    return time.strftime(TIME_FORMAT, time.gmtime())


def task_key(seed, arm):
    return f"s{seed:05d}_{arm}"


def seed_dir_name(seed):
    return f"s{seed:05d}"


# ---------------------------------------------------------------------------------------------------------------
# Hashing, strict JSON and safe file writing

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def hash_record_of_bytes(data):
    """Size, raw SHA-256 and LF SHA-256 of one snapshot of bytes. Only CRLF pairs become LF, as in the gate."""
    return {"bytes": len(data), "lf_sha256": sha256_bytes(data.replace(b"\r\n", b"\n")),
            "raw_sha256": sha256_bytes(data)}


def hash_record_of_file(path):
    """One read of the file, so the raw and the LF hash always describe the same bytes."""
    return hash_record_of_bytes(Path(path).read_bytes())


def sha256_file_raw(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_file(folder, name):
    """Size and SHA-256 of one file in an attempt folder, each taken through the same open handle."""
    digest = hashlib.sha256()
    with open(Path(folder) / name, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"bytes": size, "file": name, "sha256": digest.hexdigest()}


def _reject_constant(name):
    raise ValueError(f"the JSON constant {name} is not allowed")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the JSON number {text} is not finite")
    return value


def _reject_duplicates(pairs):
    found = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"duplicate JSON key {key!r}")
        found[key] = value
    return found


def loads_json_strict(text):
    """json.loads that refuses NaN, Infinity, numbers too large for a float (1e999) and repeated keys."""
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float,
                      object_pairs_hook=_reject_duplicates)


def load_json_strict(path):
    return loads_json_strict(Path(path).read_bytes())


def dumps_json(obj):
    """The one canonical text form: sorted keys, two-space indent, ASCII, LF, one final newline, no NaN or inf."""
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def canonical_bytes(obj):
    return dumps_json(obj).encode("utf-8")


def _remove_quietly(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def _transient(error):
    """A PermissionError that Windows raises for a moment while a virus scanner or the indexer holds a file. On
    other systems EPERM from os.link means that there are no hard links, so only EACCES counts there."""
    return isinstance(error, PermissionError) and (os.name == "nt" or error.errno == errno.EACCES)


def _remove_with_retry(path, retries=PUBLISH_RETRIES):
    """Removes path, retrying a busy file. True if the name is gone afterwards."""
    for attempt in range(max(1, retries)):
        try:
            os.unlink(path)
            return True
        except FileNotFoundError:
            return True
        except OSError as error:
            if not _transient(error) or attempt == max(1, retries) - 1:
                break
            time.sleep(0.05 * (attempt + 1))
    return not os.path.lexists(path)


def _fsync_file(path):
    # Windows only flushes a handle that was opened for writing.
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def _write_temp(directory, data, suffix=".json"):
    handle, name = tempfile.mkstemp(dir=directory, prefix=TEMP_PREFIX, suffix=suffix)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        _remove_quietly(name)
        raise
    return name


# Errors with which os.link says that the file system has no hard links.
_NO_LINK_ERRNOS = {errno.EXDEV, errno.ENOSYS, errno.EPERM, errno.EMLINK,
                   getattr(errno, "EOPNOTSUPP", errno.ENOSYS), getattr(errno, "ENOTSUP", errno.ENOSYS)}
# On Windows os.rename never replaces an existing file, so it is a second atomic no-replace publication.
# The tests switch it on to check that path on Linux.
_RENAME_NEVER_REPLACES = os.name == "nt"


def _rename_no_replace(source, target, retries):
    for attempt in range(max(1, retries)):
        try:
            os.rename(source, target)
            return
        except FileExistsError:
            raise
        except OSError as error:
            if not _transient(error) or attempt == max(1, retries) - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _publish_no_replace(source, target, retries=PUBLISH_RETRIES):
    """Gives the complete file source the name target, atomically, and fails if target exists. Returns True if the
    temp name is gone afterwards, False if target is published but the temp name is still there.

    First choice: a hard link, then the temp name is removed. A reader sees either no file or the whole file.
    A busy file (a short PermissionError on Windows) is tried again a few times; no retry can ever replace an
    existing target, because neither a hard link nor a Windows rename replaces. On Windows file systems without
    hard links (FAT, exFAT) I fall back to os.rename. On any other system without hard links I refuse: an
    exclusive create followed by a write could leave a half-written record behind after a crash."""
    for attempt in range(max(1, retries)):
        try:
            os.link(source, target)
            break
        except FileExistsError:
            raise
        except OSError as error:
            if _transient(error) and attempt < max(1, retries) - 1:
                time.sleep(0.05 * (attempt + 1))
                continue
            if _RENAME_NEVER_REPLACES:
                _rename_no_replace(source, target, retries)
                return True
            if error.errno in _NO_LINK_ERRNOS:
                raise VerificationError(f"{Path(target).parent} has no hard links ({error}). I publish records "
                                        f"and checkpoints only atomically; use a plain local folder.") from error
            raise
    return _remove_with_retry(source, retries)


def write_json_exclusive(path, obj):
    """Writes obj to a temp file next to path (write, flush, fsync, close), then publishes it with
    _publish_no_replace. An existing file is never replaced and a reader never sees half a file.
    Returns the SHA-256 of the canonical text. If the record is published but its temp name stays behind,
    TempNameLeftError says so."""
    data = canonical_bytes(obj)
    temp = _write_temp(Path(path).parent, data)
    try:
        gone = _publish_no_replace(temp, path)
    except BaseException:
        _remove_quietly(temp)
        raise
    if not gone:
        raise TempNameLeftError(path, temp)
    return sha256_bytes(data)


def _same_file(first, second):
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):
        return False


def publish_file_exclusive(src_tmp_path, dst_path):
    """Publishes a finished temp file (a checkpoint ZIP that SB3 saved into a name from reserve_temp_zip) under
    its final name in the same folder. Returns describe_file() of the published file.

    Every check comes before anything is flushed, published or removed: the source must be a plain file with a
    temp name of this module (TEMP_PREFIX) and no other name (one hard link), the target must not be a temp name,
    the two must differ as names (also under Windows case folding) and as files, and they must share one folder.
    So a permanent checkpoint can never be the source, and can never be moved or removed. An existing target is
    never replaced; the refused temp file is then removed. If the target is published but the temp name stays,
    TempNameLeftError says so and carries the description of the published file."""
    source, target = Path(src_tmp_path), Path(dst_path)
    problems = []
    if not source.name.startswith(TEMP_PREFIX):
        problems.append(f"{source.name} is not a temp file of this module (its name must start with "
                        f"{TEMP_PREFIX})")
    if target.name.lower().startswith(TEMP_PREFIX):
        problems.append(f"{target.name} is a temp name, not a final name")
    if source.name.lower() == target.name.lower() or os.path.normcase(str(source)) == os.path.normcase(str(target)) \
            or _same_path(source, target):
        problems.append(f"{source} and {target} are the same name")
    if problems:
        raise VerificationError(problems)
    if not os.path.isfile(source) or os.path.islink(source):
        raise VerificationError(f"{source} is not a plain file")
    if os.lstat(source).st_nlink != 1:
        raise VerificationError(f"{source} has other names (hard links), so it is not a fresh temp file")
    if os.path.lexists(target) and _same_file(source, target):
        raise VerificationError(f"{source} and {target} are the same file")
    if not _same_path(os.path.realpath(source.parent), os.path.realpath(target.parent)):
        raise VerificationError(f"{source} and {target} are not in the same folder")
    _fsync_file(source)
    try:
        gone = _publish_no_replace(str(source), str(target))
    except BaseException:
        # The source is a checked temp name and a different file from the target, so only it goes.
        _remove_quietly(source)
        raise
    published = describe_file(target.parent, target.name)
    if not gone:
        raise TempNameLeftError(target, source, published)
    return published


def leftover_temp_files(folder):
    """Names of the temp files in an attempt folder. The worker checks that there are none before train_ok.json."""
    return sorted(path.name for path in Path(folder).iterdir() if path.name.startswith(TEMP_PREFIX))


def _replace_with_retry(temp, path, retries):
    for attempt in range(max(1, retries)):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            # Windows refuses a replace for a moment while a virus scanner or an editor holds the file.
            if attempt == max(1, retries) - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_index_atomic(batch_root, index, retries=5):
    """Replaces index.json of a batch atomically. index.json is the only file the ledger ever replaces, because
    it can always be rebuilt from the attempts. Attempts, checkpoints and markers go through the exclusive
    writers. Only a busy file (PermissionError) is retried."""
    root = Path(batch_root)
    if not (root / BATCH_FILE).is_file():
        raise VerificationError(f"{root} is not a batch folder: it has no {BATCH_FILE}")
    data = canonical_bytes(index)
    temp = _write_temp(root, data)
    try:
        _replace_with_retry(temp, root / INDEX_FILE, retries)
    finally:
        _remove_quietly(temp)
    return sha256_bytes(data)


def ensure_not_onedrive(path):
    """Training output must not sit in a synced folder, because a sync client can lock a file in the middle of a
    save. The folder-name test (any part starting with "onedrive") is a heuristic; the OneDrive environment
    variables catch a synced root with another name."""
    resolved = Path(os.path.realpath(path))
    if any(part.lower().startswith("onedrive") for part in resolved.parts):
        raise VerificationError(f"{resolved} is inside a OneDrive folder. Use a plain local folder.")
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(name)
        if root:
            synced = Path(os.path.realpath(root))
            if _same_path(resolved, synced) or any(_same_path(parent, synced) for parent in resolved.parents):
                raise VerificationError(f"{resolved} is inside the OneDrive folder {root}.")
    return resolved


def reserve_temp_zip(target_zip_path):
    """Creates a new empty temp file next to target_zip_path, with O_CREAT | O_EXCL so no other process can own
    the same name, and returns its path. SB3 1.6.2 saves into it, then publish_file_exclusive gives it the final
    name. The temp name ends in .zip on purpose: SB3 1.6.2 adds ".zip" to a save path that has no suffix at all
    (and keeps any other name as it is), so a name ending in .zip is always written exactly where it says."""
    target = Path(target_zip_path)
    if target.suffix != ".zip" or target.name.lower().startswith(TEMP_PREFIX):
        raise ValueError(f"{target} is not a final name ending in .zip")
    for _ in range(10):
        temp = target.with_name(f"{TEMP_PREFIX}{os.getpid()}_{uuid.uuid4().hex[:8]}_{target.name}")
        try:
            handle = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
        except FileExistsError:
            continue
        os.close(handle)
        return temp
    raise VerificationError(f"no free temp name next to {target}")


def zip_problem(path):
    """None if path is a readable ZIP that holds each entry every SB3 1.6.2 model has exactly once, and every
    entry passes its CRC check. This is a structural check: it does not show that the model inside is the right
    one. Loading with SB3 and the parameter hashes of the worker and of the evaluator do that."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            missing = [name for name in SB3_ZIP_ENTRIES if name not in names]
            repeated = sorted({name for name in names if names.count(name) > 1})
            if missing or repeated:
                return f"{Path(path).name} is not an SB3 model ZIP: missing {missing}, repeated {repeated}"
            broken = archive.testzip()
            if broken is not None:
                return f"{Path(path).name} has a bad CRC in {broken}"
    except (OSError, EOFError, RuntimeError, NotImplementedError, ValueError, zipfile.BadZipFile,
            zipfile.LargeZipFile, zlib.error) as error:
        return f"{Path(path).name} is not a readable ZIP: {error}"
    return None


# ---------------------------------------------------------------------------------------------------------------
# Paths

def _same_path(first, second):
    return os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second))


def _relative_path_problem(name):
    """None for a plain repository path such as src/train_worker.py, else the reason it is refused.

    Refused on every platform, whatever the host: empty names, NUL, backslashes, colons (drive letters such as
    C:x.py and git pathspec magic such as :(glob)), Windows drives, roots and UNC shares, absolute paths, empty,
    "." and ".." parts, a leading "-" (an option to git), glob characters, parts ending in a dot or a space and
    Windows device names such as CON, NUL, COM1 or con.txt."""
    if not isinstance(name, str) or not name:
        return f"{name!r} is not a plain relative path"
    reasons = []
    if "\x00" in name or "\\" in name or ":" in name:
        reasons.append("it has NUL, a backslash or a colon")
    if PureWindowsPath(name).drive or PureWindowsPath(name).root or PurePosixPath(name).is_absolute():
        reasons.append("it has a drive, a root or a share")
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        reasons.append("it has an empty, '.' or '..' part")
    if name.startswith("-") or any(char in name for char in "*?[]"):
        reasons.append("git would read it as an option or a pattern")
    if any(part.endswith((".", " ")) for part in parts):
        reasons.append("a part ends in a dot or a space")
    if any(_windows_reserved(part) for part in parts):
        reasons.append("a part is a reserved device name on Windows")
    if reasons:
        return f"{name!r} is not a plain relative path with forward slashes: " + "; ".join(reasons)
    return None


def _inside_problem(root, relative):
    """None if root/relative stays inside root after resolving links and has no link or junction on the way."""
    base = Path(os.path.realpath(root))
    current = base
    for part in relative.split("/"):
        current = current / part
        if os.path.lexists(current) and (os.path.islink(current)
                                         or not _same_path(os.path.realpath(current), current)):
            return f"{current} is a link or a junction"
    return None


def batch_root_path(repo_root, mode, batch_id):
    """<repo_root>/<root of the mode>/<batch_id>, refused if the id is not valid or a link leads elsewhere."""
    rule = MODES.get(mode)
    if rule is None:
        raise VerificationError(f"unknown mode {mode!r}")
    problem = _batch_id_problem(batch_id)
    if problem:
        raise VerificationError(problem)
    relative = f"{rule.root_rel}/{batch_id}"
    problem = _inside_problem(repo_root, relative)
    if problem:
        raise VerificationError(problem)
    return Path(os.path.realpath(repo_root)).joinpath(*relative.split("/"))


def longest_temp_path(batch_root, spec):
    """The longest path a worker of this batch creates: the temp ZIP of the last checkpoint (or of model_final.zip
    if that name is longer) in attempt a99, with room for a 10-digit process id."""
    seed = max(spec["seeds"])
    final = max((f"ckpt_{spec['total_timesteps']}.zip", FINAL_MODEL_FILE), key=len)
    name = f"{TEMP_PREFIX}{'9' * 10}_{'f' * 8}_{final}"
    return Path(batch_root) / seed_dir_name(seed) / "D" / f"a{MAX_ATTEMPTS}" / name


def path_length_problem(batch_root, spec):
    longest = str(Path(os.path.abspath(longest_temp_path(batch_root, spec))))
    if _path_units(longest) >= MAX_PATH_CHARS:
        return (f"the longest temp checkpoint path has {_path_units(longest)} UTF-16 units, Windows needs fewer "
                f"than {MAX_PATH_CHARS}; move the repository to a shorter folder")
    return None


# ---------------------------------------------------------------------------------------------------------------
# Git

def _git(folder, arguments):
    """Runs git and returns (exit code, stdout, stderr). Paths are literal pathspecs and messages are in English.
    If git refuses the folder because of its owner, the call is repeated once with safe.directory for that folder
    only, so no git config is changed."""
    executable = shutil.which("git")
    if executable is None:
        raise VerificationError("git was not found")
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_LITERAL_PATHSPECS="1", LC_ALL="C", LANGUAGE="C")
    options = []
    while True:
        try:
            done = subprocess.run([executable, *options, "-C", str(folder), *arguments], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=60, env=environment)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise VerificationError(f"git {arguments[0]} failed to run: {error}") from error
        if done.returncode != 0 and not options and "dubious ownership" in done.stderr:
            options = ["-c", f"safe.directory={Path(folder).resolve()}"]
            continue
        return done.returncode, done.stdout, done.stderr


def git_state(folder, files=()):
    """The git record of a folder: status, HEAD, the changed, untracked or untracked-by-HEAD files among files
    (all files if none are named) and clean. The folder must be the top level of its own repository, so git
    never silently reports on an enclosing one. Every failure gives clean False, never a silent pass."""
    problem = {"status": "error", "commit": None, "clean": False, "dirty": [], "reason": None}
    extra = ["--", *files] if files else []
    try:
        code, out, err = _git(folder, ["rev-parse", "--show-toplevel"])
        if code != 0 or not _same_path(os.path.realpath(out.strip()), os.path.realpath(folder)):
            return dict(problem, reason=f"{folder} is not the top level of a git repository "
                                        f"(git says {out.strip() or err.strip()[:160]!r})")
        code, out, err = _git(folder, ["rev-parse", "HEAD"])
        commit = out.strip()
        if code != 0 or not HEX40.match(commit):
            return dict(problem, reason=f"git rev-parse HEAD failed: {err.strip()[:160]}")
        code, out, err = _git(folder, ["status", "--porcelain", "--untracked-files=all", *extra])
        if code != 0:
            return dict(problem, commit=commit, reason=f"git status failed: {err.strip()[:160]}")
        dirty = [line[3:] for line in out.splitlines()]
        if files:
            code, out, err = _git(folder, ["ls-tree", "-r", "--name-only", commit, *extra])
            if code != 0:
                return dict(problem, commit=commit, reason=f"git ls-tree failed: {err.strip()[:160]}")
            known = set(out.splitlines())
            dirty += [name for name in files if name not in known and name not in dirty]
    except VerificationError as error:
        return dict(problem, reason=str(error))
    return {"status": "ok", "commit": commit, "clean": not dirty, "dirty": sorted(dirty), "reason": None}


def _git_is_ancestor(folder, ancestor):
    code, _, err = _git(folder, ["merge-base", "--is-ancestor", ancestor, "HEAD"])
    if code not in (0, 1):
        raise VerificationError(f"git merge-base failed: {err.strip()[:160]}")
    return code == 0


# ---------------------------------------------------------------------------------------------------------------
# Receipt and repository verification

def _pinned_git_problems(record, label, commit):
    if not isinstance(record, dict):
        return [f"{label} is missing"]
    found = [f"{label}.{key} is {record.get(key)!r}" for key, want in (("status", "ok"), ("clean", True),
                                                                      ("commit", commit))
             if record.get(key) != want or type(record.get(key)) is not type(want)]
    return found + ([f"{label} lists dirty files {record.get('dirty')}"] if record.get("dirty") else [])


def receipt_problems(raw, pins=PINS):
    """Every way in which the receipt bytes differ from what the plan requires, as a list of sentences.

    The object is parsed from the same bytes whose hash is checked, so the two can never come from different
    files. The raw hash or the hash of the LF text must be the pinned one, so a CRLF checkout still passes."""
    if not isinstance(raw, bytes):
        return ["the receipt must be given as bytes"]
    if pins.receipt_sha256 not in (sha256_bytes(raw), sha256_bytes(raw.replace(b"\r\n", b"\n"))):
        return [f"receipt SHA-256 is {sha256_bytes(raw)}, expected {pins.receipt_sha256}"]
    try:
        receipt = loads_json_strict(raw)
    except (ValueError, UnicodeDecodeError) as error:
        return [f"the receipt is not strict JSON: {error}"]
    try:
        return _receipt_content_problems(receipt, pins)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        return [f"the receipt is malformed: {error!r}"]


def _receipt_content_problems(receipt, pins):
    if not isinstance(receipt, dict):
        return ["the receipt is not a JSON object"]
    found = []
    for key, want in (("schema", "stage3_gate_receipt"), ("version", 3), ("mode", "all"),
                      ("require_laptop_hashes", True), ("passed", True), ("production_authorised", True)):
        if receipt.get(key) != want or type(receipt.get(key)) is not type(want):
            found.append(f"receipt {key} is {receipt.get(key)!r}, expected {want!r}")
    for key in ("runtime_error", "git_error", "git_required_files_error", "mbt_gym_at_end_error"):
        if receipt.get(key) is not None:
            found.append(f"receipt {key} is {receipt.get(key)!r}")
    if receipt.get("warnings") != []:
        found.append(f"receipt warnings are {receipt.get('warnings')!r}")
    conditions = receipt.get("authorisation_conditions")
    if not isinstance(conditions, dict) or sorted(conditions) != sorted(pins.condition_names):
        found.append("authorisation_conditions do not have exactly the 12 pinned names")
    else:
        found += [f"authorisation condition {name} is not true" for name in pins.condition_names
                  if conditions[name] is not True]
    checks = receipt.get("checks")
    names = [item.get("name") if isinstance(item, dict) else None for item in checks] if isinstance(checks, list) \
        else None
    if names != list(pins.check_names):
        found.append("the checks are not the 17 pinned names in the pinned order")
    else:
        found += [f"check {item['name']} has status {item.get('status')!r}" for item in checks
                  if item.get("status") != "PASS"]
    contract = receipt.get("check_contract")
    if not isinstance(contract, dict) or (contract.get("expected"), contract.get("found"), contract.get("skipped"),
                                          contract.get("problems")) != (len(pins.check_names),) * 2 + (0, []):
        found.append(f"check_contract is {contract!r}")
    found += _pinned_git_problems(receipt.get("git"), "receipt git", pins.gate_commit)
    for label in ("git_required_files", "git_required_files_at_start"):
        found += _pinned_git_problems(receipt.get(label), f"receipt {label}", pins.gate_commit)
    for label in ("mbt_gym_at_start", "mbt_gym_at_end", "mbt_gym_after_the_checks"):
        found += _pinned_git_problems(receipt.get(label), f"receipt {label}", pins.mbt_gym_commit)
    runtime = receipt.get("runtime")
    fingerprint = runtime.get("fingerprint") if isinstance(runtime, dict) else None
    if not isinstance(fingerprint, dict) or not all(key in fingerprint and _same_json(fingerprint[key], want)
                                                    for key, want in pins.runtime.items()):
        found.append("the runtime fingerprint of the receipt is not the pinned runtime")
    if names == list(pins.check_names):
        parity = checks[pins.check_names.index("stage2_parity_100k")].get("facts") \
            if "stage2_parity_100k" in pins.check_names else None
        if not isinstance(parity, dict) or (parity.get("step0_hash"), parity.get("final_hash"),
                                            parity.get("adam_hash")) != tuple(pins.parity):
            found.append("the stage2_parity_100k hashes of the receipt are not the pinned parity hashes")
    calibration = receipt.get("frozen_calibration")
    if not isinstance(calibration, dict) or calibration.get("matches_pinned") is not True \
            or calibration.get("lf_sha256") != pins.calibration_sha256 \
            or calibration.get("pinned_sha256") != pins.calibration_sha256:
        found.append("frozen_calibration in the receipt does not match the pinned calibration")
    before, after = receipt.get("required_files_before"), receipt.get("required_files_after")
    if not (isinstance(before, dict) and isinstance(after, dict)) \
            or sorted(before) != sorted(pins.required_files) or sorted(after) != sorted(pins.required_files):
        found.append("required_files_before or required_files_after do not list exactly the 14 pinned files")
    else:
        for name in pins.required_files:
            entry = before[name]
            if before[name] != after[name]:
                found.append(f"{name} changed while the gate was running")
            if not (isinstance(entry, dict) and _is_hex64(entry.get("raw_sha256"))
                    and _is_hex64(entry.get("lf_sha256"))):
                found.append(f"{name} has no valid raw and LF SHA-256 in the receipt")
    return found


def read_receipt(raw, pins=PINS):
    """Returns the receipt parsed from raw, or raises VerificationError with every problem."""
    problems = receipt_problems(raw, pins)
    if problems:
        raise VerificationError(problems)
    return loads_json_strict(raw)


def verify_repo_and_receipt(repo_root, *, check_git=True, check_mbt_gym=True, executable_inputs=(),
                            mbt_gym_path=None, strict_raw_hashes=False, pins=PINS):
    """Checks the receipt file, the 14 frozen files, the frozen calibration, the executable inputs, and
    (optionally) git and mbt_gym. Returns the provenance a batch records.

    The LF hash of every frozen file must match the receipt. With strict_raw_hashes the raw hash must match as
    well, which is the rule on the Windows checkout where the receipt was written. Raw hash, LF hash and size of
    each file come from one read. I only ask git to show that the gate commit is an ancestor of HEAD and that the
    frozen files and the executable inputs are committed and clean, so results written under results/raw/stage3
    never look like a dirty tree."""
    root = Path(os.path.realpath(repo_root))
    receipt_path = root / RECEIPT_REL_PATH
    try:
        raw = receipt_path.read_bytes()
    except OSError as error:
        raise VerificationError(f"cannot read the receipt {receipt_path}: {error}") from error
    receipt = read_receipt(raw, pins)

    problems, frozen, inputs = [], {}, {}
    for name in pins.required_files:
        path = root / name
        if not path.is_file():
            problems.append(f"frozen file {name} is missing")
            continue
        frozen[name] = hash_record_of_file(path)
        entry = receipt["required_files_before"][name]
        if frozen[name]["lf_sha256"] != entry["lf_sha256"]:
            problems.append(f"frozen file {name} has LF SHA-256 {frozen[name]['lf_sha256']}, the receipt has "
                            f"{entry['lf_sha256']}")
        elif strict_raw_hashes and frozen[name]["raw_sha256"] != entry["raw_sha256"]:
            problems.append(f"frozen file {name} has a different raw SHA-256 from the receipt")
    calibration = frozen.get(CALIBRATION_REL_PATH)
    if calibration and pins.calibration_sha256 not in (calibration["raw_sha256"], calibration["lf_sha256"]):
        problems.append(f"{CALIBRATION_REL_PATH} is not the pinned frozen calibration")
    if not isinstance(executable_inputs, (list, tuple)):
        problems.append("executable_inputs must be a list of repository paths")
        executable_inputs = ()
    if len(set(executable_inputs)) != len(executable_inputs):
        problems.append(f"executable_inputs {list(executable_inputs)} repeat a name")
    for name in executable_inputs:
        problem = _relative_path_problem(name)
        if problem is None and name in pins.required_files:
            problem = f"{name} is a frozen file, not an executable input"
        if problem is None:
            problem = _inside_problem(root, name)
        if problem is None and not (root / name).is_file():
            problem = f"executable input {name} is missing"
        if problem:
            problems.append(problem)
        else:
            inputs[name] = hash_record_of_file(root / name)

    head = mbt_commit = None
    if check_git:
        try:
            if not _git_is_ancestor(root, pins.gate_commit):
                problems.append(f"gate commit {pins.gate_commit} is not an ancestor of HEAD")
            state = git_state(root, [*pins.required_files, *inputs])
            head = state["commit"]
            if state["status"] != "ok":
                problems.append(f"git state of the repo is unusable: {state['reason']}")
            elif not state["clean"]:
                problems.append(f"changed or untracked frozen files and executable inputs: {state['dirty']}")
        except VerificationError as error:
            problems.append(str(error))
    if check_mbt_gym:
        folder = Path(mbt_gym_path) if mbt_gym_path else root.parent / "mbt_gym"
        state = git_state(folder) if folder.is_dir() else {"status": "missing", "reason": f"{folder} not found"}
        found = _pinned_git_problems(state, f"mbt_gym at {folder}", pins.mbt_gym_commit)
        problems += found + ([f"mbt_gym: {state.get('reason')}"] if state.get("reason") else [])
        mbt_commit = None if found else state["commit"]
    if problems:
        raise VerificationError(problems)
    fingerprint = receipt["runtime"]["fingerprint"]
    return {"calibration_sha256": pins.calibration_sha256, "executable_inputs": inputs, "frozen_files": frozen,
            "gate_commit": pins.gate_commit, "git_checked": bool(check_git), "head_commit": head,
            "mbt_gym_checked": bool(check_mbt_gym), "mbt_gym_commit": mbt_commit,
            "receipt_sha256": pins.receipt_sha256,
            "runtime_pins": {key: copy.deepcopy(fingerprint[key]) for key in sorted(pins.runtime)},
            "strict_raw_hashes": bool(strict_raw_hashes)}


PROVENANCE_KEYS = ("calibration_sha256", "executable_inputs", "frozen_files", "gate_commit", "git_checked",
                   "head_commit", "mbt_gym_checked", "mbt_gym_commit", "receipt_sha256", "runtime_pins",
                   "strict_raw_hashes")
HASH_RECORD_KEYS = ("bytes", "lf_sha256", "raw_sha256")


def _hash_record_problem(label, entry):
    problem = _keys_problem(label, entry, HASH_RECORD_KEYS)
    if problem:
        return problem
    if not (_is_int(entry["bytes"]) and entry["bytes"] >= 0 and _is_hex64(entry["raw_sha256"])
            and _is_hex64(entry["lf_sha256"])):
        return f"{label} has no valid size and SHA-256 values"
    return None


def provenance_problems(provenance, mode, pins=PINS):
    """The strict provenance schema of a batch. Every mode carries the pinned runtime of the receipt. main and
    parallel_proof need checked git and mbt_gym, strict raw hashes and exactly the three Module 5 files that run
    during training. Smoke and parity may run with fewer checks."""
    problem = _keys_problem("provenance", provenance, PROVENANCE_KEYS)
    if problem:
        return [problem]
    found = []
    for key, want in (("receipt_sha256", pins.receipt_sha256), ("gate_commit", pins.gate_commit),
                      ("calibration_sha256", pins.calibration_sha256)):
        if provenance[key] != want:
            found.append(f"provenance {key} is {provenance[key]!r}, expected {want!r}")
    if not _same_json(provenance["runtime_pins"], dict(pins.runtime)):
        found.append("provenance runtime_pins are not the pinned runtime of the receipt")
    for key in ("git_checked", "mbt_gym_checked", "strict_raw_hashes"):
        if type(provenance[key]) is not bool:
            found.append(f"provenance {key} must be true or false")
    if provenance["git_checked"] is True and not _is_hex40(provenance["head_commit"]):
        found.append("provenance head_commit is not a full commit hash")
    if provenance["git_checked"] is False and provenance["head_commit"] is not None:
        found.append("provenance head_commit must be null when git was not checked")
    want_mbt = pins.mbt_gym_commit if provenance["mbt_gym_checked"] is True else None
    if provenance["mbt_gym_commit"] != want_mbt:
        found.append(f"provenance mbt_gym_commit is {provenance['mbt_gym_commit']!r}, expected {want_mbt!r}")
    frozen = provenance["frozen_files"]
    if not isinstance(frozen, dict) or sorted(frozen) != sorted(pins.required_files):
        found.append("provenance frozen_files do not list exactly the 14 frozen files")
    else:
        found += [problem for problem in (_hash_record_problem(f"frozen file record {name}", frozen[name])
                                          for name in pins.required_files) if problem]
    inputs = provenance["executable_inputs"]
    if not isinstance(inputs, dict):
        found.append("provenance executable_inputs is not a JSON object")
        inputs = {}
    for name in sorted(inputs):
        problem = _relative_path_problem(name) or _hash_record_problem(f"executable input record {name}",
                                                                         inputs[name])
        if problem is None and name in pins.required_files:
            problem = f"{name} is a frozen file, not an executable input"
        if problem:
            found.append(problem)
    if mode in ("main", "parallel_proof"):
        if provenance["git_checked"] is not True or provenance["mbt_gym_checked"] is not True:
            found.append(f"{mode} mode needs provenance with git and mbt_gym checked")
        missing = [name for name in REQUIRED_MAIN_INPUTS if name not in inputs]
        if missing:
            found.append(f"{mode} mode needs the Module 5 executable inputs {missing}")
        elif sorted(inputs) != sorted(REQUIRED_MAIN_INPUTS):
            found.append(f"{mode} mode freezes exactly the executable inputs {list(REQUIRED_MAIN_INPUTS)}, not "
                         f"{sorted(inputs)}")
        if provenance["strict_raw_hashes"] is not True:
            found.append(f"{mode} mode needs strict_raw_hashes true")
    return found


# ---------------------------------------------------------------------------------------------------------------
# The frozen batch spec

EXTENSION_DECISION_KEYS = ("decided_before_any_stage3_return", "recorded_utc", "run_extension_seeds")
QUALIFICATION_KEYS = ("arm", "checkpoints_compared", "final_param_hash", "grid_quote_sha256", "host", "identical",
                      "runtime_fingerprint", "schema", "seed", "solo_attempt", "solo_batch_id", "solo_batch_sha256",
                      "version", "wave_attempts", "wave_batch_id", "wave_batch_sha256", "wave_overlap_seconds",
                      "wave_run_id")
ATTEMPT_REF_KEYS = ("attempt", "pid", "train_finished_utc", "train_ok_sha256", "train_started_utc")


def no_extension_decision(recorded_utc=None):
    """The pre-committed decision of the plan: the 40 main runs only, decided before any Stage 3 return."""
    return {"decided_before_any_stage3_return": True, "recorded_utc": recorded_utc or utc_now(),
            "run_extension_seeds": False}


def _extension_problems(decision):
    problem = _keys_problem("extension_decision", decision, EXTENSION_DECISION_KEYS)
    if problem:
        return [problem]
    found = []
    if decision["run_extension_seeds"] is not False:
        found.append("extension_decision run_extension_seeds must be false: the extension seeds are not part "
                     "of this experiment")
    if decision["decided_before_any_stage3_return"] is not True:
        found.append("extension_decision must be decided before any Stage 3 return")
    if not _is_utc(decision["recorded_utc"]):
        found.append("extension_decision recorded_utc is not a UTC time such as 2026-12-13T16:00:00Z")
    return found


def _attempt_ref_problems(label, ref):
    problem = _keys_problem(label, ref, ATTEMPT_REF_KEYS)
    if problem:
        return [problem]
    found = []
    if not (isinstance(ref["attempt"], str) and ATTEMPT_RE.match(ref["attempt"])):
        found.append(f"{label} attempt is not an attempt folder name")
    if not (_is_int(ref["pid"]) and ref["pid"] > 0):
        found.append(f"{label} pid is not a process id")
    if not _is_hex64(ref["train_ok_sha256"]):
        found.append(f"{label} train_ok_sha256 is not a SHA-256")
    if not _in_order(ref["train_started_utc"], ref["train_finished_utc"]):
        found.append(f"{label} has no valid training window")
    return found


def _qualification_problems(record):
    problem = _keys_problem("parallel_qualification", record, QUALIFICATION_KEYS)
    if problem:
        return [problem]
    found = []
    for key, want in (("schema", "stage3_parallel_qualification"), ("version", 2), ("arm", "D"),
                      ("seed", DEV_TRAIN_SEED), ("checkpoints_compared", len(CHECKPOINT_STEPS)),
                      ("identical", True)):
        if record[key] != want or type(record[key]) is not type(want):
            found.append(f"parallel_qualification {key} is {record[key]!r}, expected {want!r}")
    for key in ("wave_batch_id", "solo_batch_id"):
        problem = _batch_id_problem(record[key], f"parallel_qualification {key}")
        if problem:
            found.append(problem)
    for key in ("wave_batch_sha256", "solo_batch_sha256", "final_param_hash", "grid_quote_sha256"):
        if not _is_hex64(record[key]):
            found.append(f"parallel_qualification {key} is not a SHA-256")
    if not (isinstance(record["wave_run_id"], str) and WAVE_RUN_RE.match(record["wave_run_id"])):
        found.append("parallel_qualification wave_run_id is not a run id of 32 hex digits")
    if not (isinstance(record["host"], str) and record["host"]):
        found.append("parallel_qualification host is not a host name")
    if not (_is_int(record["wave_overlap_seconds"]) and record["wave_overlap_seconds"] > 0):
        found.append("parallel_qualification wave_overlap_seconds must be a positive whole number")
    found += _runtime_problems(record["runtime_fingerprint"], PINNED_RUNTIME, "parallel_qualification runtime")
    waves = record["wave_attempts"]
    if not isinstance(waves, dict) or sorted(waves) != list(ARMS):
        found.append(f"parallel_qualification wave_attempts must name the arms {list(ARMS)}")
    else:
        for arm in ARMS:
            found += _attempt_ref_problems(f"parallel_qualification wave attempt of Arm {arm}", waves[arm])
    found += _attempt_ref_problems("parallel_qualification solo attempt", record["solo_attempt"])
    return found


def _mode_problems(mode, seeds, arms, total, chunk, workers, proof_phase, qualification):
    found = []
    if not (_is_int(total) and _is_int(chunk)):
        return ["total_timesteps and chunk_timesteps must be integers"]
    budget_main = (total, chunk) == (MAIN_TOTAL_TIMESTEPS, MAIN_CHUNK_TIMESTEPS)
    if mode != "parallel_proof" and proof_phase is not None:
        found.append(f"{mode} mode takes no proof_phase")
    if not (mode == "main" and workers != 1) and qualification is not None:
        found.append("only a main batch with more than one worker takes a parallel_qualification")
    if mode == "main":
        if seeds != MAIN_SEEDS:
            found.append(f"main mode needs exactly the seeds {MAIN_SEEDS}")
        if arms != ARMS:
            found.append(f"main mode needs exactly the arms {ARMS}")
        if not budget_main:
            found.append(f"main mode needs {MAIN_TOTAL_TIMESTEPS} steps in chunks of {MAIN_CHUNK_TIMESTEPS}")
        if workers != 1:
            found += _qualification_problems(qualification) if qualification is not None else [
                "a main batch with more than one worker needs a parallel_qualification record"]
    elif mode == "smoke":
        if seeds != (DEV_TRAIN_SEED,):
            found.append(f"smoke mode only allows the seeds {(DEV_TRAIN_SEED,)}")
        if not (0 < chunk <= total and total % chunk == 0 and chunk % ROLLOUT_STEPS == 0):
            found.append(f"the budget {total} in chunks of {chunk} must be whole rollouts of {ROLLOUT_STEPS} steps "
                         f"and chunks must divide the total")
    elif mode == "parallel_proof":
        if seeds != (DEV_TRAIN_SEED,):
            found.append(f"parallel_proof mode only allows the seeds {(DEV_TRAIN_SEED,)}")
        if not budget_main:
            found.append(f"parallel_proof mode needs the full {MAIN_TOTAL_TIMESTEPS} steps in chunks of "
                         f"{MAIN_CHUNK_TIMESTEPS}")
        if proof_phase == "wave" and (arms, workers) != (ARMS, MAX_WORKERS):
            found.append(f"the wave of a parallel proof runs the arms {ARMS} with {MAX_WORKERS} workers")
        elif proof_phase == "solo" and (arms, workers) != (("D",), 1):
            found.append("the solo run of a parallel proof runs Arm D alone with one worker")
        elif proof_phase not in PROOF_PHASES:
            found.append(f"parallel_proof mode needs proof_phase in {PROOF_PHASES}")
    elif mode == "parity":
        if (seeds, arms) != ((PARITY_SEED,), ("A",)):
            found.append(f"parity mode only allows the seed {PARITY_SEED} and Arm A")
        if (total, chunk, workers) != (PARITY_TIMESTEPS, PARITY_TIMESTEPS, 1):
            found.append(f"parity mode runs {PARITY_TIMESTEPS} steps in one chunk with one worker")
    return found


def build_batch_spec(*, batch_id, mode, seeds, arms, total_timesteps, chunk_timesteps, max_workers,
                     extension_decision, provenance, parent_batch_id=None, proof_phase=None,
                     parallel_qualification=None, pins=PINS):
    """Builds the content of batch.json. Each mode has its own schema, root, role, seeds and budget, so a smoke
    run can never be mistaken for a production run, and no training mode ever uses the curve seed 21,000,000.
    Tasks come seed by seed, in SCHEDULING_ORDER within a seed. parent_batch_id is lineage only: it never lets
    attempts of two batches be combined."""
    rule = MODES.get(mode) if isinstance(mode, str) else None
    if rule is None:
        raise VerificationError(f"unknown mode {mode!r}")
    problems = []
    if not isinstance(seeds, (list, tuple)) or not isinstance(arms, (list, tuple)):
        raise VerificationError("seeds and arms must be lists")
    seeds, arms = tuple(seeds), tuple(arms)
    problem = _batch_id_problem(batch_id)
    if problem:
        problems.append(problem)
    if parent_batch_id is not None and (_batch_id_problem(parent_batch_id) or parent_batch_id == batch_id):
        problems.append(f"parent_batch_id {parent_batch_id!r} is not another valid batch id")
    if not seeds or not all(_is_int(seed) and seed >= 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        problems.append(f"seeds {seeds!r} must be distinct non-negative integers")
    elif DEV_CURVE_SEED in seeds:
        problems.append(f"the seed {DEV_CURVE_SEED} is kept for the development curves and never trains")
    if not arms or len(set(arms)) != len(arms) or not all(isinstance(arm, str) and arm in ARMS for arm in arms):
        problems.append(f"arms {arms!r} must be distinct arms out of {ARMS}")
    canonical_seeds = tuple(sorted(seeds)) if not problems else seeds
    canonical_arms = tuple(arm for arm in ARMS if arm in arms)
    if not _is_int(max_workers) or not 1 <= max_workers <= MAX_WORKERS:
        problems.append(f"max_workers must be an integer from 1 to {MAX_WORKERS}")
    problems += _mode_problems(mode, canonical_seeds, canonical_arms, total_timesteps, chunk_timesteps,
                               max_workers, proof_phase, parallel_qualification)
    problems += _extension_problems(extension_decision)
    problems += provenance_problems(provenance, mode, pins)
    if problems:
        raise VerificationError(problems)

    steps = list(range(0, total_timesteps + 1, chunk_timesteps))
    tasks = [{"arm": arm, "calibration_sha256": pins.calibration_sha256 if arm in CALIBRATED_ARMS else None,
              "checkpoint_steps": steps, "chunk_timesteps": chunk_timesteps, "dir": f"{seed_dir_name(seed)}/{arm}",
              "key": task_key(seed, arm), "role": rule.role, "seed": seed, "total_timesteps": total_timesteps}
             for seed in canonical_seeds for arm in SCHEDULING_ORDER if arm in canonical_arms]
    return {"arms": list(canonical_arms), "batch_id": batch_id, "checkpoint_steps": steps,
            "chunk_timesteps": chunk_timesteps, "extension_decision": loads_json_strict(dumps_json(extension_decision)),
            "max_workers": max_workers, "mode": mode,
            "parallel_qualification": loads_json_strict(dumps_json(parallel_qualification)),
            "parent_batch_id": parent_batch_id, "proof_phase": proof_phase,
            "provenance": loads_json_strict(dumps_json(provenance)), "role": rule.role, "root_rel": rule.root_rel,
            "schema": rule.schema, "scheduling_order": list(SCHEDULING_ORDER), "seeds": list(canonical_seeds),
            "tasks": tasks, "total_timesteps": total_timesteps, "version": 1}


BATCH_KEYS = ("arms", "batch_id", "checkpoint_steps", "chunk_timesteps", "extension_decision", "max_workers", "mode",
              "parallel_qualification", "parent_batch_id", "proof_phase", "provenance", "role", "root_rel", "schema",
              "scheduling_order", "seeds", "tasks", "total_timesteps", "version")


def validate_batch_spec(spec, *, expected_mode=None, pins=PINS):
    """I rebuild the spec from its own parameters and demand the same canonical JSON text. Text equality is type
    strict (true is not 1, 0.0 is not 0) and sees a missing key even if its value would be null, so the one
    comparison covers the schema, the mode rules, the budgets, the checkpoint schedule and the calibration
    binding (B and D to the pinned hash, A and C to null). Returns the spec or raises VerificationError."""
    if not isinstance(spec, dict):
        raise VerificationError("the batch spec is not a JSON object")
    problems = []
    if expected_mode is not None and spec.get("mode") != expected_mode:
        problems.append(f"the batch mode is {spec.get('mode')!r}, expected {expected_mode!r}")
    problem = _keys_problem("the batch spec", spec, BATCH_KEYS)
    if problem:
        problems.append(problem)
    try:
        rebuilt = build_batch_spec(
            batch_id=spec.get("batch_id"), mode=spec.get("mode"), seeds=spec.get("seeds"), arms=spec.get("arms"),
            total_timesteps=spec.get("total_timesteps"), chunk_timesteps=spec.get("chunk_timesteps"),
            max_workers=spec.get("max_workers"), extension_decision=spec.get("extension_decision"),
            provenance=spec.get("provenance"), parent_batch_id=spec.get("parent_batch_id"),
            proof_phase=spec.get("proof_phase"), parallel_qualification=spec.get("parallel_qualification"),
            pins=pins)
    except VerificationError as error:
        problems += error.problems
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        problems.append(f"malformed spec: {error!r}")
    else:
        try:
            text_spec = {key: dumps_json(value) for key, value in spec.items()}
        except (TypeError, ValueError) as error:
            problems.append(f"the batch spec is not strict JSON: {error}")
        else:
            problems += [f"batch spec field {key!r} differs from the canonical value"
                         for key in sorted(set(rebuilt) | set(spec))
                         if text_spec.get(key) != dumps_json(rebuilt.get(key)) or key not in spec]
    if problems:
        raise VerificationError(problems)
    return spec


def batch_sha256(spec):
    """The hash every attempt records: the hash of the canonical LF text of batch.json."""
    return sha256_bytes(canonical_bytes(spec))


def write_batch_spec(repo_root, spec, *, pins=PINS):
    """Freezes batch.json once at <repo_root>/<root of its mode>/<batch_id>/batch.json, the only place it may
    sit. A second call for the same batch fails instead of overwriting. Returns (its SHA-256, the batch root)."""
    validate_batch_spec(spec, pins=pins)
    root = batch_root_path(repo_root, spec["mode"], spec["batch_id"])
    ensure_not_onedrive(root)
    problem = path_length_problem(root, spec)
    if problem:
        raise VerificationError(problem)
    root.mkdir(parents=True, exist_ok=True)
    problem = _inside_problem(repo_root, f"{spec['root_rel']}/{spec['batch_id']}")
    if problem:
        raise VerificationError(problem)
    return write_json_exclusive(root / BATCH_FILE, spec), root


def load_batch_spec(repo_root, mode, batch_id, *, pins=PINS):
    """Reads <repo_root>/<root of mode>/<batch_id>/batch.json, checks that it is the canonical text of a valid
    spec of that mode and id, and returns (spec, its SHA-256, the batch root). A smoke batch.json copied into the
    main tree, or a batch.json moved to another batch folder, is refused. CRLF line ends are accepted. On every
    load (so on every resume) the batch folder must still be outside OneDrive and short enough for Windows."""
    root = batch_root_path(repo_root, mode, batch_id)
    ensure_not_onedrive(root)
    path = root / BATCH_FILE
    try:
        raw = path.read_bytes()
        spec = loads_json_strict(raw)
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise VerificationError(f"cannot read {path}: {error}") from error
    validate_batch_spec(spec, expected_mode=mode, pins=pins)
    if spec["batch_id"] != batch_id:
        raise VerificationError(f"{path} holds the batch {spec['batch_id']!r}, not {batch_id!r}")
    if raw.replace(b"\r\n", b"\n") != canonical_bytes(spec):
        raise VerificationError(f"{path} is not in the canonical form it was written in")
    problem = path_length_problem(root, spec)
    if problem:
        raise VerificationError(problem)
    return spec, batch_sha256(spec), root


def _task_problem(task):
    if not isinstance(task, dict) or task.get("arm") not in ARMS or not _is_int(task.get("seed")) \
            or task.get("dir") != f"{seed_dir_name(task['seed'])}/{task['arm']}" \
            or task.get("key") != task_key(task["seed"], task["arm"]):
        return f"{task!r} is not a task of a validated batch"
    return None


def task_of_batch(batch_spec, task):
    """The task of batch_spec that task names, refused unless task is exactly one of the tasks of that batch."""
    problem = _task_problem(task)
    if problem:
        raise VerificationError(problem)
    found = next((item for item in batch_spec["tasks"] if item["key"] == task["key"]), None)
    if found is None or not _same_json(found, task):
        raise VerificationError(f"{task['key']} is not a task of the batch {batch_spec['batch_id']}")
    return found


def task_dir(batch_root, task):
    problem = _task_problem(task)
    if problem:
        raise VerificationError(problem)
    return Path(batch_root) / seed_dir_name(task["seed"]) / task["arm"]


def attempt_name(attempt_num):
    if not _is_int(attempt_num) or not 1 <= attempt_num <= MAX_ATTEMPTS:
        raise ValueError(f"attempt number {attempt_num!r} is outside 1..{MAX_ATTEMPTS}")
    return f"a{attempt_num:02d}"


def attempt_dir(batch_root, task, attempt_num):
    return task_dir(batch_root, task) / attempt_name(attempt_num)


def list_attempts(batch_root, task):
    folder = task_dir(batch_root, task)
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.is_dir() and ATTEMPT_RE.match(path.name))


# ---------------------------------------------------------------------------------------------------------------
# Batch lock

def _windows_open_failure(code):
    """What a failed OpenProcess says about a process. Only ERROR_INVALID_PARAMETER (87: no such process) means
    that it is gone. Access denied (5) and every other error mean that it cannot be told."""
    return False if code == 87 else None


def _pid_alive(pid):
    """True if the process runs on this machine, False if it is known to be gone, None if that cannot be told. On
    Windows os.kill would end the process, so I ask the kernel for its exit code instead."""
    if not _is_int(pid) or pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel32.OpenProcess(0x1000, 0, pid)
        if not handle:
            return _windows_open_failure(ctypes.get_last_error())
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


LOCK_KEYS = ("host", "pid", "schema", "started_utc", "token", "version")
HEX32 = re.compile(r"[0-9a-f]{32}\Z")


def _lock_record_problem(record):
    problem = _keys_problem("the lock", record, LOCK_KEYS)
    if problem:
        return problem
    if not (record["schema"] == "stage3_batch_lock" and _is_int(record["version"]) and record["version"] == 1
            and _is_int(record["pid"]) and record["pid"] > 0 and isinstance(record["host"], str) and record["host"]
            and _is_utc(record["started_utc"]) and isinstance(record["token"], str)
            and HEX32.match(record["token"])):
        return "the lock has no valid schema, pid, host, start time and token"
    return None


def _read_lock(path):
    try:
        record = load_json_strict(path)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as error:
        return None, f"the lock {path} cannot be read ({error})"
    problem = _lock_record_problem(record)
    if problem:
        return None, f"{path}: {problem}"
    return record, None


class _MaintenanceGuard:
    """A short-lived second lock file, batch.lock.maint, created with O_CREAT | O_EXCL. BatchLock.acquire and
    remove_stale_lock each hold it while they read and change batch.lock, so a stale-lock removal can never run at
    the same time as a new orchestrator taking the batch, or as a second removal. It waits up to
    MAINTENANCE_WAIT_SECONDS for another holder and then gives up. It is always removed when the block ends."""

    def __init__(self, batch_root):
        self.path = Path(batch_root) / MAINTENANCE_FILE
        self.handle = None

    def __enter__(self):
        deadline = time.monotonic() + MAINTENANCE_WAIT_SECONDS
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        while self.handle is None:
            try:
                self.handle = os.open(self.path, flags, 0o644)
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise BatchLockedError(f"{self.path} is held by another lock operation. If no orchestrator "
                                           f"is starting and no lock removal is running, delete it by hand.") from None
                time.sleep(0.05)
        return self

    def __exit__(self, *exc_info):
        os.close(self.handle)
        self.handle = None
        # A virus scanner may hold the new file for a moment on Windows, so the removal is retried.
        _remove_with_retry(self.path)
        return False


class BatchLock:
    """The one-orchestrator lock of a batch: batch.lock, created with O_CREAT | O_EXCL, holding the pid, the host,
    the start time and a random token. A second orchestrator fails at once. A lock left by a dead process is
    reported as stale and is never taken over silently; remove_stale_lock removes it on request. If a process is
    killed while it holds batch.lock.maint, that file stays and later lock operations give up after waiting. To
    recover, check that no orchestrator of the batch is running, then delete batch.lock.maint by hand.

        with BatchLock(batch_root) as lock:
            folder = allocate_next_attempt_dir(lock, batch_spec, task)
    """

    def __init__(self, batch_root):
        self.batch_root = Path(batch_root)
        self.path = self.batch_root / LOCK_FILE
        self.record = None

    @property
    def held(self):
        return self.record is not None

    def acquire(self):
        if self.held:
            raise BatchLockedError(f"{self.path} is already held by this object")
        if not (self.batch_root / BATCH_FILE).is_file():
            raise VerificationError(f"{self.batch_root} is not a batch folder: it has no {BATCH_FILE}")
        record = {"host": platform.node(), "pid": os.getpid(), "schema": "stage3_batch_lock",
                  "started_utc": utc_now(), "token": uuid.uuid4().hex, "version": 1}
        with _MaintenanceGuard(self.batch_root):
            try:
                handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
            except FileExistsError:
                raise BatchLockedError(self.describe_holder()) from None
            try:
                data = canonical_bytes(record)
                if os.write(handle, data) != len(data):
                    raise OSError(errno.EIO, f"short write of {self.path}")
                os.fsync(handle)
            except BaseException:
                # The file was created by this call, so a half-written lock is removed instead of being left behind.
                os.close(handle)
                _remove_quietly(self.path)
                raise
            os.close(handle)
        self.record = record
        return self

    def describe_holder(self):
        record, problem = _read_lock(self.path)
        if problem:
            return f"{problem}. Another orchestrator may be starting; check by hand before deleting it."
        pid, host = record["pid"], record["host"]
        holder = f"pid {pid} on {host!r} since {record['started_utc']} (token {record['token']})"
        if host == platform.node() and _pid_alive(pid) is False:
            return (f"{self.path} is a stale lock: {holder} is no longer running. Check that no worker of this "
                    f"batch is running, then call remove_stale_lock with this pid, host and token.")
        return f"{self.path} is held by {holder}. Only one orchestrator may run a batch."

    def verify(self):
        record, problem = _read_lock(self.path)
        if not self.held or problem or record["token"] != self.record["token"]:
            raise BatchLockedError(f"{self.path} is no longer held by this process")
        return True

    def release(self):
        if not self.held:
            return
        record, _ = _read_lock(self.path)
        if record and record["token"] == self.record["token"]:
            os.unlink(self.path)
        self.record = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc_info):
        self.release()
        return False


def remove_stale_lock(batch_root, *, pid, host, token):
    """Removes batch.lock only if it is a complete lock record naming exactly this pid, host and token, the host
    is this machine, and the process is known to be gone. Anything else raises BatchLockedError and leaves the
    lock in place.

    This is a maintenance step. Call it by hand, after checking that no worker of the batch runs, and only while
    no orchestrator of the batch is starting or running. The whole check and removal holds batch.lock.maint, the
    same file BatchLock.acquire holds, so no new orchestrator can take the batch in between and a second removal
    waits. As a last guard the removal is one rename to a unique temp name, and the renamed file is read again: if
    it is not the lock that was checked, it is put back without replacing anything and nothing is removed. If a
    process is killed while it holds batch.lock.maint, that file stays and this removal gives up after waiting.
    To recover, check that no orchestrator of the batch is running, then delete batch.lock.maint by hand."""
    path = Path(batch_root) / LOCK_FILE
    with _MaintenanceGuard(batch_root):
        record, problem = _read_lock(path)
        if problem:
            raise BatchLockedError(f"{problem}. Check by hand before deleting it.")
        if (record["pid"], record["host"], record["token"]) != (pid, host, token) or host != platform.node():
            raise BatchLockedError(f"{path} names pid {record['pid']} on {record['host']!r} with token "
                                   f"{record['token']}, not pid {pid} on {host!r} with token {token} on this "
                                   f"machine")
        if _pid_alive(pid) is not False:
            raise BatchLockedError(f"{path}: pid {pid} may still be running; the lock stays")
        moved = path.with_name(f"{TEMP_PREFIX}stale_{uuid.uuid4().hex}.lock")
        try:
            os.rename(path, moved)
        except FileNotFoundError:
            raise BatchLockedError(f"{path} was removed by someone else meanwhile") from None
        taken, problem = _read_lock(moved)
        if problem or taken["token"] != token:
            try:
                _publish_no_replace(str(moved), str(path))
            except (OSError, VerificationError) as error:
                raise BatchLockedError(f"the lock changed during removal and could not be put back from {moved}: "
                                       f"{error}; check by hand") from error
            raise BatchLockedError(f"{path} changed while it was being removed; the new lock is back in place")
        if not _remove_with_retry(moved):
            raise BatchLockedError(f"the stale lock was released, but {moved.name} could not be removed")
    return record


def _cross_arm_start_problems(batch_spec, records):
    """The matched-start problems of a batch, from the accepted train_ok.json records keyed by task key: for each
    seed, the raw step 0 parameter hash must be the same for Arms A, B and D, and the calibrated step 0 parameter
    hash must be the same for Arms B and D. Arms without an accepted record are left out. Only the metadata of the
    records is read, so no ZIP is hashed. scan_batch_state and _allocation_problem use this one check."""
    problems = []
    for seed in batch_spec["seeds"]:
        starts = {arm: records[task_key(seed, arm)]["raw_step0_hash"] for arm in MATCHED_START_ARMS
                  if task_key(seed, arm) in records}
        if len(set(starts.values())) > 1:
            problems.append(f"seed {seed}: the raw step 0 hashes of Arms {sorted(starts)} differ, but they share "
                            f"one matched start")
        calibrated = {arm: records[task_key(seed, arm)]["step0_hash"] for arm in CALIBRATED_ARMS
                      if task_key(seed, arm) in records}
        if len(set(calibrated.values())) > 1:
            problems.append(f"seed {seed}: the calibrated step 0 hashes of Arms {sorted(calibrated)} differ, but "
                            f"they apply one frozen calibration to one matched start")
    return problems


def _allocation_problem(root, batch_spec, task):
    """Why the task may not get a new attempt folder now, or None. Only a pending task or a crash (needs_rerun) may
    start again, and only while nothing in the batch is blocked. The check reads the records of the batch but does
    not hash the ZIPs: a damaged ZIP can only turn an accepted attempt into a conflict, and either state already
    refuses a new attempt. It also applies the matched-start checks of the scan (_cross_arm_start_problems) to the
    accepted records, so a batch that the scan reports as blocked never gets a new attempt."""
    sha = batch_sha256(batch_spec)
    problems = []
    status, records = {}, {}
    for item in batch_spec["tasks"]:
        attempts = _scan_task(root, batch_spec, sha, item, False, problems)
        if attempts is None:
            status[item["key"]] = "conflict"
            continue
        value, accepted = _task_status(attempts)
        status[item["key"]] = value
        chosen = next((one for one in attempts if one["name"] == accepted), None)
        if chosen is not None and chosen["record"] is not None:
            records[item["key"]] = chosen["record"]
    stray, _ = _stray_problems(root, batch_spec)
    problems += stray
    problems += _cross_arm_start_problems(batch_spec, records)
    mine = status[task["key"]]
    if mine not in ("pending", "needs_rerun"):
        return f"{task['key']} is {mine}: only a pending task or a crash (needs_rerun) may start a new attempt"
    blocked = sorted(key for key, value in status.items() if value in BLOCKING_TASK_STATUSES)
    if blocked or problems:
        return f"the batch is blocked ({blocked} {problems[:3]}); a person must look at it before any new attempt"
    return None


def allocate_next_attempt_dir(lock, batch_spec, task, *, pins=PINS):
    """Creates the next free aNN folder of a task of the locked batch. Only the holder of the batch lock may
    allocate; batch_spec must be the batch.json of the locked folder and task one of its tasks. The seed, arm and
    existing attempt folders on the way must be plain folders inside the batch, never links or junctions, and
    mkdir without exist_ok means two callers can never share a folder. An unfinished attempt stays untouched.
    Before it creates anything, it checks under the lock that the task may start again (_allocation_problem), so a
    task that is completed, running, possibly in flight, failed or blocked never gets a second worker."""
    if not isinstance(lock, BatchLock):
        raise VerificationError("allocating an attempt needs the BatchLock of the batch")
    lock.verify()
    validate_batch_spec(batch_spec, pins=pins)
    root = Path(os.path.realpath(lock.batch_root))
    try:
        raw = (root / BATCH_FILE).read_bytes()
    except OSError as error:
        raise VerificationError(f"cannot read {root / BATCH_FILE}: {error}") from error
    if raw.replace(b"\r\n", b"\n") != canonical_bytes(batch_spec) or root.name != batch_spec["batch_id"] \
            or root.parent.name != PurePosixPath(batch_spec["root_rel"]).name:
        raise VerificationError(f"the batch spec {batch_spec['batch_id']} is not the batch.json of {root}")
    task = task_of_batch(batch_spec, task)
    ensure_not_onedrive(root)
    problem = path_length_problem(root, batch_spec)
    if problem:
        raise VerificationError(problem)
    seed_rel = seed_dir_name(task["seed"])
    arm_rel = f"{seed_rel}/{task['arm']}"
    for relative in (seed_rel, arm_rel):
        problem = _inside_problem(root, relative)
        if problem:
            raise VerificationError(problem)
    # The task check comes before any folder is made, so a refused allocation leaves the batch tree unchanged.
    problem = _allocation_problem(root, batch_spec, task)
    if problem:
        raise VerificationError(problem)
    for relative in (seed_rel, arm_rel):
        try:
            root.joinpath(*relative.split("/")).mkdir()
        except FileExistsError:
            pass
        problem = _inside_problem(root, relative) or (None if root.joinpath(*relative.split("/")).is_dir()
                                                      else f"{relative} is not a folder")
        if problem:
            raise VerificationError(problem)
    folder = root / seed_rel / task["arm"]
    for _ in range(20):
        names = [path.name for path in list_attempts(root, task)]
        problems = [problem for problem in (_inside_problem(root, f"{arm_rel}/{name}") for name in names) if problem]
        if problems:
            raise VerificationError(problems)
        number = max((int(name[1:]) for name in names), default=0) + 1
        if number > MAX_ATTEMPTS:
            raise VerificationError(f"{folder} already has {MAX_ATTEMPTS} attempts")
        target = folder / attempt_name(number)
        try:
            target.mkdir()
        except FileExistsError:
            continue
        problem = _inside_problem(root, f"{arm_rel}/{target.name}")
        if problem:
            raise VerificationError(problem)
        return target
    raise VerificationError(f"could not reserve a new attempt folder in {folder}")


def worker_environment(base=None):
    """The environment of a worker process: one thread for OpenMP, MKL and OpenBLAS, set before numpy and torch
    are imported, no bytecode files, so mbt_gym stays clean, and no PYTHONPATH or PYTHONHOME in any letter case,
    so every import comes from the checkout and the pinned environment. The worker runs with the repository root
    as its working directory, because "python -m src.train_worker" finds src/ there (src/ has no __init__.py)."""
    environment = dict(os.environ if base is None else base)
    for name in list(environment):
        if name.upper() in STRIPPED_WORKER_VARIABLES:
            environment.pop(name)
    environment.update(WORKER_ENV)
    return environment


def worker_command(python, *arguments, module="src.train_worker"):
    """[python, -B, -m, module, arguments...]: -B is the second guard against __pycache__ in mbt_gym."""
    return [str(python), "-B", "-m", module, *[str(argument) for argument in arguments]]



# ---------------------------------------------------------------------------------------------------------------
# Attempt records: started.json, train_ok.json, failed.json, review_ok.json

STARTED_KEYS = ("arm", "attempt", "attempt_num", "batch_id", "batch_sha256", "calibration_sha256", "chunk_timesteps",
                "host", "live_head_commit", "mode", "pid", "provenance", "role", "schema", "seed", "started_utc",
                "task_key", "total_timesteps", "version")
TRAIN_OK_KEYS = ("arm", "attempt", "attempt_num", "batch_id", "batch_sha256", "calibration_applied",
                 "calibration_sha256", "checkpoints", "chunk_timesteps", "chunks", "final_adam_hash",
                 "final_param_hash", "final_timesteps", "finished_utc", "grid_quote_sha256", "host", "mode",
                 "model_final", "pid", "provenance", "raw_step0_hash", "reload_check", "rng_fingerprint", "role",
                 "runtime_fingerprint", "schema", "seed", "status", "step0_adam_hash", "step0_hash", "task_key",
                 "thread_env", "total_timesteps", "train_finished_utc", "train_started_utc", "version", "wave_run_id")
RNG_KEYS = ("global_sha256", "market_sha256")
CHECKPOINT_KEYS = ("adam_hash", "bytes", "file", "param_hash", "sha256", "timesteps")
CHUNK_KEYS = ("guard_report", "index", "timesteps_after", "timesteps_before")
MODEL_FINAL_KEYS = ("bytes", "file", "sha256")
RELOAD_KEYS = ("adam_hash", "file", "fresh_process", "grid_quote_sha256", "grid_states", "num_timesteps",
               "param_hash", "passed", "policy_validated", "sha256")
FAILED_KEYS = ("attempt", "batch_sha256", "error", "error_type", "failed_utc", "host", "pid", "schema", "task_key",
               "version")
FAILED_OPTIONAL_KEYS = ("guard_report", "last_checkpoint_timesteps", "traceback")
REVIEW_KEYS = ("attempt", "batch_sha256", "failed_sha256", "reason", "retry_authorised", "reviewed_utc", "schema",
               "task_key", "version")
_GUARD_OTHER_FIELDS = ("arm", "max_gradient_norm", "first_rollout_checked", "parameter_hash_after", "seconds")
GUARD_INT_FIELDS = tuple(name for name in GUARD_FIELDS if name not in _GUARD_OTHER_FIELDS + GUARD_RATIO_FIELDS)


def _same_json(first, second):
    try:
        return dumps_json(first) == dumps_json(second)
    except (TypeError, ValueError):
        return False


def _host_problem(label, record):
    if not (_is_int(record.get("pid")) and record["pid"] > 0 and isinstance(record.get("host"), str)
            and record["host"]):
        return f"{label} has no valid pid and host"
    return None


def new_started_record(batch_spec, task, attempt_num, *, live_head_commit, pid=None, host=None, started_utc=None):
    """The content of started.json, written by the worker before its first step. It binds the attempt folder to
    the batch hash, the task, the frozen provenance and the process, so a crash can be told apart later."""
    return {"arm": task["arm"], "attempt": attempt_name(attempt_num), "attempt_num": attempt_num,
            "batch_id": batch_spec["batch_id"], "batch_sha256": batch_sha256(batch_spec),
            "calibration_sha256": task["calibration_sha256"], "chunk_timesteps": task["chunk_timesteps"],
            "host": platform.node() if host is None else host, "live_head_commit": live_head_commit,
            "mode": batch_spec["mode"], "pid": os.getpid() if pid is None else pid,
            "provenance": copy.deepcopy(batch_spec["provenance"]), "role": task["role"],
            "schema": "stage3_started", "seed": task["seed"], "started_utc": started_utc or utc_now(),
            "task_key": task["key"], "total_timesteps": task["total_timesteps"], "version": 1}


def started_problems(started, batch_spec, batch_sha, task, folder_name):
    problem = _keys_problem(STARTED_FILE, started, STARTED_KEYS)
    if problem:
        return [problem]
    found = []
    wanted = {"schema": "stage3_started", "version": 1, "batch_sha256": batch_sha,
              "batch_id": batch_spec["batch_id"], "mode": batch_spec["mode"], "task_key": task["key"],
              "arm": task["arm"], "seed": task["seed"], "role": task["role"],
              "calibration_sha256": task["calibration_sha256"], "total_timesteps": task["total_timesteps"],
              "chunk_timesteps": task["chunk_timesteps"], "attempt": folder_name,
              "attempt_num": int(folder_name[1:]), "provenance": batch_spec["provenance"]}
    found += [f"{STARTED_FILE} {key} is not {value!r}" if key != "provenance" else
              f"{STARTED_FILE} provenance differs from the batch provenance"
              for key, value in wanted.items() if not _same_json(started[key], value)]
    found += [problem for problem in (_host_problem(STARTED_FILE, started),) if problem]
    if not _is_utc(started["started_utc"]):
        found.append(f"{STARTED_FILE} started_utc is not a UTC time")
    head = started["live_head_commit"]
    if not (_is_hex40(head) or (head is None and batch_spec["provenance"]["git_checked"] is False)):
        found.append(f"{STARTED_FILE} live_head_commit is not a full commit hash")
    return found


def new_train_ok_record(batch_spec, task, started, *, checkpoints, chunks, model_final, calibration_applied,
                        calibration_sha256, raw_step0_hash, step0_hash, runtime_fingerprint, thread_env,
                        grid_quote_sha256, reload_check, rng_fingerprint, train_started_utc, train_finished_utc,
                        wave_run_id=None, finished_utc=None):
    """The content of train_ok.json, published last.

    train_started_utc and train_finished_utc enclose the learning itself (the first and the last learn_checked
    call), not the start-up checks or the reload. wave_run_id is the id the orchestrator gives the four workers
    of one parallel-proof wave, and null everywhere else. rng_fingerprint holds the SHA-256 of the final global
    and market generator states (RNG_KEYS). runtime_fingerprint must hold every key of PINNED_RUNTIME.

    checkpoints: one entry per scheduled step (timesteps, file, bytes, sha256, param_hash, adam_hash), adam_hash
    null at step 0. chunks: one entry per learn_checked call (index, timesteps_before, timesteps_after and
    guard_report = json.loads(GuardReport.to_json())). model_final: describe_file() of model_final.zip.
    calibration_applied and calibration_sha256 come from the bundle (bundle.calibration.source_sha256 or null).
    reload_check: the result of loading model_final.zip again in a fresh process (RELOAD_KEYS)."""
    return {"arm": task["arm"], "attempt": started["attempt"], "attempt_num": started["attempt_num"],
            "batch_id": batch_spec["batch_id"], "batch_sha256": started["batch_sha256"],
            "calibration_applied": calibration_applied, "calibration_sha256": calibration_sha256,
            "checkpoints": checkpoints, "chunk_timesteps": task["chunk_timesteps"], "chunks": chunks,
            "final_adam_hash": checkpoints[-1]["adam_hash"], "final_param_hash": checkpoints[-1]["param_hash"],
            "final_timesteps": checkpoints[-1]["timesteps"], "finished_utc": finished_utc or utc_now(),
            "grid_quote_sha256": grid_quote_sha256, "host": started["host"], "mode": batch_spec["mode"],
            "model_final": model_final, "pid": started["pid"], "provenance": copy.deepcopy(started["provenance"]),
            "raw_step0_hash": raw_step0_hash, "reload_check": reload_check, "rng_fingerprint": rng_fingerprint,
            "role": task["role"], "runtime_fingerprint": runtime_fingerprint, "schema": "stage3_train_ok",
            "seed": task["seed"], "status": "completed", "step0_adam_hash": checkpoints[0]["adam_hash"],
            "step0_hash": step0_hash, "task_key": task["key"], "thread_env": thread_env,
            "total_timesteps": task["total_timesteps"], "train_finished_utc": train_finished_utc,
            "train_started_utc": train_started_utc, "version": 1, "wave_run_id": wave_run_id}


def expected_guard_counts(task, index):
    """The exact counter values of the GuardReport of chunk index (from 0), derived from the scheduled steps:
    k rollouts before a chunk mean 3k updates and 30k Adam steps, and a chunk of r rollouts adds 3r updates,
    30r Adam steps, clips and post-step checks, 100r forward and action checks and r loss checks."""
    steps = task["checkpoint_steps"]
    before, after = steps[index], steps[index + 1]
    rollouts = (after - before) // ROLLOUT_STEPS
    done_before, done_after = before // ROLLOUT_STEPS, after // ROLLOUT_STEPS
    return {"seed": task["seed"], "total_timesteps": after - before, "timesteps_before": before,
            "timesteps_after": after, "n_updates_before": UPDATES_PER_ROLLOUT * done_before,
            "n_updates_after": UPDATES_PER_ROLLOUT * done_after,
            "adam_step_before": ADAM_STEPS_PER_ROLLOUT * done_before,
            "adam_step_after": ADAM_STEPS_PER_ROLLOUT * done_after, "expected_rollouts": rollouts,
            "rollouts_completed": rollouts, "rollouts_checked": rollouts, "rollouts_rechecked": rollouts,
            "checked_clip_count": ADAM_STEPS_PER_ROLLOUT * rollouts,
            "optimizer_step_count": ADAM_STEPS_PER_ROLLOUT * rollouts,
            "post_step_checks": ADAM_STEPS_PER_ROLLOUT * rollouts,
            "forward_checks": FORWARD_CHECKS_PER_ROLLOUT * rollouts,
            "finite_action_checks": FORWARD_CHECKS_PER_ROLLOUT * rollouts, "loss_checks": rollouts,
            "ratio_rows": ROLLOUT_STEPS if index == 0 else 0}


def guard_problems(guard, task, index):
    """Every way in which one guard report differs from the exact GuardReport of chunk index of task. The first
    chunk must carry the first-rollout ratio check ("auto" at step 0); later chunks must not run it again."""
    label = f"chunk {index + 1} guard report"
    problem = _keys_problem(label, guard, GUARD_FIELDS)
    if problem:
        return [problem]
    found = [f"{label} {name} must be a whole number" for name in GUARD_INT_FIELDS
             if not _is_int(guard[name]) or guard[name] < 0]
    if found:
        return found
    found += [f"{label} {name} is {guard[name]}, expected {want}"
              for name, want in expected_guard_counts(task, index).items() if guard[name] != want]
    if guard["arm"] != task["arm"]:
        found.append(f"{label} arm is {guard['arm']!r}, expected {task['arm']!r}")
    for name in ("max_gradient_norm", "seconds"):
        if not (_is_number(guard[name]) and guard[name] >= 0):
            found.append(f"{label} {name} is not a finite non-negative number")
    if not _is_hex64(guard["parameter_hash_after"]):
        found.append(f"{label} parameter_hash_after is not a SHA-256")
    if index == 0:
        if guard["first_rollout_checked"] is not True:
            found.append(f"{label} has no first-rollout ratio check")
        for name in ("max_abs_log_prob_diff", "max_abs_ratio_diff"):
            if not (_is_number(guard[name]) and 0 <= guard[name] <= RATIO_TOLERANCE):
                found.append(f"{label} {name} is {guard[name]!r}, not a number within {RATIO_TOLERANCE}")
        for name in ("ratio_check_rng_unchanged", "ratio_check_buffer_unchanged"):
            if guard[name] is not True:
                found.append(f"{label} {name} is {guard[name]!r}, not true")
    else:
        if guard["first_rollout_checked"] is not False:
            found.append(f"{label} ran the first-rollout check again, but \"auto\" skips it after step 0")
        found += [f"{label} {name} must be null after the first chunk" for name in GUARD_RATIO_FIELDS
                  if guard[name] is not None]
    return found


def _runtime_problems(runtime, pinned, label="runtime_fingerprint"):
    """All pinned runtime fields must be there, and each must match its pinned value exactly (a version string
    is not enough). Other fields, such as the OS release and version, are recorded as plain JSON values but are
    not pinned."""
    if not isinstance(runtime, dict) or any(key not in runtime for key in pinned):
        return [f"{label} must hold at least {sorted(pinned)}"]
    found = [f"{label} {key} is {runtime[key]!r}, the gate approved {want!r}" for key, want in sorted(pinned.items())
             if not _same_json(runtime[key], want)]
    found += [f"{label} {key} is not a plain JSON value" for key, value in sorted(runtime.items())
              if key not in pinned and not (value is None or isinstance(value, (str, bool)) or _is_number(value))]
    return found


def _checkpoint_problems(record, task, attempt, verify_zip_hashes):
    steps = task["checkpoint_steps"]
    checkpoints = record["checkpoints"]
    if not isinstance(checkpoints, list) or len(checkpoints) != len(steps):
        return [f"the checkpoint list does not have the {len(steps)} scheduled entries"]
    found = []
    for entry, step in zip(checkpoints, steps):
        name = f"ckpt_{step}.zip"
        problem = _keys_problem(f"checkpoint record {name}", entry, CHECKPOINT_KEYS)
        if problem:
            found.append(problem)
            continue
        if not (_is_int(entry["timesteps"]) and entry["timesteps"] == step and entry["file"] == name):
            found.append(f"the checkpoint schedule is not exactly {steps}")
            continue
        if not (_is_int(entry["bytes"]) and entry["bytes"] > 0 and _is_hex64(entry["sha256"])):
            found.append(f"checkpoint {name} has no valid size and SHA-256")
        if not _is_hex64(entry["param_hash"]):
            found.append(f"checkpoint {name} has no parameter hash")
        if (step == 0 and entry["adam_hash"] is not None) or (step > 0 and not _is_hex64(entry["adam_hash"])):
            found.append(f"checkpoint {name} has the wrong Adam hash entry (null at step 0, a SHA-256 after)")
        path = attempt / name
        if not path.is_file() or path.is_symlink():
            found.append(f"checkpoint {name} is missing or not a plain file")
        elif path.stat().st_size != entry["bytes"]:
            found.append(f"checkpoint {name} has {path.stat().st_size} bytes, the record says {entry['bytes']}")
        elif verify_zip_hashes:
            if sha256_file_raw(path) != entry["sha256"]:
                found.append(f"checkpoint {name} does not match its recorded SHA-256")
            else:
                found += [problem for problem in (zip_problem(path),) if problem]
    return found


def _chunk_problems(record, task):
    steps, chunks, checkpoints = task["checkpoint_steps"], record["chunks"], record["checkpoints"]
    if not isinstance(chunks, list) or len(chunks) != len(steps) - 1:
        return [f"expected {len(steps) - 1} chunk records"]
    found, previous = [], None
    for index, chunk in enumerate(chunks):
        label = f"chunk {index + 1}"
        problem = _keys_problem(f"{label} record", chunk, CHUNK_KEYS)
        if problem:
            found.append(problem)
            previous = None
            continue
        if (chunk["index"], chunk["timesteps_before"], chunk["timesteps_after"]) != (index, steps[index],
                                                                                      steps[index + 1]) \
                or not all(_is_int(chunk[key]) for key in ("index", "timesteps_before", "timesteps_after")):
            found.append(f"{label} record does not describe steps {steps[index]} to {steps[index + 1]}")
        guard = chunk["guard_report"]
        found += guard_problems(guard, task, index)
        if isinstance(guard, dict):
            if guard.get("parameter_hash_after") != checkpoints[index + 1].get("param_hash"):
                found.append(f"{label} parameter hash differs from the checkpoint at step {steps[index + 1]}")
            if isinstance(previous, dict) and (previous.get("n_updates_after"), previous.get("adam_step_after"),
                                               previous.get("timesteps_after")) != (
                    guard.get("n_updates_before"), guard.get("adam_step_before"), guard.get("timesteps_before")):
                found.append(f"{label} does not continue the counters of the previous chunk")
        previous = guard
    return found


def train_ok_problems(record, started, batch_spec, batch_sha, task, attempt_path, *, verify_zip_hashes=True):
    """Every reason why a train_ok.json cannot be trusted. Empty means the attempt is a valid finished run."""
    attempt = Path(attempt_path)
    problem = _keys_problem(TRAIN_OK_FILE, record, TRAIN_OK_KEYS)
    if problem:
        return [problem]
    found = []
    wanted = {"schema": "stage3_train_ok", "version": 1, "status": "completed", "batch_sha256": batch_sha,
              "batch_id": batch_spec["batch_id"], "mode": batch_spec["mode"], "task_key": task["key"],
              "arm": task["arm"], "seed": task["seed"], "role": task["role"],
              "total_timesteps": task["total_timesteps"], "chunk_timesteps": task["chunk_timesteps"],
              "final_timesteps": task["total_timesteps"], "calibration_sha256": task["calibration_sha256"],
              "calibration_applied": task["arm"] in CALIBRATED_ARMS, "step0_adam_hash": None,
              "attempt": started["attempt"], "attempt_num": started["attempt_num"], "pid": started["pid"],
              "host": started["host"], "thread_env": WORKER_ENV}
    found += [f"{TRAIN_OK_FILE} {key} is {record[key]!r}, expected {value!r}" for key, value in wanted.items()
              if not _same_json(record[key], value)]
    if not _same_json(record["provenance"], started["provenance"]):
        found.append(f"{TRAIN_OK_FILE} provenance differs from {STARTED_FILE}")
    for key in ("raw_step0_hash", "step0_hash", "grid_quote_sha256"):
        if not _is_hex64(record[key]):
            found.append(f"{TRAIN_OK_FILE} {key} is not a SHA-256")
    if task["arm"] not in CALIBRATED_ARMS and record["raw_step0_hash"] != record["step0_hash"]:
        found.append(f"Arm {task['arm']} is not calibrated, so its step 0 hash must equal its raw step 0 hash")
    if not _in_order(started["started_utc"], record["train_started_utc"], record["train_finished_utc"],
                     record["finished_utc"]):
        found.append(f"{TRAIN_OK_FILE} times are not valid UTC times in the order started_utc, train_started_utc, "
                     f"train_finished_utc, finished_utc")
    wave = batch_spec["mode"] == "parallel_proof" and batch_spec["proof_phase"] == "wave"
    if wave and not (isinstance(record["wave_run_id"], str) and WAVE_RUN_RE.match(record["wave_run_id"])):
        found.append(f"{TRAIN_OK_FILE} of a parallel-proof wave needs a wave_run_id of 32 hex digits")
    elif not wave and record["wave_run_id"] is not None:
        found.append(f"{TRAIN_OK_FILE} wave_run_id must be null outside a parallel-proof wave")
    rng = record["rng_fingerprint"]
    problem = _keys_problem(f"{TRAIN_OK_FILE} rng_fingerprint", rng, RNG_KEYS)
    if problem or not all(_is_hex64(rng[key]) for key in RNG_KEYS):
        found.append(problem or f"{TRAIN_OK_FILE} rng_fingerprint values are not SHA-256 hashes")
    found += _runtime_problems(record["runtime_fingerprint"], batch_spec["provenance"]["runtime_pins"])
    found += _checkpoint_problems(record, task, attempt, verify_zip_hashes)
    if found:
        return found
    checkpoints = record["checkpoints"]
    if checkpoints[0]["param_hash"] != record["step0_hash"]:
        found.append("the step 0 checkpoint parameter hash differs from step0_hash")
    if (record["final_param_hash"], record["final_adam_hash"]) != (checkpoints[-1]["param_hash"],
                                                                   checkpoints[-1]["adam_hash"]):
        found.append("final_param_hash or final_adam_hash differs from the last checkpoint")
    final = record["model_final"]
    problem = _keys_problem(f"{TRAIN_OK_FILE} model_final", final, MODEL_FINAL_KEYS)
    if problem:
        found.append(problem)
    elif not (_is_int(final["bytes"]) and final["bytes"] > 0 and _is_hex64(final["sha256"])):
        found.append(f"{FINAL_MODEL_FILE} has no valid size and SHA-256 in its record")
    elif final["file"] != FINAL_MODEL_FILE or (final["sha256"], final["bytes"]) != (checkpoints[-1]["sha256"],
                                                                                    checkpoints[-1]["bytes"]):
        found.append(f"{FINAL_MODEL_FILE} is not recorded as a copy of the last checkpoint")
    else:
        path = attempt / FINAL_MODEL_FILE
        if not path.is_file() or path.is_symlink() or path.stat().st_size != final["bytes"] \
                or (verify_zip_hashes and sha256_file_raw(path) != final["sha256"]):
            found.append(f"{FINAL_MODEL_FILE} is missing or differs from its record")
    found += _chunk_problems(record, task)
    reload_check = record["reload_check"]
    problem = _keys_problem(f"{TRAIN_OK_FILE} reload_check", reload_check, RELOAD_KEYS)
    if problem:
        found.append(problem)
    else:
        wanted = {"passed": True, "fresh_process": True, "policy_validated": True,
                  "param_hash": record["final_param_hash"], "adam_hash": record["final_adam_hash"],
                  "grid_quote_sha256": record["grid_quote_sha256"], "grid_states": GRID_STATES,
                  "num_timesteps": task["total_timesteps"], "file": FINAL_MODEL_FILE,
                  "sha256": final.get("sha256") if isinstance(final, dict) else None}
        found += [f"reload_check {key} is {reload_check[key]!r}, expected {value!r}"
                  for key, value in wanted.items() if not _same_json(reload_check[key], value)]
    return found


def new_failed_record(batch_sha, task, attempt, error_type, error, *, pid=None, host=None, failed_utc=None,
                      **optional):
    """The content of failed.json. optional may hold guard_report, last_checkpoint_timesteps and traceback."""
    unknown = sorted(set(optional) - set(FAILED_OPTIONAL_KEYS))
    if unknown:
        raise ValueError(f"unknown failed.json fields {unknown}")
    return dict({"attempt": attempt, "batch_sha256": batch_sha, "error": str(error), "error_type": str(error_type),
                 "failed_utc": failed_utc or utc_now(), "host": platform.node() if host is None else host,
                 "pid": os.getpid() if pid is None else pid, "schema": "stage3_failed", "task_key": task["key"],
                 "version": 1}, **optional)


def record_sha256(path):
    """The SHA-256 of the LF text of a JSON record file, which is what write_json_exclusive returned for it."""
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def failed_problems(failed, batch_sha, task, folder_name):
    if not isinstance(failed, dict):
        return [f"{FAILED_FILE} is not a JSON object"]
    missing = sorted(set(FAILED_KEYS) - set(failed))
    extra = sorted(set(failed) - set(FAILED_KEYS) - set(FAILED_OPTIONAL_KEYS))
    if missing or extra:
        return [f"{FAILED_FILE} has missing keys {missing} and unexpected keys {extra}"]
    found = [f"{FAILED_FILE} {key} is {failed[key]!r}" for key, want in (
        ("schema", "stage3_failed"), ("version", 1), ("batch_sha256", batch_sha), ("task_key", task["key"]),
        ("attempt", folder_name)) if not _same_json(failed[key], want)]
    if not (isinstance(failed["error"], str) and isinstance(failed["error_type"], str) and failed["error_type"]):
        found.append(f"{FAILED_FILE} has no error type and message")
    if not _is_utc(failed["failed_utc"]):
        found.append(f"{FAILED_FILE} failed_utc is not a UTC time")
    found += [problem for problem in (_host_problem(FAILED_FILE, failed),) if problem]
    if "last_checkpoint_timesteps" in failed:
        value = failed["last_checkpoint_timesteps"]
        if not (value is None or (_is_int(value) and value in task["checkpoint_steps"])):
            found.append(f"{FAILED_FILE} last_checkpoint_timesteps is {value!r}, not null or a scheduled step")
    if "guard_report" in failed and not (failed["guard_report"] is None or isinstance(failed["guard_report"], dict)):
        found.append(f"{FAILED_FILE} guard_report must be null or a JSON object")
    if "traceback" in failed and not isinstance(failed["traceback"], str):
        found.append(f"{FAILED_FILE} traceback must be text")
    return found


def new_review_record(batch_sha, task, attempt, reason, *, failed_sha256, reviewed_utc=None):
    """The content of review_ok.json, written by a person after a failed or crashed attempt was investigated. It
    is the only thing that lets the orchestrator start a fresh attempt after a technical failure, and after more
    than MAX_CRASH_RERUNS crashes. failed_sha256 is record_sha256 of the failed.json that was reviewed, or null
    for a crash without failed.json. A later attempt must start after reviewed_utc."""
    return {"attempt": attempt, "batch_sha256": batch_sha, "failed_sha256": failed_sha256, "reason": reason,
            "retry_authorised": True, "reviewed_utc": reviewed_utc or utc_now(), "schema": "stage3_failure_review",
            "task_key": task["key"], "version": 1}


def review_problems(review, batch_sha, task, folder_name, failed_sha256):
    problem = _keys_problem(REVIEW_FILE, review, REVIEW_KEYS)
    if problem:
        return [problem]
    found = [f"{REVIEW_FILE} {key} is {review[key]!r}" for key, want in (
        ("schema", "stage3_failure_review"), ("version", 1), ("batch_sha256", batch_sha), ("task_key", task["key"]),
        ("attempt", folder_name), ("retry_authorised", True)) if not _same_json(review[key], want)]
    if review["failed_sha256"] != failed_sha256:
        found.append(f"{REVIEW_FILE} reviewed the failed.json {review['failed_sha256']!r}, but the attempt holds "
                     f"{failed_sha256!r}")
    if not (isinstance(review["reason"], str) and review["reason"].strip()):
        found.append(f"{REVIEW_FILE} must give the reason of the investigation")
    if not _is_utc(review["reviewed_utc"]):
        found.append(f"{REVIEW_FILE} reviewed_utc is not a UTC time")
    return found


# ---------------------------------------------------------------------------------------------------------------
# Attempt classification and the batch scan

ATTEMPT_STATUSES = ("completed_valid", "crashed_reviewed", "failed", "failed_reviewed", "incomplete",
                    "invalid_conflict", "running", "unknown_in_flight")
TASK_STATUSES = ("completed", "conflict", "crash_limit", "duplicate_valid_attempts", "failed_needs_review",
                 "needs_rerun", "pending", "running", "unknown_in_flight")
BLOCKING_TASK_STATUSES = ("conflict", "crash_limit", "duplicate_valid_attempts", "failed_needs_review")
IN_FLIGHT_STATUSES = ("running", "unknown_in_flight")
# What reading a damaged or hostile attempt can raise. Each makes the attempt invalid_conflict instead of
# crashing the scan: malformed fields, integers too large for a float, nesting too deep for the parser, files that
# vanish or cannot be read, and broken, encrypted or unsupported ZIP entries.
_RECORD_ERRORS = (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, RecursionError,
                  OSError, EOFError, RuntimeError, NotImplementedError, zipfile.BadZipFile, zipfile.LargeZipFile,
                  zlib.error)


def _load_record(path):
    """(record, SHA-256 of its LF text, None) or (None, None, reason). After atomic publication a record that does
    not parse was damaged."""
    try:
        raw = path.read_bytes()
        return loads_json_strict(raw), sha256_bytes(raw.replace(b"\r\n", b"\n")), None
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as error:
        return None, None, f"{path.name} is corrupted or unreadable: {error}"


def _unexpected_attempt_entries(attempt, task, finished):
    """Every entry of an attempt folder that a worker never writes. Folders and links are never allowed. Temp
    files are allowed only while the attempt is not finished."""
    allowed = {STARTED_FILE, TRAIN_OK_FILE, FAILED_FILE, REVIEW_FILE, FINAL_MODEL_FILE, *ATTEMPT_EXTRA_FILES}
    allowed |= {f"ckpt_{step}.zip" for step in task["checkpoint_steps"]}
    found = []
    for path in sorted(attempt.iterdir()):
        if path.is_symlink() or path.is_dir() or not _same_path(os.path.realpath(path), path):
            found.append(f"unexpected folder or link {path.name}")
        elif path.name not in allowed and (finished or not path.name.startswith(TEMP_PREFIX)):
            found.append(f"unexpected file {path.name}")
    return found


def _worker_state(started):
    """running, unknown_in_flight or incomplete for an attempt with started.json and no marker. Only a worker on
    this machine whose process is known to be gone makes the attempt a crash that may be rerun."""
    host, pid = started["host"], started["pid"]
    if host != platform.node():
        return "unknown_in_flight", f"the worker ran on {host!r}, not on this machine; check it by hand"
    alive = _pid_alive(pid)
    if alive is True:
        return "running", f"worker pid {pid} is still running"
    if alive is None:
        return "unknown_in_flight", f"cannot tell whether worker pid {pid} still runs; check it by hand"
    return "incomplete", f"worker pid {pid} is gone and left no marker (a crash)"


def _folder_age(path):
    try:
        return time.time() - os.stat(path).st_mtime
    except OSError:
        return None


def classify_attempt(attempt_path, batch_spec, batch_sha, task, *, verify_zip_hashes=True):
    """Returns (status, reasons, train_ok record or None). The status is one of ATTEMPT_STATUSES:

    completed_valid    started.json and a fully valid train_ok.json
    failed             a valid failed.json and no review_ok.json: a person must investigate first
    failed_reviewed    a valid failed.json and a valid review_ok.json bound to it: a fresh attempt may start
    running            no marker, and the worker named in started.json still runs on this machine
    unknown_in_flight  no marker, and the worker may still run: another host, a process that cannot be checked,
                       or a folder reserved less than RESERVATION_GRACE_SECONDS ago without started.json
    incomplete         no marker and the worker is known to be gone (a crash), or an old reservation that never
                       started: a fresh attempt may start from step 0
    crashed_reviewed   a crash with a review_ok.json (failed_sha256 null): it no longer counts towards the limit
    invalid_conflict   anything else, including the two markers together, a damaged record, a malformed field,
                       an unexpected entry or an unreadable file

    A malformed record never raises out of here; it becomes invalid_conflict."""
    found = _classify_details(Path(attempt_path), batch_spec, batch_sha, task, verify_zip_hashes)
    return found["status"], found["errors"], found["record"]


def _classify_details(attempt, batch_spec, batch_sha, task, verify_zip_hashes):
    try:
        return _classify(attempt, batch_spec, batch_sha, task, verify_zip_hashes)
    except _RECORD_ERRORS as error:
        return {"errors": [f"malformed or unreadable attempt: {error!r}"], "record": None, "reviewed_utc": None,
                "started_utc": None, "status": "invalid_conflict", "train_ok_sha256": None}


def _reviewed(attempt, batch_sha, task, failed_sha, after_utc, status, result):
    review, _, problem = _load_record(attempt / REVIEW_FILE)
    problems = [problem] if problem else review_problems(review, batch_sha, task, attempt.name, failed_sha)
    if not problems and after_utc is not None and not _in_order(after_utc, review["reviewed_utc"]):
        problems.append(f"{REVIEW_FILE} reviewed_utc is earlier than the failure it reviews")
    if problems:
        return dict(result, errors=problems, status="invalid_conflict")
    return dict(result, reviewed_utc=review["reviewed_utc"], status=status)


def _attempt_snapshot(attempt):
    """The names, sizes and modification times of the entries of an attempt folder, to see whether it changed."""
    entries = []
    try:
        for path in attempt.iterdir():
            info = path.lstat()
            entries.append((path.name, info.st_size, info.st_mtime_ns))
    except OSError as error:
        return f"unreadable: {error}"
    return sorted(entries)


def _classify(attempt, batch_spec, batch_sha, task, verify_zip_hashes):
    """Classifies one attempt. A worker can publish train_ok.json or failed.json and exit while the scan checks
    its pid. Then the folder no longer matches what was read before the check, and the attempt is read again from
    the start, so that worker is never taken for a crash. An attempt that changes on every read is
    unknown_in_flight: it is never dispatched twice and the next scan looks at it again."""
    for _ in range(CLASSIFY_RETRIES):
        before = _attempt_snapshot(attempt)
        found = _classify_once(attempt, batch_spec, batch_sha, task, verify_zip_hashes, before)
        if found is not None:
            return found
    return {"errors": [f"the attempt changed on each of {CLASSIFY_RETRIES} reads; its worker may still be finishing"],
            "record": None, "reviewed_utc": None, "started_utc": None, "status": "unknown_in_flight",
            "train_ok_sha256": None}


def _classify_once(attempt, batch_spec, batch_sha, task, verify_zip_hashes, before):
    """One reading of an attempt, or None if it changed since the snapshot before was taken."""
    result = {"errors": [], "record": None, "reviewed_utc": None, "started_utc": None, "status": None,
              "train_ok_sha256": None}

    def verdict(status, errors=()):
        return dict(result, errors=list(errors), status=status)

    has = {name: os.path.lexists(attempt / name) for name in (STARTED_FILE, TRAIN_OK_FILE, FAILED_FILE, REVIEW_FILE)}
    stray = _unexpected_attempt_entries(attempt, task, has[TRAIN_OK_FILE])
    if stray:
        return verdict("invalid_conflict", stray)
    if has[TRAIN_OK_FILE] and has[FAILED_FILE]:
        return verdict("invalid_conflict", [f"{TRAIN_OK_FILE} and {FAILED_FILE} exist together"])
    started = None
    if has[STARTED_FILE]:
        started, _, problem = _load_record(attempt / STARTED_FILE)
        problems = [problem] if problem else started_problems(started, batch_spec, batch_sha, task, attempt.name)
        if problems:
            return verdict("invalid_conflict", problems)
        result["started_utc"] = started["started_utc"]
    elif has[TRAIN_OK_FILE] or has[FAILED_FILE]:
        return verdict("invalid_conflict", [f"a terminal marker without {STARTED_FILE}"])
    if has[TRAIN_OK_FILE]:
        record, digest, problem = _load_record(attempt / TRAIN_OK_FILE)
        if problem:
            return verdict("invalid_conflict", [problem])
        problems = [f"{REVIEW_FILE} next to {TRAIN_OK_FILE}"] if has[REVIEW_FILE] else []
        problems += train_ok_problems(record, started, batch_spec, batch_sha, task, attempt,
                                      verify_zip_hashes=verify_zip_hashes)
        if problems:
            return verdict("invalid_conflict", problems)
        result.update(record=record, train_ok_sha256=digest)
        return verdict("completed_valid")
    if has[FAILED_FILE]:
        failed, failed_sha, problem = _load_record(attempt / FAILED_FILE)
        problems = [problem] if problem else failed_problems(failed, batch_sha, task, attempt.name)
        if not problems and not _in_order(started["started_utc"], failed["failed_utc"]):
            problems.append(f"{FAILED_FILE} failed_utc is earlier than started_utc")
        if problems:
            return verdict("invalid_conflict", problems)
        if not has[REVIEW_FILE]:
            return verdict("failed", [f"technical failure: {failed['error_type']}: {failed['error'][:200]}"])
        return _reviewed(attempt, batch_sha, task, failed_sha, failed["failed_utc"], "failed_reviewed", result)
    if started is not None:
        status, reason = _worker_state(started)
        if status == "incomplete" and _attempt_snapshot(attempt) != before:
            # The worker may have written its marker and exited while its pid was checked: read the folder again.
            return None
        if status != "incomplete":
            if has[REVIEW_FILE]:
                return verdict("invalid_conflict", [f"{REVIEW_FILE} next to an attempt that may still run"])
            return verdict(status, [reason])
        if has[REVIEW_FILE]:
            return _reviewed(attempt, batch_sha, task, None, started["started_utc"], "crashed_reviewed", result)
        return verdict("incomplete", [reason])
    # A reservation without started.json. The age comes first, so a review_ok.json cannot release a folder whose
    # worker may still be starting.
    age = _folder_age(attempt)
    if age is None or age < RESERVATION_GRACE_SECONDS:
        reasons = [f"reserved without {STARTED_FILE} less than {RESERVATION_GRACE_SECONDS} s ago; the worker may "
                   f"still be starting"]
        if has[REVIEW_FILE]:
            reasons.append(f"{REVIEW_FILE} counts only after {RESERVATION_GRACE_SECONDS} s")
        return verdict("unknown_in_flight", reasons)
    if has[REVIEW_FILE]:
        # A person reviewed a reservation whose worker never wrote started.json.
        return _reviewed(attempt, batch_sha, task, None, None, "crashed_reviewed", result)
    return verdict("incomplete", [f"reserved but never started (no {STARTED_FILE})"])


def _task_status(attempts):
    statuses = [item["status"] for item in attempts]
    valid = [item["name"] for item in attempts if item["status"] == "completed_valid"]
    if "invalid_conflict" in statuses:
        return "conflict", None
    if len(valid) > 1:
        return "duplicate_valid_attempts", None
    if "failed" in statuses:
        return "failed_needs_review", None
    if "unknown_in_flight" in statuses:
        return "unknown_in_flight", None
    if "running" in statuses:
        return "running", None
    crashes = statuses.count("incomplete")
    if valid and crashes > MAX_CRASH_RERUNS:
        # The valid attempt should never have started: the crash limit had stopped the task.
        return "conflict", None
    if valid:
        return "completed", valid[0]
    if crashes > MAX_CRASH_RERUNS:
        return "crash_limit", None
    return ("needs_rerun" if attempts else "pending"), None


def _stray_problems(root, spec):
    """(problems, abandoned): entries of the batch tree that belong to no task (files other than batch.json,
    index.json and batch.lock, seed folders of other seeds, arm folders of other arms, links and junctions
    anywhere), and the temp files of an index or batch.json write that a crash left in the batch folder. The
    latter are harmless candidates; remove_abandoned_temp_files removes them under the batch lock."""
    found, abandoned = [], []
    seeds = {seed_dir_name(seed): {task["arm"] for task in spec["tasks"] if task["seed"] == seed}
             for seed in spec["seeds"]}
    for path in sorted(root.iterdir()):
        if path.is_file() and not path.is_symlink() and INDEX_TEMP_RE.match(path.name):
            abandoned.append(path.name)
        elif path.is_symlink() or _inside_problem(root, path.name) \
                or (path.is_file() and path.name not in BATCH_ROOT_FILES) \
                or (path.is_dir() and path.name not in seeds) or not (path.is_file() or path.is_dir()):
            found.append(f"unexpected entry {path.name} in the batch folder")
        elif path.is_dir():
            for inner in sorted(path.iterdir()):
                if inner.is_symlink() or not inner.is_dir() or inner.name not in seeds[path.name] \
                        or _inside_problem(root, f"{path.name}/{inner.name}"):
                    found.append(f"unexpected entry {path.name}/{inner.name}")
    return found, abandoned


def _scan_task(root, batch_spec, sha, task, verify_zip_hashes, problems):
    """The attempts of one task, oldest first, each with its status and the internal facts the scan needs."""
    for relative in (seed_dir_name(task["seed"]), task["dir"]):
        problem = _inside_problem(root, relative)
        if problem:
            problems.append(f"{task['key']}: {problem}")
            return None
    folder = task_dir(root, task)
    attempts = []
    for path in (sorted(folder.iterdir()) if folder.is_dir() else []):
        if path.is_symlink() or not path.is_dir() or not ATTEMPT_RE.match(path.name) \
                or _inside_problem(root, f"{task['dir']}/{path.name}"):
            problems.append(f"{task['key']}: unexpected entry {path.name}")
            if ATTEMPT_RE.match(path.name):
                return None
            continue
        found = _classify_details(path, batch_spec, sha, task, verify_zip_hashes)
        attempts.append(dict(found, name=path.name))
    reviewed = None
    for item in attempts:
        if reviewed and item["started_utc"] and not _in_order(reviewed, item["started_utc"]):
            item.update(status="invalid_conflict", record=None,
                        errors=item["errors"] + [f"started at {item['started_utc']}, before the review of an "
                                                 f"earlier attempt at {reviewed}"])
        if item["reviewed_utc"]:
            reviewed = item["reviewed_utc"]
    return attempts


def scan_batch_state(repo_root, batch_spec, *, verify_zip_hashes=True, pins=PINS):
    """Classifies every attempt of every task of the batch.json on disk, which must be the supplied spec.

    A task is completed with exactly one valid attempt and nothing else that is valid, unresolved or still in
    flight next to it. I never pick between two valid attempts, and a conflict, an uninvestigated failure, too
    many crashes or a link or junction inside the batch blocks the task until a person resolves it. A task with a
    worker that is running or may be running is never offered for a rerun. Only a full scan (verify_zip_hashes
    True) can report training_complete and ready_for_eval; a metadata-only scan is a progress view.
    ready_for_module6 is always false here: the offline checks of scripts/eval_dev.py give that verdict."""
    if type(verify_zip_hashes) is not bool:
        raise VerificationError("verify_zip_hashes must be true or false")
    validate_batch_spec(batch_spec, pins=pins)
    disk, sha, root = load_batch_spec(repo_root, batch_spec["mode"], batch_spec["batch_id"], pins=pins)
    if not _same_json(disk, batch_spec):
        raise VerificationError(f"{root / BATCH_FILE} differs from the supplied batch spec")
    tasks, problems, records = {}, [], {}
    for task in batch_spec["tasks"]:
        attempts = _scan_task(root, batch_spec, sha, task, verify_zip_hashes, problems)
        if attempts is None:
            tasks[task["key"]] = {"accepted_attempt": None, "accepted_sha256": None, "attempts": [],
                                  "status": "conflict"}
            continue
        for item in attempts:
            if item["status"] == "invalid_conflict":
                problems.append(f"{task['key']}: {item['name']} is invalid_conflict")
        status, accepted = _task_status(attempts)
        if status == "conflict" and "invalid_conflict" not in [item["status"] for item in attempts]:
            problems.append(f"{task['key']}: a valid attempt after more than {MAX_CRASH_RERUNS} crashes that no "
                            f"person reviewed")
        if status == "duplicate_valid_attempts":
            problems.append(f"{task['key']}: several valid attempts, none is picked automatically")
        chosen = next((item for item in attempts if item["name"] == accepted), None)
        if chosen is not None:
            records[task["key"]] = chosen["record"]
        tasks[task["key"]] = {"accepted_attempt": accepted,
                              "accepted_sha256": chosen["train_ok_sha256"] if chosen else None,
                              "attempts": [{"errors": item["errors"], "name": item["name"], "status": item["status"]}
                                           for item in attempts], "status": status}
    stray, abandoned = _stray_problems(root, batch_spec)
    problems += stray
    problems += _cross_arm_start_problems(batch_spec, records)
    counts = {}
    for item in tasks.values():
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    all_done = all(item["status"] == "completed" for item in tasks.values())
    complete = all_done and not problems and verify_zip_hashes
    return {"abandoned_temp_files": abandoned, "all_tasks_completed": all_done, "batch_id": batch_spec["batch_id"],
            "batch_sha256": sha, "counts": counts, "mode": batch_spec["mode"], "problems": problems,
            "ready_for_eval": complete, "ready_for_module6": False, "schema": "stage3_batch_state",
            "task_count": len(tasks), "task_order": [task["key"] for task in batch_spec["tasks"]], "tasks": tasks,
            "training_complete": complete, "verification": "full_hashes" if verify_zip_hashes else "metadata_only"}


def scheduling_plan(state):
    """What the orchestrator may do next, from a full scan, in the task order of batch.json (seed by seed, D C A B
    within a seed), even after the state went through sorted-key JSON. Pending tasks and crashes (needs_rerun)
    may start a fresh attempt. Tasks in flight (running, unknown_in_flight) are never started again but do not
    stop the others. Anything blocked (conflict, crash_limit, duplicates, an uninvestigated failure) or any batch
    problem means may_schedule is false and the orchestrator stops for a person. Then runnable is empty, so no
    caller can dispatch a task while may_schedule is false."""
    if state.get("verification") != "full_hashes":
        raise VerificationError("scheduling needs a full scan with verify_zip_hashes=True")
    tasks, order = state["tasks"], state.get("task_order")
    if not isinstance(order, list) or len(set(order)) != len(order) or sorted(order) != sorted(tasks):
        raise VerificationError("the scan state has no valid task_order")
    status = {key: tasks[key]["status"] for key in order}
    blocked = {key: value for key, value in status.items() if value in BLOCKING_TASK_STATUSES}
    may_schedule = not blocked and not state["problems"]
    runnable = [key for key in order if status[key] in ("pending", "needs_rerun")]
    return {"blocked": blocked, "completed": [key for key in order if status[key] == "completed"],
            "in_flight": {key: value for key, value in status.items() if value in IN_FLIGHT_STATUSES},
            "may_schedule": may_schedule, "problems": list(state["problems"]),
            "runnable": runnable if may_schedule else []}


def remove_abandoned_temp_files(lock, batch_spec, state):
    """Removes the abandoned index and batch.json temp files that a full scan of the locked batch listed. Only the
    holder of the batch lock may do this, so no index write of a living orchestrator can be hit."""
    if not isinstance(lock, BatchLock):
        raise VerificationError("removing temp files needs the BatchLock of the batch")
    lock.verify()
    root = Path(os.path.realpath(lock.batch_root))
    if state.get("batch_sha256") != batch_sha256(batch_spec) or root.name != batch_spec["batch_id"]:
        raise VerificationError("the scan state does not belong to the locked batch")
    removed = []
    for name in state.get("abandoned_temp_files", []):
        if isinstance(name, str) and INDEX_TEMP_RE.match(name) and (root / name).is_file() \
                and not (root / name).is_symlink() and _remove_with_retry(root / name):
            removed.append(name)
    return removed


def write_batch_index(repo_root, batch_spec, state, *, pins=PINS):
    """The orchestrator's summary. Workers never touch it and it can always be rebuilt from the attempts. The
    state must come from the batch.json on disk."""
    disk, sha, root = load_batch_spec(repo_root, batch_spec["mode"], batch_spec["batch_id"], pins=pins)
    if not _same_json(disk, batch_spec) or state.get("batch_sha256") != sha \
            or state.get("batch_id") != batch_spec["batch_id"]:
        raise VerificationError("the scan state does not belong to the batch.json on disk")
    index = {"all_tasks_completed": state["all_tasks_completed"], "batch_id": batch_spec["batch_id"],
             "batch_sha256": sha, "counts": state["counts"], "mode": batch_spec["mode"],
             "problems": state["problems"], "ready_for_eval": state["ready_for_eval"], "ready_for_module6": False,
             "schema": "stage3_batch_index", "task_order": state["task_order"],
             "tasks": {key: {"accepted_attempt": item["accepted_attempt"], "accepted_sha256": item["accepted_sha256"],
                             "status": item["status"]} for key, item in state["tasks"].items()},
             "training_complete": state["training_complete"], "verification": state["verification"],
             "version": 1}
    write_index_atomic(root, index)
    return index


def load_accepted_record(repo_root, batch_spec, state, key):
    """The train_ok.json of the accepted attempt of a task, from a full scan of exactly this batch. The bytes are
    read again and must still have the SHA-256 the scan verified, so a record that changed after the scan is
    refused instead of being used as evidence."""
    if state.get("verification") != "full_hashes" or state.get("batch_id") != batch_spec["batch_id"] \
            or state.get("mode") != batch_spec["mode"] or state.get("batch_sha256") != batch_sha256(batch_spec):
        raise VerificationError(f"the scan state is not a full scan of the batch {batch_spec['batch_id']}")
    item = state["tasks"].get(key)
    task = next((task for task in batch_spec["tasks"] if task["key"] == key), None)
    if not item or task is None or item.get("status") != "completed" \
            or not (isinstance(item.get("accepted_attempt"), str) and ATTEMPT_RE.match(item["accepted_attempt"])) \
            or not _is_hex64(item.get("accepted_sha256")):
        raise VerificationError(f"{key} has no accepted attempt in a full scan")
    root = batch_root_path(repo_root, batch_spec["mode"], batch_spec["batch_id"])
    relative = f"{task['dir']}/{item['accepted_attempt']}/{TRAIN_OK_FILE}"
    problem = _inside_problem(root, relative)
    if problem:
        raise VerificationError(problem)
    path = root.joinpath(*relative.split("/"))
    try:
        raw = path.read_bytes()
        if sha256_bytes(raw.replace(b"\r\n", b"\n")) != item["accepted_sha256"]:
            raise VerificationError(f"{relative} changed after the scan")
        record = loads_json_strict(raw)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as error:
        raise VerificationError(f"cannot read {relative} again: {error}") from error
    if not isinstance(record, dict) or (record.get("batch_id"), record.get("batch_sha256"), record.get("task_key"),
                                        record.get("attempt")) != (batch_spec["batch_id"], state["batch_sha256"],
                                                                   key, item["accepted_attempt"]):
        raise VerificationError(f"{relative} does not name this batch, task and attempt")
    return record


# ---------------------------------------------------------------------------------------------------------------
# Parallel proof, parity and code-drift binding

def compare_attempts(attempt_a_ok, attempt_b_ok):
    """Compares two train_ok records of the same task (the wave and the solo run of Arm D in the parallel proof).
    Each must be a record that a full scan accepted; this function compares, it does not validate. identical is
    true only if the two have the same schedule, every checkpoint has the same parameter and Adam hash (step 0
    and the final model included), the grid quotes of the reload and the final generator states are the same,
    the two ran on the same host with the same runtime. The ZIP bytes may differ. Every checkpoint is reported."""
    result = {"checkpoints": [], "final_adam_equal": False, "final_param_equal": False, "grid_quote_equal": False,
              "identical": False, "mismatched_steps": [], "problems": [], "rng_equal": False, "step0_equal": False}
    try:
        first, second = attempt_a_ok, attempt_b_ok
        result["problems"] += [f"{key} differs: {first[key]!r} and {second[key]!r}" for key in (
            "arm", "seed", "role", "total_timesteps", "chunk_timesteps", "calibration_sha256", "host")
            if not _same_json(first[key], second[key])]
        if not _same_json(first["runtime_fingerprint"], second["runtime_fingerprint"]):
            result["problems"].append("runtime_fingerprint differs")
        steps = [entry["timesteps"] for entry in first["checkpoints"]]
        if steps != [entry["timesteps"] for entry in second["checkpoints"]] or not steps:
            result["problems"].append("the checkpoint schedules differ")
        for one, two in zip(first["checkpoints"], second["checkpoints"]):
            row = {"adam_equal": one["adam_hash"] == two["adam_hash"],
                   "param_equal": _is_hex64(one["param_hash"]) and one["param_hash"] == two["param_hash"],
                   "timesteps": one["timesteps"]}
            result["checkpoints"].append(row)
            if not (row["param_equal"] and row["adam_equal"]):
                result["mismatched_steps"].append(one["timesteps"])
        result["final_param_equal"] = _is_hex64(first["final_param_hash"]) \
            and first["final_param_hash"] == second["final_param_hash"]
        result["final_adam_equal"] = _is_hex64(first["final_adam_hash"]) \
            and first["final_adam_hash"] == second["final_adam_hash"]
        result["step0_equal"] = _is_hex64(first["step0_hash"]) and first["step0_hash"] == second["step0_hash"]
        result["grid_quote_equal"] = _is_hex64(first["grid_quote_sha256"]) \
            and first["grid_quote_sha256"] == second["grid_quote_sha256"]
        result["rng_equal"] = isinstance(first["rng_fingerprint"], dict) \
            and all(_is_hex64(first["rng_fingerprint"].get(key)) for key in RNG_KEYS) \
            and _same_json(first["rng_fingerprint"], second["rng_fingerprint"])
    except (KeyError, TypeError, AttributeError) as error:
        result["problems"].append(f"malformed record: {error!r}")
    result["identical"] = bool(result["checkpoints"]) and not result["problems"] \
        and not result["mismatched_steps"] and result["final_param_equal"] and result["final_adam_equal"] \
        and result["step0_equal"] and result["grid_quote_equal"] and result["rng_equal"]
    return result


def _hash_view(group, keys):
    return {name: tuple(entry[key] for key in keys) for name, entry in group.items()}


def _code_drift_problems(label, first, second):
    """The frozen files and executable inputs of two batches must have the same LF hashes, and the same raw
    hashes as well when the two batches were frozen with strict raw hashes."""
    strict = first["provenance"]["strict_raw_hashes"] is True and second["provenance"]["strict_raw_hashes"] is True
    keys = ("lf_sha256", "raw_sha256") if strict else ("lf_sha256",)
    return [f"{label}: {group} differ" for group in ("frozen_files", "executable_inputs")
            if _hash_view(first["provenance"][group], keys) != _hash_view(second["provenance"][group], keys)]


def _execution_problems(wave_records, solo, solo_started_utc):
    """The evidence that the four wave runs trained at the same time in four processes on one machine, and that
    the solo run started after the whole wave had finished, on the same machine and runtime. The four runs must
    share a training window of at least half the shortest wave training time, so a short touch does not count.
    The solo run must start strictly after the last wave finished_utc (reload included) and must start training
    strictly after the last wave train_finished_utc."""
    found = []
    run_ids = {record["wave_run_id"] for record in wave_records}
    if len(run_ids) != 1 or not all(isinstance(run_id, str) and WAVE_RUN_RE.match(run_id) for run_id in run_ids):
        found.append(f"the four accepted wave attempts do not share one wave_run_id: {sorted(map(str, run_ids))}")
    hosts = {record["host"] for record in wave_records + [solo]}
    if len(hosts) != 1:
        found.append(f"the proof attempts ran on different hosts: {sorted(hosts)}")
    if len({record["pid"] for record in wave_records}) != len(wave_records):
        found.append("the four accepted wave attempts do not have four distinct worker pids")
    starts = [_parse_utc(record["train_started_utc"]) for record in wave_records]
    ends = [_parse_utc(record["train_finished_utc"]) for record in wave_records]
    overlap = (min(ends) - max(starts)).total_seconds()
    shortest = min((end - start).total_seconds() for start, end in zip(starts, ends))
    if overlap <= 0:
        found.append("the four accepted wave attempts never trained at the same time (no common training window)")
    elif overlap < 0.5 * shortest:
        found.append(f"the four accepted wave attempts trained together for only {int(overlap)} s, less than half "
                     f"of the shortest wave training time ({int(shortest)} s)")
    wave_finished = max(_parse_utc(record["finished_utc"]) for record in wave_records)
    if not _parse_utc(solo_started_utc) > wave_finished:
        found.append("the solo Arm D run started before every wave attempt had finished, reload included")
    if not _parse_utc(solo["train_started_utc"]) > max(ends):
        found.append("the solo Arm D run started training before every wave attempt had finished training")
    if not all(_same_json(record["runtime_fingerprint"], solo["runtime_fingerprint"]) for record in wave_records):
        found.append("the wave and solo attempts report different runtimes")
    return found


def _attempt_ref(record, item):
    return {"attempt": record["attempt"], "pid": record["pid"], "train_finished_utc": record["train_finished_utc"],
            "train_ok_sha256": item["accepted_sha256"], "train_started_utc": record["train_started_utc"]}


def build_parallel_qualification(repo_root, wave_batch_id, solo_batch_id, *, pins=PINS):
    """Checks the parallel proof and returns the parallel_qualification record of a multi-worker main batch.

    The wave batch ran A, B, C and D of seed 20,000,000 with four workers, the solo batch ran Arm D alone. Each
    must be complete under a full scan and must have run the same code. The four accepted wave attempts must
    share one wave_run_id and one host, have four distinct pids and a real common training window; the solo run
    must start after the whole wave finished, on the same host and runtime (see _execution_problems). The two
    Arm D runs must agree in every checkpoint parameter and Adam hash, the grid quotes and the final generator
    states. The record binds the accepted attempts by their train_ok.json SHA-256."""
    wave, wave_sha, _ = load_batch_spec(repo_root, "parallel_proof", wave_batch_id, pins=pins)
    solo, solo_sha, solo_root = load_batch_spec(repo_root, "parallel_proof", solo_batch_id, pins=pins)
    problems = []
    if (wave["proof_phase"], solo["proof_phase"]) != ("wave", "solo"):
        raise VerificationError(f"{wave_batch_id} must be a wave batch and {solo_batch_id} a solo batch")
    problems += _code_drift_problems("the wave and solo batches ran different code", wave, solo)
    records, items = {}, {}
    for label, spec in (("wave", wave), ("solo", solo)):
        state = scan_batch_state(repo_root, spec, verify_zip_hashes=True, pins=pins)
        if not state["training_complete"]:
            problems.append(f"the {label} batch is not complete under a full scan: {state['counts']} "
                            f"{state['problems'][:3]}")
            continue
        for task in spec["tasks"]:
            records[(label, task["arm"])] = load_accepted_record(repo_root, spec, state, task["key"])
            items[(label, task["arm"])] = state["tasks"][task["key"]]
    if problems:
        raise VerificationError(problems)
    wave_records, solo_record = [records[("wave", arm)] for arm in ARMS], records[("solo", "D")]
    solo_task = solo["tasks"][0]
    solo_name = items[("solo", "D")]["accepted_attempt"]
    solo_started, _, problem = _load_record(task_dir(solo_root, solo_task) / solo_name / STARTED_FILE)
    if problem:
        raise VerificationError(problem)
    problems = started_problems(solo_started, solo, solo_sha, solo_task, solo_name)
    if problems:
        raise VerificationError(problems)
    problems += _execution_problems(wave_records, solo_record, solo_started["started_utc"])
    comparison = compare_attempts(records[("wave", "D")], solo_record)
    if not comparison["identical"]:
        problems.append(f"the parallel and the solo Arm D runs differ at the steps {comparison['mismatched_steps']} "
                        f"(grid quotes equal {comparison['grid_quote_equal']}, generators equal "
                        f"{comparison['rng_equal']}) {comparison['problems']}")
    if problems:
        raise VerificationError(problems)
    overlap = min(_parse_utc(record["train_finished_utc"]) for record in wave_records) \
        - max(_parse_utc(record["train_started_utc"]) for record in wave_records)
    return {"arm": "D", "checkpoints_compared": len(comparison["checkpoints"]),
            "final_param_hash": solo_record["final_param_hash"], "grid_quote_sha256": solo_record["grid_quote_sha256"],
            "host": solo_record["host"], "identical": True,
            "runtime_fingerprint": copy.deepcopy(solo_record["runtime_fingerprint"]),
            "schema": "stage3_parallel_qualification", "seed": DEV_TRAIN_SEED,
            "solo_attempt": _attempt_ref(solo_record, items[("solo", "D")]), "solo_batch_id": solo_batch_id,
            "solo_batch_sha256": solo_sha, "version": 2,
            "wave_attempts": {arm: _attempt_ref(records[("wave", arm)], items[("wave", arm)]) for arm in ARMS},
            "wave_batch_id": wave_batch_id, "wave_batch_sha256": wave_sha,
            "wave_overlap_seconds": int(overlap.total_seconds()), "wave_run_id": wave_records[0]["wave_run_id"]}


def verify_parallel_qualification(repo_root, main_spec, *, pins=PINS):
    """For a main batch with more than one worker: rebuilds its parallel_qualification from the proof batches on
    disk, demands the same record, and demands that the proof ran the same code as the main batch."""
    if main_spec["max_workers"] == 1:
        return None
    record = main_spec["parallel_qualification"]
    rebuilt = build_parallel_qualification(repo_root, record["wave_batch_id"], record["solo_batch_id"], pins=pins)
    if not _same_json(rebuilt, record):
        raise VerificationError("parallel_qualification of the main batch does not match the proof batches")
    wave, _, _ = load_batch_spec(repo_root, "parallel_proof", record["wave_batch_id"], pins=pins)
    problems = _code_drift_problems("the parallel proof ran other code than the main batch", wave, main_spec)
    if problems:
        raise VerificationError(problems)
    return rebuilt


def verify_parity_batch(repo_root, batch_spec, *, pins=PINS):
    """Checks the driver parity run: the accepted Arm A, seed 1000, 100k attempt of a complete parity batch must
    reproduce the three laptop hashes of the gate (step 0 parameters, parameters at 100k, Adam state at 100k). A
    completed parity attempt alone is not a passed parity test; this function is."""
    if not isinstance(batch_spec, dict) or batch_spec.get("mode") != "parity":
        raise VerificationError("verify_parity_batch needs a parity batch")
    state = scan_batch_state(repo_root, batch_spec, verify_zip_hashes=True, pins=pins)
    if not state["training_complete"]:
        raise VerificationError(f"the parity batch is not complete under a full scan: {state['counts']} "
                                f"{state['problems'][:3]}")
    key = task_key(PARITY_SEED, "A")
    record = load_accepted_record(repo_root, batch_spec, state, key)
    found = (record["step0_hash"], record["checkpoints"][-1]["param_hash"], record["checkpoints"][-1]["adam_hash"])
    labels = ("step 0 parameter hash", "parameter hash at 100k", "Adam hash at 100k")
    differ = [label for label, got, want in zip(labels, found, pins.parity) if got != want]
    if differ:
        raise VerificationError(f"the parity run differs from the laptop hashes of the gate in: {differ}")
    return {"attempt": record["attempt"], "batch_id": batch_spec["batch_id"], "batch_sha256": state["batch_sha256"],
            "hashes": dict(zip(("adam_100k", "param_100k", "step0"), (found[2], found[1], found[0]))),
            "passed": True, "train_ok_sha256": state["tasks"][key]["accepted_sha256"]}


def _live_problems(repo_root, batch_spec, *, strict, check_git, check_mbt_gym, mbt_gym_path, pins):
    """(batch hash, live provenance or None, problems) of the checkout against the frozen batch."""
    validate_batch_spec(batch_spec, pins=pins)
    disk, sha, _ = load_batch_spec(repo_root, batch_spec["mode"], batch_spec["batch_id"], pins=pins)
    if not _same_json(disk, batch_spec):
        raise VerificationError("the batch.json on disk differs from the supplied batch spec")
    frozen = batch_spec["provenance"]
    try:
        live = verify_repo_and_receipt(repo_root, check_git=check_git, check_mbt_gym=check_mbt_gym,
                                       executable_inputs=sorted(frozen["executable_inputs"]),
                                       mbt_gym_path=mbt_gym_path, strict_raw_hashes=strict, pins=pins)
    except VerificationError as error:
        return sha, None, error.problems
    problems = []
    for group in ("frozen_files", "executable_inputs"):
        for name, want in sorted(frozen[group].items()):
            got = live[group].get(name)
            if got is None:
                problems.append(f"{name} is missing from the checkout")
            elif got["lf_sha256"] != want["lf_sha256"] or (strict and got["raw_sha256"] != want["raw_sha256"]):
                problems.append(f"{name} changed since the batch was frozen")
    return sha, live, problems


def verify_against_batch(repo_root, batch_spec, *, strict_raw_hashes=None, check_git=True, check_mbt_gym=True,
                         mbt_gym_path=None, check_qualification=True, pins=PINS):
    """Checks the live checkout against a frozen batch: the batch.json on disk is the spec, the receipt and git
    still pass, and every frozen file and every executable input has exactly the hashes recorded in the batch
    provenance. The orchestrator calls this on every start and resume and each worker calls it before training
    and again before train_ok.json, so no attempt ever runs edited code. HEAD may move (a notebook commit), the
    code may not. In main and parallel_proof mode no check can be switched off: check_git, check_mbt_gym and
    check_qualification must stay true and strict_raw_hashes must be None or true, else VerificationError. A main
    batch with more than one worker also needs a parallel proof that ran on this machine. A weaker read-only look
    at a frozen batch (a CRLF clone, a copy without git, another machine) is inspect_batch_offline."""
    validate_batch_spec(batch_spec, pins=pins)
    production = batch_spec["mode"] in ("main", "parallel_proof")
    if production:
        weakened = [name for name, value in (("check_git", check_git), ("check_mbt_gym", check_mbt_gym),
                                             ("check_qualification", check_qualification)) if value is not True]
        if strict_raw_hashes not in (None, True):
            weakened.append("strict_raw_hashes")
        if weakened:
            raise VerificationError(f"a {batch_spec['mode']} batch is never verified with {weakened} switched off; "
                                    f"use inspect_batch_offline for a read-only look")
    strict = batch_spec["provenance"]["strict_raw_hashes"] if strict_raw_hashes is None else bool(strict_raw_hashes)
    sha, live, problems = _live_problems(repo_root, batch_spec, strict=strict, check_git=check_git,
                                         check_mbt_gym=check_mbt_gym, mbt_gym_path=mbt_gym_path, pins=pins)
    if problems:
        raise VerificationError(problems)
    qualification = None
    if check_qualification and batch_spec["mode"] == "main":
        qualification = verify_parallel_qualification(repo_root, batch_spec, pins=pins)
    if qualification is not None and qualification["host"] != platform.node():
        raise VerificationError(f"the parallel proof ran on {qualification['host']!r}, not on this machine "
                                f"({platform.node()!r}); it cannot authorise parallel training here")
    return {"batch_sha256": sha, "git_checked": live["git_checked"], "live_head_commit": live["head_commit"],
            "mbt_gym_checked": live["mbt_gym_checked"], "parallel_qualification": qualification,
            "production_verified": production, "strict_raw_hashes": strict}


def inspect_batch_offline(repo_root, batch_spec, *, strict_raw_hashes=False, check_git=False, check_mbt_gym=False,
                          mbt_gym_path=None, pins=PINS):
    """A read-only look at a frozen batch with checks that may be weaker than production (for example a CRLF clone
    without git). It never raises for drift: the problems come back in a list, and production_authorised is
    always false, so its result can never stand in for verify_against_batch."""
    sha, _, problems = _live_problems(repo_root, batch_spec, strict=bool(strict_raw_hashes), check_git=check_git,
                                      check_mbt_gym=check_mbt_gym, mbt_gym_path=mbt_gym_path, pins=pins)
    return {"batch_sha256": sha, "problems": problems, "production_authorised": False,
            "strict_raw_hashes": bool(strict_raw_hashes), "unchanged": not problems}


# ---------------------------------------------------------------------------------------------------------------
# Self-tests

class _Report:
    def __init__(self):
        self.passed, self.failed = 0, []

    def check(self, name, condition, detail=""):
        condition = bool(condition)
        if condition:
            self.passed += 1
        else:
            self.failed.append(name)
        print(("PASS  " if condition else "FAIL  ") + name + ("" if condition or not detail else f"\n      {detail}"))

    def rejects(self, name, call, *needles, errors=(VerificationError,)):
        try:
            call()
        except errors as error:
            text = str(error)
            self.check(name, all(needle in text for needle in needles), text[:500])
        else:
            self.check(name, False, "nothing was raised")


def _h(text):
    return sha256_bytes(text.encode("utf-8"))


GUARD_PROBE = """
import dataclasses
import json
import sys
sys.path.insert(0, sys.argv[1])
from src.numerical_guards import GuardReport
reports = json.loads(sys.stdin.read())
default = GuardReport(arm="A", seed=1, total_timesteps=100000, timesteps_before=0, n_updates_before=0,
                      adam_step_before=0, expected_rollouts=1)
print(json.dumps({"fields": [field.name for field in dataclasses.fields(GuardReport)],
                  "default_keys": sorted(json.loads(default.to_json())),
                  "reports": [json.loads(GuardReport(**report).to_json()) for report in reports]}))
"""


def _dataclass_fields(path, name):
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return [item.target.id for item in node.body
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]
    return None


def _module_constants(path, names):
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return {}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in names:
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return found


def _fake_guard(task, index, param_hash):
    first = index == 0
    return dict(expected_guard_counts(task, index), arm=task["arm"], first_rollout_checked=first,
                max_abs_log_prob_diff=2.5e-7 if first else None, max_abs_ratio_diff=2.5e-7 if first else None,
                max_gradient_norm=0.42, parameter_hash_after=param_hash,
                ratio_check_buffer_unchanged=True if first else None, ratio_check_rng_unchanged=True if first else None,
                seconds=12.5)


def _guard_contract_tests(report, root, import_check):
    fields = _dataclass_fields(root / "src" / "numerical_guards.py", "GuardReport")
    report.check("GuardReport in src/numerical_guards.py has exactly GUARD_FIELDS, in order",
                 fields == list(GUARD_FIELDS), f"found {fields}")
    constants = dict(_module_constants(root / "scripts" / "ppo_train.py",
                                       ("PPO_N_STEPS", "PPO_BATCH_SIZE", "PPO_N_EPOCHS")),
                     **_module_constants(root / "scripts" / "check_env.py", ("N_EPISODES",)))
    report.check("the PPO settings behind every guard count are those of scripts/ppo_train.py and check_env.py",
                 constants == {"PPO_N_STEPS": PPO_N_STEPS, "PPO_BATCH_SIZE": PPO_BATCH_SIZE,
                               "PPO_N_EPOCHS": PPO_N_EPOCHS, "N_EPISODES": N_EPISODES}, f"found {constants}")
    report.check("one rollout is 100,000 steps, 3 updates, 30 Adam steps and 100 forward checks",
                 (ROLLOUT_STEPS, UPDATES_PER_ROLLOUT, ADAM_STEPS_PER_ROLLOUT, FORWARD_CHECKS_PER_ROLLOUT,
                  GRID_STATES) == (100_000, 3, 30, 100, 20_100))
    task = _spec()["tasks"][0]
    counts = [expected_guard_counts(task, index) for index in range(10)]
    report.check("a main chunk of 1M adds 30 updates and 300 Adam steps, and 10 chunks end at 300 and 3,000",
                 (counts[0]["n_updates_after"], counts[0]["adam_step_after"], counts[9]["n_updates_after"],
                  counts[9]["adam_step_after"], counts[9]["forward_checks"]) == (30, 300, 300, 3000, 1000))
    if not import_check:
        print("NOTE  the GuardReport import check was skipped (--no-import-check)")
        return
    reports = [_fake_guard(task, index, _h(f"p{index}")) for index in (0, 1)]
    try:
        done = subprocess.run([sys.executable, "-B", "-c", GUARD_PROBE, str(root)], input=json.dumps(reports),
                              capture_output=True, text=True, timeout=900, env=worker_environment(), cwd=str(root))
        found = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as error:
        report.check("the real GuardReport can be imported in a separate process", False, repr(error))
        return
    report.check("the real GuardReport can be imported in a separate process", done.returncode == 0,
                 done.stderr[-600:])
    report.check("dataclasses.fields(GuardReport) of the real class are exactly GUARD_FIELDS",
                 found["fields"] == list(GUARD_FIELDS) and found["default_keys"] == sorted(GUARD_FIELDS),
                 f"{found['fields']}")
    real = found["reports"]
    report.check("real GuardReport.to_json() output of chunks 1 and 2 passes guard_problems",
                 not guard_problems(real[0], task, 0) and not guard_problems(real[1], task, 1),
                 f"{guard_problems(real[0], task, 0)} {guard_problems(real[1], task, 1)}")
    real[1]["n_updates_after"] -= 1
    report.check("a real GuardReport with one update missing is rejected",
                 any("n_updates_after" in line for line in guard_problems(real[1], task, 1)))


def _git_run(folder, *arguments):
    subprocess.run(["git", "-C", str(folder), *arguments], check=True, capture_output=True, text=True)


def _git_head(folder):
    return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit_all(folder, message="step"):
    _git_run(folder, "add", "-A")
    _git_run(folder, "commit", "-q", "-m", message)
    return _git_head(folder)


def _make_world(base):
    """A small git repo with 14 synthetic frozen files (one with CRLF line ends) and a separate mbt_gym repo.
    core.autocrlf is off in each, so the bytes are the same on Windows and Linux."""
    repo, simulator, contents = base / "repo", base / "mbt_gym", {}
    for folder in (repo, simulator):
        folder.mkdir(parents=True)
        _git_run(folder, "init", "-q")
        _git_run(folder, "config", "core.autocrlf", "false")
    for name in EXPECTED_REQUIRED_FILES:
        data = {"requirements.txt": b"one\r\ntwo\r\n", CALIBRATION_REL_PATH: b'{"calibration": 1}\n'}.get(
            name, f"frozen file {name}\n".encode())
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(data)
        contents[name] = data
    (simulator / "setup.py").write_bytes(b"print(1)\n")
    return {"repo": repo, "mbt": simulator, "contents": contents, "gate": _commit_all(repo, "gate"),
            "mbt_commit": _commit_all(simulator, "pinned")}


def _world_receipt(world, template, mutate=None, gate=None):
    receipt, data = copy.deepcopy(template), world["contents"]
    for label in ("required_files_before", "required_files_after"):
        receipt[label] = {name: {"raw_sha256": sha256_bytes(blob),
                                 "lf_sha256": sha256_bytes(blob.replace(b"\r\n", b"\n"))}
                          for name, blob in data.items()}
    calibration = sha256_bytes(data[CALIBRATION_REL_PATH])
    receipt["frozen_calibration"].update(lf_sha256=calibration, raw_sha256=calibration, pinned_sha256=calibration)
    for label in ("git", "git_required_files", "git_required_files_at_start"):
        receipt[label]["commit"] = gate or world["gate"]
    for label in ("mbt_gym_at_start", "mbt_gym_at_end", "mbt_gym_after_the_checks"):
        receipt[label]["commit"] = world["mbt_commit"]
    if mutate:
        mutate(receipt)
    raw = canonical_bytes(receipt)
    pins = PINS._replace(receipt_sha256=sha256_bytes(raw), gate_commit=gate or world["gate"],
                         mbt_gym_commit=world["mbt_commit"], calibration_sha256=calibration)
    return raw, pins


def _real_receipt_tests(report, real_raw):
    real = read_receipt(real_raw)
    report.check("real receipt passes every pinned check", isinstance(real, dict))
    report.check("real receipt has 12 conditions, 17 checks, 14 files",
                 (len(real["authorisation_conditions"]), len(real["checks"]), len(real["required_files_before"]))
                 == (12, 17, 14))
    report.check("a CRLF checkout of the real receipt still passes",
                 read_receipt(real_raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == real)
    report.rejects("tampered receipt byte is rejected", lambda: read_receipt(real_raw + b" "), "receipt SHA-256")
    report.check("receipt_problems refuses a parsed object instead of bytes", receipt_problems(real) != [])
    report.check("the pinned runtime and parity hashes are those of the real receipt",
                 all(_same_json(real["runtime"]["fingerprint"][key], want) for key, want in PINNED_RUNTIME.items())
                 and (real["checks"][9]["facts"]["step0_hash"], real["checks"][9]["facts"]["final_hash"],
                      real["checks"][9]["facts"]["adam_hash"]) == PARITY_HASHES)

    def swap(data):
        data["checks"][0], data["checks"][1] = data["checks"][1], data["checks"][0]

    def update(label, **changes):
        return lambda data: data[label].update(changes)

    cases = [
        ("missing authorisation condition", lambda d: d["authorisation_conditions"].pop("mode_is_all"),
         "authorisation_conditions"),
        ("false authorisation condition", update("authorisation_conditions", mode_is_all=False), "mode_is_all"),
        ("production_authorised false", lambda d: d.update(production_authorised=False), "production_authorised"),
        ("passed false", lambda d: d.update(passed=False), "passed"),
        ("version true instead of 3", lambda d: d.update(version=True), "version"),
        ("wrong mbt_gym commit", update("mbt_gym_at_end", commit="0" * 40), "mbt_gym_at_end"),
        ("dirty mbt_gym at start", update("mbt_gym_at_start", clean=False, dirty=["x"]), "mbt_gym_at_start"),
        ("wrong gate commit", update("git", commit="1" * 40), "receipt git"),
        ("failed check", lambda d: d["checks"][3].update(status="FAIL"), "action_maps_and_wrapper"),
        ("swapped checks", swap, "pinned order"),
        ("duplicated check", lambda d: d["checks"].__setitem__(1, dict(d["checks"][0])), "pinned order"),
        ("skipped check", lambda d: d["checks"].pop(), "pinned order"),
        ("wrong mode", lambda d: d.update(mode="quick"), "mode"),
        ("laptop hashes off", lambda d: d.update(require_laptop_hashes=False), "require_laptop_hashes"),
        ("file changed during the gate", lambda d: d["required_files_after"]["Plan.md"].update(lf_sha256="0" * 64),
         "Plan.md changed"),
        ("file missing from the receipt", lambda d: d["required_files_before"].pop("Plan.md"), "14 pinned files"),
        ("a file record that is a string", lambda d: d["required_files_before"].__setitem__("Plan.md", "x"),
         "Plan.md"),
        ("warning present", lambda d: d["warnings"].append("x"), "warnings"),
        ("calibration not matching", update("frozen_calibration", matches_pinned=False), "frozen_calibration"),
        ("a runtime with another numpy", lambda d: d["runtime"]["fingerprint"].update(numpy="1.26.4"),
         "runtime fingerprint"),
        ("a runtime with four torch threads", lambda d: d["runtime"]["fingerprint"].update(torch_threads=4),
         "runtime fingerprint"),
        ("a runtime without scipy", lambda d: d["runtime"]["fingerprint"].pop("scipy"), "runtime fingerprint"),
        ("another parity Adam hash", lambda d: d["checks"][9]["facts"].update(adam_hash="0" * 64), "parity hashes"),
        ("another parity step 0 hash", lambda d: d["checks"][9]["facts"].update(step0_hash="0" * 64),
         "parity hashes"),
    ]
    for name, mutate, needle in cases:
        changed = copy.deepcopy(real)
        mutate(changed)
        raw = canonical_bytes(changed)
        report.rejects(f"receipt with {name} is rejected",
                       lambda r=raw: read_receipt(r, PINS._replace(receipt_sha256=sha256_bytes(r))), needle)
    big = canonical_bytes(real).replace(b'"version": 3', b'"version": 1e999')
    report.rejects("receipt with a number too large for a float is rejected",
                   lambda: read_receipt(big, PINS._replace(receipt_sha256=sha256_bytes(big))), "not finite")


def _path_tests(report):
    for name in ("C:x.py", "C:\\x.py", "C:/x.py", "\\\\server\\share\\x.py", "//server/share/x.py", "/abs.py",
                 "../x.py", "src/../x.py", "src\\x.py", "-x.py", ":(glob)src/x.py", "src/:x.py", "src/a\x00.py", "",
                 ".", "src//x.py", "./src/x.py", "src/*.py", "src/x.py.", "src /x.py", None, 3, "src/con.py",
                 "CON/x.py", "src/nul", "src/COM1.txt", "lpt9/x.py", "aux", "src/Prn.json"):
        report.check(f"relative path {name!r} is refused", _relative_path_problem(name) is not None)
    report.check("relative path src/train_worker.py is accepted", _relative_path_problem("src/train_worker.py") is None)
    report.check("relative paths src/console.py and src/com10.py are not device names",
                 _relative_path_problem("src/console.py") is None and _relative_path_problem("src/com10.py") is None)


def _helper_tests(report):
    for name in ("con", "aux", "nul", "prn", "com1", "com9", "lpt1", "lpt0"):
        report.check(f"batch id {name!r} is refused as a Windows device name", _batch_id_problem(name) is not None)
    report.check("batch id b01 is accepted", _batch_id_problem("b01") is None)
    report.check("a character outside the BMP counts as 2 UTF-16 units", _path_units("a\U0001F600") == 3)
    for text in ("2025-98-70T89:99:99Z", "2026-02-29T00:00:00Z", "2026-12-13T24:00:00Z", "2026-12-13 10:00:00Z",
                 "2026-12-13T10:00:00", None, 20261213):
        report.check(f"time {text!r} is refused by the calendar check", not _is_utc(text))
    report.check("a real leap day is a valid time", _is_utc("2028-02-29T23:59:59Z"))
    report.check("_in_order accepts equal and rising times and refuses a step back or a bad time",
                 _in_order("2026-12-13T10:00:00Z", "2026-12-13T10:00:00Z", "2026-12-14T00:00:00Z")
                 and not _in_order("2026-12-13T10:00:01Z", "2026-12-13T10:00:00Z")
                 and not _in_order("2026-12-13T10:00:00Z", "2026-99-13T10:00:00Z"))
    report.check("an integer too large for a float is not a number and does not raise",
                 _is_number(10 ** 400) is False and _is_number(3) and _is_number(0.5) and not _is_number(True))
    report.check("only error 87 of OpenProcess means a process is gone; 5 and any other error mean unknown",
                 (_windows_open_failure(87), _windows_open_failure(5), _windows_open_failure(6)) == (False, None, None))
    report.check("_pid_alive of this process is true and of a finished child is false",
                 _pid_alive(os.getpid()) is True and _pid_alive(_dead_pid()) is False and _pid_alive(0) is None)


def _good_provenance(pins=PINS, inputs=REQUIRED_MAIN_INPUTS):
    record = {"bytes": 10, "lf_sha256": "1" * 64, "raw_sha256": "1" * 64}
    return {"calibration_sha256": pins.calibration_sha256, "executable_inputs": {name: dict(record) for name in inputs},
            "frozen_files": {name: dict(record) for name in pins.required_files}, "gate_commit": pins.gate_commit,
            "git_checked": True, "head_commit": "3" * 40, "mbt_gym_checked": True,
            "mbt_gym_commit": pins.mbt_gym_commit, "receipt_sha256": pins.receipt_sha256,
            "runtime_pins": copy.deepcopy(dict(pins.runtime)), "strict_raw_hashes": True}


DECISION = no_extension_decision("2026-12-13T09:00:00Z")


def _spec(mode="main", **changes):
    options = {"main": dict(seeds=MAIN_SEEDS, arms=ARMS, total_timesteps=MAIN_TOTAL_TIMESTEPS,
                            chunk_timesteps=MAIN_CHUNK_TIMESTEPS, max_workers=1),
               "smoke": dict(seeds=(DEV_TRAIN_SEED,), arms=("A", "D"), total_timesteps=600_000,
                             chunk_timesteps=200_000, max_workers=2),
               "parallel_proof": dict(seeds=(DEV_TRAIN_SEED,), arms=ARMS, total_timesteps=MAIN_TOTAL_TIMESTEPS,
                                      chunk_timesteps=MAIN_CHUNK_TIMESTEPS, max_workers=4, proof_phase="wave"),
               "parity": dict(seeds=(PARITY_SEED,), arms=("A",), total_timesteps=PARITY_TIMESTEPS,
                              chunk_timesteps=PARITY_TIMESTEPS, max_workers=1)}.get(
        mode, dict(seeds=MAIN_SEEDS, arms=ARMS, total_timesteps=1, chunk_timesteps=1, max_workers=1))
    options.update(batch_id="b01", mode=mode, extension_decision=DECISION,
                   provenance=_good_provenance(changes.get("pins", PINS)))
    options.update(changes)
    return build_batch_spec(**options)


def _qualification(**changes):
    ref = {"attempt": "a01", "pid": 4100, "train_finished_utc": "2026-12-13T11:59:00Z", "train_ok_sha256": "7" * 64,
           "train_started_utc": "2026-12-13T10:00:30Z"}
    record = {"arm": "D", "checkpoints_compared": 11, "final_param_hash": "4" * 64, "grid_quote_sha256": "8" * 64,
              "host": "laptop", "identical": True, "runtime_fingerprint": copy.deepcopy(FAKE_RUNTIME),
              "schema": "stage3_parallel_qualification", "seed": DEV_TRAIN_SEED,
              "solo_attempt": dict(ref, pid=4200, train_finished_utc="2026-12-13T14:59:00Z",
                                   train_started_utc="2026-12-13T13:00:30Z"),
              "solo_batch_id": "solo", "solo_batch_sha256": "5" * 64, "version": 2,
              "wave_attempts": {arm: dict(ref, pid=4100 + index) for index, arm in enumerate(ARMS)},
              "wave_batch_id": "wave", "wave_batch_sha256": "6" * 64, "wave_overlap_seconds": 7110,
              "wave_run_id": "ab" * 16}
    record.update(changes)
    return record


def _repo_tests(report, base, real_raw):
    world = _make_world(base)
    repo, simulator = world["repo"], world["mbt"]
    raw, pins = _world_receipt(world, loads_json_strict(real_raw))
    (repo / RECEIPT_REL_PATH).parent.mkdir(parents=True)
    (repo / RECEIPT_REL_PATH).write_bytes(raw)

    def verify(**options):
        return verify_repo_and_receipt(repo, mbt_gym_path=simulator, pins=pins, **options)

    found = verify(strict_raw_hashes=True)
    report.check("clean synthetic checkout passes with strict raw hashes",
                 found["head_commit"] == world["gate"] and found["mbt_gym_commit"] == world["mbt_commit"])
    entry = found["frozen_files"]["requirements.txt"]
    report.check("each frozen file records raw SHA-256, LF SHA-256 and size of one read",
                 entry == hash_record_of_bytes(b"one\r\ntwo\r\n") and entry["raw_sha256"] != entry["lf_sha256"])
    report.check("the provenance is accepted by the strict schema",
                 provenance_problems(found, "smoke", pins) == [] and sorted(found) == list(PROVENANCE_KEYS))
    out = repo / "results/raw/stage3/smoke/b99"
    out.mkdir(parents=True)
    (out / "batch.json").write_bytes(b"{}\n")
    verify()
    report.check("untracked training output and the untracked receipt do not make the tree dirty", True)
    for name in MODULE5_INPUTS:
        (repo / name).write_bytes(f"# {name}\n".encode())
    report.rejects("untracked executable input is rejected", lambda: verify(executable_inputs=MODULE5_INPUTS),
                   "scripts/train_arms.py")
    report.rejects("executable input outside the repo is rejected", lambda: verify(executable_inputs=["../x.py"]),
                   "relative path")
    report.rejects("a frozen file named as executable input is rejected",
                   lambda: verify(executable_inputs=["src/arm_factory.py"]), "frozen file")
    report.rejects("a drive-relative executable input is rejected",
                   lambda: verify(executable_inputs=["C:src/run_ledger.py"]), "relative path")
    head = _commit_all(repo, "module 5")
    found = verify(executable_inputs=MODULE5_INPUTS, strict_raw_hashes=True)
    report.check("HEAD may move past the gate commit once the inputs are committed",
                 found["head_commit"] == head != world["gate"] and sorted(found["executable_inputs"])
                 == sorted(MODULE5_INPUTS))
    report.check("git and mbt_gym checks can be switched off and the provenance says so",
                 verify(check_git=False, check_mbt_gym=False)["head_commit"] is None
                 and verify(check_git=False, check_mbt_gym=False)["git_checked"] is False)
    try:
        os.symlink(repo / "src/run_ledger.py", repo / "src/linked.py")
    except (OSError, NotImplementedError):
        pass
    else:
        report.rejects("an executable input that is a link is rejected",
                       lambda: verify(executable_inputs=["src/linked.py"], check_git=False), "link")
        (repo / "src/linked.py").unlink()

    original = (repo / "src/arm_factory.py").read_bytes()
    (repo / "src/arm_factory.py").write_bytes(b"tampered\n")
    report.rejects("tampered frozen file is rejected by its hash", lambda: verify(check_git=False),
                   "src/arm_factory.py", "LF SHA-256")
    report.rejects("tampered frozen file is rejected as dirty by git", verify, "changed or untracked")
    (repo / "src/arm_factory.py").write_bytes(original)
    (repo / "src/calibration.py").unlink()
    report.rejects("missing frozen file is rejected", verify, "src/calibration.py is missing")
    (repo / "src/calibration.py").write_bytes(world["contents"]["src/calibration.py"])
    verify()

    (simulator / "extra.txt").write_bytes(b"x\n")
    report.rejects("dirty mbt_gym is rejected", verify, "mbt_gym")
    (simulator / "extra.txt").unlink()
    _git_run(simulator, "commit", "-q", "--allow-empty", "-m", "moved")
    report.rejects("mbt_gym at another commit is rejected", verify, "mbt_gym")
    _git_run(simulator, "reset", "-q", "--hard", world["mbt_commit"])
    report.rejects("missing mbt_gym folder is rejected",
                   lambda: verify_repo_and_receipt(repo, mbt_gym_path=base / "nowhere", pins=pins), "not found")
    report.rejects("an mbt_gym folder inside another repository is not mistaken for its top level",
                   lambda: verify_repo_and_receipt(repo, mbt_gym_path=repo / "src", pins=pins), "top level")

    provenance = verify(executable_inputs=REQUIRED_MAIN_INPUTS, strict_raw_hashes=True)
    report.check("the provenance carries the pinned runtime of the receipt",
                 provenance["runtime_pins"] == PINNED_RUNTIME)
    report.rejects("a main batch that also freezes scripts/eval_dev.py is refused",
                   lambda: _spec(provenance=verify(executable_inputs=MODULE5_INPUTS, strict_raw_hashes=True),
                                 pins=pins), "freezes exactly")
    main = _spec(provenance=provenance, pins=pins)
    write_batch_spec(repo, main, pins=pins)

    def against(**options):
        return verify_against_batch(repo, main, mbt_gym_path=simulator, pins=pins, **options)

    report.check("an unchanged checkout passes verify_against_batch",
                 against()["batch_sha256"] == batch_sha256(main) and against()["production_verified"] is True)
    for name, options in [("check_git", dict(check_git=False)), ("check_mbt_gym", dict(check_mbt_gym=False)),
                          ("strict_raw_hashes", dict(strict_raw_hashes=False)),
                          ("check_qualification", dict(check_qualification=False))]:
        report.rejects(f"a main batch cannot be verified with {name} switched off", lambda o=options: against(**o),
                       "switched off", name)

    def offline(**options):
        return inspect_batch_offline(repo, main, mbt_gym_path=simulator, pins=pins, **options)

    report.check("the offline look at an unchanged checkout finds nothing and never authorises production",
                 offline()["unchanged"] and offline()["production_authorised"] is False)
    worker = repo / "src/train_worker.py"
    worker.write_bytes(b"# edited worker\n")
    report.rejects("an uncommitted edit of the worker is refused before any resume", against, "src/train_worker.py")
    report.check("the offline look names the edited worker",
                 "src/train_worker.py changed since the batch was frozen" in offline()["problems"])
    _commit_all(repo, "edited worker")
    report.rejects("a committed edit of the worker is refused as well", against,
                   "src/train_worker.py changed since the batch was frozen")
    worker.write_bytes(b"# src/train_worker.py\n")
    moved = _commit_all(repo, "worker back")
    report.check("the same code at a later HEAD passes", against()["live_head_commit"] == moved != head)
    (repo / "scripts/train_arms.py").unlink()
    report.rejects("a deleted executable input is refused", against, "scripts/train_arms.py")
    (repo / "scripts/train_arms.py").write_bytes(b"# scripts/train_arms.py\n")
    report.check("scripts/eval_dev.py may change after a main batch is frozen, because it is not frozen into it",
                 (repo / "scripts/eval_dev.py").write_bytes(b"# a fixed evaluator\n") > 0
                 and offline()["unchanged"])
    worker.write_bytes(b"# src/train_worker.py\r\n")
    report.check("a raw-byte change (CRLF) is found under the strict rule of a main batch",
                 "src/train_worker.py changed since the batch was frozen"
                 in offline(strict_raw_hashes=True)["problems"])
    report.check("the offline look with strict_raw_hashes=False lets a CRLF clone be read later",
                 offline(strict_raw_hashes=False)["unchanged"]
                 and offline(strict_raw_hashes=False)["production_authorised"] is False)
    worker.write_bytes(b"# src/train_worker.py\n")
    _commit_all(repo, "evaluator")

    _git_run(repo, "commit", "-q", "--allow-empty", "-m", "side")
    root_commit = subprocess.run(["git", "-C", str(repo), "commit-tree", "HEAD^{tree}", "-m", "unrelated"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    other_raw, other_pins = _world_receipt(world, loads_json_strict(real_raw), gate=root_commit)
    (repo / RECEIPT_REL_PATH).write_bytes(other_raw)
    report.rejects("gate commit that is not an ancestor of HEAD is rejected",
                   lambda: verify_repo_and_receipt(repo, mbt_gym_path=simulator, pins=other_pins), "not an ancestor")
    (repo / RECEIPT_REL_PATH).write_bytes(raw)

    (repo / "requirements.txt").write_bytes(b"one\ntwo\n")
    _commit_all(repo, "line ends")
    report.check("LF-normalised copy passes without strict raw hashes", verify()["head_commit"] is not None)
    report.rejects("LF-normalised copy fails with strict raw hashes", lambda: verify(strict_raw_hashes=True),
                   "raw SHA-256")
    (repo / RECEIPT_REL_PATH).write_bytes(raw + b"\n")
    report.rejects("tampered receipt file in the repo is rejected", verify, "receipt SHA-256")


def _batch_tests(report, base):
    main = _spec()
    keys = [task["key"] for task in main["tasks"]]
    report.check("main batch has 40 unique tasks, seed by seed, D C A B within a seed",
                 len(set(keys)) == 40 and keys[:5] == ["s06000_D", "s06000_C", "s06000_A", "s06000_B", "s07000_D"])
    report.check("calibration is bound to B and D only",
                 all((task["calibration_sha256"] == EXPECTED_CALIBRATION_SHA256) == (task["arm"] in "BD")
                     for task in main["tasks"]))
    report.check("main checkpoint schedule is 0, 1M, ..., 10M and the role is stage3_training",
                 all(task["checkpoint_steps"] == list(CHECKPOINT_STEPS) and task["role"] == "stage3_training"
                     for task in main["tasks"]) and main["schema"] == "stage3_main_batch")
    report.check("a spec survives a JSON round trip and validates",
                 validate_batch_spec(loads_json_strict(dumps_json(main)), expected_mode="main") is not None)
    roots = [mode.root_rel for mode in MODES.values()]
    report.check("roots and schemas are distinct and no root contains another",
                 len(set(roots)) == 4 and len({mode.schema for mode in MODES.values()}) == 4
                 and not any(a != b and (b + "/").startswith(a + "/") for a in roots for b in roots))
    report.check("attempt folders are short: s06000/D/a01",
                 attempt_dir(Path("x/b01"), main["tasks"][0], 1).as_posix() == "x/b01/s06000/D/a01")
    report.check("smoke, proof (wave and solo) and parity specs build",
                 all(_spec(mode)["mode"] == mode for mode in ("smoke", "parallel_proof", "parity"))
                 and _spec("parallel_proof", proof_phase="solo", arms=("D",), max_workers=1)["arms"] == ["D"])
    report.check("a main batch with four workers builds with a parallel_qualification record",
                 _spec(max_workers=4, parallel_qualification=_qualification())["max_workers"] == 4)

    good = _good_provenance()
    for name, call, needle in [
        ("main with a short budget", lambda: _spec(total_timesteps=9_000_000), "main mode needs"),
        ("main with other chunks", lambda: _spec(chunk_timesteps=500_000), "main mode needs"),
        ("main with the dev training seed", lambda: _spec(seeds=(DEV_TRAIN_SEED,)), "seeds"),
        ("main with a missing arm", lambda: _spec(arms=("A", "B", "C")), "arms"),
        ("main with a missing seed", lambda: _spec(seeds=MAIN_SEEDS[:-1]), "seeds"),
        ("main with an extension seed", lambda: _spec(seeds=MAIN_SEEDS + (16000,)), "seeds"),
        ("seeds given as true values", lambda: _spec("smoke", seeds=(True,)), "seeds"),
        ("smoke with main seeds", lambda: _spec("smoke", seeds=(6000,)), "smoke mode only allows"),
        ("smoke with the curve seed 21,000,000", lambda: _spec("smoke", seeds=(DEV_CURVE_SEED,)), "never trains"),
        ("proof with the curve seed 21,000,000", lambda: _spec("parallel_proof", seeds=(DEV_CURVE_SEED,)),
         "never trains"),
        ("proof with main seeds", lambda: _spec("parallel_proof", seeds=(15000,)), "parallel_proof mode only"),
        ("a short single-arm proof", lambda: _spec("parallel_proof", arms=("A",), total_timesteps=100_000,
                                                   chunk_timesteps=100_000, max_workers=1), "full"),
        ("a wave proof with Arm A only", lambda: _spec("parallel_proof", arms=("A",)), "wave"),
        ("a solo proof with four workers", lambda: _spec("parallel_proof", proof_phase="solo", arms=("D",)), "solo"),
        ("a proof without a phase", lambda: _spec("parallel_proof", proof_phase=None), "proof_phase"),
        ("a smoke batch with a proof phase", lambda: _spec("smoke", proof_phase="wave"), "proof_phase"),
        ("parity with arm B", lambda: _spec("parity", arms=("B",)), "parity mode only allows"),
        ("parity with seed 6000", lambda: _spec("parity", seeds=(6000,)), "parity mode only allows"),
        ("parity with 200k steps", lambda: _spec("parity", total_timesteps=200_000), "parity mode runs"),
        ("budget that is not whole rollouts", lambda: _spec("smoke", total_timesteps=150_000, chunk_timesteps=150_000),
         "whole rollouts"),
        ("five workers", lambda: _spec(max_workers=5), "max_workers"),
        ("workers given as true", lambda: _spec(max_workers=True), "max_workers"),
        ("four main workers without a qualification", lambda: _spec(max_workers=4), "parallel_qualification"),
        ("one main worker with a qualification", lambda: _spec(parallel_qualification=_qualification()),
         "parallel_qualification"),
        ("a qualification that is not identical",
         lambda: _spec(max_workers=4, parallel_qualification=_qualification(identical=False)), "identical"),
        ("a qualification with a missing key",
         lambda: _spec(max_workers=4, parallel_qualification={k: v for k, v in _qualification().items()
                                                              if k != "solo_batch_sha256"}), "missing keys"),
        ("unknown mode", lambda: _spec("quick"), "unknown mode"),
        ("an extension decision that runs the extension seeds",
         lambda: _spec(extension_decision=dict(DECISION, run_extension_seeds=True)), "run_extension_seeds"),
        ("an extension decision of 0 instead of false",
         lambda: _spec(extension_decision=dict(DECISION, run_extension_seeds=0)), "run_extension_seeds"),
        ("a free-text extension decision", lambda: _spec(extension_decision="extend after the rewards"),
         "extension_decision"),
        ("an extension decision without its time",
         lambda: _spec(extension_decision={k: v for k, v in DECISION.items() if k != "recorded_utc"}),
         "missing keys"),
        ("an extension decision taken after the returns",
         lambda: _spec(extension_decision=dict(DECISION, decided_before_any_stage3_return=False)), "decided"),
        ("provenance with another gate commit", lambda: _spec(provenance=dict(good, gate_commit="1" * 40)),
         "gate_commit"),
        ("provenance without a HEAD hash", lambda: _spec(provenance=dict(good, head_commit="main")), "head_commit"),
        ("provenance of only five fields",
         lambda: _spec(provenance={k: good[k] for k in ("receipt_sha256", "gate_commit", "mbt_gym_commit",
                                                         "calibration_sha256", "head_commit")}), "missing keys"),
        ("provenance missing a frozen file",
         lambda: _spec(provenance=dict(good, frozen_files={k: v for k, v in good["frozen_files"].items()
                                                           if k != "Plan.md"})), "14 frozen files"),
        ("provenance with a broken file record",
         lambda: _spec(provenance=dict(good, frozen_files=dict(good["frozen_files"], **{"Plan.md": {"bytes": 1}}))),
         "Plan.md"),
        ("main without executable inputs", lambda: _spec(provenance=dict(good, executable_inputs={})),
         "Module 5 executable inputs"),
        ("main without the worker", lambda: _spec(provenance=dict(good, executable_inputs={
            k: v for k, v in good["executable_inputs"].items() if k != "src/train_worker.py"})), "src/train_worker.py"),
        ("main without strict raw hashes", lambda: _spec(provenance=dict(good, strict_raw_hashes=False)),
         "strict_raw_hashes"),
        ("main without git checks", lambda: _spec(provenance=dict(good, git_checked=False, head_commit=None)),
         "git and mbt_gym checked"),
        ("proof without the Module 5 inputs",
         lambda: _spec("parallel_proof", provenance=dict(good, executable_inputs={})), "Module 5"),
        ("an executable input with a drive letter", lambda: _spec(provenance=dict(good, executable_inputs=dict(
            good["executable_inputs"], **{"C:x.py": good["executable_inputs"]["src/run_ledger.py"]}))),
         "relative path"),
        ("main that also freezes scripts/eval_dev.py",
         lambda: _spec(provenance=_good_provenance(inputs=MODULE5_INPUTS)), "freezes exactly"),
        ("a proof that also freezes scripts/eval_dev.py",
         lambda: _spec("parallel_proof", provenance=_good_provenance(inputs=MODULE5_INPUTS)), "freezes exactly"),
        ("a proof without strict raw hashes", lambda: _spec("parallel_proof", provenance=dict(
            good, strict_raw_hashes=False)), "strict_raw_hashes"),
        ("provenance with another runtime", lambda: _spec("smoke", provenance=dict(
            good, runtime_pins=dict(PINNED_RUNTIME, numpy="1.26.4"))), "runtime_pins"),
        ("provenance without runtime pins", lambda: _spec("smoke", provenance={
            k: v for k, v in good.items() if k != "runtime_pins"}), "missing keys"),
        ("the batch id con", lambda: _spec(batch_id="con"), "reserved device name"),
        ("the batch id lpt1", lambda: _spec(batch_id="lpt1"), "reserved device name"),
        ("the parent batch id nul", lambda: _spec(parent_batch_id="nul"), "parent_batch_id"),
        ("a qualification of the first schema version",
         lambda: _spec(max_workers=4, parallel_qualification=_qualification(version=1)), "version"),
        ("a qualification without wave attempts",
         lambda: _spec(max_workers=4, parallel_qualification={k: v for k, v in _qualification().items()
                                                              if k != "wave_attempts"}), "missing keys"),
        ("a qualification that binds three wave arms",
         lambda: _spec(max_workers=4, parallel_qualification=_qualification(wave_attempts={
             arm: ref for arm, ref in _qualification()["wave_attempts"].items() if arm != "C"})), "wave_attempts"),
        ("a qualification without a training overlap",
         lambda: _spec(max_workers=4, parallel_qualification=_qualification(wave_overlap_seconds=0)), "overlap"),
        ("a qualification without a wave run id",
         lambda: _spec(max_workers=4, parallel_qualification=_qualification(wave_run_id=None)), "wave_run_id"),
        ("a qualification on another runtime",
         lambda: _spec(max_workers=4, parallel_qualification=_qualification(
             runtime_fingerprint=dict(FAKE_RUNTIME, torch="2.5.1"))), "torch"),
        ("a qualification with a forged solo window", lambda: _spec(
            max_workers=4, parallel_qualification=_qualification(solo_attempt=dict(
                _qualification()["solo_attempt"], train_started_utc="2026-12-13T16:00:00Z"))),
         "training window"),
    ]:
        report.rejects(f"build rejects {name}", call, needle)
    report.check("smoke may run with fewer provenance checks",
                 _spec("smoke", provenance=dict(good, strict_raw_hashes=False, executable_inputs={}))["mode"]
                 == "smoke")

    def broken(change):
        spec = copy.deepcopy(main)
        change(spec)
        return spec

    for name, change, needle in [
        ("a duplicated task", lambda s: s["tasks"].append(dict(s["tasks"][0])), "tasks"),
        ("a task for another arm", lambda s: s["tasks"][0].update(arm="A"), "tasks"),
        ("B without its calibration", lambda s: s["tasks"][3].update(calibration_sha256=None), "tasks"),
        ("A with a calibration", lambda s: s["tasks"][2].update(calibration_sha256=EXPECTED_CALIBRATION_SHA256),
         "tasks"),
        ("a shortened checkpoint schedule", lambda s: s["tasks"][0]["checkpoint_steps"].pop(), "tasks"),
        ("a smoke schema", lambda s: s.update(schema="stage3_smoke_batch"), "schema"),
        ("the smoke root", lambda s: s.update(root_rel=SMOKE_ROOT_REL), "root_rel"),
        ("version true instead of 1", lambda s: s.update(version=True), "version"),
        ("version 1.0 instead of 1", lambda s: s.update(version=1.0), "version"),
        ("checkpoint step 0.0 instead of 0", lambda s: s["tasks"][0]["checkpoint_steps"].__setitem__(0, 0.0),
         "tasks"),
        ("a missing parent_batch_id key", lambda s: s.pop("parent_batch_id"), "parent_batch_id"),
        ("an unexpected key", lambda s: s.update(note="x"), "note"),
        ("seeds that are not a list", lambda s: s.update(seeds=6000), "seeds"),
        ("a task with an extra key", lambda s: s["tasks"][0].update(extra=1), "tasks"),
    ]:
        report.rejects(f"validate rejects {name}", lambda s=broken(change): validate_batch_spec(s), needle)
    report.rejects("validate rejects a mode mismatch", lambda: validate_batch_spec(main, expected_mode="smoke"),
                   "expected 'smoke'")

    repo = base / "repo"
    repo.mkdir(parents=True)
    sha, root = write_batch_spec(repo, main)
    report.check("batch.json is written once at <repo>/results/raw/stage3/main/b01 and its hash is the spec hash",
                 root == Path(os.path.realpath(repo)) / "results/raw/stage3/main/b01"
                 and sha == batch_sha256(main) == sha256_file_raw(root / BATCH_FILE)
                 and load_batch_spec(repo, "main", "b01") == (main, sha, root))
    report.rejects("batch.json cannot be written twice", lambda: write_batch_spec(repo, main),
                   errors=(FileExistsError,))
    crlf = repo / "results/raw/stage3/main/b03"
    crlf.mkdir()
    main3 = dict(copy.deepcopy(main), batch_id="b03")
    (crlf / BATCH_FILE).write_bytes(canonical_bytes(main3).replace(b"\n", b"\r\n"))
    report.check("a CRLF copy of batch.json loads with the hash of its canonical LF text",
                 load_batch_spec(repo, "main", "b03")[1] == batch_sha256(main3))
    smoke = _spec("smoke")
    smoke_sha, smoke_root = write_batch_spec(repo, smoke)
    report.check("a smoke batch goes to the smoke root", smoke_root.parent.name == "smoke")
    stray = repo / "results/raw/stage3/main/b02"
    stray.mkdir()
    shutil.copyfile(smoke_root / BATCH_FILE, stray / BATCH_FILE)
    report.rejects("a smoke batch.json copied into the main tree does not load",
                   lambda: load_batch_spec(repo, "main", "b02"), "mode")
    moved = repo / "results/raw/stage3/smoke/b09"
    moved.mkdir()
    shutil.copyfile(smoke_root / BATCH_FILE, moved / BATCH_FILE)
    report.rejects("a batch.json moved to another batch folder does not load",
                   lambda: load_batch_spec(repo, "smoke", "b09"), "holds the batch")
    report.rejects("a batch id with a path in it is refused", lambda: batch_root_path(repo, "main", "../b01"),
                   "batch_id")
    report.rejects("an unknown mode root is refused", lambda: batch_root_path(repo, "quick", "b01"), "unknown mode")
    report.rejects("batch.json cannot be placed in a OneDrive folder",
                   lambda: write_batch_spec(base / "OneDrive - Test", main), "OneDrive")
    synced = base / "OneDrive - Test" / "repo" / "results/raw/stage3/main/b01"
    synced.mkdir(parents=True)
    (synced / BATCH_FILE).write_bytes(canonical_bytes(main))
    report.rejects("a batch moved into a OneDrive folder is refused when it is loaded again",
                   lambda: load_batch_spec(base / "OneDrive - Test" / "repo", "main", "b01"), "OneDrive")
    # The repository path is built from its long, resolved form (Windows gives the temp folder as an 8.3 name
    # such as TONGTO~1), so its own length stays creatable while the deepest temp checkpoint goes past 240.
    tail = _path_units(str(longest_temp_path(Path(MAIN_ROOT_REL) / "b01", main))) + 1

    def repo_of_length(length, name):
        folder = Path(os.path.realpath(base)) / name
        while _path_units(str(folder)) < length:
            folder = folder / ("x" * max(1, min(40, length - _path_units(str(folder)) - 1)))
        return folder

    deep = repo_of_length(MAX_PATH_CHARS - tail + 2, "d")
    report.check("the deep test repository itself is short enough to create on Windows (under 220 units)",
                 _path_units(str(deep)) < 220, f"{_path_units(str(deep))} units")
    deep.mkdir(parents=True)
    report.check("its deepest temp checkpoint path reaches 240 UTF-16 units",
                 _path_units(os.path.abspath(longest_temp_path(deep / MAIN_ROOT_REL / "b01", main))) >= MAX_PATH_CHARS)
    report.rejects("a repository so deep that a temp checkpoint path reaches 240 characters is refused",
                   lambda: write_batch_spec(deep, main), "240")
    shallow = repo_of_length(MAX_PATH_CHARS - tail - 3, "e")
    shallow.mkdir(parents=True)
    report.check("a repository a few units shorter is accepted",
                 write_batch_spec(shallow, main)[0] == batch_sha256(main))
    edited = copy.deepcopy(main)
    edited["extension_decision"]["recorded_utc"] = "2026-12-13T09:30:00Z"
    other = repo / "results/raw/stage3/main/b04"
    other.mkdir()
    edited4 = dict(edited, batch_id="b04")
    (other / BATCH_FILE).write_bytes(canonical_bytes(edited4))
    report.check("an edited but canonical batch.json loads with another hash",
                 load_batch_spec(repo, "main", "b04")[1] != batch_sha256(dict(main, batch_id="b04")))
    report.rejects("a scan with a spec that differs from batch.json on disk is refused",
                   lambda: scan_batch_state(repo, dict(main, batch_id="b04")), "differs from the supplied")
    try:
        os.symlink(base, repo / "results/raw/stage3/parity")
    except (OSError, NotImplementedError):
        pass
    else:
        report.rejects("a batch root reached through a link is refused",
                       lambda: write_batch_spec(repo, _spec("parity")), "link")
    return main


def _io_tests(report, base):
    global _RENAME_NEVER_REPLACES
    folder = base
    folder.mkdir(parents=True)
    target = folder / "one.json"
    first = write_json_exclusive(target, {"a": 1})
    report.rejects("exclusive write refuses to overwrite", lambda: write_json_exclusive(target, {"a": 2}),
                   errors=(FileExistsError,))
    report.check("the existing file is unchanged and no temp file is left behind",
                 sha256_file_raw(target) == first and [p.name for p in folder.iterdir()] == ["one.json"])
    report.rejects("NaN is refused before anything is created",
                   lambda: write_json_exclusive(folder / "nan.json", {"x": float("nan")}), errors=(ValueError,))
    report.rejects("infinity is refused before anything is created",
                   lambda: write_json_exclusive(folder / "inf.json", {"x": float("inf")}), errors=(ValueError,))
    report.check("the refused writes leave no file", sorted(p.name for p in folder.iterdir()) == ["one.json"])

    real_link, real_rename = os.link, os.rename

    def racing_link(source, destination):
        Path(destination).write_bytes(b"theirs\n")
        return real_link(source, destination)

    os.link = racing_link
    try:
        report.rejects("a file that appears during publication is never replaced",
                       lambda: write_json_exclusive(folder / "race.json", {"r": 1}), errors=(FileExistsError,))
    finally:
        os.link = real_link
    report.check("the file that appeared is kept and the temp file is gone",
                 (folder / "race.json").read_bytes() == b"theirs\n"
                 and sorted(p.name for p in folder.iterdir()) == ["one.json", "race.json"])

    def no_links(*arguments):
        raise OSError(errno.EPERM, "links are not supported here")

    saved_flag = _RENAME_NEVER_REPLACES
    os.link = no_links
    try:
        _RENAME_NEVER_REPLACES = False
        report.rejects("without hard links on a non-Windows system the write fails closed",
                       lambda: write_json_exclusive(folder / "two.json", {"b": 1}), "no hard links")
        report.check("failing closed leaves neither the file nor a temp file",
                     sorted(p.name for p in folder.iterdir()) == ["one.json", "race.json"])

        def windows_rename(source, destination):
            if os.path.lexists(destination):
                raise FileExistsError(errno.EEXIST, "exists", str(destination))
            return real_rename(source, destination)

        _RENAME_NEVER_REPLACES = True
        os.rename = windows_rename
        write_json_exclusive(folder / "two.json", {"b": 1})
        report.rejects("the Windows rename fallback also refuses to overwrite",
                       lambda: write_json_exclusive(folder / "two.json", {"b": 2}), errors=(FileExistsError,))
    finally:
        os.link, os.rename, _RENAME_NEVER_REPLACES = real_link, real_rename, saved_flag
    report.check("the rename fallback wrote the file atomically and left no temp file",
                 load_json_strict(folder / "two.json") == {"b": 1}
                 and sorted(p.name for p in folder.iterdir()) == ["one.json", "race.json", "two.json"])

    for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1, "x": 2}', '{"x": 1e999}',
                 '{"x": -1e999}', '{"x": [1.5e400]}'):
        report.rejects(f"strict JSON refuses {text}", lambda t=text: loads_json_strict(t), errors=(ValueError,))
    report.check("strict JSON keeps big integers and normal floats",
                 loads_json_strict('{"x": 123456789012345678901234567890, "y": 1e-7}')["y"] == 1e-7)

    batch = folder / "batch_like"
    batch.mkdir()
    report.rejects("index.json can only be written in a batch folder", lambda: write_index_atomic(batch, {"a": 1}),
                   "not a batch folder")
    (batch / BATCH_FILE).write_bytes(b"{}\n")
    write_index_atomic(batch, {"a": 3})
    report.check("index.json is replaced atomically", load_json_strict(batch / INDEX_FILE) == {"a": 3})
    real_replace, calls = os.replace, []

    def flaky(source, destination):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(errno.EACCES, "busy")
        return real_replace(source, destination)

    os.replace = flaky
    try:
        write_index_atomic(batch, {"a": 4})
        report.check("index replace retries a busy file", load_json_strict(batch / INDEX_FILE) == {"a": 4}
                     and len(calls) == 3)
        os.replace = lambda source, destination: (_ for _ in ()).throw(OSError(errno.EIO, "disk error"))
        report.rejects("index replace does not retry a real disk error",
                       lambda: write_index_atomic(batch, {"a": 5}), errors=(OSError,))
        os.replace = lambda source, destination: (_ for _ in ()).throw(PermissionError(errno.EACCES, "busy"))
        report.rejects("index replace gives up after the retries",
                       lambda: write_index_atomic(batch, {"a": 5}, retries=2), errors=(PermissionError,))
    finally:
        os.replace = real_replace
    report.check("a failed replace leaves the old index and no temp file",
                 load_json_strict(batch / INDEX_FILE) == {"a": 4}
                 and sorted(p.name for p in batch.iterdir()) == [BATCH_FILE, INDEX_FILE])
    report.check("index.json is the only file the ledger replaces: no public replace of any other file",
                 "write_json_atomic_replace" not in globals())

    temp = reserve_temp_zip(folder / "ckpt_0.zip")
    other_temp = reserve_temp_zip(folder / "ckpt_0.zip")
    report.check("a reserved temp ZIP ends in .zip, is an empty file of its own in the same folder",
                 temp.suffix == ".zip" and temp.parent == folder and temp.name.startswith(TEMP_PREFIX)
                 and temp.is_file() and temp.stat().st_size == 0 and other_temp != temp)
    other_temp.unlink()
    report.rejects("a temp ZIP needs a .zip target", lambda: reserve_temp_zip(folder / "model"),
                   errors=(ValueError,))
    report.rejects("a temp ZIP cannot be reserved for a temp name", lambda: reserve_temp_zip(temp),
                   errors=(ValueError,))
    temp.write_bytes(b"zip bytes")
    published = publish_file_exclusive(temp, folder / "ckpt_0.zip")
    report.check("a finished temp ZIP is published under its final name and the temp name is gone",
                 published == describe_file(folder, "ckpt_0.zip") and not temp.exists())
    again = reserve_temp_zip(folder / "ckpt_0.zip")
    again.write_bytes(b"other bytes")
    report.rejects("publishing over an existing checkpoint is refused",
                   lambda: publish_file_exclusive(again, folder / "ckpt_0.zip"), errors=(FileExistsError,))
    report.check("the existing checkpoint is unchanged and the refused temp is removed",
                 (folder / "ckpt_0.zip").read_bytes() == b"zip bytes" and not again.exists())
    elsewhere = folder / "sub"
    elsewhere.mkdir()
    loose = reserve_temp_zip(elsewhere / "x.zip")
    loose.write_bytes(b"x")
    report.rejects("publishing into another folder is refused",
                   lambda: publish_file_exclusive(loose, folder / "x.zip"), "same folder")
    loose.unlink()
    report.check("zip_problem refuses a file that is not a ZIP", zip_problem(folder / "ckpt_0.zip") is not None)
    _publish_tests(report, folder)

    for bad in ("C:/Home/x/OneDrive - Imperial College London/work", "/home/x/OneDrive/work"):
        report.rejects(f"OneDrive path {bad} is refused", lambda b=bad: ensure_not_onedrive(b), "OneDrive")
    synced = folder / "SyncRoot"
    synced.mkdir()
    saved = os.environ.get("OneDrive")
    os.environ["OneDrive"] = str(synced)
    try:
        report.rejects("a folder inside the OneDrive root named by the environment is refused",
                       lambda: ensure_not_onedrive(synced / "repo"), "OneDrive folder")
    finally:
        if saved is None:
            os.environ.pop("OneDrive", None)
        else:
            os.environ["OneDrive"] = saved
    report.check("a plain folder is accepted", _same_path(ensure_not_onedrive(folder), os.path.realpath(folder)))
    data = b"a\r\nb\r\n"
    report.check("one read gives raw and LF hash: only CRLF pairs become LF",
                 hash_record_of_bytes(data) == {"bytes": 6, "lf_sha256": sha256_bytes(b"a\nb\n"),
                                                "raw_sha256": sha256_bytes(data)})
    command = worker_command("python", "--batch", "b01", "--task", "s06000_D")
    environment = worker_environment({"PATH": "x", "OMP_NUM_THREADS": "8", "PYTHONPATH": "elsewhere",
                                      "PYTHONHOME": "other"})
    report.check("workers start with -B, one thread, no bytecode and no PYTHONPATH or PYTHONHOME",
                 command[:4] == ["python", "-B", "-m", "src.train_worker"]
                 and all(environment[key] == "1" for key in WORKER_ENV) and environment["PATH"] == "x"
                 and "PYTHONPATH" not in environment and "PYTHONHOME" not in environment)
    environment = worker_environment({"PATH": "x", "PythonPath": "elsewhere", "pythonhome": "other"})
    report.check("PYTHONPATH and PYTHONHOME are removed in any letter case",
                 sorted(environment) == sorted(["PATH", *WORKER_ENV]), f"{sorted(environment)}")
    stderr = sys.stderr
    try:
        sys.stderr = open(os.devnull, "w")
        try:
            main(["--self-test", "--verify", "x"])
            code = None
        except SystemExit as error:
            code = error.code
    finally:
        sys.stderr.close()
        sys.stderr = stderr
    report.check("--self-test and --verify cannot be given together", code == 2)


def _lock_tests(report, base):
    base.mkdir(parents=True)
    report.rejects("a lock needs a batch folder", lambda: BatchLock(base).acquire(), "not a batch folder")
    (base / BATCH_FILE).write_bytes(b"{}\n")
    with BatchLock(base) as lock:
        record = load_json_strict(base / LOCK_FILE)
        report.check("the lock records pid, host and start time",
                     record["pid"] == os.getpid() and record["host"] == platform.node()
                     and _is_utc(record["started_utc"]))
        report.rejects("a second orchestrator cannot take a held batch", lambda: BatchLock(base).acquire(),
                       "held by", errors=(BatchLockedError,))
        report.check("the holder can verify its lock", lock.verify())
    report.check("leaving the block releases the lock", not (base / LOCK_FILE).exists())
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    dead = {"host": platform.node(), "pid": child.pid, "schema": "stage3_batch_lock",
            "started_utc": "2026-12-13T10:00:00Z", "token": "c" * 32, "version": 1}
    (base / LOCK_FILE).write_bytes(canonical_bytes(dead))
    report.rejects("a lock of a dead process is reported as stale and not taken over",
                   lambda: BatchLock(base).acquire(), "stale lock", errors=(BatchLockedError,))
    report.check("the stale lock is still there", load_json_strict(base / LOCK_FILE) == dead)
    report.rejects("remove_stale_lock refuses another pid",
                   lambda: remove_stale_lock(base, pid=child.pid + 1, host=platform.node(), token="c" * 32),
                   errors=(BatchLockedError,))
    report.rejects("remove_stale_lock refuses another token",
                   lambda: remove_stale_lock(base, pid=child.pid, host=platform.node(), token="d" * 32), "token",
                   errors=(BatchLockedError,))
    real_rename = os.rename

    def taken_meanwhile(source, destination):
        # A new orchestrator replaced the stale lock between the check and the removal.
        Path(source).unlink()
        Path(source).write_bytes(canonical_bytes(dict(dead, pid=os.getpid(), token="e" * 32)))
        return real_rename(source, destination)

    os.rename = taken_meanwhile
    try:
        report.rejects("a lock that a new orchestrator took during the removal is put back, not removed",
                       lambda: remove_stale_lock(base, pid=child.pid, host=platform.node(), token="c" * 32),
                       "changed while", errors=(BatchLockedError,))
    finally:
        os.rename = real_rename
    report.check("the new lock is in place and no temp file is left in the folder",
                 load_json_strict(base / LOCK_FILE)["token"] == "e" * 32
                 and sorted(p.name for p in base.iterdir()) == [BATCH_FILE, LOCK_FILE])
    (base / LOCK_FILE).unlink()
    (base / LOCK_FILE).write_bytes(canonical_bytes(dead))
    remove_stale_lock(base, pid=child.pid, host=platform.node(), token="c" * 32)
    report.check("remove_stale_lock removes a lock whose process is gone and leaves no temp file",
                 sorted(p.name for p in base.iterdir()) == [BATCH_FILE])
    _maintenance_tests(report, base, dead)
    alive = dict(dead, pid=os.getpid())
    (base / LOCK_FILE).write_bytes(canonical_bytes(alive))
    report.rejects("remove_stale_lock refuses a lock of a running process",
                   lambda: remove_stale_lock(base, pid=os.getpid(), host=platform.node(), token="c" * 32),
                   "may still be running", errors=(BatchLockedError,))
    report.check("the live lock is not disturbed at all and batch.lock.maint is gone again",
                 (base / LOCK_FILE).read_bytes() == canonical_bytes(alive)
                 and sorted(p.name for p in base.iterdir()) == [BATCH_FILE, LOCK_FILE])
    (base / LOCK_FILE).unlink()
    for name, record in [("without a token", {k: v for k, v in dead.items() if k != "token"}),
                         ("with a short token", dict(dead, token="x")), ("with a pid of true", dict(dead, pid=True))]:
        (base / LOCK_FILE).write_bytes(canonical_bytes(record))
        report.rejects(f"remove_stale_lock refuses a lock {name}",
                       lambda: remove_stale_lock(base, pid=child.pid, host=platform.node(), token="c" * 32),
                       "Check by hand", errors=(BatchLockedError,))
        report.rejects(f"a lock {name} blocks a new orchestrator", lambda: BatchLock(base).acquire(),
                       errors=(BatchLockedError,))
        (base / LOCK_FILE).unlink()
    real_fsync = os.fsync
    os.fsync = lambda handle: (_ for _ in ()).throw(OSError(errno.EIO, "disk full"))
    try:
        report.rejects("a lock that cannot be written raises", lambda: BatchLock(base).acquire(), errors=(OSError,))
    finally:
        os.fsync = real_fsync
    report.check("a lock that could not be written is not left behind", not (base / LOCK_FILE).exists())
    spec = _spec("smoke")
    task = spec["tasks"][0]
    report.rejects("allocating an attempt without the lock is refused",
                   lambda: allocate_next_attempt_dir(base, spec, task), "BatchLock")
    lock = BatchLock(base).acquire()
    (base / LOCK_FILE).unlink()
    report.rejects("allocating with a lock that was removed meanwhile is refused",
                   lambda: allocate_next_attempt_dir(lock, spec, task), "no longer held", errors=(BatchLockedError,))
    lock.record = None


def _maintenance_tests(report, base, dead):
    """batch.lock.maint keeps BatchLock.acquire and remove_stale_lock apart. base holds only batch.json."""
    saved_wait = MAINTENANCE_WAIT_SECONDS
    saved_alive = globals()["_pid_alive"]
    globals()["MAINTENANCE_WAIT_SECONDS"] = 0.2
    try:
        with BatchLock(base):
            names = sorted(p.name for p in base.iterdir())
        report.check("a held lock leaves no batch.lock.maint behind", names == [BATCH_FILE, LOCK_FILE], f"{names}")
        (base / MAINTENANCE_FILE).write_bytes(b"")
        report.rejects("while another lock operation holds batch.lock.maint, no orchestrator takes the batch",
                       lambda: BatchLock(base).acquire(), "another lock operation", errors=(BatchLockedError,))
        report.check("the refused orchestrator wrote no batch.lock", not (base / LOCK_FILE).exists())
        (base / LOCK_FILE).write_bytes(canonical_bytes(dead))
        report.rejects("while batch.lock.maint is held, remove_stale_lock waits and then gives up",
                       lambda: remove_stale_lock(base, pid=dead["pid"], host=platform.node(), token="c" * 32),
                       "another lock operation", errors=(BatchLockedError,))
        report.check("the stale lock and the batch.lock.maint of the other holder are untouched",
                     load_json_strict(base / LOCK_FILE) == dead and (base / MAINTENANCE_FILE).exists())
        (base / MAINTENANCE_FILE).unlink()
        seen = []

        def orchestrator_starts(pid):
            # A new orchestrator starts while the removal is between its check and its rename.
            try:
                BatchLock(base).acquire()
                seen.append("taken")
            except BatchLockedError as error:
                seen.append(str(error))
            return saved_alive(pid)

        globals()["_pid_alive"] = orchestrator_starts
        remove_stale_lock(base, pid=dead["pid"], host=platform.node(), token="c" * 32)
        names = sorted(p.name for p in base.iterdir())
        report.check("an orchestrator that starts during a stale-lock removal is refused and the removal finishes",
                     len(seen) == 1 and "another lock operation" in seen[0] and names == [BATCH_FILE],
                     f"{seen} {names}")
        globals()["_pid_alive"] = saved_alive
        (base / LOCK_FILE).write_bytes(canonical_bytes(dead))
        seen.clear()

        def second_removal(pid):
            # A second remover runs at the same time as the first one.
            try:
                remove_stale_lock(base, pid=dead["pid"], host=platform.node(), token="c" * 32)
                seen.append("removed")
            except BatchLockedError as error:
                seen.append(str(error))
            return saved_alive(pid)

        globals()["_pid_alive"] = second_removal
        remove_stale_lock(base, pid=dead["pid"], host=platform.node(), token="c" * 32)
        names = sorted(p.name for p in base.iterdir())
        report.check("a second stale-lock removal at the same time waits and gives up; the first one finishes",
                     len(seen) == 1 and "another lock operation" in seen[0] and names == [BATCH_FILE],
                     f"{seen} {names}")
    finally:
        globals()["_pid_alive"] = saved_alive
        globals()["MAINTENANCE_WAIT_SECONDS"] = saved_wait


FAKE_RUNTIME = dict(copy.deepcopy(PINNED_RUNTIME), release="10", version="10.0.26300")
WAVE_ID = "ab" * 16
FAILED_AT = "2026-12-13T10:30:00Z"
REVIEWED_AT = "2026-12-13T11:00:00Z"
LATE_RUN = {"finished_utc": "2026-12-13T14:00:00Z", "started_utc": "2026-12-13T12:00:00Z",
            "train_finished_utc": "2026-12-13T13:59:00Z", "train_started_utc": "2026-12-13T12:00:30Z"}
_DEAD_PIDS = []


def _dead_pid():
    """The pid of a child process that has already exited: an attempt whose worker is known to be gone."""
    if not _DEAD_PIDS:
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        _DEAD_PIDS.append(child.pid)
    return _DEAD_PIDS[0]


def _write_fake_zip(path, payload, encrypted=False):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name in SB3_ZIP_ENTRIES:
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), f"{name} {payload}")
    if encrypted:
        # Sets the "encrypted" flag of every entry, in the local headers and in the central directory.
        data = bytearray(Path(path).read_bytes())
        for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
            start = data.find(signature)
            while start >= 0:
                data[start + offset] |= 1
                start = data.find(signature, start + 4)
        Path(path).write_bytes(bytes(data))


def _default_run(spec, task, number, finish):
    """Process and times of a stand-in attempt. A finished attempt gets its own pid; an unfinished one gets the pid
    of a process that is gone, so it reads as a crash on this machine. The solo run of a proof comes later."""
    hour = 13 if spec["proof_phase"] == "solo" else 10
    return {"finished_utc": f"2026-12-13T{hour + 2:02d}:00:00Z", "host": platform.node(),
            "pid": 4000 + 10 * ARMS.index(task["arm"]) + number if finish else _dead_pid(),
            "started_utc": f"2026-12-13T{hour:02d}:00:00Z", "train_finished_utc": f"2026-12-13T{hour + 1:02d}:59:00Z",
            "train_started_utc": f"2026-12-13T{hour:02d}:00:30Z",
            "wave_run_id": WAVE_ID if spec["proof_phase"] == "wave" else None}


def _fake_attempt(batch_root, spec, task, number, *, tweak=None, finish=True, variant="", started_tweak=None,
                  raw_start=None, step0=None, hashes=None, run=None, before_finish=None):
    """Writes the files of one attempt the way a worker would, with small stand-in SB3 ZIPs. run may change the
    pid, host, wave_run_id and times; hashes may set step0, param_last and adam_last (the parity hashes)."""
    settings = _default_run(spec, task, number, finish)
    settings.update(run or {})
    hashes = hashes or {}
    folder = attempt_dir(batch_root, task, number)
    folder.mkdir(parents=True, exist_ok=True)
    started = new_started_record(spec, task, number, live_head_commit="3" * 40, pid=settings["pid"],
                                 host=settings["host"], started_utc=settings["started_utc"])
    if started_tweak:
        started_tweak(started)
    write_json_exclusive(folder / STARTED_FILE, started)
    key, steps = task["key"], task["checkpoint_steps"]
    raw = hashes.get("step0") or raw_start or _h(f"raw{task['seed']}")
    if step0 is None:
        step0 = raw if task["arm"] not in CALIBRATED_ARMS else _h(f"calibrated{task['seed']}")
    checkpoints = []
    for step in steps:
        name = f"ckpt_{step}.zip"
        _write_fake_zip(folder / name, f"{key} {step} {variant}")
        last = step == steps[-1]
        param = step0 if step == 0 else hashes.get("param_last") if last and "param_last" in hashes \
            else _h(f"p{key}{step}{variant}")
        adam = None if step == 0 else hashes.get("adam_last") if last and "adam_last" in hashes \
            else _h(f"a{key}{step}{variant}")
        checkpoints.append(dict(describe_file(folder, name), timesteps=step, param_hash=param, adam_hash=adam))
    chunks = [{"guard_report": _fake_guard(task, index, checkpoints[index + 1]["param_hash"]), "index": index,
               "timesteps_after": steps[index + 1], "timesteps_before": steps[index]}
              for index in range(len(steps) - 1)]
    shutil.copyfile(folder / f"ckpt_{steps[-1]}.zip", folder / FINAL_MODEL_FILE)
    final = describe_file(folder, FINAL_MODEL_FILE)
    grid = _h(f"grid{key}{variant}")
    reload_check = {"adam_hash": checkpoints[-1]["adam_hash"], "file": FINAL_MODEL_FILE, "fresh_process": True,
                    "grid_quote_sha256": grid, "grid_states": GRID_STATES, "num_timesteps": task["total_timesteps"],
                    "param_hash": checkpoints[-1]["param_hash"], "passed": True, "policy_validated": True,
                    "sha256": final["sha256"]}
    record = new_train_ok_record(spec, task, started, checkpoints=checkpoints, chunks=chunks, model_final=final,
                                 calibration_applied=task["arm"] in CALIBRATED_ARMS,
                                 calibration_sha256=task["calibration_sha256"], raw_step0_hash=raw, step0_hash=step0,
                                 runtime_fingerprint=copy.deepcopy(FAKE_RUNTIME), thread_env=dict(WORKER_ENV),
                                 grid_quote_sha256=grid, reload_check=reload_check,
                                 rng_fingerprint={"global_sha256": _h(f"g{key}{variant}"),
                                                  "market_sha256": _h(f"m{key}{variant}")},
                                 train_started_utc=settings["train_started_utc"],
                                 train_finished_utc=settings["train_finished_utc"],
                                 wave_run_id=settings["wave_run_id"], finished_utc=settings["finished_utc"])
    if tweak:
        tweak(record)
    if before_finish:
        before_finish(folder, record)
    if finish:
        write_json_exclusive(folder / TRAIN_OK_FILE, record)
    return folder, record


def _publish_tests(report, base):
    folder = base / "publish"
    folder.mkdir()
    keep = folder / "ckpt_1000000.zip"
    keep.write_bytes(b"permanent checkpoint")
    before = sha256_file_raw(keep)
    report.rejects("publishing a checkpoint onto itself is refused and the checkpoint stays",
                   lambda: publish_file_exclusive(keep, keep), "same name")
    report.rejects("a permanent checkpoint is never a publication source",
                   lambda: publish_file_exclusive(keep, folder / "ckpt_2000000.zip"), "not a temp file")
    report.rejects("a Windows case alias of the source is refused",
                   lambda: publish_file_exclusive(keep, folder / "CKPT_1000000.ZIP"), "same name")
    temp = reserve_temp_zip(folder / "ckpt_3000000.zip")
    temp.write_bytes(b"new")
    report.rejects("a temp name is never a publication target",
                   lambda: publish_file_exclusive(temp, folder / f"{TEMP_PREFIX}x.zip"), "temp name")
    report.rejects("a temp file and its upper-case alias are the same name",
                   lambda: publish_file_exclusive(temp, temp.with_name(temp.name.upper())), "same name")
    report.check("after the refused calls the checkpoint and the temp file are untouched and nothing else exists",
                 sha256_file_raw(keep) == before and temp.read_bytes() == b"new"
                 and sorted(path.name for path in folder.iterdir()) == sorted([keep.name, temp.name]))
    linked = folder / f"{TEMP_PREFIX}linked_ckpt_4000000.zip"
    try:
        os.link(keep, linked)
    except OSError:
        pass
    else:
        report.rejects("a temp name that is a second name of a permanent checkpoint is refused",
                       lambda: publish_file_exclusive(linked, folder / "ckpt_4000000.zip"), "other names")
        report.check("the two names of that checkpoint stay", keep.exists() and linked.exists())
        linked.unlink()
    real_link, real_unlink, calls = os.link, os.unlink, []

    def busy_link(source, destination):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(errno.EACCES, "held by a virus scanner")
        return real_link(source, destination)

    os.link = busy_link
    try:
        published = publish_file_exclusive(temp, folder / "ckpt_3000000.zip")
    finally:
        os.link = real_link
    report.check("a busy file is linked again until it works, and then the temp name is gone",
                 published["sha256"] == sha256_bytes(b"new") and len(calls) == 3 and not temp.exists())
    stuck = reserve_temp_zip(folder / "ckpt_5000000.zip")
    stuck.write_bytes(b"five")

    def locked_unlink(path, *arguments, **options):
        name = Path(path).name
        if name == stuck.name or (name.startswith(TEMP_PREFIX) and name.endswith(".json")):
            raise PermissionError(errno.EACCES, "held by a virus scanner")
        return real_unlink(path, *arguments, **options)

    left = left_json = None
    os.unlink = locked_unlink
    try:
        try:
            publish_file_exclusive(stuck, folder / "ckpt_5000000.zip")
        except TempNameLeftError as error:
            left = error
        try:
            write_json_exclusive(folder / "record.json", {"a": 1})
        except TempNameLeftError as error:
            left_json = error
    finally:
        os.unlink = real_unlink
    report.check("a temp name that cannot be removed is reported, and the published checkpoint is complete",
                 left is not None and left.published == describe_file(folder, "ckpt_5000000.zip")
                 and (folder / "ckpt_5000000.zip").read_bytes() == b"five" and stuck.exists())
    report.check("the same holds for a JSON record", left_json is not None
                 and load_json_strict(folder / "record.json") == {"a": 1} and left_json.temp.exists())
    report.check("leftover_temp_files lists the two for the worker",
                 sorted(leftover_temp_files(folder)) == sorted([stuck.name, left_json.temp.name]))
    stuck.unlink()
    left_json.temp.unlink()
    good = folder / "good.zip"
    _write_fake_zip(good, "x")
    report.check("a stand-in SB3 ZIP passes zip_problem", zip_problem(good) is None)
    locked = folder / "locked.zip"
    _write_fake_zip(locked, "x", encrypted=True)
    report.check("an encrypted ZIP is refused by zip_problem instead of raising",
                 "not a readable ZIP" in (zip_problem(locked) or ""), f"{zip_problem(locked)}")
    twice = folder / "twice.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(twice, "w") as archive:
            for name in SB3_ZIP_ENTRIES + ("data",):
                archive.writestr(name, "x")
    report.check("a ZIP with a repeated entry is refused", "repeated ['data']" in (zip_problem(twice) or ""))


def _flight_tests(report, repo):
    four = _spec("smoke", batch_id="fly1", arms=ARMS)
    root = write_batch_spec(repo, four)[1]
    tasks = {task["arm"]: task for task in four["tasks"]}
    key = {arm: task["key"] for arm, task in tasks.items()}
    _fake_attempt(root, four, tasks["A"], 1)
    _fake_attempt(root, four, tasks["D"], 1, finish=False, run={"pid": os.getpid()})
    state = scan_batch_state(repo, four)
    plan = scheduling_plan(state)
    report.check("Arm A finished while Arm D still runs: D is running and never runnable, A, B and C go on",
                 state["tasks"][key["D"]]["status"] == "running" and plan["in_flight"] == {key["D"]: "running"}
                 and plan["runnable"] == [key["C"], key["B"]] and plan["completed"] == [key["A"]]
                 and plan["may_schedule"], f"{plan}")
    report.check("a running worker keeps the batch from training_complete and ready_for_eval",
                 not state["ready_for_eval"] and not state["training_complete"])
    (root / LOCK_FILE).write_bytes(canonical_bytes({
        "host": platform.node(), "pid": _dead_pid(), "schema": "stage3_batch_lock",
        "started_utc": "2026-12-13T09:00:00Z", "token": "f" * 32, "version": 1}))
    remove_stale_lock(root, pid=_dead_pid(), host=platform.node(), token="f" * 32)
    plan = scheduling_plan(scan_batch_state(repo, four))
    report.check("after the orchestrator crashed and its lock was removed, the living Arm D is not dispatched again",
                 key["D"] not in plan["runnable"] and plan["in_flight"].get(key["D"]) == "running")

    second = _spec("smoke", batch_id="fly2")
    root = write_batch_spec(repo, second)[1]
    task_d, task_a = second["tasks"]
    _fake_attempt(root, second, task_d, 1)
    _fake_attempt(root, second, task_a, 1)
    _fake_attempt(root, second, task_a, 2, finish=False, run={"pid": os.getpid()})
    state = scan_batch_state(repo, second)
    report.check("an accepted a01 next to a running a02 is not completed and the batch is not ready_for_eval",
                 state["tasks"][task_a["key"]]["status"] == "running"
                 and state["tasks"][task_a["key"]]["accepted_attempt"] is None and not state["ready_for_eval"])

    third = _spec("smoke", batch_id="fly3")
    root = write_batch_spec(repo, third)[1]
    task_d, task_a = third["tasks"]
    _fake_attempt(root, third, task_a, 1)
    _fake_attempt(root, third, task_d, 1, finish=False, run={"host": "otherhost", "pid": 4242})
    plan = scheduling_plan(scan_batch_state(repo, third))
    report.check("an unfinished attempt of another host is unknown_in_flight and never rerun",
                 plan["in_flight"] == {task_d["key"]: "unknown_in_flight"} and plan["runnable"] == [])
    fourth = _spec("smoke", batch_id="fly4")
    root = write_batch_spec(repo, fourth)[1]
    task_d, task_a = fourth["tasks"]
    _fake_attempt(root, fourth, task_a, 1)
    _fake_attempt(root, fourth, task_d, 1, finish=False)
    saved = globals()["_pid_alive"]
    globals()["_pid_alive"] = lambda pid: None
    try:
        unknown = scan_batch_state(repo, fourth)
    finally:
        globals()["_pid_alive"] = saved
    report.check("an unfinished attempt whose process cannot be checked is unknown_in_flight, not a crash",
                 unknown["tasks"][task_d["key"]]["status"] == "unknown_in_flight")
    report.check("the same attempt with its process known to be gone is a crash that may be rerun",
                 scheduling_plan(scan_batch_state(repo, fourth))["runnable"] == [task_d["key"]])


def _tree_tests(report, repo, main):
    spec = _spec("smoke", batch_id="lnk1")
    root = write_batch_spec(repo, spec)[1]
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_a, 1)
    with BatchLock(root) as lock:
        report.rejects("allocating a task of another batch is refused",
                       lambda: allocate_next_attempt_dir(lock, spec, main["tasks"][0]), "not a task of the batch")
        report.rejects("allocating a task with a changed field is refused",
                       lambda: allocate_next_attempt_dir(lock, spec, dict(task_a, total_timesteps=1)),
                       "not a task of the batch")
        report.rejects("allocating with the spec of another batch is refused",
                       lambda: allocate_next_attempt_dir(lock, main, main["tasks"][0]), "is not the batch.json")
    outside = repo / "outside"
    outside.mkdir()
    try:
        os.symlink(outside, root / seed_dir_name(DEV_TRAIN_SEED) / "D", target_is_directory=True)
    except (OSError, NotImplementedError):
        print("NOTE  links cannot be made here; the link and junction tests were skipped")
        return
    state = scan_batch_state(repo, spec)
    report.check("an arm folder that is a link makes its task a conflict and blocks the batch",
                 state["tasks"][task_d["key"]]["status"] == "conflict" and not scheduling_plan(state)["may_schedule"]
                 and any("link" in line for line in state["problems"]), f"{state['problems']}")
    with BatchLock(root) as lock:
        report.rejects("no attempt is allocated through an arm folder that is a link",
                       lambda: allocate_next_attempt_dir(lock, spec, task_d), "link")
    report.check("nothing was created at the place the link points to", not list(outside.iterdir()))
    os.symlink(outside, attempt_dir(root, task_a, 2), target_is_directory=True)
    state = scan_batch_state(repo, spec)
    report.check("an attempt folder that is a link makes its task a conflict",
                 state["tasks"][task_a["key"]]["status"] == "conflict" and not state["ready_for_eval"])


def _robustness_tests(report, repo, smoke, fresh, judge, scan):
    task_d, task_a = smoke["tasks"]
    key_a = task_a["key"]
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    (attempt_dir(root, task_a, 1) / TRAIN_OK_FILE).write_bytes(b"[" * 100_000 + b"]" * 100_000)
    report.check("a train_ok.json nested too deep for the parser is a conflict, not a crash",
                 judge(spec, root, task_a)[0] == "invalid_conflict")

    def encrypt(folder, record):
        path = folder / "ckpt_200000.zip"
        path.unlink()
        _write_fake_zip(path, "locked", encrypted=True)
        record["checkpoints"][1].update(describe_file(folder, "ckpt_200000.zip"))

    spec, root = fresh((task_a, 1, {"before_finish": encrypt}), (task_d, 1, {}))
    status, reasons = judge(spec, root, task_a)
    report.check("an encrypted checkpoint ZIP with a matching hash is a conflict, not a crash",
                 status == "invalid_conflict" and any("readable" in line for line in reasons), f"{reasons}")
    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    state = scan(spec)
    report.check("load_accepted_record returns the record that the scan verified",
                 load_accepted_record(repo, spec, state, key_a)["attempt"] == "a01")
    report.rejects("load_accepted_record refuses a state of another batch",
                   lambda: load_accepted_record(repo, spec, dict(state, batch_sha256="0" * 64), key_a),
                   "not a full scan")
    report.rejects("load_accepted_record refuses a metadata-only scan",
                   lambda: load_accepted_record(repo, spec, scan(spec, verify_zip_hashes=False), key_a),
                   "not a full scan")
    forged = copy.deepcopy(state)
    forged["tasks"][key_a]["accepted_attempt"] = "../a01"
    report.rejects("load_accepted_record refuses an attempt name that is not an attempt folder",
                   lambda: load_accepted_record(repo, spec, forged, key_a), "no accepted attempt")
    path = attempt_dir(root, task_a, 1) / TRAIN_OK_FILE
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data + b"\n")
    report.rejects("a train_ok.json changed after the scan is refused by load_accepted_record",
                   lambda: load_accepted_record(repo, spec, state, key_a), "changed after the scan")
    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    (root / ".tmp_k3j4h5.json").write_bytes(b'{"half": ')
    state = scan(spec)
    report.check("an index temp file left by a crash does not block the batch and is listed",
                 state["abandoned_temp_files"] == [".tmp_k3j4h5.json"] and state["ready_for_eval"]
                 and scheduling_plan(state)["may_schedule"])
    with BatchLock(root) as lock:
        removed = remove_abandoned_temp_files(lock, spec, state)
    report.check("the batch lock holder removes the abandoned temp file",
                 removed == [".tmp_k3j4h5.json"] and not (root / ".tmp_k3j4h5.json").exists())
    (root / ".tmp_other.lock").write_bytes(b"x")
    report.check("any other temp file in the batch folder still blocks the batch",
                 any(".tmp_other.lock" in line for line in scan(spec)["problems"]))


def _parity_tests(report, repo, main):
    step0, param, adam = PARITY_HASHES
    good = _spec("parity", batch_id="par1")
    root = write_batch_spec(repo, good)[1]
    _fake_attempt(root, good, good["tasks"][0], 1, hashes={"adam_last": adam, "param_last": param, "step0": step0})
    found = verify_parity_batch(repo, good)
    report.check("a parity run with the three laptop hashes of the gate passes verify_parity_batch",
                 found["passed"] and found["hashes"] == {"adam_100k": adam, "param_100k": param, "step0": step0})
    for batch_id, hashes, needle in [("par2", {"adam_last": "0" * 64, "param_last": param, "step0": step0},
                                      "Adam hash at 100k"),
                                     ("par3", {"adam_last": adam, "param_last": param, "step0": "0" * 64},
                                      "step 0 parameter hash"),
                                     ("par4", {"adam_last": adam, "param_last": "0" * 64, "step0": step0},
                                      "parameter hash at 100k")]:
        spec = _spec("parity", batch_id=batch_id)
        root = write_batch_spec(repo, spec)[1]
        _fake_attempt(root, spec, spec["tasks"][0], 1, hashes=hashes)
        report.rejects(f"a completed parity run with another {needle} fails the parity test",
                       lambda s=spec: verify_parity_batch(repo, s), needle)
    spec = _spec("parity", batch_id="par5")
    write_batch_spec(repo, spec)
    report.rejects("a parity batch without a finished run fails", lambda: verify_parity_batch(repo, spec),
                   "not complete")
    report.rejects("verify_parity_batch needs a parity batch", lambda: verify_parity_batch(repo, main), "parity batch")


def _snapshot(folder):
    return {p.relative_to(folder).as_posix(): sha256_file_raw(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def _guard_tweak(index, **changes):
    def tweak(record):
        record["chunks"][index]["guard_report"].update(changes)
    return tweak


def _attempt_tests(report, base, main):
    repo = base / "repo"
    repo.mkdir(parents=True)
    smoke = _spec("smoke")
    counter = [0]
    task_d, task_a = smoke["tasks"][0], smoke["tasks"][1]
    key_a = task_a["key"]

    def fresh(*attempts):
        """A new smoke batch holding the given (task, attempt number, options) attempts."""
        counter[0] += 1
        spec = dict(copy.deepcopy(smoke), batch_id=f"t{counter[0]:02d}")
        _, root = write_batch_spec(repo, spec)
        for task, number, options in attempts:
            _fake_attempt(root, spec, task, number, **options)
        return spec, root

    def judge(spec, root, task, number=1):
        status, reasons, _ = classify_attempt(attempt_dir(root, task, number), spec, batch_sha256(spec), task)
        return status, reasons

    def scan(spec, **options):
        return scan_batch_state(repo, spec, **options)

    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    state = scan(spec)
    report.check("a valid attempt is accepted", judge(spec, root, task_a) == ("completed_valid", []),
                 f"{judge(spec, root, task_a)}")
    report.check("two valid tasks give training_complete and ready_for_eval, never ready_for_module6",
                 state["training_complete"] and state["ready_for_eval"] and not state["ready_for_module6"]
                 and state["counts"] == {"completed": 2} and state["verification"] == "full_hashes")
    index = write_batch_index(repo, spec, state)
    report.check("index.json is rebuilt from the scan", load_json_strict(root / INDEX_FILE) == index
                 and index["tasks"][key_a]["accepted_attempt"] == "a01" and index["ready_for_module6"] is False)
    report.rejects("index.json refuses a state of another batch",
                   lambda: write_batch_index(repo, spec, dict(state, batch_sha256="0" * 64)), "does not belong")
    light = scan(spec, verify_zip_hashes=False)
    report.check("a metadata-only scan shows progress but never certifies the batch",
                 light["all_tasks_completed"] and not light["training_complete"] and not light["ready_for_eval"]
                 and light["verification"] == "metadata_only")
    report.rejects("scheduling refuses a metadata-only scan", lambda: scheduling_plan(light), "full scan")
    report.check("a complete batch has nothing to schedule",
                 scheduling_plan(state)["runnable"] == [] and scheduling_plan(state)["may_schedule"])
    path = attempt_dir(root, task_a, 1) / "ckpt_200000.zip"
    path.write_bytes(path.read_bytes()[:-1] + b"X")
    state = scan(spec)
    light = scan(spec, verify_zip_hashes=False)
    report.check("tampered ZIP bytes are caught by the full scan and the task becomes a conflict",
                 state["tasks"][key_a]["status"] == "conflict" and not state["training_complete"]
                 and any("SHA-256" in line for line in state["tasks"][key_a]["attempts"][0]["errors"]))
    report.check("the same tampering is not certified by a metadata-only scan either", not light["ready_for_eval"])

    spec, root = fresh((task_a, 1, {}))
    (attempt_dir(root, task_a, 1) / "ckpt_400000.zip").unlink()
    report.check("a missing checkpoint file is rejected", judge(spec, root, task_a)[0] == "invalid_conflict")
    spec, root = fresh((task_a, 1, {}))
    bad = attempt_dir(root, task_a, 1) / "ckpt_400000.zip"
    size = bad.stat().st_size
    bad.write_bytes(b"0" * size)
    _, reasons = judge(spec, root, task_a)
    report.check("a checkpoint overwritten with zeros is rejected", any("SHA-256" in line for line in reasons))

    def retarget(**changes):
        return lambda record: record.update(changes)

    def short(record):
        record["final_timesteps"] = record["checkpoints"][-2]["timesteps"]
        record["checkpoints"].pop()

    def all_updates_zero(record):
        for chunk in record["chunks"]:
            chunk["guard_report"].update(n_updates_before=0, n_updates_after=0)

    def adam_from_100(record):
        for index, chunk in enumerate(record["chunks"]):
            chunk["guard_report"].update(adam_step_before=100 + index, adam_step_after=101 + index)

    def drop_guard_key(name, index=0):
        return lambda record: record["chunks"][index]["guard_report"].pop(name)

    def drop_checkpoint_key(name, index=1):
        return lambda record: record["checkpoints"][index].pop(name)

    def reload_change(**changes):
        return lambda record: record["reload_check"].update(changes)

    def step0_adam_omitted(record):
        record["checkpoints"][0].pop("adam_hash")

    cases = [
        ("wrong arm in train_ok.json", retarget(arm="B"), "arm"),
        ("wrong seed in train_ok.json", retarget(seed=6000), "seed"),
        ("wrong task key", retarget(task_key="s06000_A"), "task_key"),
        ("wrong role", retarget(role="stage3_training"), "role"),
        ("another batch hash", retarget(batch_sha256="0" * 64), "batch_sha256"),
        ("a status that is not completed", retarget(status="running"), "status"),
        ("version true instead of 1", retarget(version=True), "version"),
        ("a missing last checkpoint (fewer steps than the budget)", short, "checkpoint"),
        ("zero PPO updates in every chunk", all_updates_zero, "n_updates"),
        ("Adam counters that start at 100", adam_from_100, "adam_step_before"),
        ("one checked rollout per chunk", _guard_tweak(1, rollouts_checked=1), "rollouts_checked"),
        ("a missing rollout recheck count", _guard_tweak(0, rollouts_rechecked=0), "rollouts_rechecked"),
        ("post-step checks one short", _guard_tweak(1, post_step_checks=ADAM_STEPS_PER_ROLLOUT - 1),
         "post_step_checks"),
        ("forward checks one short", _guard_tweak(2, forward_checks=FORWARD_CHECKS_PER_ROLLOUT - 1), "forward_checks"),
        ("loss checks missing", _guard_tweak(0, loss_checks=0), "loss_checks"),
        ("a guard report without post_step_checks", drop_guard_key("post_step_checks"), "missing keys"),
        ("a guard report without arm", drop_guard_key("arm"), "missing keys"),
        ("a guard report with an extra key", _guard_tweak(0, extra=1), "unexpected keys"),
        ("rollouts_completed given as true", _guard_tweak(0, rollouts_completed=True), "whole number"),
        ("a first chunk without the ratio check", _guard_tweak(0, first_rollout_checked=False),
         "first-rollout ratio check"),
        ("a first chunk with a ratio difference of 2e-5", _guard_tweak(0, max_abs_ratio_diff=2e-5),
         "max_abs_ratio_diff"),
        ("a first chunk whose ratio check moved the generators", _guard_tweak(0, ratio_check_rng_unchanged=False),
         "ratio_check_rng_unchanged"),
        ("a first chunk whose ratio covered half a rollout", _guard_tweak(0, ratio_rows=50_000), "ratio_rows"),
        ("a later chunk that ran the ratio check again", _guard_tweak(1, first_rollout_checked=True, ratio_rows=0),
         "again"),
        ("a later chunk with a ratio value", _guard_tweak(2, max_abs_ratio_diff=0.0), "null after the first chunk"),
        ("a gradient norm that is a string", _guard_tweak(1, max_gradient_norm="0.4"), "max_gradient_norm"),
        ("a chunk parameter hash that differs from its checkpoint",
         _guard_tweak(0, parameter_hash_after="0" * 64), "parameter hash"),
        ("chunks that are not a list", retarget(chunks={"0": 1}), "chunk records"),
        ("a guard report that is a list", lambda r: r["chunks"][0].__setitem__("guard_report", [1]),
         "not a JSON object"),
        ("a chunk record with the wrong index", lambda r: r["chunks"][1].update(index=5), "does not describe"),
        ("a checkpoint without param_hash", drop_checkpoint_key("param_hash"), "missing keys"),
        ("an omitted Adam entry at step 0", step0_adam_omitted, "missing keys"),
        ("an Adam hash at step 0", lambda r: r["checkpoints"][0].update(adam_hash="0" * 64), "Adam"),
        ("a checkpoint size given as true", lambda r: r["checkpoints"][1].update(bytes=True), "size"),
        ("a final model that is not the last checkpoint", lambda r: r["model_final"].update(sha256="0" * 64),
         "model_final"),
        ("an applied calibration on Arm A", retarget(calibration_applied=True), "calibration_applied"),
        ("a calibration hash on Arm A", retarget(calibration_sha256=EXPECTED_CALIBRATION_SHA256),
         "calibration_sha256"),
        ("a raw step 0 hash on Arm A that differs from step 0", retarget(raw_step0_hash="7" * 64), "raw step 0"),
        ("a step 0 hash that is not the step 0 checkpoint", retarget(step0_hash="7" * 64, raw_step0_hash="7" * 64),
         "step0_hash"),
        ("thread variables that are not 1", lambda r: r["thread_env"].update(OMP_NUM_THREADS="4"), "thread_env"),
        ("a runtime with two torch threads", lambda r: r["runtime_fingerprint"].update(torch_threads=2),
         "torch_threads"),
        ("a runtime without versions", retarget(runtime_fingerprint={}), "runtime_fingerprint"),
        ("provenance that differs from started.json",
         lambda r: r["provenance"].update(head_commit="9" * 40), "provenance"),
        ("a pid that differs from started.json", retarget(pid=1), "pid"),
        ("no reload check", lambda r: r.pop("reload_check"), "missing keys"),
        ("a failed reload check", reload_change(passed=False), "passed"),
        ("a reload in the same process", reload_change(fresh_process=False), "fresh_process"),
        ("a reload with another parameter hash", reload_change(param_hash="0" * 64), "param_hash"),
        ("a reload with another Adam hash", reload_change(adam_hash="0" * 64), "adam_hash"),
        ("a reload on 20,000 grid states", reload_change(grid_states=20_000), "grid_states"),
        ("a reload with other grid quotes", reload_change(grid_quote_sha256="0" * 64), "grid_quote_sha256"),
        ("a policy that failed validation", reload_change(policy_validated=False), "policy_validated"),
        ("an empty train_ok.json object", lambda r: (r.clear(), None), "missing keys"),
        ("a runtime with numpy 1.26.4", lambda r: r["runtime_fingerprint"].update(numpy="1.26.4"), "numpy"),
        ("a runtime with Python 3.10.11", lambda r: r["runtime_fingerprint"].update(python="3.10.11"), "python"),
        ("a runtime with gym 0.21.0", lambda r: r["runtime_fingerprint"].update(gym="0.21.0"), "gym"),
        ("a runtime with torch 2.5.1", lambda r: r["runtime_fingerprint"].update(torch="2.5.1"), "torch"),
        ("a runtime with one interop thread", lambda r: r["runtime_fingerprint"].update(torch_interop_threads=1),
         "torch_interop_threads"),
        ("a runtime without scipy", lambda r: r["runtime_fingerprint"].pop("scipy"), "runtime_fingerprint"),
        ("a runtime with a nested extra field", lambda r: r["runtime_fingerprint"].update(extra={"a": 1}),
         "plain JSON value"),
        ("training that starts before started.json", retarget(train_started_utc="2026-12-13T09:00:00Z"), "times"),
        ("training that ends after finished_utc", retarget(train_finished_utc="2026-12-13T12:30:00Z"), "times"),
        ("a training window that runs backwards",
         retarget(train_started_utc="2026-12-13T11:00:00Z", train_finished_utc="2026-12-13T10:30:00Z"), "times"),
        ("an impossible calendar time", retarget(finished_utc="2025-98-70T89:99:99Z"), "times"),
        ("a wave_run_id outside a parallel-proof wave", retarget(wave_run_id=WAVE_ID), "wave_run_id"),
        ("no final generator states", lambda r: r.pop("rng_fingerprint"), "missing keys"),
        ("a market generator hash that is not a SHA-256", lambda r: r["rng_fingerprint"].update(market_sha256="x"),
         "rng_fingerprint"),
        ("a final model of 0 bytes", lambda r: r["model_final"].update(bytes=0), "no valid size"),
        ("a gradient norm too large for a float", _guard_tweak(1, max_gradient_norm=10 ** 400), "max_gradient_norm"),
        ("a checkpoint size too large for a float", lambda r: r["checkpoints"][2].update(bytes=10 ** 400),
         "checkpoint ckpt_400000.zip has"),
    ]
    for name, tweak, needle in cases:
        spec, root = fresh((task_a, 1, {"tweak": tweak}))
        status, reasons = judge(spec, root, task_a)
        report.check(f"{name} is rejected", status == "invalid_conflict" and any(needle in line for line in reasons),
                     f"{status}: {'; '.join(reasons)[:400]}")
    spec, root = fresh((task_a, 1, {"finish": False}))
    write_json_exclusive(attempt_dir(root, task_a, 1) / TRAIN_OK_FILE, [1, 2])
    report.check("a train_ok.json that is a JSON list is a conflict, not a crash",
                 judge(spec, root, task_a)[0] == "invalid_conflict")
    for name, change in [("a calibration hash missing on Arm D", dict(calibration_sha256=None)),
                         ("Arm D without the calibration applied", dict(calibration_applied=False))]:
        spec, root = fresh((task_d, 1, {"tweak": retarget(**change)}))
        report.check(f"{name} is rejected", judge(spec, root, task_d)[0] == "invalid_conflict")

    for name, started_tweak, needle in [
        ("started.json of another batch", lambda s: s.update(batch_sha256="0" * 64), "batch_sha256"),
        ("started.json with another attempt number", lambda s: s.update(attempt_num=2), "attempt_num"),
        ("started.json without a pid", lambda s: s.update(pid=None), "pid"),
        ("started.json with other provenance", lambda s: s["provenance"].update(head_commit="9" * 40), "provenance"),
        ("started.json with the calibration of B on A",
         lambda s: s.update(calibration_sha256=EXPECTED_CALIBRATION_SHA256), "calibration_sha256"),
        ("started.json with an impossible start time", lambda s: s.update(started_utc="2026-13-01T00:00:00Z"),
         "started_utc"),
    ]:
        spec, root = fresh((task_a, 1, {"started_tweak": started_tweak}))
        status, reasons = judge(spec, root, task_a)
        report.check(f"{name} is rejected", status == "invalid_conflict" and any(needle in line for line in reasons),
                     f"{status}: {reasons}")
    spec, root = fresh((task_a, 1, {}))
    (attempt_dir(root, task_a, 1) / STARTED_FILE).unlink()
    report.check("train_ok.json without started.json is rejected",
                 judge(spec, root, task_a)[0] == "invalid_conflict")

    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    guard_path = attempt_dir(root, task_a, 1) / TRAIN_OK_FILE
    record = load_json_strict(guard_path)
    del record["chunks"][0]["guard_report"]["arm"]
    guard_path.unlink()
    write_json_exclusive(guard_path, record)
    state = scan(spec)
    report.check("a guard report without arm makes the task a conflict instead of crashing the scan",
                 state["tasks"][key_a]["status"] == "conflict")

    main_task = main["tasks"][0]
    main_root = repo / "main_like"
    main_root.mkdir()
    _, record = _fake_attempt(main_root, main, main_task, 1)
    report.check("a 10M main attempt with 11 checkpoints and 10 exact chunks is accepted",
                 not train_ok_problems(record, load_json_strict(attempt_dir(main_root, main_task, 1) / STARTED_FILE),
                                       main, batch_sha256(main), main_task, attempt_dir(main_root, main_task, 1)))
    report.check("the main record ends at 300 updates and 3,000 Adam steps",
                 (record["chunks"][-1]["guard_report"]["n_updates_after"],
                  record["chunks"][-1]["guard_report"]["adam_step_after"]) == (300, 3000))

    spec, root = fresh((task_a, 1, {}), (task_a, 2, {}), (task_d, 1, {}))
    state = scan(spec)
    report.check("two valid attempts for one task are flagged and never auto-picked",
                 state["tasks"][key_a]["status"] == "duplicate_valid_attempts"
                 and state["tasks"][key_a]["accepted_attempt"] is None and not state["training_complete"])

    spec, root = fresh((task_a, 1, {}), (task_a, 2, {}), (task_d, 1, {}))
    ok_path = attempt_dir(root, task_a, 2) / TRAIN_OK_FILE
    ok_path.write_bytes(ok_path.read_bytes()[:40])
    state = scan(spec)
    report.check("a valid attempt next to a damaged one is not accepted: the task is a conflict",
                 state["tasks"][key_a]["status"] == "conflict" and state["tasks"][key_a]["accepted_attempt"] is None
                 and state["tasks"][key_a]["attempts"][1]["status"] == "invalid_conflict")

    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    write_json_exclusive(attempt_dir(root, task_a, 1) / FAILED_FILE,
                         new_failed_record(batch_sha256(spec), task_a, "a01", "RuntimeError", "late"))
    state = scan(spec)
    report.check("train_ok.json and failed.json in one attempt make a conflict",
                 state["tasks"][key_a]["attempts"][0]["status"] == "invalid_conflict"
                 and state["tasks"][key_a]["status"] == "conflict")

    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    before = _snapshot(attempt_dir(root, task_a, 1))
    state = scan(spec)
    report.check("a crash (started.json and ZIPs, no marker, the worker is gone) is incomplete and needs a rerun",
                 state["tasks"][key_a]["attempts"][0]["status"] == "incomplete"
                 and state["tasks"][key_a]["status"] == "needs_rerun"
                 and scheduling_plan(state)["runnable"] == [key_a] and scheduling_plan(state)["may_schedule"])
    with BatchLock(root) as lock:
        fresh_dir = allocate_next_attempt_dir(lock, spec, task_a)
        report.check("resume allocates a02 from step 0 and leaves a01 untouched",
                     fresh_dir.name == "a02" and not list(fresh_dir.iterdir())
                     and _snapshot(attempt_dir(root, task_a, 1)) == before)
        report.rejects("an attempt folder cannot be created twice", fresh_dir.mkdir, errors=(FileExistsError,))
        report.rejects("a02 was reserved a moment ago, so no a03 is allocated next to it",
                       lambda: allocate_next_attempt_dir(lock, spec, task_a), "unknown_in_flight")
        old = time.time() - 2 * RESERVATION_GRACE_SECONDS
        os.utime(fresh_dir, (old, old))
        report.check("once the a02 reservation is old and never started, the next allocation is a03",
                     allocate_next_attempt_dir(lock, spec, task_a).name == "a03")
    state = scan(spec)
    plan = scheduling_plan(state)
    report.check("folders reserved a moment ago without started.json are in flight: never rerun, never ready",
                 state["tasks"][key_a]["status"] == "unknown_in_flight" and key_a not in plan["runnable"]
                 and plan["in_flight"] == {key_a: "unknown_in_flight"} and plan["may_schedule"]
                 and not state["ready_for_eval"] and not state["problems"], f"{state['tasks'][key_a]}")
    old = time.time() - 2 * RESERVATION_GRACE_SECONDS
    for number in (2, 3):
        os.utime(attempt_dir(root, task_a, number), (old, old))
    state = scan(spec)
    plan = scheduling_plan(state)
    report.check("a crash and two old reservations that never started reach the crash limit and block the batch",
                 state["tasks"][key_a]["status"] == "crash_limit" and plan["blocked"] == {key_a: "crash_limit"}
                 and not plan["may_schedule"] and key_a not in plan["runnable"], f"{state['tasks'][key_a]}")
    write_json_exclusive(attempt_dir(root, task_a, 3) / REVIEW_FILE,
                         new_review_record(batch_sha256(spec), task_a, "a03", "the worker could not import torch",
                                           failed_sha256=None, reviewed_utc="2026-12-13T11:00:00Z"))
    state = scan(spec)
    report.check("writing the review changes the reservation folder, so it counts only after the grace period",
                 state["tasks"][key_a]["attempts"][2]["status"] == "unknown_in_flight"
                 and key_a not in scheduling_plan(state)["runnable"], f"{state['tasks'][key_a]}")
    os.utime(attempt_dir(root, task_a, 3), (old, old))
    state = scan(spec)
    report.check("a review of one crash lifts the crash limit and the task may run again",
                 state["tasks"][key_a]["attempts"][2]["status"] == "crashed_reviewed"
                 and state["tasks"][key_a]["status"] == "needs_rerun"
                 and scheduling_plan(state)["runnable"] == [key_a], f"{state['tasks'][key_a]}")
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    write_json_exclusive(attempt_dir(root, task_a, 1) / REVIEW_FILE,
                         new_review_record(batch_sha256(spec), task_a, "a01", "checked",
                                           failed_sha256="0" * 64, reviewed_utc="2026-12-13T11:00:00Z"))
    report.check("a crash review that names a failed.json that does not exist is a conflict",
                 judge(spec, root, task_a)[0] == "invalid_conflict")

    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    ok_path = attempt_dir(root, task_a, 1) / TRAIN_OK_FILE
    ok_path.write_bytes(ok_path.read_bytes()[:40])
    state = scan(spec)
    report.check("a truncated train_ok.json is a conflict, not a crash to rerun",
                 state["tasks"][key_a]["attempts"][0]["status"] == "invalid_conflict"
                 and state["tasks"][key_a]["status"] == "conflict")

    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    failed_dir = attempt_dir(root, task_a, 1)
    write_json_exclusive(failed_dir / FAILED_FILE,
                         new_failed_record(batch_sha256(spec), task_a, "a01", "FloatingPointError", "NaN loss",
                                           pid=4242, host="testhost", failed_utc=FAILED_AT,
                                           last_checkpoint_timesteps=200_000))
    state = scan(spec)
    plan = scheduling_plan(state)
    report.check("a technical failure is failed_needs_review and blocks scheduling",
                 state["tasks"][key_a]["status"] == "failed_needs_review" and key_a in plan["blocked"]
                 and not plan["may_schedule"])
    _fake_attempt(root, spec, task_a, 2)
    state = scan(spec)
    report.check("a valid attempt after an uninvestigated failure is not accepted",
                 state["tasks"][key_a]["status"] == "failed_needs_review"
                 and state["tasks"][key_a]["accepted_attempt"] is None)
    write_json_exclusive(failed_dir / REVIEW_FILE, new_review_record(
        batch_sha256(spec), task_a, "a01", "the NaN came from a test build",
        failed_sha256=record_sha256(failed_dir / FAILED_FILE), reviewed_utc=REVIEWED_AT))
    state = scan(spec)
    report.check("an attempt that started before the failure was reviewed is a conflict, never accepted",
                 state["tasks"][key_a]["status"] == "conflict" and state["tasks"][key_a]["accepted_attempt"] is None
                 and any("before the review" in line for line in state["tasks"][key_a]["attempts"][1]["errors"]))

    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    failed_dir = attempt_dir(root, task_a, 1)
    write_json_exclusive(failed_dir / FAILED_FILE,
                         new_failed_record(batch_sha256(spec), task_a, "a01", "E", "x", failed_utc=FAILED_AT))
    write_json_exclusive(failed_dir / REVIEW_FILE, new_review_record(
        batch_sha256(spec), task_a, "a01", "checked", failed_sha256=record_sha256(failed_dir / FAILED_FILE),
        reviewed_utc=REVIEWED_AT))
    _fake_attempt(root, spec, task_a, 2, run=LATE_RUN)
    state = scan(spec)
    report.check("after review_ok.json the failure is kept and an attempt that started later is accepted",
                 state["tasks"][key_a]["attempts"][0]["status"] == "failed_reviewed"
                 and state["tasks"][key_a]["accepted_attempt"] == "a02" and state["ready_for_eval"],
                 f"{state['tasks'][key_a]}")

    def failure_case(failed_options=None, review_options=None):
        spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
        folder = attempt_dir(root, task_a, 1)
        options = dict(dict(failed_utc=FAILED_AT), **(failed_options or {}))
        write_json_exclusive(folder / FAILED_FILE, new_failed_record(batch_sha256(spec), task_a, "a01", "E", "x",
                                                                     **options))
        if review_options is not None:
            review = dict(dict(failed_sha256=record_sha256(folder / FAILED_FILE), reviewed_utc=REVIEWED_AT,
                               reason="checked"), **review_options)
            write_json_exclusive(folder / REVIEW_FILE, new_review_record(batch_sha256(spec), task_a, "a01", **review))
        return judge(spec, root, task_a)

    for name, failed_options, review_options, needle in [
        ("a review without a reason", None, dict(reason=" "), "reason"),
        ("a review bound to another failed.json", None, dict(failed_sha256="0" * 64), "reviewed the failed.json"),
        ("a review of a crash given to a failure", None, dict(failed_sha256=None), "reviewed the failed.json"),
        ("a review written before the failure", None, dict(reviewed_utc="2026-12-13T10:15:00Z"), "earlier"),
        ("a failure before its own start", dict(failed_utc="2026-12-13T09:00:00Z"), None, "earlier than started_utc"),
        ("a failure at an impossible time", dict(failed_utc="2026-12-13T25:00:00Z"), None, "failed_utc"),
        ("a failure with a negative last checkpoint", dict(last_checkpoint_timesteps=-1), None,
         "last_checkpoint_timesteps"),
        ("a failure with an unscheduled last checkpoint", dict(last_checkpoint_timesteps=150_000), None,
         "last_checkpoint_timesteps"),
        ("a failure whose guard report is text", dict(guard_report="broken"), None, "guard_report"),
        ("a failure whose traceback is a number", dict(traceback=5), None, "traceback"),
    ]:
        status, reasons = failure_case(failed_options, review_options)
        report.check(f"{name} is a conflict", status == "invalid_conflict" and any(needle in line for line in reasons),
                     f"{status}: {reasons}")
    status, _ = failure_case(dict(last_checkpoint_timesteps=None, guard_report=None, traceback="Traceback ..."))
    report.check("a failure with null optional fields and a text traceback is a plain failure", status == "failed")
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    write_json_exclusive(attempt_dir(root, task_a, 1) / FAILED_FILE, {"error": "crash"})
    report.check("a failed.json without its schema is a conflict", judge(spec, root, task_a)[0] == "invalid_conflict")
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    folder = attempt_dir(root, task_a, 1)
    write_json_exclusive(folder / FAILED_FILE, new_failed_record(batch_sha256(spec), task_a, "a01", "E", "x",
                                                                 failed_utc=FAILED_AT))
    write_json_exclusive(folder / REVIEW_FILE, new_review_record(
        batch_sha256(spec), task_a, "a01", "checked", failed_sha256=record_sha256(folder / FAILED_FILE),
        reviewed_utc=REVIEWED_AT))
    state = scan(spec)
    report.check("a reviewed failure with no later attempt needs a rerun",
                 state["tasks"][key_a]["status"] == "needs_rerun" and scheduling_plan(state)["runnable"] == [key_a])

    for name, make, needle in [
        ("a seed folder of no task", lambda r: (r / "s06000").mkdir(), "s06000"),
        ("an arm folder E", lambda r: (r / "s20000000" / "E").mkdir(), "s20000000/E"),
        ("an arm folder of an arm outside the batch", lambda r: (r / "s20000000" / "B").mkdir(), "s20000000/B"),
        ("a stray file in the batch folder", lambda r: (r / "notes.txt").write_bytes(b"x"), "notes.txt"),
        ("an attempt folder a00", lambda r: (r / "s20000000" / "A" / "a00").mkdir(), "a00"),
        ("an attempt folder a100", lambda r: (r / "s20000000" / "A" / "a100").mkdir(), "a100"),
        ("an attempt folder attempt_old", lambda r: (r / "s20000000" / "A" / "attempt_old").mkdir(), "attempt_old"),
        ("a stray file in a task folder", lambda r: (r / "s20000000" / "A" / "x.zip").write_bytes(b"x"), "x.zip"),
    ]:
        spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
        make(root)
        state = scan(spec)
        report.check(f"{name} is reported and blocks the batch",
                     not state["training_complete"] and any(needle in line for line in state["problems"])
                     and not scheduling_plan(state)["may_schedule"], f"{state['problems']}")
    spec, root = fresh((task_a, 1, {}), (task_d, 1, {}))
    (attempt_dir(root, task_a, 1) / "extra.bin").write_bytes(b"x")
    report.check("an unexpected file inside a finished attempt is a conflict",
                 judge(spec, root, task_a)[0] == "invalid_conflict")
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    (attempt_dir(root, task_a, 1) / "progress.csv").write_bytes(b"x\n")
    report.check("the SB3 progress.csv of a crashed attempt is allowed", judge(spec, root, task_a)[0] == "incomplete")
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    (attempt_dir(root, task_a, 1) / "extra.bin").write_bytes(b"x")
    report.check("an unexpected file inside a crashed attempt is a conflict",
                 judge(spec, root, task_a)[0] == "invalid_conflict")
    spec, root = fresh((task_a, 1, {"finish": False}), (task_d, 1, {}))
    write_json_exclusive(attempt_dir(root, task_a, 1) / FAILED_FILE,
                         new_failed_record(batch_sha256(spec), task_a, "a01", "E", "x", failed_utc=FAILED_AT))
    (attempt_dir(root, task_a, 1) / "nested").mkdir()
    report.check("a folder inside a failed attempt is a conflict", judge(spec, root, task_a)[0] == "invalid_conflict")
    report.check("an empty batch is all pending", scan(fresh()[0])["counts"] == {"pending": 2})

    root = write_batch_spec(repo, main)[1]
    for task in main["tasks"]:
        _fake_attempt(root, main, task, 1)
    state = scan(main)
    report.check("40 valid main attempts give training_complete and ready_for_eval, but not ready_for_module6",
                 state["task_count"] == 40 and state["training_complete"] and state["ready_for_eval"]
                 and state["ready_for_module6"] is False, f"{state['problems'][:3]}")
    first = main["tasks"][5]
    shutil.copytree(attempt_dir(root, first, 1), attempt_dir(root, first, 2))
    state = scan(main)
    report.check("an attempt folder copied to a02 among 40 is a conflict (its records name a01) and stops the batch",
                 not state["training_complete"] and state["counts"].get("conflict") == 1)
    _fake_attempt(root, main, first, 3)
    state = scan(main)
    report.check("a second valid attempt of a task among 40 is never picked automatically",
                 state["tasks"][first["key"]]["accepted_attempt"] is None and not state["training_complete"])
    other = dict(copy.deepcopy(main), batch_id="m02")
    other_root = write_batch_spec(repo, other)[1]
    for task in other["tasks"][:4]:
        _fake_attempt(other_root, other, task, 1, raw_start=_h("other start") if task["arm"] == "B" else None)
    state = scan(other)
    report.check("Arms A, B and D of one seed with different raw starts are reported",
                 any("raw step 0" in line for line in state["problems"]), f"{state['problems'][:2]}")
    other = dict(copy.deepcopy(main), batch_id="m03")
    other_root = write_batch_spec(repo, other)[1]
    for task in other["tasks"][:4]:
        _fake_attempt(other_root, other, task, 1, step0=_h("other calibration") if task["arm"] == "D" else None)
    state = scan(other)
    report.check("Arms B and D of one seed with different calibrated step 0 hashes are reported",
                 any("calibrated step 0" in line for line in state["problems"]) and not state["ready_for_eval"],
                 f"{state['problems'][:2]}")
    order = dict(copy.deepcopy(main), batch_id="ord")
    write_batch_spec(repo, order)
    state = loads_json_strict(dumps_json(scan(order)))
    plan = scheduling_plan(state)
    report.check("after a sorted-key JSON round trip the runnable tasks keep the order of batch.json (D C A B)",
                 plan["runnable"][:5] == ["s06000_D", "s06000_C", "s06000_A", "s06000_B", "s07000_D"]
                 and len(plan["runnable"]) == 40, f"{plan['runnable'][:5]}")
    report.rejects("a scan state without a complete task order is refused",
                   lambda: scheduling_plan(dict(state, task_order=state["task_order"][:-1])), "task_order")
    _robustness_tests(report, repo, smoke, fresh, judge, scan)
    _exit_race_tests(report, repo, fresh)
    _eligibility_tests(report, repo, fresh, scan, main)
    return repo


def _exit_race_tests(report, repo, fresh):
    """A worker that publishes its marker and exits while the scan checks its pid is never taken for a crash."""
    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_d, 1)
    folder, record = _fake_attempt(root, spec, task_a, 1, finish=False)
    saved = globals()["_pid_alive"]
    calls = []

    def finish_during_check(pid):
        calls.append(pid)
        if len(calls) == 1:
            write_json_exclusive(folder / TRAIN_OK_FILE, record)
        return False

    globals()["_pid_alive"] = finish_during_check
    try:
        state = scan_batch_state(repo, spec)
    finally:
        globals()["_pid_alive"] = saved
    plan = scheduling_plan(state)
    report.check("a worker that writes train_ok.json and exits during the pid check is completed at the first scan",
                 calls and state["tasks"][task_a["key"]]["status"] == "completed"
                 and task_a["key"] not in plan["runnable"] and plan["may_schedule"] and state["ready_for_eval"],
                 f"{state['tasks'][task_a['key']]}")

    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_d, 1)
    folder, _ = _fake_attempt(root, spec, task_a, 1, finish=False)
    failed = new_failed_record(batch_sha256(spec), task_a, "a01", "FloatingPointError", "NaN loss",
                               failed_utc=FAILED_AT)
    calls.clear()

    def fail_during_check(pid):
        calls.append(pid)
        if len(calls) == 1:
            write_json_exclusive(folder / FAILED_FILE, failed)
        return False

    globals()["_pid_alive"] = fail_during_check
    try:
        state = scan_batch_state(repo, spec)
    finally:
        globals()["_pid_alive"] = saved
    plan = scheduling_plan(state)
    report.check("a worker that writes failed.json and exits during the pid check is failed_needs_review at once",
                 calls and state["tasks"][task_a["key"]]["status"] == "failed_needs_review"
                 and plan["blocked"] == {task_a["key"]: "failed_needs_review"} and not plan["may_schedule"]
                 and plan["runnable"] == [], f"{state['tasks'][task_a['key']]} {plan}")

    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_d, 1)
    folder, _ = _fake_attempt(root, spec, task_a, 1, finish=False)
    calls.clear()

    def keeps_writing(pid):
        calls.append(pid)
        (folder / "worker.log").write_text("line\n" * len(calls))
        return False

    globals()["_pid_alive"] = keeps_writing
    try:
        state = scan_batch_state(repo, spec)
    finally:
        globals()["_pid_alive"] = saved
    report.check("an attempt that changes on every read is unknown_in_flight, never a crash to rerun",
                 len(calls) == CLASSIFY_RETRIES and state["tasks"][task_a["key"]]["status"] == "unknown_in_flight"
                 and task_a["key"] not in scheduling_plan(state)["runnable"], f"{state['tasks'][task_a['key']]}")


def _eligibility_tests(report, repo, fresh, scan, main):
    """allocate_next_attempt_dir gives a new attempt only to a pending task or a crash in an unblocked batch, the
    crash limit cannot be passed by a later valid attempt, a fresh reservation outlives a review, and a blocked
    batch has nothing runnable."""
    spec, root = fresh()
    task_d, task_a = spec["tasks"]

    def failed_attempt(root, spec, task):
        _fake_attempt(root, spec, task, 1, finish=False)
        write_json_exclusive(attempt_dir(root, task, 1) / FAILED_FILE,
                             new_failed_record(batch_sha256(spec), task, "a01", "E", "x", failed_utc=FAILED_AT))

    def truncated(root, spec, task):
        path = _fake_attempt(root, spec, task, 1)[0] / TRAIN_OK_FILE
        path.write_bytes(path.read_bytes()[:40])

    cases = [
        ("completed", lambda r, s, t: _fake_attempt(r, s, t, 1)),
        ("running", lambda r, s, t: _fake_attempt(r, s, t, 1, finish=False, run={"pid": os.getpid()})),
        ("unknown_in_flight", lambda r, s, t: _fake_attempt(r, s, t, 1, finish=False,
                                                            run={"host": "otherhost", "pid": 4242})),
        ("failed_needs_review", failed_attempt),
        ("crash_limit", lambda r, s, t: [_fake_attempt(r, s, t, n, finish=False) for n in (1, 2, 3)]),
        ("conflict", truncated),
        ("unknown_in_flight", lambda r, s, t: attempt_dir(r, t, 1).mkdir(parents=True)),
    ]
    for index, (status, make) in enumerate(cases):
        spec, root = fresh()
        task_d, task_a = spec["tasks"]
        make(root, spec, task_a)
        before = [path.name for path in list_attempts(root, task_a)]
        with BatchLock(root) as lock:
            report.rejects(f"no new attempt is allocated for a task that is {status} (case {index + 1})",
                           lambda: allocate_next_attempt_dir(lock, spec, task_a), status)
        report.check(f"the refused allocation created nothing (case {index + 1})",
                     [path.name for path in list_attempts(root, task_a)] == before)
    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    failed_attempt(root, spec, task_d)
    with BatchLock(root) as lock:
        report.rejects("a pending task gets no new attempt while another task of the batch is blocked",
                       lambda: allocate_next_attempt_dir(lock, spec, task_a), "the batch is blocked")
    plan = scheduling_plan(scan(spec))
    report.check("while may_schedule is false nothing is runnable, not even a pending task",
                 not plan["may_schedule"] and plan["runnable"] == [] and plan["blocked"], f"{plan}")
    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_d, 1)
    with BatchLock(root) as lock:
        report.check("a pending task in an unblocked batch gets a01",
                     allocate_next_attempt_dir(lock, spec, task_a).name == "a01")

    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_d, 1)
    for number in (1, 2, 3):
        _fake_attempt(root, spec, task_a, number, finish=False)
    _fake_attempt(root, spec, task_a, 4)
    state = scan(spec)
    report.check("three crashes that no person reviewed and then a valid a04 make a conflict, not completed",
                 state["tasks"][task_a["key"]]["status"] == "conflict"
                 and state["tasks"][task_a["key"]]["accepted_attempt"] is None and not state["ready_for_eval"]
                 and any("crashes that no person reviewed" in line for line in state["problems"]),
                 f"{state['tasks'][task_a['key']]}")

    spec, root = fresh()
    task_d, task_a = spec["tasks"]
    _fake_attempt(root, spec, task_d, 1)
    folder = attempt_dir(root, task_a, 1)
    folder.mkdir(parents=True)
    write_json_exclusive(folder / REVIEW_FILE, new_review_record(
        batch_sha256(spec), task_a, "a01", "the worker never started", failed_sha256=None, reviewed_utc=REVIEWED_AT))
    status, reasons, _ = classify_attempt(folder, spec, batch_sha256(spec), task_a)
    report.check("a review_ok.json does not release a reservation made a moment ago",
                 status == "unknown_in_flight" and any(REVIEW_FILE in line for line in reasons), f"{status} {reasons}")
    old = time.time() - 2 * RESERVATION_GRACE_SECONDS
    os.utime(folder, (old, old))
    status, _, _ = classify_attempt(folder, spec, batch_sha256(spec), task_a)
    report.check("the same review counts once the reservation is old", status == "crashed_reviewed", status)
    _matched_start_allocation_tests(report, repo, main)


def _matched_start_allocation_tests(report, repo, main):
    """A matched-start conflict between completed arms blocks a new attempt of another arm of the seed, and the
    refused allocation creates nothing."""

    def tree(root):
        return sorted(str(path.relative_to(root)) for path in root.rglob("*"))

    cases = [
        ("m10", "B", {"A": {"raw_start": _h("other start")}}, "raw step 0"),
        ("m11", "A", {"D": {"step0": _h("other calibration")}}, "calibrated step 0"),
    ]
    for batch_id, pending_arm, options, needle in cases:
        spec = dict(copy.deepcopy(main), batch_id=batch_id)
        root = write_batch_spec(repo, spec)[1]
        by_arm = {task["arm"]: task for task in spec["tasks"][:4]}
        for arm in (("A", "D") if pending_arm == "B" else ("B", "D")):
            _fake_attempt(root, spec, by_arm[arm], 1, **options.get(arm, {}))
        state = scan_batch_state(repo, spec)
        pending = by_arm[pending_arm]
        report.check(f"the scan reports the {needle} conflict while {pending['key']} is pending",
                     state["tasks"][pending["key"]]["status"] == "pending"
                     and any(needle in line for line in state["problems"]), f"{state['problems'][:2]}")
        before = tree(root)
        with BatchLock(root) as lock:
            report.rejects(f"{pending['key']} gets no new attempt while the {needle} hashes of the seed differ",
                           lambda: allocate_next_attempt_dir(lock, spec, pending), "the batch is blocked")
        report.check(f"the refused allocation for {pending['key']} created nothing",
                     tree(root) == before and not list_attempts(root, pending))


def _proof_tests(report, repo, main):
    wave = _spec("parallel_proof", batch_id="wave")
    solo = _spec("parallel_proof", batch_id="solo", proof_phase="solo", arms=("D",), max_workers=1)
    wave_root, solo_root = write_batch_spec(repo, wave)[1], write_batch_spec(repo, solo)[1]
    records = {}
    for task in wave["tasks"]:
        records[("wave", task["arm"])] = _fake_attempt(wave_root, wave, task, 1)[1]
    records[("solo", "D")] = _fake_attempt(solo_root, solo, solo["tasks"][0], 1)[1]
    comparison = compare_attempts(records[("wave", "D")], records[("solo", "D")])
    report.check("compare_attempts finds the wave and the solo Arm D identical at all 11 checkpoints",
                 comparison["identical"] and len(comparison["checkpoints"]) == 11 and comparison["grid_quote_equal"]
                 and comparison["rng_equal"]
                 and all(row["param_equal"] and row["adam_equal"] for row in comparison["checkpoints"]))
    changed = copy.deepcopy(records[("solo", "D")])
    changed["checkpoints"][5]["param_hash"] = "0" * 64
    comparison = compare_attempts(records[("wave", "D")], changed)
    report.check("compare_attempts reports a parameter difference at 5M", not comparison["identical"]
                 and comparison["mismatched_steps"] == [5_000_000])
    changed = copy.deepcopy(records[("solo", "D")])
    changed["checkpoints"][3]["adam_hash"] = "0" * 64
    report.check("compare_attempts reports an Adam difference at 3M",
                 compare_attempts(records[("wave", "D")], changed)["mismatched_steps"] == [3_000_000])
    for name, change, field in [
        ("grid quotes", lambda r: r.update(grid_quote_sha256="0" * 64), "grid_quote_equal"),
        ("final market generator states", lambda r: r["rng_fingerprint"].update(market_sha256="0" * 64), "rng_equal"),
        ("final global generator states", lambda r: r["rng_fingerprint"].update(global_sha256="0" * 64),
         "rng_equal")]:
        changed = copy.deepcopy(records[("solo", "D")])
        change(changed)
        comparison = compare_attempts(records[("wave", "D")], changed)
        report.check(f"compare_attempts refuses other {name} although every checkpoint matches",
                     not comparison["identical"] and not comparison[field] and not comparison["mismatched_steps"])
    for name, change, needle in [("host", lambda r: r.update(host="otherlaptop"), "host differs"),
                                 ("runtime", lambda r: r["runtime_fingerprint"].update(version="10.0.26400"),
                                  "runtime_fingerprint differs")]:
        changed = copy.deepcopy(records[("solo", "D")])
        change(changed)
        comparison = compare_attempts(records[("wave", "D")], changed)
        report.check(f"compare_attempts refuses another {name}",
                     not comparison["identical"] and any(needle in line for line in comparison["problems"]))
    report.check("compare_attempts refuses records of different arms",
                 not compare_attempts(records[("wave", "D")], records[("wave", "C")])["identical"])
    report.check("compare_attempts does not crash on a malformed record",
                 compare_attempts(records[("wave", "D")], {"arm": "D"})["identical"] is False)
    qualification = build_parallel_qualification(repo, "wave", "solo")
    wave_state = scan_batch_state(repo, wave)
    report.check("build_parallel_qualification binds the proof batches, the accepted attempts and the final hash",
                 qualification["identical"] and qualification["version"] == 2
                 and qualification["wave_batch_sha256"] == batch_sha256(wave)
                 and qualification["solo_batch_sha256"] == batch_sha256(solo)
                 and qualification["final_param_hash"] == records[("solo", "D")]["final_param_hash"]
                 and qualification["grid_quote_sha256"] == records[("solo", "D")]["grid_quote_sha256"]
                 and qualification["wave_run_id"] == WAVE_ID and qualification["wave_overlap_seconds"] == 7110
                 and all(qualification["wave_attempts"][arm]["train_ok_sha256"]
                         == wave_state["tasks"][task_key(DEV_TRAIN_SEED, arm)]["accepted_sha256"] for arm in ARMS)
                 and len({ref["pid"] for ref in qualification["wave_attempts"].values()}) == 4
                 and not _qualification_problems(qualification), f"{_qualification_problems(qualification)}")
    report.rejects("a proof with the phases swapped is refused",
                   lambda: build_parallel_qualification(repo, "solo", "wave"), "wave batch")
    parallel_main = _spec(batch_id="m04", max_workers=4, parallel_qualification=qualification)
    write_batch_spec(repo, parallel_main)
    report.check("a four-worker main batch passes against the proof batches on disk",
                 verify_parallel_qualification(repo, parallel_main) == qualification)
    for batch_id, forged_record, name in [
        ("m05", dict(qualification, final_param_hash="0" * 64), "a forged final hash"),
        ("m07", dict(qualification, wave_attempts=dict(qualification["wave_attempts"], A=dict(
            qualification["wave_attempts"]["A"], train_ok_sha256="0" * 64))), "a forged accepted wave attempt")]:
        forged = _spec(batch_id=batch_id, max_workers=4, parallel_qualification=forged_record)
        write_batch_spec(repo, forged)
        report.rejects(f"a qualification record with {name} is refused",
                       lambda f=forged: verify_parallel_qualification(repo, f), "does not match")
    for batch_id, field in (("m06", "lf_sha256"), ("m08", "raw_sha256")):
        drift = _good_provenance()
        drift["executable_inputs"]["src/train_worker.py"][field] = "2" * 64
        drifted = _spec(batch_id=batch_id, max_workers=4, parallel_qualification=qualification, provenance=drift)
        write_batch_spec(repo, drifted)
        report.rejects(f"a main batch whose worker differs from the proof in {field} is refused",
                       lambda d=drifted: verify_parallel_qualification(repo, d), "other code")
    solo2 = _spec("parallel_proof", batch_id="solo2", proof_phase="solo", arms=("D",), max_workers=1)
    solo2_root = write_batch_spec(repo, solo2)[1]
    _fake_attempt(solo2_root, solo2, solo2["tasks"][0], 1, variant="moved")
    report.rejects("a solo run that ends with other parameters fails the proof",
                   lambda: build_parallel_qualification(repo, "wave", "solo2"), "differ at the steps")
    solo3 = _spec("parallel_proof", batch_id="solo3", proof_phase="solo", arms=("D",), max_workers=1)
    write_batch_spec(repo, solo3)
    report.rejects("an unfinished solo run fails the proof",
                   lambda: build_parallel_qualification(repo, "wave", "solo3"), "not complete")

    def serial_window(index, started=None, finished=None):
        hour = 1 + 2 * index
        return {"finished_utc": finished or f"2026-12-13T{hour + 1:02d}:00:00Z",
                "started_utc": started or f"2026-12-13T{hour:02d}:00:00Z",
                "train_finished_utc": f"2026-12-13T{hour:02d}:59:00Z",
                "train_started_utc": f"2026-12-13T{hour:02d}:00:30Z"}

    def wave_batch(batch_id, runs, extra=None):
        spec = _spec("parallel_proof", batch_id=batch_id)
        root = write_batch_spec(repo, spec)[1]
        for task in spec["tasks"]:
            if extra and task["arm"] == "D":
                extra(root, spec, task)
            else:
                _fake_attempt(root, spec, task, 1, run=runs.get(task["arm"]))
        return batch_id

    def rerun_alone(root, spec, task):
        _fake_attempt(root, spec, task, 1, finish=False)
        _fake_attempt(root, spec, task, 2, run={"finished_utc": "2026-12-13T12:31:00Z",
                                                "started_utc": "2026-12-13T12:00:00Z",
                                                "train_finished_utc": "2026-12-13T12:30:00Z",
                                                "train_started_utc": "2026-12-13T12:00:10Z", "wave_run_id": "cd" * 16})

    for name, batch_id, runs, extra, needle in [
        ("four runs one after another", "wave2", {arm: serial_window(i) for i, arm in enumerate(ARMS)}, None,
         "never trained at the same time"),
        ("four wave arms with one pid", "wave3", {arm: {"pid": 777} for arm in ARMS}, None, "four distinct"),
        ("wave runs that overlap only in start-up and reload, not in training", "wave4",
         {arm: serial_window(i, "2026-12-13T01:00:00Z", "2026-12-13T09:00:00Z") for i, arm in enumerate(ARMS)}, None,
         "never trained at the same time"),
        ("a wave whose Arm D was rerun alone with another wave_run_id", "wave5", {}, rerun_alone,
         "share one wave_run_id"),
        ("four runs that train together for only one second", "wave6", {
            arm: {"finished_utc": "2026-12-13T08:30:00Z", "started_utc": "2026-12-13T00:59:00Z",
                  "train_finished_utc": f"2026-12-13T{end}Z", "train_started_utc": f"2026-12-13T{start}Z"}
            for arm, start, end in (("A", "01:00:00", "05:00:00"), ("B", "02:00:00", "06:00:00"),
                                    ("C", "03:00:00", "07:00:00"), ("D", "04:59:59", "08:00:00"))}, None,
         "together for only 1 s"),
    ]:
        wave_batch(batch_id, runs, extra)
        report.rejects(f"a proof of {name} is refused",
                       lambda b=batch_id: build_parallel_qualification(repo, b, "solo"), needle)
    for batch_id, options, needle in [
        ("solo4", dict(run={"started_utc": "2026-12-13T10:59:00Z", "train_started_utc": "2026-12-13T11:00:00Z"}),
         "before every wave attempt"),
        ("solo5", dict(tweak=lambda r: r["runtime_fingerprint"].update(version="10.0.26400")), "different runtimes"),
        ("solo6", dict(run={"host": "otherlaptop"}), "different hosts"),
        ("solo7", dict(run={"started_utc": "2026-12-13T12:00:00Z", "train_started_utc": "2026-12-13T12:00:30Z"}),
         "reload included"),
        ("solo8", dict(run={"started_utc": "2026-12-13T11:59:30Z", "train_started_utc": "2026-12-13T12:00:30Z"}),
         "reload included"),
    ]:
        spec = _spec("parallel_proof", batch_id=batch_id, proof_phase="solo", arms=("D",), max_workers=1)
        root = write_batch_spec(repo, spec)[1]
        _fake_attempt(root, spec, spec["tasks"][0], 1, **options)
        report.rejects(f"a solo run of {batch_id} is refused ({needle})",
                       lambda b=batch_id: build_parallel_qualification(repo, "wave", b), needle)
    spec = _spec("parallel_proof", batch_id="solo9", proof_phase="solo", arms=("D",), max_workers=1)
    root = write_batch_spec(repo, spec)[1]
    _fake_attempt(root, spec, spec["tasks"][0], 1, run={"started_utc": "2026-12-13T12:00:01Z",
                                                        "train_started_utc": "2026-12-13T12:00:30Z"})
    report.check("a solo run that starts one second after the last wave finished_utc passes",
                 build_parallel_qualification(repo, "wave", "solo9")["identical"])
    _host_tests(report, repo, parallel_main, qualification)


def _host_tests(report, repo, parallel_main, qualification):
    """A parallel proof authorises parallel training only on the machine where it ran."""
    wave = _spec("parallel_proof", batch_id="wavex")
    solo = _spec("parallel_proof", batch_id="solox", proof_phase="solo", arms=("D",), max_workers=1)
    wave_root, solo_root = write_batch_spec(repo, wave)[1], write_batch_spec(repo, solo)[1]
    for task in wave["tasks"]:
        _fake_attempt(wave_root, wave, task, 1, run={"host": "otherlaptop"})
    _fake_attempt(solo_root, solo, solo["tasks"][0], 1, run={"host": "otherlaptop"})
    away = build_parallel_qualification(repo, "wavex", "solox")
    away_main = _spec(batch_id="m09", max_workers=4, parallel_qualification=away)
    write_batch_spec(repo, away_main)
    report.check("a valid proof from another machine can still be rebuilt and read",
                 away["host"] == "otherlaptop" and verify_parallel_qualification(repo, away_main) == away)
    saved = globals()["_live_problems"]

    def unchanged_checkout(repo_root, batch_spec, **options):
        live = {"git_checked": True, "head_commit": "3" * 40, "mbt_gym_checked": True}
        return batch_sha256(batch_spec), live, []

    globals()["_live_problems"] = unchanged_checkout
    try:
        here = verify_against_batch(repo, parallel_main)
        report.check("a proof from this machine authorises the four-worker main batch",
                     here["parallel_qualification"] == qualification and here["production_verified"] is True)
        report.rejects("a proof from another machine does not authorise parallel training on this one",
                       lambda: verify_against_batch(repo, away_main), "not on this machine")
        offline = inspect_batch_offline(repo, away_main)
        report.check("inspect_batch_offline still reads the batch with the proof of another machine",
                     offline["unchanged"] and offline["production_authorised"] is False)
    finally:
        globals()["_live_problems"] = saved


def run_self_tests(repo_root=None, import_check=True):
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[1]
    report = _Report()
    saved = dict(os.environ)
    os.environ.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
                       "GIT_AUTHOR_EMAIL": "t@example.org", "GIT_COMMITTER_NAME": "t",
                       "GIT_COMMITTER_EMAIL": "t@example.org"})
    try:
        raw = (root / RECEIPT_REL_PATH).read_bytes()
        with tempfile.TemporaryDirectory(prefix="run_ledger_test_") as name:
            base = Path(name)
            _guard_contract_tests(report, root, import_check)
            _real_receipt_tests(report, raw)
            _path_tests(report)
            _helper_tests(report)
            _repo_tests(report, base / "git", raw)
            main_spec = _batch_tests(report, base / "batch")
            _io_tests(report, base / "io")
            _lock_tests(report, base / "lock")
            repo = _attempt_tests(report, base / "attempts", main_spec)
            _flight_tests(report, repo)
            _tree_tests(report, repo, main_spec)
            _proof_tests(report, repo, main_spec)
            _parity_tests(report, repo, main_spec)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    print(f"\n{report.passed} passed, {len(report.failed)} failed")
    for name in report.failed:
        print("FAILED: " + name)
    return not report.failed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run ledger of the four-arm training: self-tests and checkout "
                                                 "verification.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--self-test", action="store_true", help="run the built-in unit and fault-injection tests")
    action.add_argument("--verify", metavar="REPO", help="verify the receipt, frozen files and git state of a checkout")
    parser.add_argument("--strict-raw", action="store_true", help="with --verify: also match the raw SHA-256")
    parser.add_argument("--no-git", action="store_true", help="with --verify: skip the git and mbt_gym checks")
    parser.add_argument("--inputs", nargs="*", default=[], metavar="PATH",
                        help="with --verify: executable inputs to hash, such as " + " ".join(MODULE5_INPUTS))
    parser.add_argument("--no-import-check", action="store_true",
                        help="with --self-test: skip importing the real GuardReport in a separate process")
    arguments = parser.parse_args(argv)
    if arguments.self_test:
        return 0 if run_self_tests(import_check=not arguments.no_import_check) else 1
    if arguments.verify:
        try:
            found = verify_repo_and_receipt(arguments.verify, check_git=not arguments.no_git,
                                            check_mbt_gym=not arguments.no_git, executable_inputs=arguments.inputs,
                                            strict_raw_hashes=arguments.strict_raw)
        except VerificationError as error:
            print("NOT VERIFIED:\n" + str(error))
            return 1
        print(dumps_json(found), end="")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
