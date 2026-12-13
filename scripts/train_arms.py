"""Orchestrator of the Stage 3 training batches. Run it from the repository root with -B:

    python -B scripts/train_arms.py freeze --mode parity --batch-id p01
    python -B scripts/train_arms.py run --mode parity --batch-id p01
    python -B scripts/train_arms.py check-parity --batch-id p01
    python -B scripts/train_arms.py freeze --mode smoke --batch-id k10 --arms A D --total 1000000 --chunk 100000
    python -B scripts/train_arms.py freeze --mode smoke --batch-id k11 --arms A D --total 1000000 --chunk 1000000
    python -B scripts/train_arms.py run --mode smoke --batch-id k10
    python -B scripts/train_arms.py run --mode smoke --batch-id k11
    python -B scripts/train_arms.py check-chunks --one-chunk k11 --chunked k10
    python -B scripts/train_arms.py freeze --mode parallel_proof --phase wave --batch-id w01 --parity-batch p01
    python -B scripts/train_arms.py freeze --mode parallel_proof --phase solo --batch-id d01 --parity-batch p01
    python -B scripts/train_arms.py prove --wave-batch w01 --solo-batch d01
    python -B scripts/train_arms.py freeze --mode main --batch-id b01 --workers 4 --wave-batch w01 --solo-batch d01 \
        --parity-batch p01
    python -B scripts/train_arms.py run --mode main --batch-id b01
    python -B scripts/train_arms.py status --mode main --batch-id b01
    python -B scripts/train_arms.py --self-test

freeze writes batch.json once, after verify_repo_and_receipt and after checking that .gitattributes keeps
results/raw/** as raw bytes. The parity batch is frozen first: its freeze records the no-extension decision
time, and a main or parallel_proof batch reuses the time of the parity batch it names. A main or parallel_proof
batch also needs a passed parity batch that was frozen with every check and ran the same code (seed scripts
included); it is recorded as the parent_batch_id of the batch and checked again on every run. Use a new batch
id for every batch. run holds the batch lock for the whole batch. Right before each allocation it reaps the
workers that have exited, scans the batch with full ZIP hashes and asks scheduling_plan (fresh_plan); it starts
a task only if no worker exited with an error, may_schedule is true, nothing is in flight from another process,
the task is in runnable and a slot is free. allocate_next_attempt_dir checks the task once more. A full scan
hashes every ZIP of the batch, so it takes longer as the batch grows. Each worker is a fresh process
"python -B -m src.train_worker" with one thread and no PYTHONPATH. A worker that exits with an error stops new
starts; the running workers finish, and the batch waits for a person (failed.json needs review_ok.json).
If the orchestrator itself fails, it starts nothing more and waits for its workers before it lets go of the lock;
Ctrl+C ends its workers together with their reload processes. If a failure cannot be recorded or a worker does not
end, batch.lock stays, so nothing runs until a person has checked.

A parallel_proof batch only runs through prove: the wave batch starts A, B, C and D of seed 20,000,000 together
with one wave run id, all four must exit, then the solo batch runs Arm D alone from the next UTC second on, and
the two Arm D runs are compared with build_parallel_qualification. The two batches must be unused. A main batch with
4 workers can only be frozen after that.

Only one orchestrator runs on the checkout at a time: run and prove refuse to start while another batch.lock
exists. Nothing here imports numpy, torch or mbt_gym, and no return of any run is printed. Before a long batch:
plug in the laptop and set the lid action to "Do nothing"; while run or prove is active the orchestrator asks
Windows not to sleep.
"""

import argparse
import copy
import os
import platform
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # As a script, Python puts scripts/ first on sys.path; src.run_ledger must come from the repository root.
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True

import src.run_ledger as ledger  # noqa: E402
from src.train_worker import (EXIT_CHECK_BY_HAND, EXIT_NO_MARKER, LOCK_TOKEN_VARIABLE, SEED_SOURCES,  # noqa: E402
                              marker_state, seed_source_problems, verify_live)

GITATTRIBUTES_LINE = "results/raw/** -text"
# What the fields of train_ok.json must share between a run in one chunk and the same run in several chunks.
CHUNK_FIELDS = ("final_adam_hash", "final_param_hash", "grid_quote_sha256", "host", "raw_step0_hash",
                "rng_fingerprint", "runtime_fingerprint", "step0_hash", "total_timesteps")
CHUNK_COUNTS = ("adam_step_after", "n_updates_after", "timesteps_after")
POLL_SECONDS = 5.0
# How long a scan may see a conflict on a task whose own worker is still publishing before it counts as real.
TRANSIENT_SECONDS = 60.0
STOP_SECONDS = 30.0
WAVE_BROKEN = "the wave could not start all its arms together, so the started ones are stopped"


def say(text):
    """A console line. A console that cannot be written never stops the orchestrator or its cleanup."""
    try:
        print(f"[{ledger.utc_now()}] {text}", flush=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------------------------
# Freezing a batch

def _git_output(root, *arguments):
    """git through the ledger: GIT_OPTIONAL_LOCKS=0, literal paths, English messages and the one safe.directory
    retry. Returns (exit code, stdout)."""
    code, out, _ = ledger._git(root, list(arguments))
    return code, out.strip()


def gitattributes_problems(root=ROOT, check_git=True):
    """results/raw/** must be stored as raw bytes before the first batch.json is frozen, so a clone with
    core.autocrlf never changes a record or a ZIP. With git the file must also be committed, unchanged, and
    really apply to a batch.json path of every mode, with no clean or smudge filter."""
    path = Path(root) / ".gitattributes"
    if not path.is_file():
        return [f"{path} is missing; it needs the line {GITATTRIBUTES_LINE!r}"]
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    if GITATTRIBUTES_LINE not in lines:
        return [f"{path} has no line {GITATTRIBUTES_LINE!r}"]
    if not check_git:
        return []
    found = []
    state = ledger.git_state(root, [".gitattributes"])
    if state["status"] != "ok" or not state["clean"]:
        found.append(f".gitattributes is not committed and clean: {state['reason'] or state['dirty']}")
    for folder in sorted({mode.root_rel for mode in ledger.MODES.values()}):
        name = f"{folder}/b01/{ledger.BATCH_FILE}"
        code, text = _git_output(root, "check-attr", "text", "filter", "--", name)
        if code != 0 or text.splitlines() != [f"{name}: text: unset", f"{name}: filter: unspecified"]:
            found.append(f"git does not keep {folder} files as raw bytes: {text!r}")
    return found


def seed_source_hashes(root=ROOT):
    """SHA-256 of the two seed scripts, printed at freeze for the notebook."""
    return {name: ledger.sha256_file_raw(Path(root) / name) if (Path(root) / name).is_file() else None
            for name in SEED_SOURCES}


def drift_problems(root, label, first, second):
    """_code_drift_problems of the ledger, plus the two seed scripts: with git at the commits of the two batches
    they must be the same (git diff-tree), as the worker checks them against its own commit."""
    found = ledger._code_drift_problems(label, first, second)
    commits = (first["provenance"]["head_commit"], second["provenance"]["head_commit"])
    if None not in commits and commits[0] != commits[1]:
        code, _, err = ledger._git(root, ["diff-tree", "-r", "--quiet", *commits, "--", *SEED_SOURCES])
        if code != 0:
            found.append(f"{label}: the seed scripts differ" if code == 1 else
                         f"{label}: git could not compare the seed scripts: {err.strip()[:200]}")
    return found


def parity_evidence_problems(root, parity_batch, provenance, pins=ledger.PINS):
    """A main or parallel_proof batch needs a passed driver parity run (verify_parity_batch: the three laptop
    hashes of the gate) whose batch was frozen with git, mbt_gym and strict raw hashes, and which ran exactly the
    frozen files and Module 5 code of the new batch. Returns the problems, or []."""
    if not parity_batch:
        return ["a main or parallel_proof batch needs --parity-batch: a passed parity batch frozen with every check"]
    try:
        spec, _, _ = ledger.load_batch_spec(root, "parity", parity_batch, pins=pins)
        frozen = spec["provenance"]
        if not (frozen["git_checked"] and frozen["mbt_gym_checked"] and frozen["strict_raw_hashes"]):
            return [f"the parity batch {parity_batch} was frozen without git, mbt_gym or strict raw hashes, so it "
                    f"cannot authorise this batch; freeze and run a parity batch with every check"]
        found = drift_problems(root, f"the parity batch {parity_batch} ran other code than this batch", spec,
                               {"provenance": provenance})
        if not found:
            ledger.verify_parity_batch(root, spec, pins=pins)
        return found
    except ledger.VerificationError as error:
        return [f"parity batch {parity_batch}: {line}" for line in error.problems]


def batch_shape(mode, *, phase=None, arms=None, total=None, chunk=None, workers=None):
    """Seeds, arms, budget and workers of a mode. Only a smoke batch takes its arms and budget from the command
    line, and only smoke and main take --workers. A value given to a mode that does not take it is refused, never
    ignored, and an explicit 0 goes on to the ledger, which refuses it."""
    if phase is not None and mode != "parallel_proof":
        raise ledger.VerificationError(f"{mode} mode takes no --phase")
    if mode == "smoke":
        return {"seeds": (ledger.DEV_TRAIN_SEED,), "arms": tuple(ledger.ARMS if arms is None else arms),
                "total": 2 * ledger.ROLLOUT_STEPS if total is None else total,
                "chunk": ledger.ROLLOUT_STEPS if chunk is None else chunk, "workers": 1 if workers is None else workers}
    if arms is not None or total is not None or chunk is not None:
        raise ledger.VerificationError(f"{mode} mode takes no --arms, --total or --chunk")
    if mode in ("parity", "parallel_proof") and workers is not None:
        raise ledger.VerificationError(f"{mode} mode takes no --workers: it has one fixed number of workers")
    if mode == "parity":
        return {"seeds": (ledger.PARITY_SEED,), "arms": ("A",), "total": ledger.PARITY_TIMESTEPS,
                "chunk": ledger.PARITY_TIMESTEPS, "workers": 1}
    if mode == "parallel_proof":
        if phase not in ledger.PROOF_PHASES:
            raise ledger.VerificationError(f"a parallel_proof batch needs --phase {' or '.join(ledger.PROOF_PHASES)}")
        wave = phase == "wave"
        return {"seeds": (ledger.DEV_TRAIN_SEED,), "arms": ledger.ARMS if wave else ("D",),
                "total": ledger.MAIN_TOTAL_TIMESTEPS, "chunk": ledger.MAIN_CHUNK_TIMESTEPS,
                "workers": ledger.MAX_WORKERS if wave else 1}
    if mode == "main":
        return {"seeds": ledger.MAIN_SEEDS, "arms": ledger.ARMS, "total": ledger.MAIN_TOTAL_TIMESTEPS,
                "chunk": ledger.MAIN_CHUNK_TIMESTEPS, "workers": 1 if workers is None else workers}
    raise ledger.VerificationError(f"unknown mode {mode!r}")


def decided_utc_problem(decided_utc):
    """--decided-utc is when the no-extension decision was recorded: a UTC time that is not in the future."""
    if decided_utc is None:
        return None
    if not ledger._is_utc(decided_utc):
        return f"--decided-utc {decided_utc!r} is not a UTC time such as 2026-12-13T09:00:00Z"
    if decided_utc > ledger.utc_now():
        return f"--decided-utc {decided_utc} lies in the future"
    return None


def freeze_batch(mode, batch_id, *, phase=None, arms=None, total=None, chunk=None, workers=None, wave_batch=None,
                 solo_batch=None, parent=None, parity_batch=None, check_git=True, strict_raw=True, decided_utc=None,
                 pins=ledger.PINS, root=ROOT):
    """Verifies the checkout and writes batch.json. Returns (spec, its SHA-256, the batch root)."""
    production = mode in ("main", "parallel_proof")
    problem = decided_utc_problem(decided_utc)
    if problem:
        raise ledger.VerificationError(problem)
    if production and not (check_git and strict_raw):
        raise ledger.VerificationError(f"a {mode} batch is always frozen with git, mbt_gym and raw hashes checked")
    if production and parent is not None:
        raise ledger.VerificationError(f"the parent of a {mode} batch is its parity batch; use --parity-batch")
    if not production and parity_batch is not None:
        raise ledger.VerificationError("--parity-batch only goes with a main or parallel_proof batch")
    if production and not parity_batch:
        raise ledger.VerificationError(parity_evidence_problems(root, parity_batch, None, pins))
    shape = batch_shape(mode, phase=phase, arms=arms, total=total, chunk=chunk, workers=workers)
    problems = gitattributes_problems(root, check_git)
    if problems:
        raise ledger.VerificationError(problems)
    provenance = ledger.verify_repo_and_receipt(root, check_git=check_git, check_mbt_gym=check_git,
                                                executable_inputs=list(ledger.REQUIRED_MAIN_INPUTS),
                                                strict_raw_hashes=strict_raw, pins=pins)
    if check_git:
        problems = seed_source_problems(root, provenance["head_commit"])
        if problems:
            raise ledger.VerificationError(problems)
    if production:
        problems = parity_evidence_problems(root, parity_batch, provenance, pins)
        if problems:
            raise ledger.VerificationError(problems)
        parent = parity_batch
        # The no-extension decision time is recorded when the parity batch is frozen, before any Stage 3 return,
        # and a main or parallel_proof batch reuses the time of the parity batch it names.
        recorded = ledger.load_batch_spec(root, "parity", parity_batch, pins=pins)[0]["extension_decision"]
        if decided_utc not in (None, recorded["recorded_utc"]):
            raise ledger.VerificationError(f"the decision time of the parity batch {parity_batch} is "
                                           f"{recorded['recorded_utc']}; a {mode} batch reuses that time")
        decided_utc = recorded["recorded_utc"]
    qualification = None
    if mode == "main" and shape["workers"] > 1:
        if not (wave_batch and solo_batch):
            raise ledger.VerificationError("a main batch with more than one worker needs --wave-batch and "
                                           "--solo-batch of a passed parallel proof")
        qualification = ledger.build_parallel_qualification(root, wave_batch, solo_batch, pins=pins)
        if qualification["host"] != platform.node():
            raise ledger.VerificationError(f"the parallel proof ran on {qualification['host']!r}, not here")
    elif wave_batch or solo_batch:
        raise ledger.VerificationError("--wave-batch and --solo-batch only go with a main batch of several workers")
    spec = ledger.build_batch_spec(
        batch_id=batch_id, mode=mode, seeds=shape["seeds"], arms=shape["arms"], total_timesteps=shape["total"],
        chunk_timesteps=shape["chunk"], max_workers=shape["workers"],
        extension_decision=ledger.no_extension_decision(decided_utc), provenance=provenance,
        parent_batch_id=parent, proof_phase=phase if mode == "parallel_proof" else None,
        parallel_qualification=qualification, pins=pins)
    if qualification is not None:
        # The proof must have run the code of this batch; checked before the batch.json that cannot be replaced.
        ledger.verify_parallel_qualification(root, spec, pins=pins)
    sha, batch_root = ledger.write_batch_spec(root, spec, pins=pins)
    return spec, sha, batch_root


# ---------------------------------------------------------------------------------------------------------------
# Running a batch

def verify_for_run(spec, pins=ledger.PINS, root=ROOT):
    """verify_live, the check of the worker (verify_against_batch and, with git, the seed scripts); then
    .gitattributes and, for main and parallel_proof, the parity batch once more."""
    provenance = spec["provenance"]
    live = verify_live(spec, pins, root)
    problems = gitattributes_problems(root, provenance["git_checked"])
    if spec["mode"] in ("main", "parallel_proof"):
        problems += parity_evidence_problems(root, spec["parent_batch_id"], provenance, pins)
    if problems:
        raise ledger.VerificationError(problems)
    return live


def other_lock_problems(root, batch_root):
    """One orchestrator at a time on this checkout, so the solo run of a proof really runs alone and two batches
    never share the laptop: no batch.lock may exist in any other batch folder. Only a mode folder or a lock that
    clearly does not exist counts as empty; a folder that cannot be listed, an entry that cannot be checked, a link
    or a lock that marker_state cannot tell is a problem. (Path.glob would end quietly on an access error.)"""
    found, own = [], os.path.realpath(batch_root)
    for mode in ledger.MODES.values():
        folder = Path(root) / mode.root_rel
        try:
            names = sorted(entry.name for entry in os.scandir(folder))
        except FileNotFoundError:
            continue
        except OSError as error:
            found.append(f"the batch folders under {mode.root_rel} cannot be listed: {error!r}")
            continue
        for name in names:
            path = folder / name
            if ledger._same_path(os.path.realpath(path), own):
                continue
            try:
                mode_bits = os.lstat(path).st_mode
            except OSError as error:
                found.append(f"{path} cannot be checked: {error!r}")
                continue
            if stat.S_ISREG(mode_bits):
                continue
            problem = None if stat.S_ISDIR(mode_bits) else f"{path} is a link or not a plain folder"
            problem = problem or ledger._inside_problem(root, f"{mode.root_rel}/{name}")
            lock_state = None if problem else marker_state(path, ledger.LOCK_FILE)
            if problem or lock_state == "unknown":
                found.append(problem or f"{path / ledger.LOCK_FILE} cannot be checked")
            elif lock_state == "present":
                found.append(f"{path / ledger.LOCK_FILE} exists: another orchestrator runs, or a dead one left its "
                             f"lock (see remove_stale_lock); only one orchestrator may run at a time")
    return found


def is_wave(spec):
    return spec["mode"] == "parallel_proof" and spec["proof_phase"] == "wave"


def wave_start_problem(spec, state, plan):
    """A wave starts once, with all four arms at the same time: every task must be pending (no attempt at all),
    nothing may be blocked and the batch must have one slot per task."""
    keys = [task["key"] for task in spec["tasks"]]
    statuses = {key: state["tasks"][key]["status"] for key in keys}
    if spec["max_workers"] != len(keys) or set(statuses.values()) != {"pending"} or plan["runnable"] != keys \
            or not plan["may_schedule"]:
        return (f"the wave {spec['batch_id']} can only start once, with all {len(keys)} tasks pending; it has "
                f"{statuses}. Freeze a new wave batch and a new solo batch.")
    return None


def proof_fresh_problems(batch_root, spec):
    """A batch of the parallel proof runs once: it may not have any attempt folder before prove starts it."""
    used = [f"{task['key']}/{path.name}" for task in spec["tasks"] for path in ledger.list_attempts(batch_root, task)]
    if used:
        return [f"the {spec['proof_phase']} batch {spec['batch_id']} already has attempts {used}; a proof runs "
                f"once, so freeze a new wave batch and a new solo batch"]
    return []


def decide(plan, running, max_workers):
    """(tasks to start now, reason to stop starting, reason to look again soon). running holds the task keys of
    the workers this orchestrator started and that still run. A task in flight that none of them runs (a young
    reservation of another orchestrator, a worker of another process or machine) stops new starts until a person
    has looked at it; it is never taken over. A blocked task whose own worker still runs may be a train_ok.json
    in the middle of being published, so it only asks for another look; any other block stops new starts."""
    if not plan["may_schedule"]:
        blocked = set(plan["blocked"])
        tasks = {line.split(":", 1)[0] for line in plan["problems"]}
        if blocked and blocked <= set(running) and tasks <= set(running):
            return [], None, f"tasks {sorted(blocked)} are being published"
        return [], f"the batch is blocked: {plan['blocked']} {plan['problems'][:3]}", None
    foreign = sorted(key for key in plan["in_flight"] if key not in running)
    if foreign:
        return [], (f"tasks {foreign} look in flight, but no worker of this orchestrator runs them (a reservation "
                    f"younger than {ledger.RESERVATION_GRACE_SECONDS} s or a process elsewhere); check them by "
                    f"hand"), None
    free = max_workers - len(running)
    start = [key for key in plan["runnable"] if key not in running][:max(free, 0)]
    return start, None, None


def popen_options():
    """Ctrl+C in the console must not reach the workers. On Windows each worker gets its own process group,
    elsewhere its own session, so its process group holds the worker and its reload process."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def worker_command_for(spec, task, attempt, wave_run_id, python=None):
    arguments = ["--mode", spec["mode"], "--batch-id", spec["batch_id"], "--task", task["key"], "--attempt", attempt]
    if wave_run_id is not None:
        arguments += ["--wave-run-id", wave_run_id]
    return ledger.worker_command(python or sys.executable, *arguments)


class Worker:
    def __init__(self, key, folder, process, log):
        self.key, self.folder, self.process, self.log = key, folder, process, log


def start_worker(lock, spec, task, wave_run_id, command_for, root, pins, workers):
    """Allocates the next attempt folder under the lock and starts its worker with the token of the lock. The
    process goes into workers right after Popen, before anything else can fail."""
    folder = ledger.allocate_next_attempt_dir(lock, spec, task, pins=pins)
    log = open(folder / "worker.log", "ab")
    try:
        environment = dict(ledger.worker_environment(), **{LOCK_TOKEN_VARIABLE: lock.record["token"]})
        process = subprocess.Popen(command_for(spec, task, folder.name, wave_run_id), cwd=str(root), env=environment,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **popen_options())
    except BaseException:
        log.close()
        raise
    workers[task["key"]] = Worker(task["key"], folder, process, log)
    say(f"started {task['key']} {folder.name} (pid {process.pid})")


def record_lost_failure(spec, key, folder, code):
    """A worker that exits with EXIT_NO_MARKER or EXIT_CHECK_BY_HAND knew that it had failed but could not leave
    failed.json. Settled without a write only if started.json is a plain file and exactly one terminal marker
    is clearly there. If started.json is clearly there and the two terminal markers are clearly absent, the
    orchestrator writes failed.json for it, so the attempt waits for a review instead of reading as a crash that
    may run again. Returns (line for the report or None, settled). Every other case (a marker that cannot be told,
    no started.json, two terminal markers, a failed write) is not settled: then the batch lock stays."""
    label = f"{key} {folder.name} (exit code {code})"
    states = {name: marker_state(folder, name) for name in (ledger.STARTED_FILE, ledger.TRAIN_OK_FILE,
                                                            ledger.FAILED_FILE)}
    markers = (states[ledger.TRAIN_OK_FILE], states[ledger.FAILED_FILE])
    if "unknown" in states.values():
        return f"the markers of {label} cannot be told ({states}); check it by hand", False
    if states[ledger.STARTED_FILE] == "absent":
        return f"{label} has no started.json, which a worker exiting with this code always writes", False
    if markers == ("present", "present"):
        return f"{label} has train_ok.json and failed.json; check it by hand", False
    if markers != ("absent", "absent"):
        return None, True
    task = next(item for item in spec["tasks"] if item["key"] == key)
    try:
        started = ledger.load_json_strict(folder / ledger.STARTED_FILE)
        record = ledger.new_failed_record(ledger.batch_sha256(spec), task, folder.name, "WorkerExit",
                                          f"the worker exited with code {code} and left no marker; see worker.log",
                                          pid=started.get("pid"))
        ledger.write_json_exclusive(folder / ledger.FAILED_FILE, record)
    except ledger.TempNameLeftError as error:
        try:
            os.remove(error.temp)
        except OSError:
            return f"wrote failed.json for {label}, but its temp name {error.temp.name} stays; remove it", True
    except (OSError, ValueError, AttributeError, ledger.VerificationError) as error:
        return f"failed.json for {key} {folder.name} could not be written ({error}); check it by hand", False
    return f"wrote failed.json for {key} {folder.name} after exit code {code}; it needs a review", True


def collect(worker, code, spec, halted, keep):
    """The one place where an exited worker is handled: a known failure (exit 4 or 5) is recorded first, then the
    log is closed and the exit reported. A non-zero exit stops new starts. Never raises an Exception."""
    line, settled = None, True
    if code in (EXIT_NO_MARKER, EXIT_CHECK_BY_HAND):
        try:
            line, settled = record_lost_failure(spec, worker.key, worker.folder, code)
        except Exception as error:
            line, settled = f"{worker.key} {worker.folder.name} could not be checked ({error!r})", False
    if code != 0:
        halted.append(f"the worker of {worker.key} {worker.folder.name} exited with code {code}; see its worker.log")
    if line:
        halted.append(line)
    if not settled:
        keep.append(line)
    try:
        worker.log.close()
    except Exception:
        pass
    say(f"{worker.key} {worker.folder.name} exited with code {code}" + (f"; {line}" if line else ""))


def reap(workers, spec, halted, keep):
    """Collects every worker that has exited and returns their exit codes. A worker leaves workers only after
    collect has recorded its failure or put it into keep, so a collect cut off by Ctrl+C runs again later."""
    codes = []
    for key, worker in list(workers.items()):
        code = worker.process.poll()
        if code is not None:
            collect(worker, code, spec, halted, keep)
            del workers[key]
            codes.append(code)
    return codes


def _end_tree(process, force):
    """Ends a worker together with the reload process it may have started: taskkill /T /F on Windows (terminate
    alone would leave the reload child; /F is needed for a worker without a window, so Windows has no soft first
    step), SIGTERM and then SIGKILL to the process group of the worker elsewhere. Returns None, or why the reload
    process may still run."""
    if process.poll() is not None:
        return None
    problem = None
    try:
        if os.name == "nt":
            done = subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, timeout=60)
            # 128 means "not found": fine only if the worker has really exited. Any other non-zero code leaves the
            # state of the tree unknown.
            if done.returncode != 0 and (done.returncode != 128 or process.poll() is None):
                problem = f"taskkill /T for pid {process.pid} returned {done.returncode}; its tree may still run"
        else:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        pass
    except (OSError, subprocess.SubprocessError) as error:
        problem = f"the process tree of pid {process.pid} could not be ended: {error!r}"
    try:
        if process.poll() is None:
            process.kill() if force else process.terminate()
    except OSError:
        pass
    return problem


def finish(workers, spec, halted, keep, poll_seconds, stop):
    """The one ending of a run, under the lock, for the normal end (no worker left), an error of the orchestrator
    (start nothing, wait for every own worker) and Ctrl+C (stop: end every worker with its reload process, then
    force it). A worker is dropped only once it has exited; one that does not end stays in workers and goes into
    keep. During finish a Ctrl+C only asks to stop (the handler is put back at the end), so it cannot cut off
    record_lost_failure or a stop step. If a KeyboardInterrupt still arrives (finish outside the main thread),
    phase and deadline always change together and the cut-off stop step or collect runs again."""
    asked, installed = [], threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, lambda *_: asked.append(True)) if installed else None
    try:
        phase, deadline, pending = "wait", None, []
        while workers:
            try:
                stop = stop or bool(asked)
                if (stop and phase == "wait") or (phase != "wait" and time.monotonic() > deadline):
                    if phase == "hard":
                        keep.extend(f"pid {worker.process.pid} of {key} did not end; end it by hand"
                                    for key, worker in workers.items())
                        return
                    phase, deadline = ("soft" if phase == "wait" else "hard"), time.monotonic() + STOP_SECONDS
                    pending = sorted(workers)
                    say(f"stopping {pending} ({phase}); their attempts stay as crashes")
                while pending:
                    worker = workers.get(pending[0])
                    problem = _end_tree(worker.process, phase == "hard") if worker is not None else None
                    if problem:
                        keep.append(problem)
                    pending.pop(0)
                if not reap(workers, spec, halted, keep) and workers:
                    time.sleep(poll_seconds if phase == "wait" else min(poll_seconds, 0.2))
            except KeyboardInterrupt:
                stop = True
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous if previous is not None else signal.default_int_handler)


def fresh_plan(root, spec, pins, workers, halted, keep):
    """The one check that every scheduling decision uses, under the batch lock: reap, scan the batch with full ZIP
    hashes, reap again. If that second reap collected only clean exits, the scan may still show those workers in
    flight, so it runs again; each repeat follows a real exit, so this never spins. Returns (state, plan)."""
    reap(workers, spec, halted, keep)
    while True:
        state = ledger.scan_batch_state(root, spec, verify_zip_hashes=True, pins=pins)
        codes = reap(workers, spec, halted, keep)
        if not codes or any(codes):
            return state, ledger.scheduling_plan(state)


def dispatch(lock, spec, root, pins, workers, halted, keep, wave_run_id, command_for, poll_seconds):
    """The scheduling loop under the batch lock. A task starts only after fresh_plan right before it shows no
    worker exited with an error, may_schedule true, nothing in flight from another process, the task runnable and
    a free slot. The index is written once per round. Returns (last scan, whether to stop the running workers)."""
    tasks = {task["key"]: task for task in spec["tasks"]}
    first, transient_since = True, None
    while True:
        lock.verify()
        state, plan = fresh_plan(root, spec, pins, workers, halted, keep)
        start, halt, again = decide(plan, set(workers), spec["max_workers"])
        if wave_run_id is not None:
            if first:
                halt = halt or wave_start_problem(spec, state, plan)
            else:
                start = []
        first = False
        if again:
            transient_since = transient_since or time.monotonic()
            if time.monotonic() - transient_since > TRANSIENT_SECONDS:
                halt, again = f"the batch stayed blocked: {plan['blocked']}", None
        else:
            transient_since = None
        if halt and halt not in halted:
            halted.append(halt)
            say(f"no new starts: {halt}")
        broken = False
        for index, key in enumerate([] if halted else start):
            if index:  # the fresh_plan of the round, right above, was the check for the first task
                plan = fresh_plan(root, spec, pins, workers, halted, keep)[1]
                allowed, halt, again = decide(plan, set(workers), spec["max_workers"])
                reason = (halted[-1] if halted else None) or halt or again or (
                    None if key in allowed else f"{key} is no longer runnable with a free slot")
                if reason:
                    say(f"not starting {key}: {reason}")
                    # A wave runs its four arms together or not at all: the started ones are stopped.
                    broken = wave_run_id is not None
                    if broken:
                        halted.append(f"{WAVE_BROKEN}: {reason}")
                    break
            try:
                start_worker(lock, spec, tasks[key], wave_run_id, command_for, root, pins, workers)
            except BaseException as error:
                if wave_run_id is not None:
                    halted.append(f"{WAVE_BROKEN}: {type(error).__name__}: {error}")
                raise
        # Once per round, after the allocations, so nothing sits between a check and its allocation.
        ledger.remove_abandoned_temp_files(lock, spec, state)
        ledger.write_batch_index(root, spec, state, pins=pins)
        if broken:
            return state, True
        if not workers and not again:
            break
        waited = 0.0
        while workers and not reap(workers, spec, halted, keep):
            time.sleep(poll_seconds)
            waited += poll_seconds
            if again and waited >= poll_seconds:
                break
            if waited >= 600:
                lock.verify()
                waited = 0.0
        if again and not workers:
            time.sleep(poll_seconds)
    state = ledger.scan_batch_state(root, spec, verify_zip_hashes=True, pins=pins)
    ledger.write_batch_index(root, spec, state, pins=pins)
    return state, False


def run_batch(mode, batch_id, *, pins=ledger.PINS, root=ROOT, command_for=worker_command_for,
              poll_seconds=POLL_SECONDS, via_prove=False):
    """Runs every task of a frozen batch that may run, under the batch lock. Returns (exit code, last state). The
    exit code is 0 only if the batch is complete and nothing stopped the run. If a failure could not be recorded
    or a worker did not end, the batch lock stays, so nothing runs until a person has checked."""
    spec, _, batch_root = ledger.load_batch_spec(root, mode, batch_id, pins=pins)
    if spec["mode"] == "parallel_proof" and not via_prove:
        raise ledger.VerificationError("a parallel_proof batch only runs through the prove command")
    problems = other_lock_problems(root, batch_root)
    if problems:
        raise ledger.BatchLockedError(problems)
    verify_for_run(spec, pins, root)
    wave_run_id = uuid.uuid4().hex if is_wave(spec) else None
    workers, halted, keep, error, state, stop = {}, [], [], None, None, False
    say(f"batch {batch_id} ({mode}): {len(spec['tasks'])} tasks, at most {spec['max_workers']} workers")
    lock = ledger.BatchLock(batch_root).acquire()
    try:
        # Two orchestrators of different batches may each pass the first look; looking again once the own lock
        # is held means that at most one of them goes on.
        problems = other_lock_problems(root, batch_root)
        if problems:
            raise ledger.BatchLockedError(problems)
        problems = proof_fresh_problems(batch_root, spec) if spec["mode"] == "parallel_proof" else []
        if problems:
            raise ledger.VerificationError(problems)
        state, stop = dispatch(lock, spec, root, pins, workers, halted, keep, wave_run_id, command_for,
                               poll_seconds)
    except BaseException as caught:
        error = caught
        say(f"the orchestrator stopped ({type(caught).__name__}: {caught}); no new starts, "
            f"{'stopping' if isinstance(caught, KeyboardInterrupt) else 'waiting for'} {sorted(workers)}")
    stop = stop or isinstance(error, KeyboardInterrupt) or any(line.startswith(WAVE_BROKEN) for line in halted)
    finish(workers, spec, halted, keep, poll_seconds, stop)
    if keep:
        say(f"batch.lock kept in {batch_root}, so nothing runs until a person has checked: {keep}. First find out "
            f"why: confirm that no worker or reload process of the batch still runs, and for a failure without "
            f"failed.json find its cause and record the decision about a rerun. Only then remove the lock with "
            f"ledger.remove_stale_lock (pid, host and token are in the file).")
    else:
        try:
            lock.release()
            say(f"every worker of batch {batch_id} has exited; batch.lock released")
        except OSError as caught:
            error = error or caught
    if error is not None:
        raise error
    for line in halted:
        say(f"stopped: {line}")
    complete = state["training_complete"] and not halted and not keep
    say(f"batch {batch_id}: {state['counts']}, training_complete {state['training_complete']}, "
        f"stopped {bool(halted or keep)}")
    return (0 if complete else 1), state


def wait_past(utc_text, poll=0.2, timeout=120.0):
    """Sleeps until the UTC clock (whole seconds, as in the records) is strictly later than utc_text."""
    deadline = time.monotonic() + timeout
    while not ledger.utc_now() > utc_text:
        if time.monotonic() > deadline:
            raise ledger.VerificationError(f"the UTC clock did not pass {utc_text} within {timeout:.0f} s")
        time.sleep(poll)


def prove(wave_batch, solo_batch, *, pins=ledger.PINS, root=ROOT, command_for=worker_command_for,
          poll_seconds=POLL_SECONDS):
    """The parallel proof: the wave, then (after every wave process has exited and the UTC second has moved past
    the clock and the last wave finished_utc) Arm D alone, then the comparison. The two batches must be unused.
    Returns (exit code, qualification record or None)."""
    wave, _, wave_root = ledger.load_batch_spec(root, "parallel_proof", wave_batch, pins=pins)
    solo, _, solo_root = ledger.load_batch_spec(root, "parallel_proof", solo_batch, pins=pins)
    if (wave["proof_phase"], solo["proof_phase"]) != ("wave", "solo"):
        raise ledger.VerificationError(f"{wave_batch} must be a wave batch and {solo_batch} a solo batch")
    problems = proof_fresh_problems(wave_root, wave) + proof_fresh_problems(solo_root, solo)
    problems += drift_problems(root, f"{wave_batch} and {solo_batch} were frozen with other code", wave, solo)
    if problems:
        raise ledger.VerificationError(problems)
    verify_for_run(solo, pins, root)  # before the long wave; run_batch checks each batch again when it starts
    code, state = run_batch("parallel_proof", wave_batch, pins=pins, root=root, command_for=command_for,
                            poll_seconds=poll_seconds, via_prove=True)
    if code != 0:
        return code, None
    finished = max(ledger.load_accepted_record(root, wave, state, task["key"])["finished_utc"]
                   for task in wave["tasks"])
    # run_batch returns only after every wave process has exited; read the clock only now.
    wait_past(max(ledger.utc_now(), finished))
    problems = proof_fresh_problems(solo_root, solo)
    if problems:
        raise ledger.VerificationError(problems)
    code, _ = run_batch("parallel_proof", solo_batch, pins=pins, root=root, command_for=command_for,
                        poll_seconds=poll_seconds, via_prove=True)
    if code != 0:
        return code, None
    record = ledger.build_parallel_qualification(root, wave_batch, solo_batch, pins=pins)
    say(f"parallel proof passed: Arm D identical in {record['checkpoints_compared']} checkpoints, the four wave "
        f"runs trained together for {record['wave_overlap_seconds']} s")
    return 0, record


def chunk_differences(one, chunked):
    """The fields in which a run in several chunks (with a checkpoint save after each) differs from the run of
    the same arm and seed in one chunk: final parameters, Adam state, generator states, grid quotes, start, host,
    runtime and the final step, update and Adam counts."""
    differ = [name for name in CHUNK_FIELDS if not ledger._same_json(one.get(name), chunked.get(name))]
    try:
        last = (one["chunks"][-1]["guard_report"], chunked["chunks"][-1]["guard_report"])
        differ += [name for name in CHUNK_COUNTS if last[0][name] != last[1][name]]
    except (KeyError, IndexError, TypeError):
        differ.append("chunks")
    return differ


def check_chunks(one_chunk, chunked, *, pins=ledger.PINS, root=ROOT):
    """Chunk equivalence on the pinned runtime, in fresh worker processes: two complete smoke batches with the
    same arms and budget, frozen with every check and with the same code, one in a single chunk and one in
    several, must end identically for every arm. Returns ({arm: differing fields}, lines for the notebook)."""
    first, first_sha, _ = ledger.load_batch_spec(root, "smoke", one_chunk, pins=pins)
    second, second_sha, _ = ledger.load_batch_spec(root, "smoke", chunked, pins=pins)
    if first["chunk_timesteps"] != first["total_timesteps"] or second["chunk_timesteps"] >= second["total_timesteps"] \
            or (first["total_timesteps"], first["arms"]) != (second["total_timesteps"], second["arms"]):
        raise ledger.VerificationError(f"{one_chunk} must run the budget in one chunk and {chunked} the same arms "
                                       f"and budget in several chunks")
    checks = ("git_checked", "mbt_gym_checked", "strict_raw_hashes")
    problems = [f"{spec['batch_id']} was frozen without git, mbt_gym or strict raw hashes" for spec in (first, second)
                if not all(spec["provenance"][name] for name in checks)]
    problems += drift_problems(root, f"{one_chunk} and {chunked} were frozen with other code", first, second)
    if problems:
        raise ledger.VerificationError(problems)
    planned = set(first["arms"]) == {"A", "D"} and first["total_timesteps"] == 1_000_000 and \
        second["total_timesteps"] // second["chunk_timesteps"] == 10
    notes = [f"{spec['batch_id']} batch SHA-256 {sha}, commit {spec['provenance']['head_commit']}, every check"
             for spec, sha in ((first, first_sha), (second, second_sha))]
    notes.append(f"the planned laptop test (Arms A and D, 1,000,000 steps, 1 against 10 chunks): "
                 f"{'yes' if planned else 'no'}")
    states = []
    for spec in (first, second):
        state = ledger.scan_batch_state(root, spec, verify_zip_hashes=True, pins=pins)
        if not state["training_complete"]:
            raise ledger.VerificationError(f"{spec['batch_id']} is not complete: {state['counts']}")
        states.append(state)
    found = {}
    for task, other in zip(first["tasks"], second["tasks"]):
        found[task["arm"]] = chunk_differences(ledger.load_accepted_record(root, first, states[0], task["key"]),
                                               ledger.load_accepted_record(root, second, states[1], other["key"]))
    return found, notes


def keep_awake(on):
    """While run or prove is active on Windows, asks the system not to sleep (SetThreadExecutionState with
    ES_CONTINUOUS and ES_SYSTEM_REQUIRED); does nothing elsewhere. This does not cover closing the lid: set the lid
    action to "Do nothing" when plugged in."""
    if os.name != "nt":
        return
    try:
        import ctypes
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0)) and on:
            say("Windows did not accept the request to stay awake; change the sleep settings by hand")
    except (OSError, AttributeError):
        say("the request to stay awake could not be made; change the sleep settings by hand")


def print_status(mode, batch_id, *, pins=ledger.PINS, root=ROOT):
    """A read-only look: a full scan and the scheduling plan, without the lock and without writing index.json."""
    spec, sha, _ = ledger.load_batch_spec(root, mode, batch_id, pins=pins)
    state = ledger.scan_batch_state(root, spec, verify_zip_hashes=True, pins=pins)
    plan = ledger.scheduling_plan(state)
    print(f"batch {batch_id} ({mode}) {sha[:16]}: {state['counts']}")
    for key in state["task_order"]:
        item = state["tasks"][key]
        attempts = ", ".join(f"{one['name']} {one['status']}" for one in item["attempts"]) or "no attempt"
        print(f"  {key:<14} {item['status']:<26} {attempts}")
        for one in item["attempts"]:
            for line in one["errors"][:2]:
                print(f"      {one['name']}: {line}")
    print(f"may_schedule {plan['may_schedule']}, runnable {plan['runnable']}, in flight {plan['in_flight']}")
    for line in state["problems"][:10]:
        print(f"  problem: {line}")
    print(f"training_complete {state['training_complete']}")
    return state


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


def _plan(runnable=(), in_flight=None, blocked=None, problems=(), may_schedule=None):
    blocked = dict(blocked or {})
    allowed = not blocked and not problems if may_schedule is None else may_schedule
    return {"blocked": blocked, "completed": [], "in_flight": dict(in_flight or {}), "may_schedule": allowed,
            "problems": list(problems), "runnable": list(runnable) if allowed else []}


def _decide_tests(checks):
    order = ["s06000_D", "s06000_C", "s06000_A", "s06000_B", "s07000_D"]
    checks.check("four free slots start the first four tasks in batch order",
                 decide(_plan(order), set(), 4) == (order[:4], None, None))
    checks.check("a running worker of this orchestrator takes a slot",
                 decide(_plan(order[1:]), {"s06000_D"}, 4)[0] == order[1:4])
    start, halt, _ = decide(_plan(order[1:], in_flight={"s06000_D": "unknown_in_flight"}), set(), 4)
    checks.check("a task in flight that no worker of this orchestrator runs stops new starts", start == [] and halt)
    start, halt, _ = decide(_plan(order[1:], in_flight={"s06000_D": "running"}), {"s06000_D"}, 4)
    checks.check("a task in flight of this orchestrator only takes its slot", start == order[1:4] and halt is None)
    checks.check("one worker starts one task", decide(_plan(order), set(), 1)[0] == order[:1])
    checks.check("no free slot starts nothing", decide(_plan(order), set(order[:2]), 2)[0] == [])
    start, halt, again = decide(_plan(order, blocked={"s06000_A": "failed_needs_review"},
                                      problems=["s06000_A: a01 is failed"]), set(), 4)
    checks.check("a blocked batch starts nothing and stops new starts", start == [] and halt and again is None)
    start, halt, again = decide(_plan(order, blocked={"s06000_D": "conflict"},
                                      problems=["s06000_D: a01 is invalid_conflict"]), {"s06000_D"}, 4)
    checks.check("a conflict on a task whose own worker still runs only asks for another look",
                 start == [] and halt is None and again)
    start, halt, again = decide(_plan(order, problems=["unexpected entry x.txt in the batch folder"]),
                                {"s06000_D"}, 4)
    checks.check("a problem of the batch folder stops new starts", start == [] and halt)
    keys = ["s20000000_D", "s20000000_C", "s20000000_A", "s20000000_B"]
    spec = {"batch_id": "w01", "max_workers": 4, "tasks": [{"key": key} for key in keys]}

    def state(**statuses):
        return {"tasks": {key: {"status": statuses.get(key, "pending")} for key in keys}}

    checks.check("a fresh wave starts all four arms together", wave_start_problem(spec, state(), _plan(keys)) is None)
    checks.check("a wave with one task already done cannot start again",
                 wave_start_problem(spec, state(s20000000_D="completed"), _plan(keys[1:])))
    checks.check("a wave with one crash that could run again cannot start again",
                 wave_start_problem(spec, state(s20000000_D="needs_rerun"), _plan(keys)))


def _gitattributes_tests(checks, base):
    folder = base / "attributes"
    folder.mkdir()
    checks.check("a missing .gitattributes is refused", gitattributes_problems(folder, check_git=False))
    (folder / ".gitattributes").write_text("*.py text\n")
    checks.check("a .gitattributes without the results line is refused",
                 gitattributes_problems(folder, check_git=False))
    (folder / ".gitattributes").write_text("*.py text\n" + GITATTRIBUTES_LINE + "\n")
    checks.check("the results line is accepted", not gitattributes_problems(folder, check_git=False))
    environment = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t",
                       GIT_AUTHOR_EMAIL="t@example.org", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.org")
    saved = dict(os.environ)
    os.environ.update(environment)
    try:
        subprocess.run(["git", "-C", str(folder), "init", "-q"], check=True)
        checks.check("an uncommitted .gitattributes is refused", gitattributes_problems(folder))
        subprocess.run(["git", "-C", str(folder), "add", ".gitattributes"], check=True)
        subprocess.run(["git", "-C", str(folder), "commit", "-q", "-m", "attributes"], check=True)
        found = gitattributes_problems(folder)
        checks.check("a committed .gitattributes makes results/raw files raw bytes for git", not found, found)
        (folder / ".gitattributes").write_text("*.py text\n" + GITATTRIBUTES_LINE + "\n*.md text\n")
        checks.check("a changed .gitattributes is refused", gitattributes_problems(folder))
        for name in SEED_SOURCES:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text("SEED = 1\n")
        subprocess.run(["git", "-C", str(folder), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(folder), "commit", "-q", "-m", "seeds"], check=True)
        frozen = _git_output(folder, "rev-parse", "HEAD")[1]
        found = seed_source_problems(folder, frozen)
        checks.check("committed seed scripts pass at the commit of the batch", not found, found)
        (folder / SEED_SOURCES[0]).write_text("SEED = 2\n")
        checks.check("a seed script with changes that are not committed is refused",
                     seed_source_problems(folder, frozen))
        subprocess.run(["git", "-C", str(folder), "commit", "-q", "-am", "other seed"], check=True)
        checks.check("a seed script committed again after the batch commit is refused",
                     "changed since" in " ".join(seed_source_problems(folder, frozen)))
        good = ledger._good_provenance()
        old, new = ({"provenance": dict(good, head_commit=commit)} for commit in (frozen, _git_output(
            folder, "rev-parse", "HEAD")[1]))
        checks.check("two batches whose commits hold other seed scripts differ, the same commit does not",
                     "seed scripts differ" in " ".join(drift_problems(folder, "x", old, new))
                     and drift_problems(folder, "x", old, old) == [])
    finally:
        os.environ.clear()
        os.environ.update(saved)


def refusal(call):
    """The text of the VerificationError that call raises, or "" if it raises none."""
    try:
        call()
    except ledger.VerificationError as error:
        return str(error)
    return ""


def _shape_tests(checks):
    def refused(call):
        return bool(refusal(call))

    wave = batch_shape("parallel_proof", phase="wave")
    solo = batch_shape("parallel_proof", phase="solo")
    checks.check("a wave runs A, B, C and D of seed 20,000,000 with four workers for the full budget",
                 (wave["arms"], wave["seeds"], wave["workers"], wave["total"]) == (ledger.ARMS, (20_000_000,), 4,
                                                                                    10_000_000))
    checks.check("a solo run is Arm D alone", (solo["arms"], solo["workers"]) == (("D",), 1))
    checks.check("parity is Arm A, seed 1000, 100,000 steps",
                 batch_shape("parity") == {"seeds": (1000,), "arms": ("A",), "total": 100_000, "chunk": 100_000,
                                           "workers": 1})
    checks.check("a main batch refuses another budget", refused(lambda: batch_shape("main", total=100_000)))
    checks.check("a proof batch needs a phase", refused(lambda: batch_shape("parallel_proof")))
    checks.check("a main batch is never frozen without git",
                 refused(lambda: freeze_batch("main", "b99", check_git=False, root=Path(os.devnull))))
    checks.check("a main batch is never frozen without raw hashes",
                 refused(lambda: freeze_batch("main", "b99", strict_raw=False, root=Path(os.devnull))))
    checks.check("an explicit 0 is passed on to the ledger, not replaced by a default",
                 batch_shape("smoke", total=0, chunk=0, workers=0)
                 == {"seeds": (20_000_000,), "arms": ledger.ARMS, "total": 0, "chunk": 0, "workers": 0})
    checks.check("parity and proof batches refuse --workers",
                 refused(lambda: batch_shape("parity", workers=4))
                 and refused(lambda: batch_shape("parallel_proof", phase="wave", workers=1)))
    checks.check("a mode other than parallel_proof refuses --phase",
                 refused(lambda: batch_shape("smoke", phase="wave")))
    checks.check("a main batch without --parity-batch is refused",
                 "--parity-batch" in refusal(lambda: freeze_batch("main", "b99", root=Path(os.devnull))))
    checks.check("a proof batch without --parity-batch is refused",
                 "--parity-batch" in refusal(lambda: freeze_batch("parallel_proof", "w99", phase="wave",
                                                                  root=Path(os.devnull))))
    checks.check("a main batch takes no --parent besides its parity batch",
                 "--parity-batch" in refusal(lambda: freeze_batch("main", "b99", parent="p01", parity_batch="p01",
                                                                  root=Path(os.devnull))))
    checks.check("a smoke batch takes no --parity-batch",
                 refused(lambda: freeze_batch("smoke", "k99", parity_batch="p01", root=Path(os.devnull))))
    checks.check("a decision time in the future is refused",
                 "future" in refusal(lambda: freeze_batch("smoke", "k99", decided_utc="2999-01-01T00:00:00Z",
                                                          root=Path(os.devnull))))
    checks.check("a decision time that is no UTC time is refused",
                 "UTC" in refusal(lambda: freeze_batch("smoke", "k99", decided_utc="13 Dec", root=Path(os.devnull))))
    command = worker_command_for({"mode": "parallel_proof", "batch_id": "w01"}, {"key": "s20000000_D"}, "a01",
                                 "ab" * 16, python="python")
    checks.check("a wave worker command is python -B -m src.train_worker with the task, attempt and run id",
                 command[:4] == ["python", "-B", "-m", "src.train_worker"] and "--wave-run-id" in command
                 and command[command.index("--attempt") + 1] == "a01")
    options = popen_options()
    checks.check("workers do not share the console process group",
                 options.get("start_new_session") is True or "creationflags" in options)
    before = ledger.utc_now()
    started = time.monotonic()
    wait_past(before)
    checks.check("wait_past ends in the next UTC second", ledger.utc_now() > before
                 and time.monotonic() - started < 1.5)


def _evidence_tests(checks, base):
    """Parity evidence, chunk comparison and the proof guards on synthetic batches of the ledger tests."""
    repo = base / "evidence"
    repo.mkdir()
    good = ledger._good_provenance()
    step0, param, adam = ledger.PARITY_HASHES
    parity = ledger._spec("parity", batch_id="p01")
    parity_root = ledger.write_batch_spec(repo, parity)[1]
    ledger._fake_attempt(parity_root, parity, parity["tasks"][0], 1,
                         hashes={"adam_last": adam, "param_last": param, "step0": step0})
    found = parity_evidence_problems(repo, "p01", good)
    checks.check("a passed parity batch frozen with every check and the same code authorises a batch", not found, found)
    drifted = copy.deepcopy(good)
    drifted["executable_inputs"]["src/train_worker.py"]["lf_sha256"] = "2" * 64
    checks.check("a parity batch that ran other worker code is refused",
                 any("other code" in line for line in parity_evidence_problems(repo, "p01", drifted)))
    weak = dict(good, git_checked=False, head_commit=None, mbt_gym_checked=False, mbt_gym_commit=None)
    loose = ledger._spec("parity", batch_id="p02", provenance=weak)
    loose_root = ledger.write_batch_spec(repo, loose)[1]
    ledger._fake_attempt(loose_root, loose, loose["tasks"][0], 1,
                         hashes={"adam_last": adam, "param_last": param, "step0": step0})
    checks.check("a parity batch frozen without git cannot authorise a batch",
                 any("without git" in line for line in parity_evidence_problems(repo, "p02", weak)))
    wrong = ledger._spec("parity", batch_id="p03")
    wrong_root = ledger.write_batch_spec(repo, wrong)[1]
    ledger._fake_attempt(wrong_root, wrong, wrong["tasks"][0], 1,
                         hashes={"adam_last": "0" * 64, "param_last": param, "step0": step0})
    checks.check("a parity batch that misses a gate hash cannot authorise a batch",
                 any("Adam hash" in line for line in parity_evidence_problems(repo, "p03", good)))
    checks.check("a missing parity batch cannot authorise a batch", parity_evidence_problems(repo, "p09", good))

    wave = ledger._spec("parallel_proof", batch_id="w01")
    wave_root = ledger.write_batch_spec(repo, wave)[1]
    checks.check("an unused wave batch may start a proof", not proof_fresh_problems(wave_root, wave))
    checks.check("a parallel_proof batch does not run without prove",
                 "prove" in refusal(lambda: run_batch("parallel_proof", "w01", root=repo)))
    ledger._fake_attempt(wave_root, wave, wave["tasks"][0], 1)
    checks.check("a wave batch that already has an attempt cannot start a proof",
                 proof_fresh_problems(wave_root, wave))
    solo = ledger._spec("parallel_proof", batch_id="d01", proof_phase="solo", arms=("D",), max_workers=1)
    ledger.write_batch_spec(repo, solo)
    checks.check("prove refuses a used wave batch before anything starts",
                 "already has attempts" in refusal(lambda: prove("w01", "d01", root=repo)))
    # The second launch of a wave fails: the arm already started is stopped, the launch error comes out.
    ledger.write_batch_spec(repo, ledger._spec("parallel_proof", batch_id="w02"))
    launches, real_verify = [], verify_for_run

    def second_fails(spec, task, attempt, wave_run_id):
        launches.append(task["key"])
        if len(launches) > 1:
            raise OSError("injected wave launch failure")
        return [sys.executable, "-c", "import time; time.sleep(60)"]

    globals()["verify_for_run"] = lambda *arguments: None
    begun = time.monotonic()
    try:
        error = _raised(lambda: run_batch("parallel_proof", "w02", root=repo, command_for=second_fails,
                                          poll_seconds=0.2, via_prove=True))
    finally:
        globals()["verify_for_run"] = real_verify
    checks.check("a wave whose second launch fails stops the started arm and keeps the launch error",
                 isinstance(error, OSError) and "injected" in str(error) and len(launches) == 2
                 and time.monotonic() - begun < 30, (repr(error), launches))
    record = ledger._fake_attempt(wave_root, wave, wave["tasks"][1], 1)[1]
    other = copy.deepcopy(record)
    checks.check("a run in several chunks that ends identically shows no difference",
                 chunk_differences(record, other) == [])
    other["rng_fingerprint"]["market_sha256"] = "0" * 64
    other["chunks"][-1]["guard_report"]["n_updates_after"] += 1
    checks.check("other market generator states and another update count are reported",
                 chunk_differences(record, other) == ["rng_fingerprint", "n_updates_after"],
                 chunk_differences(record, other))


def _fake_world(base):
    """A synthetic repository with its own receipt, as in the ledger tests, and a smoke batch with two arms."""
    world = ledger._make_world(base)
    template = ledger.loads_json_strict((ROOT / ledger.RECEIPT_REL_PATH).read_bytes())
    raw, pins = ledger._world_receipt(world, template)
    repo = world["repo"]
    (repo / ledger.RECEIPT_REL_PATH).parent.mkdir(parents=True, exist_ok=True)
    (repo / ledger.RECEIPT_REL_PATH).write_bytes(raw)
    for name in ledger.REQUIRED_MAIN_INPUTS + SEED_SOURCES:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(f"input {name}\n".encode())
    (repo / ".gitattributes").write_text(GITATTRIBUTES_LINE + "\n")
    ledger._commit_all(repo, "module 5")
    spec, _, batch_root = freeze_batch("smoke", "k01", arms=("A", "D"), workers=2, check_git=False, pins=pins,
                                       root=repo)
    return repo, pins, spec, batch_root


def _git_test_environment():
    return {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.org", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org"}


def _fake_command(code, seconds=0.0, marker=None):
    """A stand-in worker: prints a line, waits, optionally writes a marker file, exits with code."""
    script = f"import sys, time; print('fake worker', flush=True); time.sleep({seconds})"
    if marker is not None:
        script += f"; open({str(marker)!r}, 'w').close()"
    return [sys.executable, "-B", "-c", script + f"; sys.exit({code})"]


def _gone(pid, seconds=10.0):
    """True once the process pid has ended (a zombie counts as ended)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        stat = Path(f"/proc/{pid}/stat")
        if os.name != "nt" and stat.parent.parent.is_dir() and Path("/proc/self").exists():
            try:
                if stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
            except (OSError, IndexError):
                return True
        elif ledger._pid_alive(pid) is False:
            return True
        time.sleep(0.1)
    return False


def _stop_tests(checks, base):
    """Ctrl+C handling: one worker has already exited, the other runs a child process of its own; then a worker
    whose exit is never seen."""
    child_file = base / "child.pid"
    script = ("import subprocess, sys, time; child = subprocess.Popen([sys.executable, '-c', "
              "'import time; time.sleep(60)']); open(sys.argv[1], 'w').write(str(child.pid)); time.sleep(60)")
    logs = [open(base / f"stop{index}.log", "ab") for index in range(3)]
    done = subprocess.Popen([sys.executable, "-c", "pass"], stdout=logs[0], **popen_options())
    done.wait()
    busy = subprocess.Popen([sys.executable, "-c", script, str(child_file)], stdout=logs[1], **popen_options())
    deadline = time.monotonic() + 20
    while not (child_file.is_file() and child_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.1)
    child = int(child_file.read_text())
    workers = {"x_D": Worker("x_D", base, done, logs[0]), "x_C": Worker("x_C", base, busy, logs[1])}
    keep = []
    finish(workers, None, [], keep, 0.2, stop=True)
    checks.check("Ctrl+C handles every worker although one had already exited",
                 not workers and not keep and busy.poll() is not None and all(log.closed for log in logs[:2]), keep)
    checks.check("Ctrl+C also ends the child process of a worker (its reload process)", _gone(child))

    class Stuck:
        """A real process whose exit the orchestrator is never told about."""

        def __init__(self, process):
            self.real, self.pid = process, process.pid

        def poll(self):
            return None

        def terminate(self):
            self.real.terminate()

        def kill(self):
            self.real.kill()

    real = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdout=logs[2], **popen_options())
    workers, keep = {"x_B": Worker("x_B", base, Stuck(real), logs[2])}, []
    saved = globals()["STOP_SECONDS"]
    globals()["STOP_SECONDS"] = 0.3
    try:
        finish(workers, None, [], keep, 0.1, stop=True)
    finally:
        globals()["STOP_SECONDS"] = saved
        real.wait(timeout=30)
        logs[2].close()
    checks.check("a worker that does not end stays tracked and keeps the batch lock",
                 list(workers) == ["x_B"] and any("did not end" in line for line in keep), keep)

    # Ctrl+C lands inside the first stop step: the step runs again, no deadline is compared with None.
    log = open(base / "stop3.log", "ab")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdout=log, **popen_options())
    real_end, cuts = _end_tree, []

    def cut_once(process, force):
        if not cuts:
            cuts.append(True)
            raise KeyboardInterrupt
        return real_end(process, force)

    workers, keep = {"x_A": Worker("x_A", base, sleeper, log)}, []
    globals()["_end_tree"] = cut_once
    try:
        error = _raised(lambda: finish(workers, None, [], keep, 0.1, stop=True))
    finally:
        globals()["_end_tree"] = real_end
        if sleeper.poll() is None:
            sleeper.kill()
            sleeper.wait()
    checks.check("a Ctrl+C inside a stop step repeats the step and still ends the worker",
                 error is None and cuts and not workers and not keep and log.closed, repr(error))


def _loop_tests(checks, base):
    saved = dict(os.environ)
    os.environ.update(_git_test_environment())
    try:
        repo, pins, spec, batch_root = _fake_world(base / "world")
        extra = {}
        for name, arms in (("k02", ("A", "D")), ("k03", ("A", "C", "D")), ("k04", ("A", "D")), ("k05", ("A",)),
                           ("k06", ("A",)), ("k07", ("A",)), ("k08", ("A",)), ("k09", ("A",)), ("k10", ("C", "D")),
                           ("k11", ("A",))):
            extra[name] = freeze_batch("smoke", name, arms=arms, workers=2 if len(arms) > 1 else 1, check_git=False,
                                       pins=pins, root=repo)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    checks.check("a smoke batch is frozen once with the synthetic receipt", (batch_root / ledger.BATCH_FILE).is_file())

    def crashing(spec, task, attempt, wave_run_id):
        return _fake_command(1, seconds=1.5)

    def folders_of(root):
        return sorted(path.relative_to(root).as_posix() for path in root.glob("s*/*/a*"))

    code, state = run_batch("smoke", "k01", pins=pins, root=repo, command_for=crashing, poll_seconds=0.2)
    folders = folders_of(batch_root)
    checks.check("two workers start, each exits with an error, and the batch stops",
                 code == 1 and folders == ["s20000000/A/a01", "s20000000/D/a01"], folders)
    checks.check("each attempt folder holds the worker.log of its worker",
                 all((batch_root / name / "worker.log").read_text().startswith("fake worker") for name in folders))
    checks.check("the batch lock is released at the end", not (batch_root / ledger.LOCK_FILE).exists())
    checks.check("the young empty reservations count as in flight", state["counts"] == {"unknown_in_flight": 2},
                 state["counts"])
    code, state = run_batch("smoke", "k01", pins=pins, root=repo, command_for=crashing, poll_seconds=0.2)
    checks.check("a second run starts nothing while those tasks may still be in flight",
                 code == 1 and len(folders_of(batch_root)) == 2, folders_of(batch_root))
    with ledger.BatchLock(batch_root):
        checks.check("a second orchestrator of the same batch is refused",
                     isinstance(_raised(lambda: run_batch("smoke", "k01", pins=pins, root=repo, command_for=crashing,
                                                          poll_seconds=0.2)), ledger.BatchLockedError))
    with ledger.BatchLock(extra["k06"][2]):
        error = _raised(lambda: run_batch("smoke", "k02", pins=pins, root=repo, command_for=crashing,
                                          poll_seconds=0.2))
        checks.check("no batch starts while the orchestrator of another batch holds its lock",
                     isinstance(error, ledger.BatchLockedError) and "only one orchestrator" in str(error))

    # The first worker exits with an error while the check before the second allocation runs.
    real_scan = ledger.scan_batch_state

    def slow_scan(*arguments, **options):
        time.sleep(0.6)
        return real_scan(*arguments, **options)

    ledger.scan_batch_state = slow_scan
    try:
        code, state = run_batch("smoke", "k02", pins=pins, root=repo, command_for=lambda *a: _fake_command(1),
                                poll_seconds=0.2)
    finally:
        ledger.scan_batch_state = real_scan
    checks.check("a worker that exits with an error between two allocations stops the second one",
                 code == 1 and folders_of(extra["k02"][2]) == ["s20000000/D/a01"], folders_of(extra["k02"][2]))

    # A finished ZIP is damaged (same size) between two allocations.
    spec3, _, root3 = extra["k03"]
    done = ledger._fake_attempt(root3, spec3, spec3["tasks"][0], 1)[0]

    def damaging(spec, task, attempt, wave_run_id):
        path = done / ledger.FINAL_MODEL_FILE
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(bytes(data))
        return _fake_command(0, seconds=1.0)

    code, state = run_batch("smoke", "k03", pins=pins, root=repo, command_for=damaging, poll_seconds=0.2)
    checks.check("a ZIP damaged between two allocations (same size) stops the next allocation",
                 code == 1 and folders_of(root3) == ["s20000000/C/a01", "s20000000/D/a01"]
                 and state["tasks"]["s20000000_D"]["status"] == "conflict", (folders_of(root3), state["counts"]))

    # The second launch fails while no console line can be written: the first worker is waited for before the
    # lock goes, and the original error comes out.
    from src.train_worker import _BrokenStream
    marker = base / "first_worker_done"
    calls = []

    def failing_launch(spec, task, attempt, wave_run_id):
        calls.append(task["key"])
        if len(calls) > 1:
            raise OSError("injected launch failure")
        return _fake_command(0, seconds=1.0, marker=marker)

    console, sys.stdout = sys.stdout, _BrokenStream()
    try:
        error = _raised(lambda: run_batch("smoke", "k04", pins=pins, root=repo, command_for=failing_launch,
                                          poll_seconds=0.2))
    finally:
        sys.stdout = console
    checks.check("a failed launch comes out as the original error after the first worker was waited for, even "
                 "with a console that cannot be written", isinstance(error, OSError) and "injected" in str(error)
                 and marker.is_file() and not (extra["k04"][2] / ledger.LOCK_FILE).exists(), repr(error))

    def exit_four(spec, task, attempt, wave_run_id):
        """A worker that wrote started.json and exits with code 4."""
        started = ledger.new_started_record(spec, task, int(attempt[1:]), live_head_commit=None,
                                            pid=ledger._dead_pid())
        root_of = {item[0]["batch_id"]: item[2] for item in extra.values()}[spec["batch_id"]]
        ledger.write_json_exclusive(root_of / task["dir"] / attempt / ledger.STARTED_FILE, started)
        return _fake_command(EXIT_NO_MARKER, seconds=0.5)

    # Exit code 4 while the console cannot be written: the orchestrator still writes failed.json.
    spec5, _, root5 = extra["k05"]
    console, sys.stdout = sys.stdout, _BrokenStream()
    try:
        code, state = run_batch("smoke", "k05", pins=pins, root=repo, command_for=exit_four, poll_seconds=0.2)
    finally:
        sys.stdout = console
    checks.check("exit code 4 without a marker makes the attempt wait for a review, even with a broken console",
                 code == 1 and state["tasks"][spec5["tasks"][0]["key"]]["status"] == "failed_needs_review"
                 and not (root5 / ledger.LOCK_FILE).exists(), state["counts"])

    # Exit code 4 and failed.json cannot be written by the orchestrator either: the lock stays.
    real_write = ledger.write_json_exclusive

    def no_failed(path, record):
        if Path(path).name == ledger.FAILED_FILE:
            raise OSError("injected: failed.json cannot be written")
        return real_write(path, record)

    ledger.write_json_exclusive = no_failed
    try:
        code, state = run_batch("smoke", "k07", pins=pins, root=repo, command_for=exit_four, poll_seconds=0.2)
    finally:
        ledger.write_json_exclusive = real_write
    root7 = extra["k07"][2]
    again = _raised(lambda: run_batch("smoke", "k07", pins=pins, root=repo, command_for=crashing, poll_seconds=0.2))
    checks.check("if failed.json cannot be written by the worker or the orchestrator, the lock stays and the next "
                 "run cannot allocate", code == 1 and (root7 / ledger.LOCK_FILE).exists()
                 and isinstance(again, ledger.BatchLockedError) and folders_of(root7) == ["s20000000/A/a01"],
                 repr(again))
    (root7 / ledger.LOCK_FILE).unlink()

    other = base / "with_train_ok"
    other.mkdir()
    (other / ledger.STARTED_FILE).write_text("{}\n")
    (other / ledger.TRAIN_OK_FILE).write_text("{}\n")
    checks.check("no failed.json is written next to a train_ok.json",
                 record_lost_failure(spec5, spec5["tasks"][0]["key"], other, EXIT_CHECK_BY_HAND) == (None, True)
                 and not (other / ledger.FAILED_FILE).exists())
    (other / ledger.TRAIN_OK_FILE).unlink()
    real_lstat = os.lstat

    def denied(path, *arguments, **options):
        if str(path).endswith(ledger.TRAIN_OK_FILE):
            raise PermissionError("injected: access denied")
        return real_lstat(path, *arguments, **options)

    os.lstat = denied
    try:
        line, settled = record_lost_failure(spec5, spec5["tasks"][0]["key"], other, EXIT_NO_MARKER)
    finally:
        os.lstat = real_lstat
    checks.check("a train_ok.json that lstat cannot read (PermissionError) gets no failed.json and keeps the lock",
                 line and not settled and not (other / ledger.FAILED_FILE).exists(), line)

    # Marker settlement after exit code 4 or 5: "f" a plain file, "d" a folder (unknown), "-" absent.
    table = [("---", False), ("-f-", False), ("--f", False), ("ff-", True), ("f-f", True), ("fff", False),
             ("fd-", False), ("f-d", False), ("df-", False), ("d--", False)]
    names = (ledger.STARTED_FILE, ledger.TRAIN_OK_FILE, ledger.FAILED_FILE)
    wrong = []
    for index, (row, want) in enumerate(table):
        folder = base / f"settle{index}"
        folder.mkdir()
        for name, kind in zip(names, row):
            if kind == "f":
                (folder / name).write_text("{}\n")
            elif kind == "d":
                (folder / name).mkdir()
        for code in (EXIT_NO_MARKER, EXIT_CHECK_BY_HAND):
            line, settled = record_lost_failure(spec5, spec5["tasks"][0]["key"], folder, code)
            if settled != want or (not want and not line) or sorted(path.name for path in folder.iterdir()) != \
                    sorted(name for name, kind in zip(names, row) if kind != "-"):
                wrong.append((row, code, line, settled))
    checks.check("exit 4 and 5 are settled only with started.json and exactly one clear terminal marker",
                 not wrong, wrong)

    # Ctrl+C while the orchestrator records the failure of an exit-4 worker: collect runs again, no rerun.
    spec11, _, root11 = extra["k11"]
    real_record, cuts = record_lost_failure, []

    def cut_record(*arguments):
        if not cuts:
            cuts.append(True)
            raise KeyboardInterrupt
        return real_record(*arguments)

    globals()["record_lost_failure"] = cut_record
    try:
        error = _raised(lambda: run_batch("smoke", "k11", pins=pins, root=repo, command_for=exit_four,
                                          poll_seconds=0.2))
    finally:
        globals()["record_lost_failure"] = real_record
    state = real_scan(repo, spec11, verify_zip_hashes=True, pins=pins)
    checks.check("a Ctrl+C inside record_lost_failure keeps the worker until its failure is recorded",
                 isinstance(error, KeyboardInterrupt) and cuts
                 and state["tasks"][spec11["tasks"][0]["key"]]["status"] == "failed_needs_review"
                 and not (root11 / ledger.LOCK_FILE).exists(), (repr(error), state["counts"]))

    # The other-lock check fails closed when a folder cannot be listed or a lock cannot be checked.
    smoke_root = Path(repo) / ledger.MODES["smoke"].root_rel
    real_scandir = os.scandir

    def no_listing(path=".", *arguments):
        if ledger._same_path(os.path.realpath(path), os.path.realpath(smoke_root)):
            raise PermissionError("injected: listing denied")
        return real_scandir(path, *arguments)

    os.scandir = no_listing
    try:
        found = other_lock_problems(repo, root11)
    finally:
        os.scandir = real_scandir
    checks.check("a mode folder that cannot be listed (PermissionError in os.scandir) is a problem",
                 any("cannot be listed" in line for line in found), found)

    def hidden_lock(path, *arguments, **options):
        if str(path).endswith(ledger.LOCK_FILE):
            raise PermissionError("injected: access denied")
        return real_lstat(path, *arguments, **options)

    os.lstat = hidden_lock
    try:
        found = other_lock_problems(repo, root11)
    finally:
        os.lstat = real_lstat
    checks.check("a batch.lock that lstat cannot check is a problem",
                 any("cannot be checked" in line for line in found), found)
    checks.check("readable folders without another lock give no problem", other_lock_problems(repo, root11) == [],
                 other_lock_problems(repo, root11))

    # Two orchestrators of different batches pass the first lock check at the same moment.
    import threading
    barrier, entered, results = threading.Barrier(2), [], {}
    real_verify, real_dispatch = verify_for_run, dispatch

    def verify_together(*arguments, **options):
        barrier.wait(timeout=30)
        return real_verify(*arguments, **options)

    def counted(*arguments, **options):
        entered.append(arguments[1]["batch_id"])
        time.sleep(0.5)
        return {"training_complete": False, "counts": {}}, False

    def one(name):
        results[name] = _raised(lambda: run_batch("smoke", name, pins=pins, root=repo, command_for=crashing,
                                                  poll_seconds=0.2))

    globals().update(verify_for_run=verify_together, dispatch=counted)
    try:
        threads = [threading.Thread(target=one, args=(name,)) for name in ("k08", "k09")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
    finally:
        globals().update(verify_for_run=real_verify, dispatch=real_dispatch)
    refused = [name for name, error in results.items() if isinstance(error, ledger.BatchLockedError)]
    checks.check("of two orchestrators that pass the first lock check together, at most one goes on",
                 len(entered) <= 1 and len(refused) == 2 - len(entered)
                 and not any((extra[name][2] / ledger.LOCK_FILE).exists() for name in ("k08", "k09")),
                 (entered, results))

    # The own worker of D publishes train_ok.json and exits 0 while the check before C scans: no false halt.
    spec10, _, root10 = extra["k10"]
    stage = base / "stage10"
    ledger._fake_attempt(stage, spec10, spec10["tasks"][0], 1, run={"pid": os.getpid()})

    def finishing(spec, task, attempt, wave_run_id):
        if task["arm"] != "D":
            return _fake_command(0)
        source, target = stage / task["dir"] / "a01", root10 / task["dir"] / attempt
        for path in source.iterdir():
            if path.name != ledger.TRAIN_OK_FILE:
                (target / path.name).write_bytes(path.read_bytes())
        script = (f"import shutil, time; time.sleep(0.3); shutil.copyfile({str(source / ledger.TRAIN_OK_FILE)!r}, "
                  f"{str(target / ledger.TRAIN_OK_FILE)!r})")
        return [sys.executable, "-B", "-c", script]

    def scan_then_wait(*arguments, **options):
        state = real_scan(*arguments, **options)
        time.sleep(0.6)
        return state

    ledger.scan_batch_state = scan_then_wait
    try:
        code, state = run_batch("smoke", "k10", pins=pins, root=repo, command_for=finishing, poll_seconds=0.2)
    finally:
        ledger.scan_batch_state = real_scan
    checks.check("an own worker that ends cleanly during the scan is scanned again, not taken as foreign",
                 "s20000000/C/a01" in folders_of(root10) and state["tasks"]["s20000000_D"]["status"] == "completed",
                 (folders_of(root10), state["counts"]))


def _raised(call):
    try:
        call()
    except BaseException as error:
        return error
    return None


def run_self_test():
    import tempfile
    checks = _Checks()
    _decide_tests(checks)
    _shape_tests(checks)
    with tempfile.TemporaryDirectory(prefix="train_arms_test_") as name:
        _gitattributes_tests(checks, Path(name))
        _evidence_tests(checks, Path(name))
        _stop_tests(checks, Path(name))
        _loop_tests(checks, Path(name))
    print(f"\n{checks.passed} passed, {len(checks.failed)} failed")
    for name in checks.failed:
        print("FAILED: " + name)
    return not checks.failed


# ---------------------------------------------------------------------------------------------------------------
# Command line

def main(argv=None):
    parser = argparse.ArgumentParser(description="Freeze, run and check the Stage 3 training batches.")
    parser.add_argument("--self-test", action="store_true", help="fast checks of the orchestrator, no training")
    commands = parser.add_subparsers(dest="command")
    freeze = commands.add_parser("freeze", help="verify the checkout and write batch.json once")
    freeze.add_argument("--mode", required=True, choices=sorted(ledger.MODES))
    freeze.add_argument("--batch-id", required=True)
    freeze.add_argument("--phase", choices=ledger.PROOF_PHASES, help="wave or solo, for parallel_proof")
    freeze.add_argument("--workers", type=int, help="smoke and main: number of parallel workers (default 1)")
    freeze.add_argument("--arms", nargs="+", choices=ledger.ARMS, help="smoke only")
    freeze.add_argument("--total", type=int, help="smoke only: steps per run")
    freeze.add_argument("--chunk", type=int, help="smoke only: steps per checkpoint")
    freeze.add_argument("--wave-batch", help="main with several workers: the wave batch of the parallel proof")
    freeze.add_argument("--solo-batch", help="main with several workers: the solo batch of the parallel proof")
    freeze.add_argument("--parent", help="smoke and parity: the batch this one follows, for the record only")
    freeze.add_argument("--parity-batch", help="main and parallel_proof: the passed parity batch (frozen with every "
                                               "check) that authorises this batch; it becomes its parent")
    freeze.add_argument("--decided-utc", help="smoke and parity: when the no-extension decision was recorded, such "
                                              "as 2026-12-13T09:00:00Z, not in the future (default: now); main and "
                                              "parallel_proof reuse the time of their parity batch")
    freeze.add_argument("--no-git", action="store_true", help="smoke and parity only: skip git and mbt_gym")
    freeze.add_argument("--lf-only", action="store_true", help="smoke and parity only: compare LF hashes only")
    for name, text in (("run", "run every task of a batch that may run"), ("status", "read-only scan")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--mode", required=True, choices=sorted(ledger.MODES))
        command.add_argument("--batch-id", required=True)
    proof = commands.add_parser("prove", help="run the wave, then Arm D alone, and compare them")
    proof.add_argument("--wave-batch", required=True)
    proof.add_argument("--solo-batch", required=True)
    parity = commands.add_parser("check-parity", help="compare a finished parity batch with the gate hashes")
    parity.add_argument("--batch-id", required=True)
    chunks = commands.add_parser("check-chunks", help="compare a smoke batch in one chunk with one in several chunks")
    chunks.add_argument("--one-chunk", required=True)
    chunks.add_argument("--chunked", required=True)
    arguments = parser.parse_args(argv)
    if arguments.self_test:
        return 0 if run_self_test() else 1
    if not ledger._same_path(os.getcwd(), ROOT):
        print(f"Run this from the repository root {ROOT}.", file=sys.stderr)
        return 2
    try:
        if arguments.command == "freeze":
            _, sha, batch_root = freeze_batch(
                arguments.mode, arguments.batch_id, phase=arguments.phase, arms=arguments.arms,
                total=arguments.total, chunk=arguments.chunk, workers=arguments.workers,
                wave_batch=arguments.wave_batch, solo_batch=arguments.solo_batch, parent=arguments.parent,
                parity_batch=arguments.parity_batch, check_git=not arguments.no_git,
                strict_raw=not arguments.lf_only, decided_utc=arguments.decided_utc)
            print(f"frozen {batch_root / ledger.BATCH_FILE}\nbatch SHA-256 {sha}")
            for name, digest in seed_source_hashes().items():
                print(f"{name} SHA-256 {digest}")
            return 0
        if arguments.command in ("run", "prove"):
            print("Before a long batch: plug in the laptop. While this runs, Windows is asked not to sleep.")
            keep_awake(True)
            try:
                if arguments.command == "run":
                    return run_batch(arguments.mode, arguments.batch_id)[0]
                return prove(arguments.wave_batch, arguments.solo_batch)[0]
            finally:
                keep_awake(False)
        if arguments.command == "status":
            return 0 if print_status(arguments.mode, arguments.batch_id)["training_complete"] else 1
        if arguments.command == "check-parity":
            spec, _, _ = ledger.load_batch_spec(ROOT, "parity", arguments.batch_id)
            found = ledger.verify_parity_batch(ROOT, spec)
            frozen = spec["provenance"]
            strict = frozen["git_checked"] and frozen["mbt_gym_checked"] and frozen["strict_raw_hashes"]
            print(f"parity passed: {found['hashes']}")
            print("frozen with every check, so it is eligible to authorise a main or parallel_proof batch of the same "
                  "code" if strict else "frozen with weaker checks: a diagnostic result that cannot authorise a main "
                  "or parallel_proof batch")
            return 0
        if arguments.command == "check-chunks":
            found, notes = check_chunks(arguments.one_chunk, arguments.chunked)
            for line in notes:
                print(line)
            for arm, differ in sorted(found.items()):
                print(f"Arm {arm}: " + ("identical" if not differ else f"differs in {differ}"))
            return 0 if not any(found.values()) else 1
    except ledger.VerificationError as error:
        print(f"NOT DONE:\n{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; interrupted attempts stay as crashes. If the last lines above say \"every worker ... has "
              "exited; batch.lock released\", every worker is confirmed exited. If they say \"batch.lock kept\", "
              "check by hand as they describe.", file=sys.stderr)
        return 130
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
