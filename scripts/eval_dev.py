"""Offline development evaluation of the Stage 3 batches: learning curves on the development market (seed
21,000,000, 1,000 episodes, deterministic policy), the initial quote moments of every seed and the list for Module 6.

    python -B scripts/eval_dev.py smoke --batch-id k01 --eval-id e01
    python -B scripts/eval_dev.py run --eval-id e01 --smoke k01/e01 [--reason TEXT for a repeat]
    python -B scripts/eval_dev.py verify --mode main --batch-id b01 --eval-id e01

Outputs go to results/raw/stage3-dev/<mode>/<batch_id>/<eval_id>/, verification.json last. Exit codes: 0 finished,
1 BLOCKED, an error, Ctrl+C or a verify problem, 2 refused. The console never shows a reward.
"""

import argparse
import gzip
import hashlib
import importlib
import io
import math
import os
import platform
import re
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if __name__ == "__main__":
    # One thread for OpenMP, MKL and OpenBLAS before numpy and torch are imported; src from the repository root.
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True

import src.run_ledger as ledger  # noqa: E402
import src.train_worker as worker  # noqa: E402
from scripts.train_arms import other_lock_problems, parity_evidence_problems  # noqa: E402

EVAL_ROOT_REL = "results/raw/stage3-dev"
SOURCE_REL = "scripts/eval_dev.py"
EVAL_ID_RE = re.compile(r"e(0[1-9]|[1-9][0-9])\Z")
MAIN_BATCH_ID = "b01"
EVAL_MODES = ("main", "smoke")
SCHEMA = "stage3_dev_eval_slim"

DEV_SEED = ledger.DEV_CURVE_SEED
STAGE2_DEV_SEED = 10_000_000
N_EPISODES = ledger.N_EPISODES
N_STEPS = ledger.PPO_N_STEPS
# Tolerances of scripts/ppo_eval.py and the near-bound band of Plan.md (L87), fixed before any evaluation.
REPLAY_TOLERANCE = 1e-8
IDENTITY_TOLERANCE = 1e-9
NEAR_BOUND = 1e-6
MOMENT_TOLERANCE = 0.05
MOMENT_DRAW_SET = "all_1024"
STATISTICS = ("mean_bid", "mean_ask", "sd_bid", "sd_ask", "correlation")
COMPARED_ARMS = ("B", "C", "D")
# B and D carry the frozen calibration, so a gap there is a missed matching target and a confound. C keeps the head
# of A and ties its two log standard deviations, so its gaps are structural: recorded, never a confound.
FLAG_KINDS = {"B": "calibration target not met", "C": "structure gap", "D": "calibration target not met"}

PASS, CONFOUNDS, DIAGNOSTIC, BLOCKED = "PASS", "PASS_WITH_CONFOUNDS", "DIAGNOSTIC", "BLOCKED"
VERDICTS = (PASS, CONFOUNDS, DIAGNOSTIC, BLOCKED)
HANDOVER_VERDICTS = (PASS, CONFOUNDS)
EXIT_OK, EXIT_BLOCKED, EXIT_REFUSED = 0, 1, 2
REASON_LIMIT = 500
LOCK_TRIES, LOCK_PAUSE = 5, 0.2

CURVE_FILE = "curve.csv"
SUMMARY_FILE = "summary.csv"
MOMENTS_FILE = "moments.json"
VERIFICATION_FILE = "verification.json"
RAW_COLUMNS = 4
GRID_STATES, PROBE_DRAWS = 900, 1024
PAIRS_PER_ARM = GRID_STATES * PROBE_DRAWS
# calibration_grid as float64 bytes: k outer, q inner, the state (q, k / 100).
GRID_SHA256 = hashlib.sha256(b"".join(struct.pack("<dd", float(q), k / 100) for k in range(100)
                                      for q in range(-4, 5))).hexdigest()
SIDES = ("bid", "ask")
BOUND_COUNTS = tuple(f"{side}_{kind}" for side in SIDES for kind in ("at_zero", "near_zero", "at_h", "near_h"))
EPISODE_FLOATS = ("initial_inventory", "terminal_inventory", "reward", "pnl", "running_penalty", "terminal_penalty",
                  "mean_abs_inventory")
EPISODE_COLUMNS = ("seed", "arm", "timesteps", "episode") + EPISODE_FLOATS + BOUND_COUNTS
EPISODE_INTS = frozenset(("seed", "timesteps", "episode") + BOUND_COUNTS)
CURVE_MEANS = ("pnl", "running_penalty", "terminal_penalty", "mean_abs_inventory", "terminal_inventory")
CURVE_COLUMNS = (("seed", "arm", "timesteps", "episodes", "reward_mean", "reward_sd", "reward_se")
                 + tuple(f"{name}_mean" for name in CURVE_MEANS) + ("terminal_abs_inventory_mean",)
                 + tuple(f"{name}_rate" for name in BOUND_COUNTS))
CURVE_INTS = frozenset(("seed", "timesteps", "episodes"))
SUMMARY_MEANS = CURVE_COLUMNS[7:]
SUMMARY_COLUMNS = ("arm", "timesteps", "seeds", "reward_mean", "reward_sd_across_seeds") + SUMMARY_MEANS
SUMMARY_INTS = frozenset(("timesteps", "seeds"))

RULES = {
    "dev_curve_seed": DEV_SEED, "market_stream_seeds": [DEV_SEED + offset for offset in range(4)],
    "stage2_dev_seed_never_used": STAGE2_DEV_SEED, "episodes": N_EPISODES, "steps": N_STEPS,
    "policy": "deterministic, symmetric_policy.deterministic_quotes, depths fed to the raw market",
    "reward_sum": "float64, step by step", "x_axis": "num_timesteps read from each checkpoint",
    "identity_tolerance": IDENTITY_TOLERANCE, "replay_tolerance": REPLAY_TOLERANCE, "near_bound": NEAR_BOUND,
    "moment_draw_set": MOMENT_DRAW_SET, "moment_tolerance": MOMENT_TOLERANCE,
    "moment_rule": "flag when the unrounded |difference| > 0.05; B and D: calibration target not met, a confound "
                   "(PASS_WITH_CONFOUNDS); C: structure gap, recorded but the verdict is unchanged; no model is "
                   "dropped and nothing is recalibrated",
    "float_format": "17 significant digits", "hashes": "SHA-256 of the decompressed LF text",
}


class Refusal(RuntimeError):
    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


class EvaluationError(RuntimeError):
    pass


def say(text):
    print(f"[{ledger.utc_now()}] {text}", flush=True)


def need(condition, message):
    if not condition:
        raise EvaluationError(message)


# Canonical tables and files

def number_text(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        raise TypeError("a table cell cannot be true or false")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"the value {value!r} is not finite")
        return format(value, ".17g")
    if isinstance(value, str) and value in ledger.ARMS:
        return value
    raise TypeError(f"{value!r} cannot go into a table")


def table_text(columns, rows):
    lines = [",".join(columns)]
    lines += [",".join(number_text(row[name]) for name in columns) for row in rows]
    return "\n".join(lines) + "\n"


def parse_table(text, columns, ints):
    lines = text[:-1].split("\n") if text.endswith("\n") else [""]
    if lines[0] != ",".join(columns):
        raise ValueError(f"the header is {lines[0][:120]!r}, not the fixed column order")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split(",")
        if len(cells) != len(columns):
            raise ValueError(f"line {number} has {len(cells)} cells, not {len(columns)}")
        row = {name: cell if name == "arm" else None if cell == "" else int(cell) if name in ints else float(cell)
               for name, cell in zip(columns, cells)}
        if ",".join(number_text(row[name]) for name in columns) != line:
            raise ValueError(f"line {number} is not in the canonical form")
        rows.append(row)
    return rows


def mean(values):
    return math.fsum(values) / len(values)


def sample_sd(values, centre):
    if len(values) < 2:
        return None
    return math.sqrt(math.fsum((value - centre) ** 2 for value in values) / (len(values) - 1))


def arm_order(key):
    return ledger.ARMS.index(key)


def curve_rows(episodes):
    """One curve row per (seed, arm, timesteps) from the episode rows."""
    groups = {}
    for row in episodes:
        groups.setdefault((row["seed"], row["arm"], row["timesteps"]), []).append(row)
    rows = []
    for key in sorted(groups, key=lambda item: (item[0], arm_order(item[1]), item[2])):
        items = groups[key]
        if [item["episode"] for item in items] != list(range(N_EPISODES)):
            raise ValueError(f"{key} does not hold the episodes 0 to {N_EPISODES - 1} once each, in order")
        rewards = [item["reward"] for item in items]
        centre = mean(rewards)
        spread = sample_sd(rewards, centre)
        row = {"seed": key[0], "arm": key[1], "timesteps": key[2], "episodes": len(items), "reward_mean": centre,
               "reward_sd": spread, "reward_se": spread / math.sqrt(len(items))}
        for name in CURVE_MEANS:
            row[f"{name}_mean"] = mean([item[name] for item in items])
        row["terminal_abs_inventory_mean"] = mean([abs(item["terminal_inventory"]) for item in items])
        for name in BOUND_COUNTS:
            row[f"{name}_rate"] = sum(item[name] for item in items) / (len(items) * N_STEPS)
        rows.append(row)
    return rows


def summary_rows(curve):
    """One row per (arm, timesteps)."""
    groups = {}
    for row in curve:
        groups.setdefault((row["arm"], row["timesteps"]), []).append(row)
    rows = []
    for key in sorted(groups, key=lambda item: (arm_order(item[0]), item[1])):
        items = sorted(groups[key], key=lambda item: item["seed"])
        means = [item["reward_mean"] for item in items]
        centre = mean(means)
        row = {"arm": key[0], "timesteps": key[1], "seeds": len(items), "reward_mean": centre,
               "reward_sd_across_seeds": sample_sd(means, centre)}
        for name in SUMMARY_MEANS:
            row[name] = mean([item[name] for item in items])
        rows.append(row)
    return rows


def identity_gap(episodes):
    return max((abs(row["reward"] - (row["pnl"] - row["running_penalty"] - row["terminal_penalty"]))
                for row in episodes), default=0.0)


def identity_gap_problems(episodes, label):
    worst = identity_gap(episodes)
    if worst > IDENTITY_TOLERANCE:
        return [f"{label}: the reward differs from PnL minus the penalties by {worst!r}"]
    return []


def episode_block_lines(seed, arm, timesteps, result):
    floats = [[number_text(float(value)) for value in result[name].tolist()] for name in EPISODE_FLOATS]
    counts = [[str(int(value)) for value in result[name].tolist()] for name in BOUND_COUNTS]
    head = f"{seed},{arm},{timesteps},"
    return [head + str(episode) + "," + ",".join(column[episode] for column in floats + counts)
            for episode in range(N_EPISODES)]


def episodes_text(seed, blocks):
    lines = [",".join(EPISODE_COLUMNS)]
    for arm, timesteps in sorted(blocks, key=lambda item: (arm_order(item[0]), item[1])):
        lines += episode_block_lines(seed, arm, timesteps, blocks[(arm, timesteps)])
    return "\n".join(lines) + "\n"


def episodes_name(seed):
    return f"episodes_{ledger.seed_dir_name(seed)}.csv.gz"


def gzip_bytes(name, text):
    buffer = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as stream:
        stream.write(text.encode("utf-8"))
    return buffer.getvalue()


def output_record(name, data, text_bytes, rows):
    return {"bytes": len(data), "file": name, "file_sha256": ledger.sha256_bytes(data),
            "rows": rows, "text_sha256": ledger.sha256_bytes(text_bytes)}


def publish_table(folder, name, text):
    raw = text.encode("utf-8")
    data = gzip_bytes(name[:-3], text) if name.endswith(".gz") else raw
    with open(Path(folder) / name, "xb") as handle:
        handle.write(data)
    return output_record(name, data, raw, text.count("\n") - 1)


def publish_json(folder, name, obj):
    ledger.write_json_exclusive(Path(folder) / name, obj)
    data = ledger.canonical_bytes(obj)
    return output_record(name, data, data, None)


def read_text(path):
    data = Path(path).read_bytes()
    raw = gzip.decompress(data) if str(path).endswith(".gz") else data
    return data, raw


# Verdicts and moment flags

def moment_flags(differences):
    flags = []
    for arm in COMPARED_ARMS:
        for key in STATISTICS:
            value = differences[arm][key]
            if abs(value) > MOMENT_TOLERANCE:
                flags.append({"arm": arm, "changes_verdict": arm in ledger.CALIBRATED_ARMS, "difference": value,
                              "kind": FLAG_KINDS[arm], "statistic": key})
    return flags


def flag_counts(flags):
    return {kind: sum(1 for flag in flags if flag["kind"] == kind) for kind in sorted(set(FLAG_KINDS.values()))}


def expected_verdict(mode, blocked, on_pin, source_clean, confounds):
    if blocked:
        return BLOCKED
    if mode != "main" or not on_pin or not source_clean:
        return DIAGNOSTIC
    return CONFOUNDS if confounds else PASS

# Numeric code: imported only when a batch is evaluated, after the thread variables are set

_LIB = None


def load_numeric():
    global _LIB
    if _LIB is None:
        lib = worker.load_training_modules()
        lib.ppo_train = importlib.import_module("ppo_train")
        lib.check_env = importlib.import_module("check_env")
        lib.index = importlib.import_module("mbt_gym.gym.index_names")
        _LIB = lib
    return _LIB


def measure_runtime(lib):
    return worker.runtime_fingerprint(lib)


def grid_hash(lib, model, arm):
    return worker.grid_quote_hash(lib, model, arm)


def checked_bytes(path, entry):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), f"{path.name} is missing or not a plain file")
    data = path.read_bytes()
    need(len(data) == entry["bytes"], f"{path.name} has {len(data)} bytes, the record says {entry['bytes']}")
    need(ledger.sha256_bytes(data) == entry["sha256"], f"{path.name} does not match its recorded SHA-256")
    return data


def load_checkpoint(lib, path, entry, arm, seed):
    """Loads the model from the verified bytes (CPU, no environment) and checks it against its record."""
    data = checked_bytes(path, entry)
    name = Path(path).name
    before = lib.factory.rng_fingerprint()
    with lib.factory.preserved_global_rng():
        model = lib.PPO.load(io.BytesIO(data), env=None, device="cpu")
    need(lib.factory.rng_fingerprint() == before, f"loading {name} moved a global random generator")
    need(model.get_env() is None, f"{name} was loaded with an environment")
    lib.factory.validate_arm_model(model, arm, seed)
    steps = model.num_timesteps
    need(type(steps) is int and steps == entry["timesteps"],
         f"{name} holds {steps!r} steps, the record says {entry['timesteps']}")
    need(lib.factory.parameter_hash(model) == entry["param_hash"], f"{name} has another parameter hash")
    need(worker.adam_hash(model) == entry["adam_hash"], f"{name} has another Adam hash")
    return model


def check_done(np, done, step, label):
    done = np.asarray(done)
    need(done.dtype == np.bool_ and done.shape == (N_EPISODES,),
         f"{label}: the done flags of step {step} have the dtype {done.dtype} and the shape {done.shape}")
    need(bool(np.all(done == (step == N_STEPS))), f"{label}: the done flags of step {step} are wrong; every "
                                                  f"episode must end at step {N_STEPS}")


def play(lib, model, arm):
    """Plays the 1,000 episodes of a new development market once with the deterministic policy."""
    np, index, ppo_train = lib.np, lib.index, lib.ppo_train
    inventory, time_column = index.INVENTORY_INDEX, index.TIME_INDEX
    cash, price = index.CASH_INDEX, index.ASSET_PRICE_INDEX
    settings = ppo_train.NOTEBOOK_MARKET
    step_size = lib.check_env.TERMINAL_TIME / N_STEPS
    need((settings["per_step_penalty"], settings["terminal_penalty"], step_size) == (0.5, 0.001, 0.01),
         "the market penalties or the step size are not phi = 0.5, alpha = 0.001 and dt = 0.01")
    market = ppo_train.make_market(DEV_SEED)
    ppo_train.check_market(market)
    need(lib.factory.market_streams(market) == lib.factory.fresh_streams(DEV_SEED),
         "the development market does not start from the fresh generators of its seed")
    obs = market.reset()
    need(isinstance(obs, np.ndarray) and obs.shape == (N_EPISODES, RAW_COLUMNS) and bool(np.isfinite(obs).all()),
         f"the first observation is not {N_EPISODES} finite rows of {RAW_COLUMNS} columns")
    width = RAW_COLUMNS
    initial_inventory = np.array(obs[:, inventory], dtype=np.float64, copy=True)
    initial_wealth = np.array(obs[:, cash] + initial_inventory * obs[:, price], dtype=np.float64, copy=True)
    totals = np.zeros(N_EPISODES)
    abs_inventory = np.zeros(N_EPISODES)
    squared_inventory = np.zeros(N_EPISODES)
    counts = {name: np.zeros(N_EPISODES, dtype=np.int64) for name in BOUND_COUNTS}
    upper = np.float32(lib.action_maps.H)
    midprice = hashlib.sha256(np.ascontiguousarray(obs[:, price]).tobytes())
    for step in range(1, N_STEPS + 1):
        abs_inventory += np.abs(obs[:, inventory])
        quotes = lib.symmetric.deterministic_quotes(model, arm, obs[:, [inventory, time_column]])
        wide = quotes.astype(np.float64)
        for column, side in enumerate(SIDES):
            counts[f"{side}_at_zero"] += quotes[:, column] == np.float32(0.0)
            counts[f"{side}_near_zero"] += wide[:, column] <= NEAR_BOUND
            counts[f"{side}_at_h"] += quotes[:, column] == upper
            counts[f"{side}_near_h"] += wide[:, column] >= float(upper) - NEAR_BOUND
        obs, reward, done, _ = market.step(quotes)
        reward = np.asarray(reward)
        need(reward.dtype == np.float64 and reward.shape in ((N_EPISODES,), (N_EPISODES, 1)),
             f"step {step} gave rewards of dtype {reward.dtype} and shape {reward.shape}")
        reward = reward.reshape(-1)
        need(isinstance(obs, np.ndarray) and obs.shape == (N_EPISODES, width),
             f"step {step} gave observations of the shape {getattr(obs, 'shape', None)}")
        need(bool(np.isfinite(obs).all()) and bool(np.isfinite(reward).all()),
             f"an observation or a reward of step {step} is not finite")
        check_done(np, done, step, "raw market")
        totals += reward
        squared_inventory += obs[:, inventory] ** 2
        midprice.update(np.ascontiguousarray(obs[:, price]).tobytes())
    need(bool(np.allclose(obs[:, time_column], lib.check_env.TERMINAL_TIME)),
         "the raw market reset itself after the last step")
    terminal_inventory = np.array(obs[:, inventory], dtype=np.float64, copy=True)
    pnl = obs[:, cash] + terminal_inventory * obs[:, price] - initial_wealth
    running = settings["per_step_penalty"] * step_size * squared_inventory
    terminal = settings["terminal_penalty"] * terminal_inventory ** 2
    gap = float(np.abs(totals - (pnl - running - terminal)).max())
    need(gap <= IDENTITY_TOLERANCE, f"the reward differs from PnL minus the penalties by {gap!r}")
    result = {"initial_inventory": initial_inventory, "terminal_inventory": terminal_inventory, "reward": totals,
              "pnl": pnl, "running_penalty": running, "terminal_penalty": terminal,
              "mean_abs_inventory": abs_inventory / N_STEPS, "identity_gap": gap,
              "crn": {"initial_inventory_sha256": hashlib.sha256(initial_inventory.tobytes()).hexdigest(),
                      "market_end_sha256": worker.market_fingerprint(lib, market),
                      "midprice_sha256": midprice.hexdigest()}}
    result.update(counts)
    for name in EPISODE_FLOATS:
        need(bool(np.isfinite(result[name]).all()), f"the episode values {name} are not finite")
    return result


def checked_play(lib, model, arm):
    before, parameters = lib.factory.rng_fingerprint(), lib.factory.parameter_hash(model)
    result = play(lib, model, arm)
    need(lib.factory.rng_fingerprint() == before, f"Arm {arm}: the evaluation moved a global random generator")
    need(lib.factory.parameter_hash(model) == parameters, f"Arm {arm}: the evaluation changed the model")
    return result


def replay_through_environment(lib, model, arm):
    """The second quote path."""
    np = lib.np
    before = lib.factory.rng_fingerprint()
    market, wrapper, env = lib.factory.build_environment(arm, DEV_SEED)
    try:
        lib.factory.environment_chain(env, arm, market)
        need(lib.factory.market_streams(market) == lib.factory.fresh_streams(DEV_SEED),
             "the replay market does not start from the fresh generators of its seed")
        obs = env.reset()
        width = lib.symmetric.OBS_DIM
        need(isinstance(obs, np.ndarray) and obs.shape == (N_EPISODES, width) and bool(np.isfinite(obs).all()),
             f"Arm {arm}: the first replay observation is not {N_EPISODES} finite rows of {width} columns")
        totals = np.zeros(N_EPISODES)
        for step in range(1, N_STEPS + 1):
            actions, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, _ = env.step(actions)
            need(isinstance(obs, np.ndarray) and obs.shape == (N_EPISODES, width) and bool(np.isfinite(obs).all()),
                 f"Arm {arm}: the replay observations of step {step} are not finite rows of the shape "
                 f"{(N_EPISODES, width)}")
            rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
            need(rewards.shape == (N_EPISODES,) and bool(np.isfinite(rewards).all()),
                 f"Arm {arm}: the replay rewards of step {step} are not 1,000 finite numbers")
            check_done(np, dones, step, f"Arm {arm} replay")
            totals += rewards
        if wrapper is not None:
            need(wrapper.map_calls == N_STEPS,
                 f"Arm {arm}: the wrapper mapped {wrapper.map_calls} times, not once a step")
    finally:
        env.close()
    need(lib.factory.rng_fingerprint() == before, f"Arm {arm}: the replay moved a global random generator")
    return totals


def bound_counts(lib, quotes):
    np = lib.np
    pairs = quotes.reshape(-1, 2)
    wide = pairs.astype(np.float64)
    upper = np.float32(lib.action_maps.H)
    found = {}
    for column, side in enumerate(SIDES):
        found[f"{side}_at_zero"] = int((pairs[:, column] == np.float32(0.0)).sum())
        found[f"{side}_near_zero"] = int((wide[:, column] <= NEAR_BOUND).sum())
        found[f"{side}_at_h"] = int((pairs[:, column] == upper).sum())
        found[f"{side}_near_h"] = int((wide[:, column] >= float(upper) - NEAR_BOUND).sum())
    return found


def depth_summary(lib, quotes):
    wide = quotes.astype(lib.np.float64)
    summary = {"counts": bound_counts(lib, quotes), "states": int(quotes.shape[0])}
    for column, side in enumerate(SIDES):
        values = wide[:, column].tolist()
        summary[side] = {"max": max(values), "mean": mean(values), "min": min(values)}
    return summary


def sampled_boundary(lib, policy, arm, grid, noise, pooled):
    quotes, _ = lib.calib.sampled_quotes(policy, arm, grid, noise)
    counts = bound_counts(lib, quotes)
    pairs = int(quotes.shape[0] * quotes.shape[1])
    for column, side in enumerate(SIDES):
        need(counts[f"{side}_at_zero"] == pooled["counts"]["exact_zero"][column]
             and counts[f"{side}_at_h"] == pooled["counts"]["exact_h"][column]
             and counts[f"{side}_near_zero"] + counts[f"{side}_near_h"] == pooled["counts"]["near_bound"][column],
             f"Arm {arm}: the {side} boundary counts per end do not add up to the counts of measure_policies")
    return {"counts": counts, "pairs_per_side": pairs,
            "rates": {name: value / pairs for name, value in counts.items()}}


def moment_probe(lib):
    calib = lib.calib
    before = lib.factory.rng_fingerprint()
    need(tuple(calib.STATISTICS) == STATISTICS, "calibration.STATISTICS is not the five statistics of this script")
    need(calib.TOLERANCE == MOMENT_TOLERANCE, "calibration.TOLERANCE is not 0.05")
    grid, noise = calib.calibration_grid(), calib.noise_table()
    calib.check_inputs(grid, noise)
    need(lib.factory.rng_fingerprint() == before, "building the moment grid and noise moved a global generator")
    facts = {"draw_set": MOMENT_DRAW_SET, "draws": int(calib.DRAWS), "ddof": 0,
             "grid_sha256": hashlib.sha256(grid.tobytes()).hexdigest(), "grid_states": int(calib.STATES),
             "noise_seeds": list(calib.NOISE_SEEDS),
             "noise_sha256": hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
             "order": "k outer, q inner (calibration_grid)", "pairs_per_arm": int(calib.STATES * calib.DRAWS),
             "policies_per_arm": 1, "reference_arm": "A of the same seed"}
    return grid, noise, facts


def measure_seed(lib, seed, models, grid, noise):
    """The achieved initial moments of one seed."""
    calib = lib.calib
    before = lib.factory.rng_fingerprint()
    hashes = {arm: lib.factory.parameter_hash(models[arm]) for arm in ledger.ARMS}
    policies = {arm: [models[arm].policy] for arm in ledger.ARMS}
    measurement = calib.measure_policies(policies, grid, noise, draw_sets={MOMENT_DRAW_SET: calib.ALL_DRAWS})
    table = measurement["draw_sets"][MOMENT_DRAW_SET]
    deterministic = {arm: depth_summary(lib, lib.symmetric.deterministic_quotes(models[arm], arm, grid))
                     for arm in ledger.ARMS}
    sampled = {arm: sampled_boundary(lib, models[arm].policy, arm, grid, noise, table[arm]) for arm in ledger.ARMS}
    need(lib.factory.rng_fingerprint() == before, f"seed {seed}: the moment measurement moved a global generator")
    need({arm: lib.factory.parameter_hash(models[arm]) for arm in ledger.ARMS} == hashes,
         f"seed {seed}: the moment measurement changed a step-0 model")
    arms, differences = {}, {}
    for arm in ledger.ARMS:
        entry = table[arm]
        need(entry["pairs"] == calib.STATES * calib.DRAWS, f"seed {seed}, Arm {arm}: {entry['pairs']} quote pairs")
        need(sampled[arm]["pairs_per_side"] == entry["pairs"], f"seed {seed}, Arm {arm}: sampled pairs differ")
        arms[arm] = {"deterministic_depths": deterministic[arm],
                     "deterministic_depths_measure_policies": measurement["deterministic"][arm],
                     "pairs": entry["pairs"],
                     "sampled_boundary": {key: entry[key] for key in ("counts", "exact_h", "exact_zero", "near_bound")},
                     "sampled_boundary_by_end": sampled[arm],
                     "statistics": dict(entry["statistics"]), "step0_param_hash": hashes[arm]}
    for arm in COMPARED_ARMS:
        differences[arm] = {key: arms[arm]["statistics"][key] - arms["A"]["statistics"][key] for key in STATISTICS}
        need(differences[arm] == table[arm]["gaps"], f"seed {seed}, Arm {arm}: the gaps of measure_policies differ")
    return {"arms": arms, "differences": differences, "flags": moment_flags(differences), "seed": seed}

# Provenance. Source files are read from the checkout this script runs from (ROOT).

DEPENDENCY_FILES = (SOURCE_REL, *worker.SEED_SOURCES, ledger.RECEIPT_REL_PATH, ledger.CALIBRATION_REL_PATH,
                    "configs/seed_registry.json")


def dependency_record():
    """Hashes of this script, the imported repository modules and the frozen inputs; git and mbt_gym state."""
    modules = {Path(module.__file__).resolve().relative_to(ROOT.resolve()).as_posix() for module in list(
        sys.modules.values()) if getattr(module, "__file__", None) and worker._under(module.__file__, ROOT)}
    names = sorted(modules | set(DEPENDENCY_FILES))
    files = {name: ledger.hash_record_of_file(ROOT / name) if (ROOT / name).is_file() else None for name in names}
    git = ledger.git_state(ROOT, names)
    mbt = ledger.git_state(ROOT.parent / "mbt_gym") if (ROOT.parent / "mbt_gym").is_dir() else {}
    return {"clean": git["status"] == "ok" and git["clean"] is True and None not in files.values(),
            "dirty": git["dirty"], "files": files, "head_commit": git["commit"],
            "mbt_gym_clean": mbt.get("clean") is True, "mbt_gym_commit": mbt.get("commit")}


def same(first, second):
    try:
        return ledger.canonical_bytes(first) == ledger.canonical_bytes(second)
    except (TypeError, ValueError):
        return False


def import_problems(spec):
    allowed = set(spec["provenance"]["frozen_files"]) | set(ledger.REQUIRED_MAIN_INPUTS) | {SOURCE_REL}
    return worker.import_closure_problems(dict(sys.modules), allowed, root=ROOT, mbt_gym_dir=ROOT.parent / "mbt_gym")


def seed_rule_problems(lib, spec):
    """The development market seed: registered, not the Stage 2 seed, no stream shared with a training seed."""
    found = []
    streams = set(lib.check_env.market_seeds(DEV_SEED).values())
    if DEV_SEED != 21_000_000 or streams != set(RULES["market_stream_seeds"]):
        found.append(f"the development market seed is {DEV_SEED} with the streams {sorted(streams)}")
    if lib.check_env.DEV_SEED != STAGE2_DEV_SEED or STAGE2_DEV_SEED in streams:
        found.append("the Stage 2 development seed would be reused")
    if DEV_SEED not in lib.factory.registry_seeds().get(lib.factory.DEVELOPMENT_ROLE, ()):
        found.append(f"the seed {DEV_SEED} is not registered for {lib.factory.DEVELOPMENT_ROLE}")
    for seed in spec["seeds"]:
        if streams & set(lib.check_env.market_seeds(seed).values()):
            found.append(f"the training seed {seed} shares a stream with the development market")
    return found


def inspect_batch(root, spec, pins):
    """inspect_batch_offline, the seed scripts and, for main, parity evidence and parallel qualification."""
    report = ledger.inspect_batch_offline(root, spec, strict_raw_hashes=True, check_git=True,
                                          check_mbt_gym=True, pins=pins)
    problems = list(report["problems"])
    if spec["provenance"]["git_checked"]:
        problems += worker.seed_source_problems(root, spec["provenance"]["head_commit"])
    if spec["mode"] == "main":
        problems += parity_evidence_problems(root, spec["parent_batch_id"], spec["provenance"], pins)
        try:
            ledger.verify_parallel_qualification(root, spec, pins=pins)
        except ledger.VerificationError as error:
            problems += error.problems
    return {key: report[key] for key in ("problems", "strict_raw_hashes", "unchanged")}, problems


def training_time(record, workers):
    """Wall-clock training window (UTC, 1 s, up to max_workers_configured runs side by side) and guarded seconds."""
    window = ledger._parse_utc(record["train_finished_utc"]) - ledger._parse_utc(record["train_started_utc"])
    return {"guard_seconds": math.fsum(chunk["guard_report"]["seconds"] for chunk in record["chunks"]),
            "max_workers_configured": workers, "train_finished_utc": record["train_finished_utc"],
            "train_started_utc": record["train_started_utc"], "train_window_seconds": int(window.total_seconds()),
            "window_resolution_seconds": 1}


def scan_view(state):
    return {"accepted": {key: [item["accepted_attempt"], item["accepted_sha256"]]
                         for key, item in sorted(state["tasks"].items())},
            "batch_sha256": state["batch_sha256"], "counts": state["counts"], "problems": state["problems"],
            "ready_for_eval": state["ready_for_eval"]}


def expected_counts(spec):
    points = len(spec["tasks"]) * len(spec["checkpoint_steps"])
    return {"arm_curve_points": len(spec["arms"]) * len(spec["checkpoint_steps"]), "episode_rows": points * N_EPISODES,
            "moment_differences": len(COMPARED_ARMS) * len(
        STATISTICS) * len(spec["seeds"]), "points": points, "runs": len(spec["tasks"])}


def output_names(spec):
    return [episodes_name(seed) for seed in spec["seeds"]] + [CURVE_FILE, SUMMARY_FILE, MOMENTS_FILE]


def eval_folder(root, mode, batch_id, eval_id=""):
    return Path(os.path.realpath(root)).joinpath(*EVAL_ROOT_REL.split("/"), mode, batch_id, eval_id)


def read_manifest(path):
    try:
        data = Path(path).read_bytes()
        record = ledger.loads_json_strict(data)
    except (OSError, ValueError, UnicodeDecodeError) as error:
        return None, f"{path} cannot be read: {error}"
    return (record, ledger.sha256_bytes(data)) if isinstance(record, dict) else (None, f"{path} is no JSON object")


def lock_problems(root, batch_root):
    found = [f"{Path(batch_root) / name} exists or cannot be checked: training or an evaluation holds the batch"
             for name in (ledger.LOCK_FILE, ledger.MAINTENANCE_FILE)
             if worker.marker_state(batch_root, name) != "absent"]
    return found + other_lock_problems(root, batch_root)


def main_history(root, sha, own=None):
    """Earlier main folders of b01 and what stops a new official run (hand-over, unreadable or unknown list)."""
    folder, earlier, problems = eval_folder(root, "main", MAIN_BATCH_ID), [], []
    for name in sorted(entry.name for entry in os.scandir(folder) if entry.name != own) if folder.is_dir() else []:
        state = worker.marker_state(folder / name, VERIFICATION_FILE)
        record, digest = read_manifest(folder / name / VERIFICATION_FILE) if state == "present" else ({}, None)
        verdict = record.get("verdict", "unfinished" if state == "absent" else None) if record is not None else None
        if not EVAL_ID_RE.match(name) or verdict is None or record and (
                (record.get("eval_id"), record.get("mode"), record.get("batch_sha256")) != (name, "main", sha)
                or verdict not in VERDICTS or record.get("ready_for_module6") is not (verdict in HANDOVER_VERDICTS)
                or verdict == BLOCKED and not (record.get("failed_stage") and record.get("problems"))):
            problems.append(f"{folder / name}: the list cannot be read or contradicts itself; check by hand")
        elif verdict in HANDOVER_VERDICTS:
            problems.append(f"{name} is already a hand-over list ({verdict}); there is one official evaluation")
        earlier.append({"eval_id": name, "failed_stage": (record or {}).get("failed_stage"), "sha256": digest,
                        "verdict": verdict})
    return earlier, problems


def smoke_citation(root, reference, main_ref, source, runtime):
    """The cited smoke list: finished DIAGNOSTIC of four arms, same b01, sources and runtime, order passed."""
    batch_id, _, eval_id = (reference or "").partition("/")
    path = f"{EVAL_ROOT_REL}/smoke/{batch_id}/{eval_id}/{VERIFICATION_FILE}"
    record, digest = read_manifest(Path(root) / path) if (
        not ledger._batch_id_problem(batch_id) and EVAL_ID_RE.match(eval_id)) else (None, "no --smoke BATCH/EVAL")
    try:
        good = (record["schema"], record["mode"], record["verdict"]) == (SCHEMA, "smoke", DIAGNOSTIC) and same(
            record["main_batch"], main_ref) and same(record["runtime"]["measured"], runtime) and all(same(
                record["source"][key], source[key]) for key in ("clean", "files", "mbt_gym_clean", "mbt_gym_commit")) \
            and record["counts"]["found"] == record["counts"]["expected"] and record["checks"]["order"] == "passed" \
            and sorted({run["arm"] for run in record["records"]}) == list(ledger.ARMS)
    except (KeyError, TypeError):
        good = False
    if not good:
        raise Refusal(f"--smoke {reference}: not a finished four-arm smoke list of {MAIN_BATCH_ID} from these sources "
                      f"and this runtime with a passed reverse-order check ({digest})")
    return {"path": path, "verification_sha256": digest}


def eligibility(root, mode, batch_id, eval_id, pins, reason=None, smoke=None):
    """Read-only checks before anything is written (Refusal, exit 2); a damaged batch is recorded as BLOCKED."""
    if mode not in EVAL_MODES or not EVAL_ID_RE.match(eval_id or "") or (mode == "main" and batch_id != MAIN_BATCH_ID):
        raise Refusal(f"only the main batch {MAIN_BATCH_ID} or a smoke batch, with an id such as e01, is evaluated")
    try:
        spec, sha, batch_root = ledger.load_batch_spec(root, mode, batch_id, pins=pins)
        main_sha = ledger.load_batch_spec(root, "main", MAIN_BATCH_ID, pins=pins)[1]
    except ledger.VerificationError as error:
        raise Refusal(error.problems) from error
    folder = eval_folder(root, mode, batch_id, eval_id)
    problems = lock_problems(root, batch_root) + ([f"{folder} exists; a folder is never reused"] if os.path.lexists(
        folder) else []) + ([] if spec["arms"] == list(ledger.ARMS) else ["the moment check needs all four arms"])
    context = argparse.Namespace(mode=mode, batch_id=batch_id, eval_id=eval_id, spec=spec, sha=sha, reason=reason,
                                 batch_root=batch_root, out_dir=folder, earlier=[], citation=None,
                                 main_ref={"batch_id": MAIN_BATCH_ID, "batch_sha256": main_sha})
    if mode == "main" and not problems:
        runtime = measure_runtime(load_numeric())
        source = dependency_record()
        problems += [] if source["clean"] else [f"commit the evaluator and its modules first ({source['dirty']})"]
        problems += ledger._runtime_problems(runtime, spec["provenance"]["runtime_pins"])
        context.earlier, found = main_history(root, sha)
        problems += found
        if (context.earlier or eval_id != "e01") and not (
                isinstance(reason, str) and reason.strip() and len(reason) <= REASON_LIMIT and reason.isprintable()):
            problems.append("an earlier main folder exists or the id is not e01: --reason must name the failure")
        if not problems:
            context.citation = smoke_citation(root, smoke, context.main_ref, source, runtime)
    if problems:
        raise Refusal(problems)
    try:
        state = ledger.scan_batch_state(root, spec, verify_zip_hashes=True, pins=pins)
    except ledger.VerificationError:
        return context
    if not state["problems"] and not state["all_tasks_completed"]:
        raise Refusal(f"the {mode} batch {batch_id} is not complete: {state['counts']}")
    return context

# One evaluation under the batch lock

REPLAY_TEXT = ("per-episode rewards, deterministic_quotes on the raw market against model.predict in the "
               "environment chain of the arm (a cross-check, together with one wrapper map per step for B and D)")


class Evaluation:
    """The state of one evaluation; a BLOCKED list is built from it, so it shows how far the run got."""

    def __init__(self, context, root, pins, lock):
        self.__dict__.update(vars(context))
        self.root, self.pins, self.lock, self.stage, self.failed_stage = root, pins, lock, "start", None
        self.problems = []
        self.outputs, self.records, self.task_records, self.moments, self.flags, self.curve = [], {}, [], [], [], []
        self.state = self.runtime = self.dependencies = self.inspection = self.probe = self.found = None
        self.on_pin, self.seed_text, self.started_utc, self.clock = False, {}, ledger.utc_now(), time.perf_counter()
        self.checks = {"crn": None, "identity_max_gap": 0.0, "order": "not run", "scans_equal": None,
                       "sources_unchanged": None}

    def require(self, problems):
        if problems:
            self.problems += [line for line in problems if line not in self.problems]
            raise EvaluationError(f"{len(problems)} problem(s) at the stage {self.stage}")

    def task_of(self, seed, arm):
        task = next(task for task in self.spec["tasks"] if (task["seed"], task["arm"]) == (seed, arm))
        item = self.state["tasks"][task["key"]]
        folder = ledger.attempt_dir(self.batch_root, task, int(item["accepted_attempt"][1:]))
        return task, item, self.records[task["key"]], folder

    def play_point(self, lib, task, item, folder, entry, arm, seed):
        """Loads one checkpoint from its verified bytes and plays the development market with it."""
        model = load_checkpoint(lib, folder / entry["file"], entry, arm, seed)
        result = checked_play(lib, model, arm)
        self.checks["crn"] = self.checks["crn"] or dict(result["crn"])
        need(result["crn"] == self.checks["crn"], "an evaluation did not see the common start inventories, price path "
                                                  "and market generator states of the development market")
        self.checks["identity_max_gap"] = max(self.checks["identity_max_gap"], result["identity_gap"])
        return model, result


def final_entry(spec, batch_id, task, item, train_ok):
    """The final point for Module 6: model_final.zip (a copy of the last checkpoint), paths and hashes."""
    last, final = train_ok["checkpoints"][-1], train_ok["model_final"]
    base = f"{spec['root_rel']}/{batch_id}/{task['dir']}/{item['accepted_attempt']}"
    return {"adam_hash": last["adam_hash"], "bytes": final["bytes"], "copy_of_last_checkpoint": True,
            "grid_quote_sha256": train_ok["grid_quote_sha256"], "last_checkpoint_path": f"{base}/{last['file']}",
            "model_final_path": f"{base}/{final['file']}", "model_final_sha256": final["sha256"],
            "param_hash": last["param_hash"], "timesteps": last["timesteps"]}


def final_check(lib, task, record, folder, entry, model, arm):
    """model_final.zip must be the last checkpoint and its grid quotes must give the training grid hash."""
    final = record["model_final"]
    path = folder / final["file"]
    need(final["file"] == ledger.FINAL_MODEL_FILE and path.is_file() and not path.is_symlink(),
         f"{task['key']}: {ledger.FINAL_MODEL_FILE} is missing")
    data = path.read_bytes()
    found = (len(data), ledger.sha256_bytes(data))
    need(same(list(found), [final["bytes"], final["sha256"]]) and same(list(found), [entry["bytes"], entry["sha256"]]),
         f"{task['key']}: {ledger.FINAL_MODEL_FILE} is not the last checkpoint of the record")
    before = lib.factory.rng_fingerprint()
    quotes = grid_hash(lib, model, arm)
    need(lib.factory.rng_fingerprint() == before, f"{task['key']}: the grid quotes moved a global generator")
    need(quotes == record["grid_quote_sha256"], f"{task['key']}: the grid quotes differ from training")


def evaluate_seed(ev, lib, seed, grid, noise):
    """All checkpoints of one seed, final checks, first-seed replays, moments, then its episode table."""
    blocks, starts, runs = {}, {}, []
    for arm in ledger.ARMS:
        (task, item, record, folder), replay = ev.task_of(seed, arm), None
        need([entry["timesteps"] for entry in record["checkpoints"]] == task["checkpoint_steps"],
             f"{task['key']}: the accepted checkpoints are not the frozen schedule {task['checkpoint_steps']}")
        for entry in record["checkpoints"]:
            model, result = ev.play_point(lib, task, item, folder, entry, arm, seed)
            blocks[(arm, entry["timesteps"])] = result
            starts.update({arm: model} if entry["timesteps"] == 0 else {})
            if entry is record["checkpoints"][-1]:
                final_check(lib, task, record, folder, entry, model, arm)
                if seed == ev.spec["seeds"][0]:
                    gap = float(lib.np.abs(replay_through_environment(lib, model, arm) - result["reward"]).max())
                    replay = {"compared": REPLAY_TEXT, "max_abs_difference": gap, "passed": gap <= REPLAY_TOLERANCE,
                              "seed": seed, "timesteps": entry["timesteps"]}
                    need(replay["passed"], f"Arm {arm}: the two quote paths differ by {gap!r}")
        runs.append((task, item, record, replay))
    moments = measure_seed(lib, seed, starts, grid, noise)
    starts.clear()
    for task, item, record, replay in runs:
        ev.task_records.append({
            "accepted_attempt": item["accepted_attempt"], "arm": task["arm"], "complete": True, "checkpoints": [
                {key: entry[key] for key in ledger.CHECKPOINT_KEYS} for entry in record["checkpoints"]],
            "final": final_entry(ev.spec, ev.batch_id, task, item, record), "key": task["key"],
            "moment_flags": [flag for flag in moments["flags"] if flag["arm"] == task["arm"]], "replay_check": replay,
            "seed": seed, "train_ok_sha256": item["accepted_sha256"],
            "training_time": training_time(record, ev.spec["max_workers"])})
    ev.moments.append(moments)
    ev.flags += moments["flags"]
    text = episodes_text(seed, blocks)
    episodes = parse_table(text, EPISODE_COLUMNS, EPISODE_INTS)
    ev.require(identity_gap_problems(episodes, f"seed {seed}"))
    ev.curve += curve_rows(episodes)
    ev.seed_text[seed] = ledger.sha256_bytes(text.encode("utf-8"))
    ev.outputs.append(publish_table(ev.out_dir, episodes_name(seed), text))
    say(f"seed {seed}: {len(blocks)} checkpoints evaluated, moments measured, {episodes_name(seed)} written")


def recompute(folder, outputs, spec):
    """Reads every output again and rebuilds curve, summary and moment flags; returns (problems, found, flags)."""
    problems, texts, curve, flags, differences = [], {}, [], [], 0
    for record in outputs:
        try:
            data, raw = read_text(Path(folder) / record["file"])
            texts[record["file"]] = text = raw.decode("utf-8")
            rows = text.count("\n") - 1 if record["file"].endswith((".csv", ".csv.gz")) else None
            if not same(output_record(record["file"], data, raw, rows), record):
                problems.append(f"{record['file']} differs from its record")
        except (OSError, EOFError, UnicodeDecodeError, gzip.BadGzipFile, zlib.error) as error:
            problems.append(f"{record['file']} cannot be read: {error}")
    for seed in spec["seeds"]:
        try:
            episodes = parse_table(texts[episodes_name(seed)], EPISODE_COLUMNS, EPISODE_INTS)
            if [(row["seed"], row["arm"], row["timesteps"], row["episode"]) for row in episodes] != [
                    (seed, arm, step, episode) for arm in sorted(spec["arms"], key=arm_order)
                    for step in sorted(spec["checkpoint_steps"]) for episode in range(N_EPISODES)]:
                problems.append(f"seed {seed}: the episode rows are not exactly arm, checkpoint, episode in order")
            problems += identity_gap_problems(episodes, f"seed {seed}")
            curve += curve_rows(episodes)
        except (ValueError, KeyError, TypeError) as error:
            problems.append(f"seed {seed}: {error}")
    summary = summary_rows(curve)
    if table_text(CURVE_COLUMNS, curve) != texts.get(CURVE_FILE):
        problems.append(f"{CURVE_FILE} is not the curve of the episode tables")
    if table_text(SUMMARY_COLUMNS, summary) != texts.get(SUMMARY_FILE):
        problems.append(f"{SUMMARY_FILE} is not the summary of the curve")
    try:
        moments = ledger.loads_json_strict(texts[MOMENTS_FILE])
        for entry in moments["seeds"]:
            stats = {arm: entry["arms"][arm]["statistics"] for arm in ledger.ARMS}
            found = {arm: {key: stats[arm][key] - stats["A"][key] for key in STATISTICS} for arm in COMPARED_ARMS}
            flags += moment_flags(found)
            differences += sum(len(values) for values in found.values())
            if not (same(found, entry["differences"]) and same(moment_flags(found), entry["flags"])):
                problems.append(f"seed {entry['seed']}: the stored differences or flags do not follow the rule")
        if [entry["seed"] for entry in moments["seeds"]] != list(spec["seeds"]) or not same(
                flag_counts(flags), moments["flag_counts"]):
            problems.append(f"{MOMENTS_FILE} does not hold the seeds of the batch or its flag counts are wrong")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        problems.append(f"{MOMENTS_FILE} cannot be checked: {error!r}")
    found = {"arm_curve_points": len(summary), "episode_rows": len(curve) * N_EPISODES,
             "moment_differences": differences, "points": len(curve),
             "runs": len({(row["seed"], row["arm"]) for row in curve})}
    return problems, found, flags


def run_stages(ev):
    """The stages after the lock is held and the evaluation folder exists. Returns the verdict."""
    ev.stage = "inspect"
    ev.inspection, problems = inspect_batch(ev.root, ev.spec, ev.pins)
    ev.state = ledger.scan_batch_state(ev.root, ev.spec, verify_zip_hashes=True, pins=ev.pins)
    ev.require(problems + ev.state["problems"] + ([] if ev.state["ready_for_eval"] else ["the batch is not ready"]))
    ev.records = {key: ledger.load_accepted_record(ev.root, ev.spec, ev.state, key) for key in ev.state["tasks"]}
    ev.stage = "sources"
    lib = load_numeric()
    ev.runtime, ev.dependencies = measure_runtime(lib), dependency_record()
    off_pin = ledger._runtime_problems(ev.runtime, ev.spec["provenance"]["runtime_pins"])
    ev.on_pin = not off_pin
    dirty = [] if ev.dependencies["clean"] else ["the evaluator or a module is not committed"]
    main_only = off_pin + dirty if ev.mode == "main" else []
    ev.require(import_problems(ev.spec) + seed_rule_problems(lib, ev.spec) + main_only)
    grid, noise, ev.probe = moment_probe(lib)
    need(ev.probe["grid_sha256"] == GRID_SHA256, "the moment grid is not calibration_grid")
    say(f"{ev.mode} batch {ev.batch_id}: {len(ev.spec['tasks'])} runs, runtime {'pinned' if ev.on_pin else 'other'}")
    ev.stage = "evaluate"
    rng_before = lib.factory.rng_fingerprint()
    for seed in ev.spec["seeds"]:
        evaluate_seed(ev, lib, seed, grid, noise)
    if ev.mode == "smoke":
        ev.stage = "order"
        for seed in reversed(ev.spec["seeds"]):
            blocks = {}
            for arm in reversed(ledger.ARMS):
                task, item, record, folder = ev.task_of(seed, arm)
                for entry in reversed(record["checkpoints"]):
                    blocks[(arm, entry["timesteps"])] = ev.play_point(lib, task, item, folder, entry, arm, seed)[1]
            need(ledger.sha256_bytes(episodes_text(seed, blocks).encode("utf-8")) == ev.seed_text[seed],
                 f"seed {seed}: the reverse-order replay differs")
        ev.checks["order"] = "passed"
    need(lib.factory.rng_fingerprint() == rng_before, "the evaluation moved a global random generator")
    ev.stage = "outputs"
    summary = summary_rows(ev.curve)
    ev.outputs.append(publish_table(ev.out_dir, CURVE_FILE, table_text(CURVE_COLUMNS, ev.curve)))
    ev.outputs.append(publish_table(ev.out_dir, SUMMARY_FILE, table_text(SUMMARY_COLUMNS, summary)))
    ev.outputs.append(publish_json(ev.out_dir, MOMENTS_FILE, {
        "batch_id": ev.batch_id, "batch_sha256": ev.sha, "eval_id": ev.eval_id, "flag_counts": flag_counts(ev.flags),
        "probe": ev.probe, "rule": RULES["moment_rule"], "schema": "stage3_dev_eval_moments", "seeds": ev.moments,
        "tolerance": MOMENT_TOLERANCE, "version": 1}))
    ev.stage = "final_checks"
    state = ledger.scan_batch_state(ev.root, ev.spec, verify_zip_hashes=True, pins=ev.pins)
    ev.checks["scans_equal"] = scan_view(state) == scan_view(ev.state) and all(same(
        ledger.load_accepted_record(ev.root, ev.spec, state, key), record) for key, record in ev.records.items())
    ev.checks["sources_unchanged"] = same([dependency_record(), measure_runtime(lib)], [ev.dependencies, ev.runtime])
    need(ev.checks["scans_equal"] and ev.checks["sources_unchanged"],
         "the batch, an accepted record, the sources, mbt_gym or the runtime changed during the evaluation")
    # The final output check right before the list: exactly these files, sizes, hashes and the rebuilt tables.
    problems, ev.found, _ = recompute(ev.out_dir, ev.outputs, ev.spec)
    if sorted(entry.name for entry in os.scandir(ev.out_dir)) != sorted(output_names(ev.spec)) or not same(
            ev.found, expected_counts(ev.spec)):
        problems.append(f"the folder does not hold exactly the outputs of this batch: {ev.found}")
    ev.require(problems)
    ev.stage = "publish"
    return expected_verdict(ev.mode, False, ev.on_pin, ev.dependencies["clean"],
                            any(flag["changes_verdict"] for flag in ev.flags))


def write_list(ev, verdict):
    """verification.json, last and never replaced, only while this process holds the batch lock."""
    ev.lock.verify()
    publish_json(ev.out_dir, VERIFICATION_FILE, {
        "batch_id": ev.batch_id, "batch_sha256": ev.sha, "checks": ev.checks, "counts": {
            "expected": expected_counts(ev.spec), "found": ev.found}, "earlier_evaluations": ev.earlier,
        "eval_id": ev.eval_id, "eval_seconds": round(time.perf_counter() - ev.clock, 1),
        "failed_stage": ev.failed_stage, "finished_utc": ledger.utc_now(), "inspection": ev.inspection,
        "main_batch": ev.main_ref, "mode": ev.mode, "moment_flags": flag_counts(ev.flags), "moment_probe": ev.probe,
        "outputs": ev.outputs, "problems": ev.problems, "protocol": RULES,
        "ready_for_module6": ev.mode == "main" and verdict in HANDOVER_VERDICTS, "reason": ev.reason,
        "records": ev.task_records, "runtime": {"measured": ev.runtime, "on_pin": ev.on_pin,
                                                "platform": platform.platform()},
        "scan": ev.state and scan_view(ev.state), "schema": SCHEMA, "smoke_citation": ev.citation,
        "source": ev.dependencies, "started_utc": ev.started_utc, "verdict": verdict, "version": 1})
    say(f"verdict {verdict}; {ev.out_dir / VERIFICATION_FILE} SHA-256 "
        f"{ledger.sha256_bytes((ev.out_dir / VERIFICATION_FILE).read_bytes())} (record it in the Lab Notebook)")


def locks_gone(batch_root):
    """batch.lock and batch.lock.maint must be absent after the release (a brief maint hold is retried)."""
    for _ in range(LOCK_TRIES):
        states = {name: worker.marker_state(batch_root, name) for name in (ledger.LOCK_FILE, ledger.MAINTENANCE_FILE)}
        if set(states.values()) == {"absent"}:
            return True
        time.sleep(LOCK_PAUSE)
    say(f"lock files of {batch_root} are {states} after the release: check by hand, never just delete them")
    return False


def evaluate(mode, batch_id, eval_id, *, pins, root, reason=None, smoke=None):
    context, code = eligibility(root, mode, batch_id, eval_id, pins, reason, smoke), EXIT_BLOCKED
    try:
        with ledger.BatchLock(context.batch_root) as lock:
            problems = other_lock_problems(root, context.batch_root)
            if mode == "main" and not same(main_history(root, context.sha), (context.earlier, [])):
                problems.append("the earlier main folders changed before the lock")
            if problems:
                raise Refusal(problems)
            try:
                context.out_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                raise Refusal(f"{context.out_dir} exists; an evaluation folder is never reused") from None
            ev = Evaluation(context, Path(root), pins, lock)
            try:
                write_list(ev, run_stages(ev))
                code = EXIT_OK
            except (EvaluationError, ledger.VerificationError, OSError, ValueError, KeyError, TypeError) as error:
                ev.failed_stage, ev.problems = ev.stage, ev.problems or [f"{type(error).__name__}: {error}"]
                say(f"BLOCKED at the stage {ev.stage}: {ev.problems[0]}")
                if worker.marker_state(ev.out_dir, VERIFICATION_FILE) == "absent":
                    write_list(ev, BLOCKED)
                else:
                    say(f"{VERIFICATION_FILE} already exists and is kept: run verify on it")
            except KeyboardInterrupt:
                say("interrupted; the lock is released. A folder without verification.json is unfinished: note it in "
                    "the Lab Notebook (a new run needs a new id and --reason)")
    finally:
        code = code if locks_gone(context.batch_root) else EXIT_BLOCKED
    return code


def verify(mode, batch_id, eval_id, *, pins, root):
    """Checks a finished evaluation from its files (read-only, no PPO, no ZIP); exit 0 valid, 1 otherwise."""
    if mode not in EVAL_MODES or not EVAL_ID_RE.match(eval_id or "") or ledger._batch_id_problem(batch_id) or (
            mode == "main" and batch_id != MAIN_BATCH_ID):
        raise Refusal(f"{mode}/{batch_id}/{eval_id} is not a valid evaluation identity")
    problems = lock_problems(root, Path(root) / ledger.MODES[mode].root_rel / batch_id)
    try:
        spec, sha, _ = ledger.load_batch_spec(root, mode, batch_id, pins=pins)
    except ledger.VerificationError as error:
        problems += error.problems
    if problems:
        raise Refusal(problems)
    folder = eval_folder(root, mode, batch_id, eval_id)
    record, digest = read_manifest(folder / VERIFICATION_FILE)
    problems = check_list(record, folder, spec, sha, mode, root) if record else [f"{digest}: missing or unfinished"]
    say(f"verify {mode} {batch_id} {eval_id}: verdict {(record or {}).get('verdict')}, SHA-256 {digest}")
    for line in problems[:20]:
        say(f"  problem: {line}")
    return EXIT_BLOCKED if problems else EXIT_OK


def check_list(record, folder, spec, sha, mode, root):
    try:
        if record["verdict"] == BLOCKED:
            return [f"the evaluation is BLOCKED at the stage {record['failed_stage']}: {record['problems'][:1]}"]
        if (record["schema"], record["mode"], record["batch_id"], record["eval_id"], record["batch_sha256"]) != (
                SCHEMA, mode, spec["batch_id"], folder.name, sha):
            return ["the list names another evaluation, or batch.json is not the batch it was made from"]
        if sorted(entry.name for entry in os.scandir(folder)) != sorted(output_names(spec) + [VERIFICATION_FILE]) \
                or [entry["file"] for entry in record["outputs"]] != output_names(spec):
            return ["the folder does not hold exactly the outputs of this batch and verification.json"]
        problems, found, flags = recompute(folder, record["outputs"], spec)
        first = [run for run in record["records"] if run["seed"] == spec["seeds"][0]]
        on_pin = not ledger._runtime_problems(record["runtime"]["measured"], spec["provenance"]["runtime_pins"])
        verdict = expected_verdict(mode, False, on_pin, record["source"]["clean"],
                                   any(flag["changes_verdict"] for flag in flags))
        return problems + [line for good, line in (
            (same(found, expected_counts(spec)) and same(record["counts"]["found"], found), f"the counts are {found}"),
            (sorted(run["key"] for run in record["records"]) == sorted(task["key"] for task in spec["tasks"]),
             "the run records are not the runs of this batch"),
            (record["runtime"]["on_pin"] is on_pin, "the runtime flag does not match the measured runtime"),
            (sorted(run["arm"] for run in first) == sorted(spec["arms"]) and all(
                run["replay_check"]["passed"] is True
                and 0 <= run["replay_check"]["max_abs_difference"] <= REPLAY_TOLERANCE for run in first),
             "a first-seed replay is missing or failed"),
            (record["checks"]["order"] == ("passed" if mode == "smoke" else "not run"), "the order check is wrong"),
            (mode == "smoke" or read_manifest(Path(root) / record["smoke_citation"]["path"])[1] == record[
                "smoke_citation"]["verification_sha256"], "the cited smoke list is missing or changed"),
            ((record["verdict"], record["ready_for_module6"]) == (verdict, mode == "main" and verdict
                                                                  in HANDOVER_VERDICTS), f"the verdict is {verdict}"))
            if not good]
    except (KeyError, TypeError, AttributeError, OSError) as error:
        return [f"{VERIFICATION_FILE} cannot be checked: {error!r}"]


# Self-test: pure checks, the run and verify paths on a stand-in batch of the ledger test helpers (no torch, three
# episodes per point), and real untrained step-0 models of the four arms. No reward is printed.

class Checks:
    def __init__(self):
        self.passed, self.failed = 0, []

    def check(self, name, condition, detail=""):
        self.passed += bool(condition)
        self.failed += [] if condition else [name]
        print(f"{'PASS' if condition else 'FAIL'}  {name}" + ("" if condition or not detail else f": {detail}"))

    def code(self, name, expected, function):
        try:
            found = function()
        except Exception as error:
            found = f"{type(error).__name__}: {error}"
        self.check(name, found == expected, f"got {found!r}")


def _stub_result(np, model):
    rng = np.random.default_rng(int(model["param_hash"][:12], 16))
    result = {"initial_inventory": np.random.default_rng(0).integers(-4, 5, N_EPISODES).astype(np.float64),
              "terminal_inventory": rng.integers(-9, 10, N_EPISODES).astype(np.float64),
              "pnl": rng.normal(size=N_EPISODES), "running_penalty": rng.random(N_EPISODES),
              "mean_abs_inventory": rng.random(N_EPISODES) * 3}
    result["terminal_penalty"] = 0.001 * result["terminal_inventory"] ** 2
    result["reward"] = result["pnl"] - result["running_penalty"] - result["terminal_penalty"]
    result.update({name: rng.integers(0, 10, N_EPISODES) for name in BOUND_COUNTS}, identity_gap=0.0, crn={
        "initial_inventory_sha256": hashlib.sha256(result["initial_inventory"].tobytes()).hexdigest()})
    return result


def _stub_backend(grids, statistics):
    import numpy as np
    stub = argparse.Namespace(factory=argparse.Namespace(rng_fingerprint=lambda: "stand-in"), np=np)
    source = {"clean": True, "dirty": [], "files": {}, "head_commit": "a" * 40, "mbt_gym_clean": True,
              "mbt_gym_commit": ledger.PINS.mbt_gym_commit}

    def moments(lib, seed, models, grid, noise):
        differences = {arm: {key: statistics[arm] - statistics["A"] for key in STATISTICS} for arm in COMPARED_ARMS}
        return {"arms": {arm: {"statistics": {key: statistics[arm] for key in STATISTICS}} for arm in ledger.ARMS},
                "differences": differences, "flags": moment_flags(differences), "seed": seed}
    return {"N_EPISODES": 3, "load_numeric": lambda: stub, "measure_runtime": lambda lib: dict(ledger.PINS.runtime),
            "inspect_batch": lambda root, spec, pins: ({"problems": []}, []), "import_problems": lambda spec: [],
            "seed_rule_problems": lambda lib, spec: [], "dependency_record": lambda: dict(source),
            "moment_probe": lambda lib: (None, None, {"grid_sha256": GRID_SHA256}),
            "load_checkpoint": lambda lib, path, entry, arm, seed: dict(entry, size=len(checked_bytes(path, entry))),
            "checked_play": lambda lib, model, arm: _stub_result(np, model),
            "grid_hash": lambda lib, model, arm: grids[model["param_hash"]],
            "replay_through_environment": lambda lib, model, arm: _stub_result(np, model)["reward"],
            "measure_seed": moments, "parity_evidence_problems": lambda *args, **options: []}


def _swap(changes):
    saved = {name: globals()[name] for name in changes}
    globals().update(changes)
    return saved


def _pure_tests(checks, base):
    rows = [{"seed": seed, "arm": "A", "timesteps": 0, "episode": episode, "reward": float(seed + episode), "pnl": 1.0,
             "running_penalty": 0.0, "terminal_penalty": 0.0, "mean_abs_inventory": 0.0, "terminal_inventory": 0.0,
             "initial_inventory": 0.0, **{name: 0 for name in BOUND_COUNTS}} for seed in (1, 3) for episode in (0, 1)]
    saved = _swap({"N_EPISODES": 2})
    try:
        curve = curve_rows(rows)
        summary = summary_rows(curve)
    finally:
        _swap(saved)
    checks.check("curve means, SD and SE per model, summary mean and sample SD across seeds",
                 [row["reward_mean"] for row in curve] == [1.5, 3.5] and curve[0]["reward_se"] == 0.5
                 and summary[0]["reward_mean"] == 2.5 and abs(summary[0]["reward_sd_across_seeds"] - 2 ** 0.5) < 1e-15)
    text = table_text(CURVE_COLUMNS, curve)
    checks.check("a table reads back to the same floats", parse_table(text, CURVE_COLUMNS, CURVE_INTS) == curve)
    try:
        checks.check("a cell in another text form is refused", not parse_table(text.replace("1.5", "1.50"),
                                                                               CURVE_COLUMNS, CURVE_INTS))
    except ValueError:
        checks.check("a cell in another text form is refused", True)
    exact = {arm: {key: 0.05 if arm == "B" else 0.0 for key in STATISTICS} for arm in COMPARED_ARMS}
    over = {arm: {key: 0.0501 if arm == "C" else 0.0 for key in STATISTICS} for arm in COMPARED_ARMS}
    verdict = lambda flags: expected_verdict("main", False, True, True, any(flag["changes_verdict"] for flag in flags))
    checks.check("a difference of exactly 0.05 is not flagged", moment_flags(exact) == [])
    checks.check("a C gap is a structure gap that leaves PASS", len(moment_flags(over)) == 5
                 and verdict(moment_flags(over)) == PASS)
    checks.check("a B gap gives PASS_WITH_CONFOUNDS", verdict(moment_flags(
        {"B": over["C"], "C": exact["C"], "D": exact["C"]})) == CONFOUNDS)
    checks.check("BLOCKED comes first and smoke is DIAGNOSTIC", expected_verdict("main", True, True, True, True)
                 == BLOCKED and expected_verdict("smoke", False, True, True, False) == DIAGNOSTIC)


def _run_tests(checks, base):
    root, grids, statistics = base / "repo", {}, {"A": 0.5, "B": 0.5, "C": 0.6, "D": 0.5}
    root.mkdir()
    smoke, main_spec = ledger._spec("smoke", batch_id="k01", arms=ledger.ARMS), ledger._spec("main")
    run = lambda *words: main(list(words), root=root)
    smoke_run = lambda eval_id: run("smoke", "--batch-id", "k01", "--eval-id", eval_id)
    main_run = lambda eval_id, *more: run("run", "--eval-id", eval_id, "--smoke", "k01/e01", *more)
    check_run = lambda mode, batch, eval_id: run("verify", "--mode", mode, "--batch-id", batch, "--eval-id", eval_id)
    saved = _swap(_stub_backend(grids, statistics))
    try:
        ledger.write_batch_spec(root, smoke)
        checks.code("smoke refuses (2) while no main batch.json is frozen", 2, lambda: smoke_run("e01"))
        ledger.write_batch_spec(root, main_spec)
        for spec in (smoke, main_spec):
            for task in spec["tasks"]:
                record = ledger._fake_attempt(root / spec["root_rel"] / spec["batch_id"], spec, task, 1)[1]
                grids[record["checkpoints"][-1]["param_hash"]] = record["grid_quote_sha256"]
        smoke_root, main_out = root / smoke["root_rel"] / "k01", eval_folder(root, "main", "b01")
        (smoke_root / ledger.LOCK_FILE).write_text("{}\n")
        checks.code("a batch.lock refuses the evaluation (2)", 2, lambda: smoke_run("e01"))
        checks.code("a batch.lock refuses verify (2)", 2, lambda: check_run("smoke", "k01", "e01"))
        (smoke_root / ledger.LOCK_FILE).unlink()
        checks.code("a stand-in smoke evaluation gives DIAGNOSTIC (0)", 0, lambda: smoke_run("e01"))
        checks.code("verify accepts the smoke list (0)", 0, lambda: check_run("smoke", "k01", "e01"))
        checks.code("an existing folder is never reused (2)", 2, lambda: smoke_run("e01"))
        checks.code("run without --smoke is refused (2)", 2, lambda: run("run", "--eval-id", "e01"))
        checks.code("run on another batch than b01 is refused (2)", 2, lambda: run("run", "--batch-id", "b02",
                                                                                   "--eval-id", "e01"))
        off = _swap({"measure_runtime": lambda lib: dict(ledger.PINS.runtime, system="Elsewhere")})
        checks.code("run on a runtime other than the pinned one is refused (2)", 2, lambda: main_run("e01"))
        _swap(off)
        (main_out / "e05").mkdir(parents=True)
        (main_out / "e05" / VERIFICATION_FILE).write_bytes(b"{damaged")
        checks.code("an earlier main list that cannot be read refuses the run (2)", 2, lambda: main_run("e01"))
        (main_out / "e05" / VERIFICATION_FILE).unlink()
        checks.code("an earlier unfinished main folder needs --reason (2)", 2, lambda: main_run("e06"))
        checks.code("a main evaluation with a reason finishes (0)", 0, lambda: main_run("e06", "--reason", "x"))
        record = read_manifest(main_out / "e06" / VERIFICATION_FILE)[0]
        checks.check("a hand-over list with 40 runs, flags and the earlier folder", record["verdict"] == PASS
                     and record["ready_for_module6"] and len(record["records"]) == 40 and record["moment_flags"] == {
                         "calibration target not met": 0, "structure gap": 50} and record["earlier_evaluations"][0][
                         "verdict"] == "unfinished")
        checks.code("verify accepts the main list (0)", 0, lambda: check_run("main", "b01", "e06"))
        curve = main_out / "e06" / CURVE_FILE
        data = curve.read_bytes()
        curve.write_bytes(data[:-2] + b"9\n")
        checks.code("verify finds one changed byte (1)", 1, lambda: check_run("main", "b01", "e06"))
        curve.write_bytes(data)
        checks.code("a second official evaluation is refused (2)", 2, lambda: main_run("e07", "--reason", "x"))
        bad = _swap({"replay_through_environment": lambda lib, model, arm: _stub_result(lib.np, model)["reward"] + 1})
        checks.code("a failed replay gives BLOCKED (1)", 1, lambda: smoke_run("e02"))
        _swap(bad)
        record = read_manifest(eval_folder(root, "smoke", "k01", "e02") / VERIFICATION_FILE)[0]
        checks.check("the BLOCKED list names its stage and reason", record["verdict"] == BLOCKED
                     and record["failed_stage"] == "evaluate" and record["problems"])
        stop = _swap({"run_stages": lambda ev: (_ for _ in ()).throw(KeyboardInterrupt)})
        checks.code("Ctrl+C gives 1 and releases the lock", 1, lambda: smoke_run("e03"))
        _swap(stop)
        checks.check("the lock is gone after Ctrl+C", locks_gone(smoke_root))
        zip_file = next(path for path in smoke_root.rglob("*.zip") if path.name != ledger.FINAL_MODEL_FILE)
        data = bytearray(zip_file.read_bytes())
        data[len(data) // 2] ^= 1
        zip_file.write_bytes(bytes(data))
        checks.code("a changed checkpoint byte gives BLOCKED (1)", 1, lambda: smoke_run("e04"))
    finally:
        _swap(saved)


def _numeric_tests(checks, base):
    lib = load_numeric()
    calibration = lib.calib.frozen_calibration(ledger.EXPECTED_CALIBRATION_SHA256)
    seed, models = ledger.DEV_TRAIN_SEED, {}
    for arm in ledger.ARMS:
        bundle = lib.factory.build_arm(arm, seed, lib.factory.DEVELOPMENT_ROLE,
                                       calibration if arm in ledger.CALIBRATED_ARMS else None)
        buffer = io.BytesIO()
        bundle.model.save(buffer)
        bundle.env.close()
        path, data = base / f"{arm}.zip", buffer.getvalue()
        path.write_bytes(data)
        entry = {"adam_hash": None, "bytes": len(data), "file": path.name, "timesteps": 0,
                 "param_hash": lib.factory.parameter_hash(bundle.model), "sha256": ledger.sha256_bytes(data)}
        models[arm] = load_checkpoint(lib, path, entry, arm, seed)
    checks.check("four step-0 models load from their verified bytes", len(models) == 4)
    rng_before = lib.factory.rng_fingerprint()
    forward = {(arm, 0): checked_play(lib, models[arm], arm) for arm in ledger.ARMS}
    backward = {(arm, 0): checked_play(lib, models[arm], arm) for arm in reversed(ledger.ARMS)}
    checks.check("forward and reverse order give the same episode table",
                 episodes_text(seed, forward) == episodes_text(seed, backward))
    checks.check("every play sees the same start inventories, price path and generator end states",
                 len({repr(result["crn"]) for result in list(forward.values()) + list(backward.values())}) == 1)
    gap = max(result["identity_gap"] for result in forward.values())
    checks.check("the reward identity holds within 1e-9", gap <= IDENTITY_TOLERANCE, repr(gap))
    checks.check("playing moves no global generator", lib.factory.rng_fingerprint() == rng_before)
    for arm in ledger.ARMS:
        gap = float(lib.np.abs(replay_through_environment(lib, models[arm], arm) - forward[(arm, 0)]["reward"]).max())
        checks.check(f"Arm {arm}: the environment chain with predict gives the same rewards", gap <= REPLAY_TOLERANCE)
    grid, noise, probe = moment_probe(lib)
    moments = measure_seed(lib, seed, models, grid, noise)
    checks.check("15 differences with their flags, 921,600 pairs per arm and 900 grid states",
                 sum(len(values) for values in moments["differences"].values()) == 15
                 and probe["grid_sha256"] == GRID_SHA256 and moments["arms"]["D"]["pairs"] == PAIRS_PER_ARM
                 and all(moments["arms"][arm]["deterministic_depths"]["states"] == 900 for arm in ledger.ARMS))


def run_self_test():
    checks, saved = Checks(), dict(os.environ)
    os.environ.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})
    try:
        with tempfile.TemporaryDirectory(prefix="eval_dev_test_") as name:
            for part, function in (("pure", _pure_tests), ("run", _run_tests), ("numeric", _numeric_tests)):
                (Path(name) / part).mkdir()
                function(checks, Path(name) / part)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    print(f"\n{checks.passed} passed, {len(checks.failed)} failed")
    return not checks.failed


def main(argv=None, pins=ledger.PINS, root=ROOT):
    parser = argparse.ArgumentParser(prog="eval_dev.py", description="Development evaluation of Stage 3 batches.")
    parser.add_argument("--self-test", action="store_true", help="run the tests of this script and exit")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help=f"evaluate the complete main batch {MAIN_BATCH_ID} for Module 6")
    run.add_argument("--batch-id", default=MAIN_BATCH_ID)
    run.add_argument("--smoke", help="the cited smoke list as BATCH/EVAL, for example k01/e01")
    run.add_argument("--reason", help="needed when an earlier main folder exists or the id is not e01")
    smoke = commands.add_parser("smoke", help="evaluate a complete four-arm smoke batch (always DIAGNOSTIC)")
    smoke.add_argument("--batch-id", required=True)
    check = commands.add_parser("verify", help="check a finished evaluation from its files (read-only)")
    check.add_argument("--mode", required=True, choices=EVAL_MODES)
    check.add_argument("--batch-id", required=True)
    run.add_argument("--eval-id", default="e01")
    for command in (smoke, check):
        command.add_argument("--eval-id", required=True)
    arguments = parser.parse_args(argv)
    try:
        if arguments.self_test or arguments.command is None:
            return (EXIT_OK if run_self_test() else EXIT_BLOCKED) if arguments.self_test and not arguments.command \
                else EXIT_REFUSED
        if arguments.command == "verify":
            return verify(arguments.mode, arguments.batch_id, arguments.eval_id, pins=pins, root=root)
        return evaluate("main" if arguments.command == "run" else "smoke", arguments.batch_id, arguments.eval_id,
                        pins=pins, root=root, reason=getattr(arguments, "reason", None),
                        smoke=getattr(arguments, "smoke", None))
    except Refusal as refusal:
        say("refused:\n  " + "\n  ".join(refusal.problems))
        return EXIT_REFUSED
    except KeyboardInterrupt:
        say("interrupted; check the evaluation folder with verify before any new run")
        return EXIT_BLOCKED
    except (ledger.VerificationError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        say(f"stopped: {type(error).__name__}: {error}")
        return EXIT_BLOCKED


if __name__ == "__main__":
    sys.exit(main())
