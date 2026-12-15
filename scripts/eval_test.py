"""Final evaluation of the Stage 3 arms on the held-out test markets (Module 6).

    python -B scripts/eval_test.py self-test
    python -B scripts/eval_test.py probe
    python -B scripts/eval_test.py freeze --probe p02
    python -B scripts/eval_test.py run --id t01

So far it holds the command line, the loading of one final model, its quote table on the full grid, the exact
J_1 and J_0.99 of that table (dp_reference), the probe and the freeze. The probe plays every b01 final model and
the reference policies on the development market 21,000,000, never on a test market. The freeze writes
configs/stage3_test_freeze.json from a passed probe on the pinned runtime; run comes in the next commit.
Probe outputs go to results/raw/stage3-test-probe/b01/<probe_id>/, run.json last; an existing folder is refused.
Exit codes: 0 finished, 1 a failed check or an error, 2 a command that is not ready yet.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if __name__ == "__main__":
    # I start as eval_dev.py does: one thread before numpy and torch are imported, src from the repository root.
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    SCRIPT_FOLDER = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != SCRIPT_FOLDER]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import scripts.dp_reference as dp  # noqa: E402
import scripts.eval_dev as eval_dev  # noqa: E402
import src.run_ledger as ledger  # noqa: E402
import src.train_worker as worker  # noqa: E402

N_STEPS = dp.N_STEPS
N_INVENTORIES = dp.N_STATES
MAX_INVENTORY = dp.MAX_INVENTORY
GAMMAS = (1.0, 0.99)
SIDES = ("bid", "ask")

# The paired contrasts use 10 seeds, so the 95% interval uses the t value of 9 degrees of freedom.
N_SEEDS = 10
T_95_DF9 = 2.262

# Cells of the quote table that I ask again directly from the model: the corners, the start inventories and a
# fixed spread over the rest of the grid. I keep them fixed, so no extra random seed is needed.
FIXED_CELLS = ((0, -100), (0, 100), (99, -100), (99, 100), (0, 0), (0, -4), (0, 4), (50, 0), (99, 0), (98, 1))
SPREAD_CELLS = tuple(((37 * i + 11) % N_STEPS, (53 * i + 29) % N_INVENTORIES - MAX_INVENTORY) for i in range(10))
CHECK_CELLS = FIXED_CELLS + SPREAD_CELLS


class CheckError(RuntimeError):
    """A check of the evaluation failed."""


def need(condition, message):
    if not condition:
        raise CheckError(message)


def say(text):
    print(text, flush=True)


# Loading one final model of the main batch

def final_entry(record):
    """The checkpoint entry that eval_dev.load_checkpoint expects, built from the final point of one hand-off
    record of verification.json. The final ZIP must be the copy of the last checkpoint of the same record."""
    final, last = record["final"], record["checkpoints"][-1]
    key = record["key"]
    need(final["copy_of_last_checkpoint"] is True, f"{key}: the final model is not marked as the last checkpoint")
    need(final["last_checkpoint_path"].endswith("/" + last["file"]),
         f"{key}: the last checkpoint path does not name {last['file']}")
    entry = {"adam_hash": final["adam_hash"], "bytes": final["bytes"], "param_hash": final["param_hash"],
             "sha256": final["model_final_sha256"], "timesteps": final["timesteps"]}
    for name, value in entry.items():
        need(last[name] == value, f"{key}: the final model and the last checkpoint differ in {name}")
    return entry


def repo_path(root, relative):
    """A path of the hand-off list, which must stay inside the repository."""
    path = (Path(root) / relative).resolve()
    need(Path(root).resolve() in path.parents, f"{relative} points outside the repository")
    return path


def load_final(lib, root, record):
    """Loads the final model of one arm and seed. eval_dev checks the bytes and SHA-256 of the ZIP, the steps,
    the parameter and Adam hashes and validates the model for the arm; the last checkpoint must have the same bytes."""
    entry = final_entry(record)
    final = record["final"]
    eval_dev.checked_bytes(repo_path(root, final["last_checkpoint_path"]), entry)
    return eval_dev.load_checkpoint(lib, repo_path(root, final["model_final_path"]), entry, record["arm"],
                                    record["seed"])


# Quote table on the full grid

def grid_layout_problems(grid):
    """physical_grid() lists the inventories -100 to 100 and, inside each inventory, the 100 decision times.
    After the same reshape as the quotes, cell [k, q + 100] must hold inventory q and time k / 100."""
    if grid.shape != (ledger.GRID_STATES, 2):
        return [f"the grid has the shape {grid.shape}, not ({ledger.GRID_STATES}, 2)"]
    cells = to_time_major(grid)
    problems = []
    if not np.array_equal(cells[:, :, 0], np.broadcast_to(dp.INVENTORIES, (N_STEPS, N_INVENTORIES))):
        problems.append("the grid inventories are not in the order -100 to 100")
    if not np.array_equal(cells[:, :, 1], np.broadcast_to((np.arange(N_STEPS) * 0.01)[:, None], cells.shape[:2])):
        problems.append("the grid times are not k / 100 in the order k = 0 to 99")
    return problems


def to_time_major(rows):
    """Rows in grid order (inventory-major) to an array [k, q + 100, column]."""
    return rows.reshape(N_INVENTORIES, N_STEPS, rows.shape[-1]).transpose(1, 0, 2)


def quote_table(lib, model, arm, grid_sha256):
    """The deterministic float32 quotes on the 20,100 grid states, checked against the training grid hash in the
    original order, then as float64 depths [k, q + 100, side] for the exact evaluation."""
    grid = lib.action_maps.physical_grid()
    problems = grid_layout_problems(grid)
    need(not problems, "; ".join(problems))
    need(eval_dev.grid_hash(lib, model, arm) == grid_sha256, f"Arm {arm}: the grid quotes differ from training")
    quotes = np.ascontiguousarray(lib.symmetric.deterministic_quotes(model, arm, grid))
    need(ledger.sha256_bytes(quotes.tobytes()) == grid_sha256, f"Arm {arm}: the quote table is not the hashed one")
    return to_time_major(quotes).astype(np.float64), quotes


def market_times(step_size):
    """The decision times as the market holds them: it adds the step size to the time once a step."""
    times = np.zeros(N_STEPS)
    for k in range(1, N_STEPS):
        times[k] = times[k - 1] + step_size
    return times


def cell_check(lib, model, arm, table32):
    """Asks the model again on the check cells, with the time as the market holds it, and compares the float32
    quotes with the table cells bit for bit. Returns the number of cells checked."""
    times = market_times(lib.check_env.TERMINAL_TIME / N_STEPS)
    obs = np.array([[float(q), times[k]] for k, q in CHECK_CELLS])
    # The network output can change in the last float32 bit with the batch size, so I ask in the batch size the
    # market uses (1,000 rows, the check cells repeated) and keep the first copy.
    batch = np.tile(obs, (eval_dev.N_EPISODES // len(obs), 1))
    direct = lib.symmetric.deterministic_quotes(model, arm, batch)[:len(obs)]
    cells = to_time_major(table32)
    from_table = np.array([cells[k, q + MAX_INVENTORY] for k, q in CHECK_CELLS])
    need(direct.dtype == from_table.dtype == np.float32, f"Arm {arm}: the checked quotes are not float32")
    need(np.array_equal(direct, from_table), f"Arm {arm}: a table cell differs from the direct quote")
    return len(CHECK_CELLS)


# Exact J of a quote table

def exact_j(bid, ask):
    """J_1 and J_0.99 of fixed depths of shape (steps, inventories) from the uniform start on -4 to 4."""
    need(bid.shape == ask.shape == (N_STEPS, N_INVENTORIES), f"the depths have the shape {bid.shape}")
    policy = dp.quote_policy(bid, ask)
    start = dp.uniform_start()
    return {gamma: float(start @ dp.total_by_start(policy, gamma)) for gamma in GAMMAS}


def table_j(table):
    return exact_j(table[:, :, 0], table[:, :, 1])


def dp_baseline_j1(solution=None):
    """J_1 of the DP policy for gamma = 1, the yardstick of the gap. A solution of solve_dp(1.0) can be passed in,
    so the DP is solved only once."""
    solution = dp.solve_dp(1.0) if solution is None else solution
    return exact_j(solution["bid"], solution["ask"])[1.0]


def evaluate_model(lib, root, record):
    """Load, quote table, cell check and exact J of one final model."""
    arm = record["arm"]
    model = load_final(lib, root, record)
    table, table32 = quote_table(lib, model, arm, record["final"]["grid_quote_sha256"])
    cells = cell_check(lib, model, arm, table32)
    return {"arm": arm, "seed": record["seed"], "cells_checked": cells, "J": table_j(table)}


# Probe on the development market

PROBE_ROOT_REL = "results/raw/stage3-test-probe"
PROBE_ID_RE = re.compile(r"p(0[1-9]|[1-9][0-9])\Z")
PROBE_SCHEMA = "stage3_test_probe"
HANDOFF_REL = "results/raw/stage3-dev/main/b01/e01/verification.json"
HANDOFF_SCHEMA = "stage3_dev_eval_slim"
HANDOFF_VERDICT = "PASS"
# SHA-256 of the e01 list as written on the laptop (Lab Notebook); the freeze accepts no other list.
HANDOFF_SHA256 = "226c7d5cbcd1a64b98fde94f21b7360877cf84c0e723acf642c9d6f43359cde4"
ANCHOR_REL = "results/raw/dp-reference/policy_evaluation.csv"
ANCHOR_POLICIES = ("dp_gamma_1", "cj_clipped")
ANCHOR_TOLERANCE = 1e-9
REPLAY_TOLERANCE = eval_dev.REPLAY_TOLERANCE
IDENTITY_TOLERANCE = eval_dev.IDENTITY_TOLERANCE
LARGE_Z = 3.0

# The probe market is the development curve market of eval_dev. The sampled actions use the first seed of the
# registered Stage 3 probe draws (the noise seeds of calibration.py, also behind the moment probe of eval_dev),
# and the random quotes use the registered probe stream of random quotes. None of them is a test seed.
PROBE_MARKET_SEED = ledger.DEV_CURVE_SEED
PROBE_NOISE_SEED = 23_000_000
PROBE_RANDOM_QUOTE_SEED = 50_100_000
SEED_ROLES = {PROBE_MARKET_SEED: "stage3_development", PROBE_NOISE_SEED: "stage3_probe_sampling",
              PROBE_RANDOM_QUOTE_SEED: "stage2_probe_random_quotes"}
TEST_ROLES = ("stage3_test", "stage3_random_quotes", "stage3_sampled_action_noise")

BASELINES = ("dp_gamma_1", "cj_clipped", "fixed_1", "random_uniform")
CLIP_COUNTS = ("bid_below_0", "bid_above_h", "ask_below_0", "ask_above_h")
EXACT_COLUMNS = ("policy_id", "arm", "seed", "J_1", "J_0.99")
MC_COLUMNS = ("policy_id", "mode", "arm", "seed", "episodes", "reward_mean", "reward_sd", "pnl_mean",
              "mean_abs_inventory", "abs_terminal_inventory", "identity_max_gap", "cash_bound_hits",
              "exact_start_weighted_J_1", "delta", "se", "z") + CLIP_COUNTS + ("decisions_per_side",)
CHECK_COLUMNS = ("policy_id", "arm", "seed", "cells_checked", "replay_max_abs_difference")


def handoff_problems(data):
    """The e01 list must be the passed main evaluation of b01 with one complete record per arm and seed, each
    with a final model of 10,000,000 steps."""
    problems = []
    for name, wanted in (("schema", HANDOFF_SCHEMA), ("verdict", HANDOFF_VERDICT), ("ready_for_module6", True),
                         ("mode", "main"), ("batch_id", eval_dev.MAIN_BATCH_ID), ("eval_id", "e01")):
        if data.get(name) != wanted:
            problems.append(f"{name} is {data.get(name)!r}, not {wanted!r}")
    records = data.get("records") or []
    expected = {(arm, seed) for arm in ledger.ARMS for seed in ledger.MAIN_SEEDS}
    found = [(record.get("arm"), record.get("seed")) for record in records]
    if len(found) != len(expected) or set(found) != expected:
        problems.append(f"the list has {len(found)} records, not one for each of the {len(expected)} arm and seed "
                        "pairs")
    for record in records:
        key = ledger.task_key(record.get("seed", 0), record.get("arm", "?"))
        if record.get("key") != key or record.get("complete") is not True:
            problems.append(f"{key}: the record is not complete or has another key")
        elif record["final"].get("timesteps") != ledger.MAIN_TOTAL_TIMESTEPS:
            problems.append(f"{key}: the final model has {record['final'].get('timesteps')!r} steps")
    return problems


def read_handoff(root):
    """Reads and checks the e01 hand-off list. Returns its records in seed and arm order and its SHA-256."""
    data = Path(root, HANDOFF_REL).read_bytes()
    listing = json.loads(data)
    problems = handoff_problems(listing)
    need(not problems, "the e01 hand-off list: " + "; ".join(problems[:5]))
    records = sorted(listing["records"], key=lambda record: (record["seed"], record["arm"]))
    return records, ledger.sha256_bytes(data)


def seed_problems(root):
    """The three probe seeds must belong to their registered roles, and no generator seed of the probe may be a
    seed of the Stage 3 test, its random quotes or its sampled action noise."""
    roles = {role["role"]: role for role in json.loads(Path(root, "configs/seed_registry.json").read_text())["roles"]}
    problems = [f"{seed} is not a seed of the role {name}" for seed, name in SEED_ROLES.items()
                if seed not in roles[name]["seeds"]]
    market = set(PROBE_MARKET_SEED + offset for offset in range(4))
    used = market | {PROBE_NOISE_SEED, PROBE_RANDOM_QUOTE_SEED}
    for name in TEST_ROLES:
        shared = used & set(roles[name].get("generator_seeds", roles[name]["seeds"]))
        if shared:
            problems.append(f"the probe would use the test seeds {sorted(shared)} of {name}")
    return problems


def baseline_tables(solution):
    """The reference policies as depth tables [k, q + 100, side]: DP gamma 1, CJ clipped to [0, h] as in
    dp_reference, and depth 1 on each side."""
    cj = np.clip(dp.cj_quotes(dp.decision_times()), 0.0, dp.DEPTH_MAX)
    return {"dp_gamma_1": np.stack([solution["bid"], solution["ask"]], axis=2), "cj_clipped": cj,
            "fixed_1": np.ones((N_STEPS, N_INVENTORIES, 2))}


def anchor_errors(root, tables):
    """J_1 from the uniform start of DP gamma 1 and clipped CJ against the stored Stage 2 values."""
    stored = {row["policy_id"]: float(row["J_1_uniform_start"]) for row in dp.read_csv_rows(Path(root, ANCHOR_REL))}
    errors = {}
    for name in ANCHOR_POLICIES:
        found = table_j(tables[name])[1.0]
        errors[name] = {"stored": stored[name], "computed": found, "abs_error": abs(found - stored[name])}
        need(errors[name]["abs_error"] <= ANCHOR_TOLERANCE,
             f"{name}: J_1 differs from {ANCHOR_REL} by {errors[name]['abs_error']!r}")
    return errors


def inventory_rows(obs, inventory):
    """The row index q + 100 of each episode; the inventory must be a whole number inside the grid."""
    q = obs[:, inventory]
    need(bool(np.all(q == np.round(q))) and bool(np.all(np.abs(q) <= MAX_INVENTORY)),
         "an inventory is not a whole number between -100 and 100")
    return q.astype(np.int64) + MAX_INVENTORY


def play_market(lib, act, label):
    """Plays the 1,000 episodes of a new probe market once. act(obs, k) gives the depths of step k from the raw
    observations. Returns the episode values, the reward identity gap, the cash bound hits per episode and step,
    and hashes of the start inventories, the price path and the market generators at the end."""
    index = lib.index
    inventory, clock, cash, price = index.INVENTORY_INDEX, index.TIME_INDEX, index.CASH_INDEX, index.ASSET_PRICE_INDEX
    settings = lib.ppo_train.NOTEBOOK_MARKET
    times = market_times(lib.check_env.TERMINAL_TIME / N_STEPS)
    market = lib.ppo_train.make_market(PROBE_MARKET_SEED)
    lib.ppo_train.check_market(market)
    need(lib.factory.market_streams(market) == lib.factory.fresh_streams(PROBE_MARKET_SEED),
         f"{label}: the market does not start from the fresh generators of its seed")
    obs = market.reset()
    start = np.array(obs[:, inventory], dtype=np.float64, copy=True)
    start_wealth = obs[:, cash] + start * obs[:, price]
    totals = np.zeros(eval_dev.N_EPISODES)
    abs_inventory = np.zeros(eval_dev.N_EPISODES)
    squared = np.zeros(eval_dev.N_EPISODES)
    cash_hits = np.zeros(eval_dev.N_EPISODES, dtype=np.int64)
    prices = hashlib.sha256(np.ascontiguousarray(obs[:, price]).tobytes())
    for k in range(N_STEPS):
        need(bool(np.all(obs[:, clock] == times[k])), f"{label}: the time of step {k} is not {times[k]!r}")
        abs_inventory += np.abs(obs[:, inventory])
        obs, reward, done, _ = market.step(act(obs, k))
        reward = np.asarray(reward, dtype=np.float64).reshape(-1)
        need(bool(np.isfinite(obs).all()) and bool(np.isfinite(reward).all()), f"{label}: step {k} is not finite")
        eval_dev.check_done(np, done, k + 1, label)
        totals += reward
        squared += obs[:, inventory] ** 2
        # mbt_gym clips the cash after each fill and keeps no value before the clip, so I count the bound hits.
        cash_hits += np.abs(obs[:, cash]) >= market.max_cash
        prices.update(np.ascontiguousarray(obs[:, price]).tobytes())
    end = np.array(obs[:, inventory], dtype=np.float64, copy=True)
    pnl = obs[:, cash] + end * obs[:, price] - start_wealth
    running = settings["per_step_penalty"] * dp.DT * squared
    terminal = settings["terminal_penalty"] * end ** 2
    gap = float(np.abs(totals - (pnl - running - terminal)).max())
    need(gap <= IDENTITY_TOLERANCE, f"{label}: the reward differs from PnL minus the penalties by {gap!r}")
    return {"start": start, "reward": totals, "pnl": pnl, "mean_abs_inventory": abs_inventory / N_STEPS,
            "abs_terminal_inventory": np.abs(end), "identity_gap": gap, "cash_hits": int(cash_hits.sum()),
            "crn": {"start_inventory": hashlib.sha256(start.tobytes()).hexdigest(), "price_path": prices.hexdigest(),
                    "market_end": worker.market_fingerprint(lib, market)}}


def table_act(lib, table):
    """Deterministic play by table lookup: the depths of cell [k, q + 100]."""
    def act(obs, k):
        return table[k, inventory_rows(obs, lib.index.INVENTORY_INDEX)]
    return act


def random_act(low, high):
    """Depths drawn uniformly from [low, high] for every episode, step and side, from a new generator of their own."""
    rng = np.random.default_rng(PROBE_RANDOM_QUOTE_SEED)

    def act(obs, k):
        return rng.uniform(low, high, size=(eval_dev.N_EPISODES, 2))
    return act


def clip_counts(latent, low, high):
    """Sampled latent actions below the lower and above the upper bound, per side, before the clip."""
    below, above = latent < low, latent > high
    return {"bid_below_0": int(below[:, 0].sum()), "bid_above_h": int(above[:, 0].sum()),
            "ask_below_0": int(below[:, 1].sum()), "ask_above_h": int(above[:, 1].sum())}


def sampled_act(lib, model, arm, counts):
    """Sampled play: a CPU generator of its own, reset for this model and market, gives one (1000, 2) float32
    N(0, 1) block per step. The latent action is mean + std * z of the arm's own Gaussian (after the mirror for
    C and D). A and C clip it to the action bounds as SB3 does, B and D map it once."""
    torch = lib.torch
    generator = torch.Generator(device="cpu")
    generator.manual_seed(PROBE_NOISE_SEED)
    low, high = model.action_space.low, model.action_space.high
    columns = [lib.index.INVENTORY_INDEX, lib.index.TIME_INDEX]
    model.policy.set_training_mode(False)

    def act(obs, k):
        noise = torch.randn((eval_dev.N_EPISODES, 2), generator=generator, dtype=torch.float32)
        with torch.no_grad():
            latent = lib.symmetric.actions_from_noise(model.policy, obs[:, columns], noise).cpu().numpy()
        need(latent.dtype == np.float32 and latent.shape == (eval_dev.N_EPISODES, 2),
             f"Arm {arm}: the sampled actions are not (1000, 2) float32")
        if arm in ("A", "C"):
            for name, value in clip_counts(latent, low, high).items():
                counts[name] += value
            counts["decisions_per_side"] += len(latent)
            return np.clip(latent, low, high)
        return lib.action_maps.execution_quotes(latent, lib.action_maps.H)
    return act


def stratified_check(start, reward, exact_by_start):
    """MC mean against the exact value of the same policy weighted by the realised start counts:
    Delta = MC mean - sum_q w_q J_1(q), SE^2 = sum_q w_q^2 s_q^2 / n_q, z = Delta / SE."""
    n = len(reward)
    delta = variance = weighted = 0.0
    for q0, value in exact_by_start.items():
        group = reward[start == q0]
        need(len(group) >= 2, f"the start inventory {q0} has fewer than 2 episodes")
        weight = len(group) / n
        weighted += weight * value
        delta += weight * (float(group.mean()) - value)
        variance += weight ** 2 * float(group.var(ddof=1)) / len(group)
    need(sum(int(np.sum(start == q0)) for q0 in exact_by_start) == n, "an episode starts outside the strata")
    se = math.sqrt(variance)
    return {"exact_start_weighted_J_1": weighted, "delta": delta, "se": se, "z": delta / se if se > 0 else None}


def starts_of(policy):
    """J_1 of each start inventory -4 to 4, with the start constant (total_by_start)."""
    by_start = dp.total_by_start(policy, 1.0)
    return {q0: float(by_start[q0 + MAX_INVENTORY]) for q0 in dp.START_INVENTORIES}


def mc_row(policy_id, mode, arm, seed, result, validation=None, counts=None):
    row = {"policy_id": policy_id, "mode": mode, "arm": arm, "seed": seed, "episodes": len(result["reward"]),
           "reward_mean": float(result["reward"].mean()), "reward_sd": float(result["reward"].std(ddof=1)),
           "pnl_mean": float(result["pnl"].mean()), "mean_abs_inventory": float(result["mean_abs_inventory"].mean()),
           "abs_terminal_inventory": float(result["abs_terminal_inventory"].mean()),
           "identity_max_gap": result["identity_gap"], "cash_bound_hits": result["cash_hits"]}
    row.update(validation or dict.fromkeys(("exact_start_weighted_J_1", "delta", "se", "z")))
    row.update(counts or dict.fromkeys(CLIP_COUNTS + ("decisions_per_side",)))
    return row


def cell_text(value):
    if value is None:
        return ""
    if isinstance(value, float):
        need(math.isfinite(value), f"the value {value!r} is not finite")
        return format(value, ".17g")
    return str(value)


def csv_text(columns, rows):
    lines = [",".join(columns)] + [",".join(cell_text(row[name]) for name in columns) for row in rows]
    return "\n".join(lines) + "\n"


class Probe:
    """What one probe collects: the rows of its tables, the market hashes, the checks and the timing."""

    def __init__(self, root, probe_id):
        self.root, self.probe_id = Path(root), probe_id
        self.out_dir = self.root / PROBE_ROOT_REL / eval_dev.MAIN_BATCH_ID / probe_id
        self.exact, self.mc, self.checks, self.outputs = [], [], [], []
        self.crn, self.timing, self.summary = {}, {}, {}
        self.started_utc, self.clock = ledger.utc_now(), time.perf_counter()

    def same_market(self, label, result):
        """Every policy must see the same start inventories, price path and market generators."""
        for name, value in result["crn"].items():
            first = self.crn.setdefault(name, value)
            need(value == first, f"{label}: the {name} hash differs from the first policy of the probe")

    def lap(self, name, started):
        self.timing[name] = round(self.timing.get(name, 0.0) + time.perf_counter() - started, 3)


def probe_model(probe, lib, record):
    """One final model: load, table, cell check, exact J, table play, replay through the arm's own environment
    chain and sampled play."""
    arm, seed, key = record["arm"], record["seed"], record["key"]
    started = time.perf_counter()
    model = load_final(lib, probe.root, record)
    table, table32 = quote_table(lib, model, arm, record["final"]["grid_quote_sha256"])
    cells = cell_check(lib, model, arm, table32)
    found = table_j(table)
    probe.exact.append({"policy_id": key, "arm": arm, "seed": seed, "J_1": found[1.0], "J_0.99": found[0.99]})
    probe.lap("load_table_exact", started)
    started = time.perf_counter()
    policy = dp.quote_policy(table[:, :, 0], table[:, :, 1])
    result = play_market(lib, table_act(lib, to_time_major(table32)), f"{key} deterministic")
    probe.same_market(key, result)
    probe.mc.append(mc_row(key, "deterministic", arm, seed, result,
                           stratified_check(result["start"], result["reward"], starts_of(policy))))
    probe.lap("deterministic_play", started)
    started = time.perf_counter()
    gap = float(np.abs(eval_dev.replay_through_environment(lib, model, arm) - result["reward"]).max())
    need(gap <= REPLAY_TOLERANCE, f"{key}: the environment chain and the table path differ by {gap!r}")
    probe.checks.append({"policy_id": key, "arm": arm, "seed": seed, "cells_checked": cells,
                         "replay_max_abs_difference": gap})
    probe.lap("replay", started)
    started = time.perf_counter()
    counts = dict.fromkeys(CLIP_COUNTS + ("decisions_per_side",), 0)
    sampled = play_market(lib, sampled_act(lib, model, arm, counts), f"{key} sampled")
    probe.same_market(key, sampled)
    probe.mc.append(mc_row(key, "sampled", arm, seed, sampled, counts=counts if arm in ("A", "C") else None))
    probe.lap("sampled_play", started)


def probe_baselines(probe, lib, solution):
    """DP gamma 1, clipped CJ and depth 1 by table lookup, random quotes from their own generator, each checked
    against its exact value; the anchor of DP gamma 1 and clipped CJ comes first."""
    started = time.perf_counter()
    tables = baseline_tables(solution)
    probe.summary["anchor"] = anchor_errors(probe.root, tables)
    policies = {name: dp.quote_policy(table[:, :, 0], table[:, :, 1]) for name, table in tables.items()}
    policies["random_uniform"] = dp.random_policy(0.0, dp.DEPTH_MAX)
    for name in BASELINES:
        policy = policies[name]
        found = {gamma: float(dp.uniform_start() @ dp.total_by_start(policy, gamma)) for gamma in GAMMAS}
        probe.exact.append({"policy_id": name, "arm": None, "seed": None, "J_1": found[1.0], "J_0.99": found[0.99]})
        act = random_act(0.0, dp.DEPTH_MAX) if name == "random_uniform" else table_act(lib, tables[name])
        result = play_market(lib, act, name)
        probe.same_market(name, result)
        probe.mc.append(mc_row(name, "deterministic" if name != "random_uniform" else "random", None, None, result,
                               stratified_check(result["start"], result["reward"], starts_of(policy))))
    probe.lap("baselines", started)


def probe_summary(probe):
    """The check results of run.json: largest replay and identity gaps, cells, cash hits, z values and clip rates."""
    validated = [row for row in probe.mc if row["z"] is not None]
    clip_rates = {row["policy_id"]: {name: row[name] / row["decisions_per_side"] for name in CLIP_COUNTS}
                  for row in probe.mc if row["mode"] == "sampled" and row["decisions_per_side"]}
    return {"cells_checked": sum(row["cells_checked"] for row in probe.checks),
            "replay_max_abs_difference": max(row["replay_max_abs_difference"] for row in probe.checks),
            "replays": len(probe.checks), "identity_max_gap": max(row["identity_max_gap"] for row in probe.mc),
            "cash_bound_hits": sum(row["cash_bound_hits"] for row in probe.mc),
            "policy_modes": len(probe.mc), "episodes": sum(row["episodes"] for row in probe.mc),
            "z_max_abs": max(abs(row["z"]) for row in validated), "z_validated": len(validated),
            "z_to_investigate": [row["policy_id"] for row in validated if abs(row["z"]) > LARGE_Z],
            "sampled_clip_rates": clip_rates, "market_hashes": probe.crn}


def runtime_problems(runtime):
    """Differences of the measured runtime from the pinned laptop runtime of the gate."""
    return ledger._runtime_problems(runtime, ledger.PINS.runtime)


def versions(lib, runtime):
    import gym
    import scipy
    import stable_baselines3
    return {"gym": gym.__version__, "numpy": np.__version__, "platform": platform.platform(),
            "python": platform.python_version(), "runtime_fingerprint": runtime, "scipy": scipy.__version__,
            "stable_baselines3": stable_baselines3.__version__, "torch": lib.torch.__version__}


def run_probe(probe_id, root=ROOT):
    """The probe on the development market. Refuses an existing output folder; run.json is written last, also
    when a check fails."""
    need(PROBE_ID_RE.match(probe_id) is not None, f"the probe id {probe_id!r} is not pNN")
    probe = Probe(root, probe_id)
    need(not probe.out_dir.exists(), f"{probe.out_dir} exists already; I never replace a probe")
    records, handoff_sha = read_handoff(root)
    problems = seed_problems(root)
    need(not problems, "; ".join(problems))
    probe.out_dir.mkdir(parents=True)
    status, error, record = "failed", None, {}
    try:
        lib = eval_dev.load_numeric()
        runtime = eval_dev.measure_runtime(lib)
        record = {"handoff": {"path": HANDOFF_REL, "sha256": handoff_sha}, "versions": versions(lib, runtime),
                  "on_pin": not runtime_problems(runtime),
                  "source": eval_dev.dependency_record()}
        before = lib.factory.rng_fingerprint()
        say(f"probe {probe_id}: {len(records)} final models on the development market {PROBE_MARKET_SEED}")
        started = time.perf_counter()
        solution = dp.solve_dp(1.0)
        probe.lap("dp_solve", started)
        probe_baselines(probe, lib, solution)
        for number, item in enumerate(records, start=1):
            probe_model(probe, lib, item)
            if number % 4 == 0:
                say(f"  {number} of {len(records)} models done")
        need(lib.factory.rng_fingerprint() == before, "the probe moved a global random generator")
        probe.summary.update(probe_summary(probe))
        for name, columns, rows in (("exact.csv", EXACT_COLUMNS, probe.exact), ("mc.csv", MC_COLUMNS, probe.mc),
                                    ("checks.csv", CHECK_COLUMNS, probe.checks)):
            probe.outputs.append(eval_dev.publish_table(probe.out_dir, name, csv_text(columns, rows)))
        status = "passed"
    except CheckError as problem:
        error = str(problem)
    except KeyboardInterrupt:
        status, error = "stopped", "Ctrl+C"
    except Exception as problem:
        status, error = "error", f"{type(problem).__name__}: {problem}"
    probe.timing["total"] = round(time.perf_counter() - probe.clock, 1)
    record.update({"batch_id": eval_dev.MAIN_BATCH_ID, "checks": probe.summary, "error": error,
                   "finished_utc": ledger.utc_now(), "outputs": probe.outputs, "probe_id": probe_id,
                   "schema": PROBE_SCHEMA, "seeds": {"market": PROBE_MARKET_SEED, "noise": PROBE_NOISE_SEED,
                                                    "random_quotes": PROBE_RANDOM_QUOTE_SEED},
                   "started_utc": probe.started_utc, "status": status, "timing_seconds": probe.timing,
                   "version": 1})
    eval_dev.publish_json(probe.out_dir, "run.json", record)
    say(f"probe {probe_id} {status} in {probe.timing['total']} s" + (f": {error}" if error else ""))
    report_checks(probe.summary)
    return 0 if status == "passed" else 1


def report_checks(summary):
    """The check lines of the console. No reward is shown."""
    for name, value in summary.get("anchor", {}).items():
        say(f"  anchor {name}: abs error {value['abs_error']:.3e}")
    if "replays" in summary:
        say(f"  replay: {summary['replays']} models, max abs difference {summary['replay_max_abs_difference']:.3e}")
        say(f"  reward identity: max gap {summary['identity_max_gap']:.3e}; "
            f"cash bound hits {summary['cash_bound_hits']}")
        say(f"  cells checked {summary['cells_checked']}; z max {summary['z_max_abs']:.2f} over "
            f"{summary['z_validated']} policies; |z| > {LARGE_Z:g}: {summary['z_to_investigate'] or 'none'}")


# Freeze before the test run

FREEZE_REL = "configs/stage3_test_freeze.json"
FREEZE_SCHEMA = "stage3_test_freeze"
SOURCE_REL = "scripts/eval_test.py"
DP_SUMMARY_REL = "results/raw/dp-reference/dp_reference_summary.json"
TEST_ROOT_REL = "results/raw/stage3-test"
N_TEST_MARKETS = 10
TEST_SEED_STEP = 10_000
# The three seed families of the test (Plan.md): market i, its random quotes and its sampled action noise.
TEST_SEED_FAMILIES = {"stage3_test": 60_000_000, "stage3_random_quotes": 80_000_000,
                      "stage3_sampled_action_noise": 81_000_000}
MODEL_MODES = ("deterministic", "sampled")
BASELINE_MODES = {"random_uniform": "random", "cj_clipped": "deterministic", "dp_gamma_1": "deterministic",
                  "fixed_1": "deterministic"}

# Contrasts as weights on the arm values of one seed (Plan.md). Only D - A on J_1 is confirmatory.
CONTRASTS = {
    "D-A": {"A": -1.0, "D": 1.0},
    "B-A": {"A": -1.0, "B": 1.0},
    "C-A": {"A": -1.0, "C": 1.0},
    "D-B": {"B": -1.0, "D": 1.0},
    "D-C": {"C": -1.0, "D": 1.0},
    "bounded_map_effect": {"A": -0.5, "B": 0.5, "C": -0.5, "D": 0.5},
    "symmetry_effect": {"A": -0.5, "B": -0.5, "C": 0.5, "D": 0.5},
    "interaction": {"A": 1.0, "B": -1.0, "C": -1.0, "D": 1.0},
}
CONFIRMATORY = {"contrast": "D-A", "metric": "J_1"}


def test_seeds():
    """The 30 seeds of the test: family base + 10,000 i for the markets i = 0 to 9."""
    return {role: [base + TEST_SEED_STEP * i for i in range(N_TEST_MARKETS)]
            for role, base in TEST_SEED_FAMILIES.items()}


def test_seed_problems(roles):
    """Each family must be exactly its registry role, shared with no other role, and no generator seed of a test
    market (s to s + 3) may be a random-quote or noise seed."""
    problems = []
    for role, seeds in test_seeds().items():
        entry = roles.get(role)
        if entry is None:
            problems.append(f"the registry has no role {role}")
        elif entry["seeds"] != seeds or entry["shared_with"]:
            problems.append(f"the registry role {role} is not the seeds {seeds[0]} + 10,000 i or is shared")
    families = test_seeds()
    markets = {seed + offset for seed in families["stage3_test"] for offset in range(4)}
    streams = set(families["stage3_random_quotes"]) | set(families["stage3_sampled_action_noise"])
    if markets & streams or len(streams) != 2 * N_TEST_MARKETS:
        problems.append("a market generator seed is also a stream seed, or two streams share a seed")
    return problems


def registry_roles(root):
    data = json.loads(Path(root, "configs/seed_registry.json").read_text())
    return {role["role"]: role for role in data["roles"]}


def probe_record_problems(run, handoff_sha, files):
    """The probe must have passed on the pinned runtime with the same hand-off list and the same source files
    (the evaluator included) that the freeze sees now."""
    problems = []
    for name, wanted in (("schema", PROBE_SCHEMA), ("status", "passed"), ("on_pin", True), ("error", None)):
        if run.get(name) != wanted:
            problems.append(f"the probe {name} is {run.get(name)!r}, not {wanted!r}")
    if run.get("handoff", {}).get("sha256") != handoff_sha:
        problems.append("the probe used another hand-off list")
    source = run.get("source") or {}
    if source.get("clean") is not True:
        problems.append("the probe ran on files that were not committed")
    probed = source.get("files") or {}
    if SOURCE_REL not in probed:
        problems.append(f"the probe record has no hash of {SOURCE_REL}")
    changed = sorted(name for name, entry in probed.items() if files.get(name) != entry)
    if changed:
        problems.append(f"files changed since the probe: {changed[:5]}")
    return problems


def git_problems(root, names):
    """Read-only git check: every named file is committed and unchanged against HEAD."""
    state = ledger.git_state(root, sorted(names))
    if state["status"] != "ok":
        return [f"git could not check the files, so I do not freeze ({state['reason']})"]
    return [f"not committed or changed against HEAD: {state['dirty'][:8]}"] if state["dirty"] else []


def model_entries(root, records):
    """The 40 final models as the freeze records them, after their ZIP and last checkpoint bytes are checked."""
    entries = []
    for record in records:
        entry, final = final_entry(record), record["final"]
        eval_dev.checked_bytes(repo_path(root, final["model_final_path"]), entry)
        eval_dev.checked_bytes(repo_path(root, final["last_checkpoint_path"]), entry)
        entries.append({"adam_hash": final["adam_hash"], "arm": record["arm"], "bytes": final["bytes"],
                        "grid_quote_sha256": final["grid_quote_sha256"], "key": record["key"],
                        "last_checkpoint_path": final["last_checkpoint_path"],
                        "model_final_path": final["model_final_path"],
                        "model_final_sha256": final["model_final_sha256"], "param_hash": final["param_hash"],
                        "seed": record["seed"], "timesteps": final["timesteps"]})
    return entries


def policy_modes(keys):
    """The 84 policy modes of the test: every model deterministic and sampled, then the four reference policies."""
    modes = [{"policy_id": key, "mode": mode} for key in keys for mode in MODEL_MODES]
    return modes + [{"policy_id": name, "mode": mode} for name, mode in BASELINE_MODES.items()]


def dp_settings(root):
    """The market of dp_reference as its summary records it, checked against the constants of dp_reference."""
    path = Path(root, DP_SUMMARY_REL)
    market = json.loads(path.read_text())["market"]
    constants = {"alpha": dp.TERMINAL_PENALTY, "arrival_rate": dp.ARRIVAL_RATE, "depth_max": dp.DEPTH_MAX,
                 "dt": dp.DT, "fill_exponent": dp.FILL_EXPONENT, "max_inventory": dp.MAX_INVENTORY,
                 "n_steps": dp.N_STEPS, "phi": dp.PER_STEP_PENALTY, "start_inventories": dp.START_INVENTORIES,
                 "terminal_time": dp.TERMINAL_TIME}
    need(market == constants, f"{DP_SUMMARY_REL} does not record the constants of dp_reference")
    return {"market": market, "volatility": dp.VOLATILITY, "gammas": list(GAMMAS), "mbt_gym_commit": dp.MBT_GYM_COMMIT,
            "summary": {"path": DP_SUMMARY_REL, "sha256": ledger.sha256_file_raw(path)},
            "anchor": {"path": ANCHOR_REL, "sha256": ledger.sha256_file_raw(Path(root, ANCHOR_REL)),
                       "policies": list(ANCHOR_POLICIES), "tolerance": ANCHOR_TOLERANCE}}


def statistics_rules():
    return {"unit": "training seed", "seeds": N_SEEDS, "t_value": T_95_DF9, "degrees_of_freedom": N_SEEDS - 1,
            "interval": "mean +/- t * SD / sqrt(10) of the per-seed contrasts, SD with n - 1",
            "contrasts": CONTRASTS, "confirmatory": CONFIRMATORY,
            "decision": {"low > 0": "supported", "high < 0": "contradicted", "else": "inconclusive"},
            "leave_one_out": "range of the contrast means when one seed pair is left out at a time",
            "other_contrasts": "descriptive, nominal 95% intervals, no multiplicity adjustment"}


def run_freeze(probe_id, root=ROOT):
    """Writes configs/stage3_test_freeze.json once. Every check comes before the write; an existing file is refused."""
    root = Path(root)
    target = root / FREEZE_REL
    need(not target.exists(), f"{FREEZE_REL} exists already; I never replace a freeze")
    need(PROBE_ID_RE.match(probe_id) is not None, f"the probe id {probe_id!r} is not pNN")
    records, handoff_sha = read_handoff(root)
    need(handoff_sha == HANDOFF_SHA256, f"the e01 list has the SHA-256 {handoff_sha}, not the laptop list")
    run_path = root / PROBE_ROOT_REL / eval_dev.MAIN_BATCH_ID / probe_id / "run.json"
    need(run_path.is_file(), f"there is no probe {probe_id}")
    run_bytes = run_path.read_bytes()
    lib = eval_dev.load_numeric()
    source = eval_dev.dependency_record()
    problems = probe_record_problems(json.loads(run_bytes), handoff_sha, source["files"])
    names = set(source["files"]) | set(ledger.PINS.required_files) | {ANCHOR_REL, DP_SUMMARY_REL}
    problems += git_problems(root, names)
    if not source["mbt_gym_clean"] or source["mbt_gym_commit"] != ledger.PINS.mbt_gym_commit:
        problems.append("mbt_gym is not clean at the pinned commit")
    problems += test_seed_problems(registry_roles(root)) + seed_problems(root)
    need(not problems, "; ".join(problems))
    models = model_entries(root, records)
    runtime = eval_dev.measure_runtime(lib)
    off_pin = runtime_problems(runtime)
    need(not off_pin, "the runtime is not the pinned laptop runtime: " + "; ".join(off_pin[:3]))
    keys = [entry["key"] for entry in models]
    freeze = {
        "schema": FREEZE_SCHEMA, "version": 1, "created_utc": ledger.utc_now(),
        "evaluator": {"path": SOURCE_REL, "sha256": source["files"][SOURCE_REL]["raw_sha256"],
                      "lf_sha256": source["files"][SOURCE_REL]["lf_sha256"]},
        "source": source,
        "handoff": {"path": HANDOFF_REL, "sha256": handoff_sha, "records": len(records)},
        "models": models,
        "probe": {"id": probe_id, "path": run_path.relative_to(root).as_posix(),
                  "run_json_sha256": ledger.sha256_bytes(run_bytes), "status": "passed", "on_pin": True},
        "runtime": {"fingerprint": runtime, "on_pin": True, "versions": versions(lib, runtime)},
        "seeds": {"families": test_seeds(), "step": TEST_SEED_STEP, "markets": N_TEST_MARKETS,
                  "market_rule": "a market with the seed s uses the generator seeds s to s + 3"},
        "episodes_per_market": eval_dev.N_EPISODES,
        "policies": {"modes": policy_modes(keys), "count": 2 * len(keys) + len(BASELINE_MODES),
                     "episodes_per_mode": eval_dev.N_EPISODES * N_TEST_MARKETS},
        "statistics": statistics_rules(),
        "dp_reference": dp_settings(root),
        "outputs": {"root": f"{TEST_ROOT_REL}/{eval_dev.MAIN_BATCH_ID}", "first_id": "t01",
                    "rerun": "tNN + 1 only for a technical bug, with a written reason; earlier folders are kept"},
    }
    need(freeze["policies"]["count"] == 84, f"the freeze lists {freeze['policies']['count']} policy modes, not 84")
    sha = ledger.write_json_exclusive(target, freeze)
    say(f"freeze written: {FREEZE_REL}")
    say(f"  {len(models)} models, {freeze['policies']['count']} policy modes, probe {probe_id}, "
        f"evaluator {freeze['evaluator']['sha256'][:12]}")
    say(f"  SHA-256 {sha} (record it in the Lab Notebook)")
    return 0


# Paired contrast across seeds

def paired_contrast(first, second):
    """second minus first, paired by seed: the mean, the sample SD and the 95% t interval with 9 degrees of
    freedom. first and second map each seed to one value."""
    need(sorted(first) == sorted(second), "the two arms do not have the same seeds")
    need(len(first) == N_SEEDS, f"a contrast needs {N_SEEDS} seeds, not {len(first)}")
    differences = [second[seed] - first[seed] for seed in sorted(first)]
    centre = sum(differences) / N_SEEDS
    sd = math.sqrt(sum((value - centre) ** 2 for value in differences) / (N_SEEDS - 1))
    half = T_95_DF9 * sd / math.sqrt(N_SEEDS)
    return {"mean": centre, "sd": sd, "low": centre - half, "high": centre + half, "seeds": N_SEEDS}


def decision(low, high):
    """The rule of the confirmatory contrast: the whole interval above 0, below 0, or containing 0."""
    if low > 0:
        return "supported"
    if high < 0:
        return "contradicted"
    return "inconclusive"


def leave_one_out_range(differences):
    """The smallest and largest mean of the per-seed contrasts when one seed is left out at a time."""
    total, n = sum(differences.values()), len(differences)
    means = [(total - value) / (n - 1) for value in differences.values()]
    return min(means), max(means)


# Self-test on hand-made cases (no test seed, no batch outputs)

class Checks:
    def __init__(self):
        self.failed = []
        self.count = 0

    def expect(self, condition, name):
        self.count += 1
        say(f"  {'ok  ' if condition else 'FAIL'} {name}")
        if not condition:
            self.failed.append(name)


def toy_rows():
    """Grid rows in physical_grid order with values that tell the axes apart: bid = 1000 k + (q + 100) and
    ask = -(1000 k + (q + 100))."""
    rows = []
    for q in range(-MAX_INVENTORY, MAX_INVENTORY + 1):
        for k in range(N_STEPS):
            code = 1000 * k + (q + MAX_INVENTORY)
            rows.append([code, -code])
    return np.array(rows, dtype=np.float32)


def test_axis_order(checks):
    rows = toy_rows()
    table = to_time_major(rows).astype(np.float64)
    checks.expect(table.shape == (N_STEPS, N_INVENTORIES, 2), "the table has the shape (100, 201, 2)")
    cells = [(0, -100), (0, 100), (99, -100), (7, 3), (63, -41)]
    good = all(table[k, q + MAX_INVENTORY, 0] == 1000 * k + q + MAX_INVENTORY
               and table[k, q + MAX_INVENTORY, 1] == -(1000 * k + q + MAX_INVENTORY) for k, q in cells)
    checks.expect(good, "cell [k, q + 100] holds the quotes of time k and inventory q, bid then ask")
    wrong = rows.reshape(N_STEPS, N_INVENTORIES, 2)
    checks.expect(wrong[7, 3 + MAX_INVENTORY, 0] != 1000 * 7 + 3 + MAX_INVENTORY,
                  "a time-major reshape without the transpose would give other cells")
    checks.expect(np.array_equal(to_time_major(rows)[5, 10], rows[10 * N_STEPS + 5]),
                  "row q_index * 100 + k of the grid is cell [k, q_index]")


def test_grid_layout(checks, physical_grid):
    grid = physical_grid()
    checks.expect(not grid_layout_problems(grid), "physical_grid() is inventory-major with times k / 100")
    swapped = np.array([[q, k / 100] for k in range(N_STEPS) for q in range(-MAX_INVENTORY, MAX_INVENTORY + 1)])
    checks.expect(bool(grid_layout_problems(swapped)), "a time-major grid is refused")
    times = market_times(0.01)
    same32 = np.array_equal(times.astype(np.float32), grid[:N_STEPS, 1].astype(np.float32))
    checks.expect(same32, "the market times and k / 100 are the same float32 numbers")


def test_uniform_start(checks):
    fixed = np.ones((N_STEPS, N_INVENTORIES))
    found = exact_j(fixed, fixed)
    policy = dp.quote_policy(fixed, fixed)
    by_start = {gamma: dp.total_by_start(policy, gamma) for gamma in GAMMAS}
    starts = range(-4, 5)
    for gamma in GAMMAS:
        average = sum(by_start[gamma][q0 + MAX_INVENTORY] for q0 in starts) / 9
        checks.expect(abs(found[gamma] - average) <= 1e-12,
                      f"J_{gamma:g} from uniform_start() is the mean of the 9 start values")
    forward = dp.forward_statistics(policy, dp.uniform_start())["reward"]
    checks.expect(abs(found[1.0] - forward) <= 1e-9, "J_1 of depth 1 matches the forward pass of dp_reference")
    checks.expect(found[0.99] != found[1.0], "J_0.99 and J_1 are computed separately")
    best = dp_baseline_j1()
    checks.expect(best >= found[1.0] - 1e-12, "from the uniform start the DP policy is at least as good as depth 1")
    table = np.stack([fixed, fixed], axis=2)
    checks.expect(table_j(table) == found, "the table route gives the same J as the depth arrays")


def test_paired_contrast(checks, t_quantile):
    first = {seed: 0.0 for seed in range(10)}
    second = {seed: float(seed + 1) for seed in range(10)}
    found = paired_contrast(first, second)
    sd = math.sqrt(82.5 / 9)
    half = 2.262 * sd / math.sqrt(10)
    checks.expect(abs(found["mean"] - 5.5) <= 1e-12, "the mean of 1..10 is 5.5")
    checks.expect(abs(found["sd"] - sd) <= 1e-12 and abs(found["sd"] - 3.0276503540974917) <= 1e-12,
                  "the SD of 1..10 is sqrt(82.5 / 9) = 3.02765")
    checks.expect(abs(found["low"] - (5.5 - half)) <= 1e-12 and abs(found["high"] - (5.5 + half)) <= 1e-12,
                  "the interval is 5.5 -/+ 2.262 * SD / sqrt(10) = [3.33430, 7.66570]")
    shifted = paired_contrast({s: v + 100.0 for s, v in first.items()}, {s: v + 100.0 for s, v in second.items()})
    checks.expect(abs(shifted["mean"] - 5.5) <= 1e-9 and abs(shifted["sd"] - sd) <= 1e-9,
                  "adding the same number to the two arms of a seed changes nothing")
    reverse = paired_contrast(second, first)
    checks.expect(abs(reverse["mean"] + 5.5) <= 1e-12 and abs(reverse["high"] + found["low"]) <= 1e-12,
                  "swapping the arms flips the sign")
    checks.expect(round(t_quantile(0.975, 9), 3) == T_95_DF9, "2.262 is the 97.5% t quantile with 9 df")
    nine = {seed: 1.0 for seed in range(9)}
    cases = (((first, {**second, 99: 1.0}), "a seed missing in one arm is refused"),
             ((nine, nine), "9 seeds are refused"))
    for (low, high), name in cases:
        try:
            paired_contrast(low, high)
            checks.expect(False, name)
        except CheckError:
            checks.expect(True, name)


def test_final_entry(checks):
    last = {"adam_hash": "a" * 64, "bytes": 10, "file": "ckpt_10000000.zip", "param_hash": "p" * 64,
            "sha256": "s" * 64, "timesteps": 10_000_000}
    final = {"adam_hash": "a" * 64, "bytes": 10, "copy_of_last_checkpoint": True, "grid_quote_sha256": "g" * 64,
             "last_checkpoint_path": "results/raw/stage3/main/b01/s06000/A/a01/ckpt_10000000.zip",
             "model_final_path": "results/raw/stage3/main/b01/s06000/A/a01/model_final.zip",
             "model_final_sha256": "s" * 64, "param_hash": "p" * 64, "timesteps": 10_000_000}
    record = {"arm": "A", "checkpoints": [last], "final": final, "key": "s06000_A", "seed": 6000}
    entry = final_entry(record)
    checks.expect(entry["sha256"] == "s" * 64 and entry["timesteps"] == 10_000_000,
                  "the final entry carries the final SHA-256 and steps")
    other = dict(record, checkpoints=[dict(last, param_hash="q" * 64)])
    try:
        final_entry(other)
        checks.expect(False, "a final model that is not the last checkpoint is refused")
    except CheckError:
        checks.expect(True, "a final model that is not the last checkpoint is refused")
    try:
        repo_path(ROOT, "../outside.zip")
        checks.expect(False, "a path outside the repository is refused")
    except CheckError:
        checks.expect(True, "a path outside the repository is refused")


def test_stratified(checks):
    start = np.array([0, 0, 1, 1, 1])
    reward = np.array([1.0, 3.0, 10.0, 12.0, 14.0])
    found = stratified_check(start, reward, {0: 1.5, 1: 12.5})
    checks.expect(abs(found["exact_start_weighted_J_1"] - 8.1) <= 1e-12, "the start-weighted exact value is 8.1")
    checks.expect(abs(found["delta"] + 0.1) <= 1e-12 and abs(found["delta"] - (reward.mean() - 8.1)) <= 1e-12,
                  "Delta = MC mean 8 - 8.1 = -0.1")
    checks.expect(abs(found["se"] - 0.8) <= 1e-12, "SE^2 = 0.4^2 * 2 / 2 + 0.6^2 * 4 / 3 = 0.64")
    checks.expect(abs(found["z"] + 0.125) <= 1e-12, "z = -0.1 / 0.8 = -0.125")
    counts = clip_counts(np.array([[-0.5, 1.0], [5.0, -0.1], [2.0, 9.0], [0.0, 4.6]], dtype=np.float32),
                         np.float32(0.0), np.float32(4.6))
    checks.expect(counts == {"bid_below_0": 1, "bid_above_h": 1, "ask_below_0": 1, "ask_above_h": 1},
                  "clip counts per side and per end; values on a bound are not counted")
    checks.expect(csv_text(("a", "b"), [{"a": None, "b": 0.1}]) == "a,b\n,0.10000000000000001\n",
                  "an empty cell for None and 17 digits for floats")


def test_handoff(checks):
    records = [{"arm": arm, "seed": seed, "key": ledger.task_key(seed, arm), "complete": True,
                "final": {"timesteps": ledger.MAIN_TOTAL_TIMESTEPS}}
               for seed in ledger.MAIN_SEEDS for arm in ledger.ARMS]
    good = {"schema": HANDOFF_SCHEMA, "verdict": "PASS", "ready_for_module6": True, "mode": "main",
            "batch_id": "b01", "eval_id": "e01", "records": records}
    checks.expect(handoff_problems(good) == [], "a passed list with 40 complete records is accepted")
    short = dict(good, records=records[1:])
    checks.expect(bool(handoff_problems(short)), "a list with 39 records is refused")
    early = dict(good, records=[dict(records[0], final={"timesteps": 9_000_000})] + records[1:])
    checks.expect(bool(handoff_problems(early)), "a final model of 9,000,000 steps is refused")
    checks.expect(bool(handoff_problems(dict(good, ready_for_module6=False))),
                  "a list not ready for Module 6 is refused")
    checks.expect(seed_problems(ROOT) == [], "the probe seeds are registered and are no test seeds")


def test_freeze_pieces(checks):
    files = {SOURCE_REL: {"bytes": 1, "lf_sha256": "e" * 64, "raw_sha256": "e" * 64}}
    run = {"schema": PROBE_SCHEMA, "status": "passed", "on_pin": True, "error": None,
           "handoff": {"sha256": HANDOFF_SHA256}, "source": {"clean": True, "files": dict(files)}}
    checks.expect(probe_record_problems(run, HANDOFF_SHA256, files) == [], "a passed probe on the pin is accepted")
    cases = ((dict(run, status="failed"), "a failed probe is refused"),
             (dict(run, on_pin=False), "a probe off the pinned runtime is refused"),
             (dict(run, handoff={"sha256": "0" * 64}), "a probe with another hand-off list is refused"),
             (dict(run, source={"clean": False, "files": dict(files)}), "a probe on uncommitted files is refused"))
    for changed, name in cases:
        checks.expect(bool(probe_record_problems(changed, HANDOFF_SHA256, files)), name)
    newer = {SOURCE_REL: dict(files[SOURCE_REL], raw_sha256="f" * 64)}
    checks.expect(bool(probe_record_problems(run, HANDOFF_SHA256, newer)), "a probe of another evaluator is refused")
    roles = registry_roles(ROOT)
    checks.expect(test_seed_problems(roles) == [], "the 30 test seeds are their registry roles")
    wrong = dict(roles, stage3_test=dict(roles["stage3_test"], seeds=roles["stage3_test"]["seeds"][:9] + [1]))
    checks.expect(bool(test_seed_problems(wrong)), "a test role with another seed is refused")
    shared = dict(roles, stage3_random_quotes=dict(roles["stage3_random_quotes"], shared_with=["stage3_test"]))
    checks.expect(bool(test_seed_problems(shared)), "a shared test role is refused")
    modes = policy_modes([ledger.task_key(seed, arm) for seed in ledger.MAIN_SEEDS for arm in ledger.ARMS])
    checks.expect(len(modes) == 84 and len({(m["policy_id"], m["mode"]) for m in modes}) == 84,
                  "40 models x 2 modes + 4 reference policies = 84 distinct modes")
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, FREEZE_REL).parent.mkdir(parents=True)
        Path(folder, FREEZE_REL).write_text("{}\n")
        try:
            run_freeze("p01", root=folder)
            checks.expect(False, "an existing freeze file is refused")
        except CheckError:
            checks.expect(True, "an existing freeze file is refused")


def test_statistics_rules(checks):
    sums = {name: sum(weights.values()) for name, weights in CONTRASTS.items()}
    checks.expect(all(abs(value) <= 1e-12 for value in sums.values()), "every contrast has weights that sum to 0")
    arms = {"A": 1.0, "B": 2.0, "C": 4.0, "D": 8.0}
    value = {name: sum(weight * arms[arm] for arm, weight in weights.items()) for name, weights in CONTRASTS.items()}
    checks.expect(value["interaction"] == (8.0 - 2.0) - (4.0 - 1.0), "interaction = (D - B) - (C - A)")
    checks.expect(value["bounded_map_effect"] == 0.5 * ((2.0 - 1.0) + (8.0 - 4.0)),
                  "bounded map effect = 1/2 [(B - A) + (D - C)]")
    checks.expect(value["symmetry_effect"] == 0.5 * ((4.0 - 1.0) + (8.0 - 2.0)),
                  "symmetry effect = 1/2 [(C - A) + (D - B)]")
    checks.expect((decision(0.1, 0.5), decision(-0.5, -0.1), decision(-0.1, 0.1)) ==
                  ("supported", "contradicted", "inconclusive"), "interval above, below and containing 0")
    checks.expect(leave_one_out_range({seed: float(seed + 1) for seed in range(10)}) == (5.0, 6.0),
                  "leaving one of 1..10 out gives means from 5.0 to 6.0")


def run_self_test():
    from scipy import stats

    from src.action_maps import physical_grid
    checks = Checks()
    say("axis order and reshape")
    test_axis_order(checks)
    test_grid_layout(checks, physical_grid)
    say("uniform-start J")
    test_uniform_start(checks)
    say("paired contrast")
    test_paired_contrast(checks, stats.t.ppf)
    say("hand-off record")
    test_final_entry(checks)
    test_handoff(checks)
    say("probe formulas")
    test_stratified(checks)
    say("freeze and statistics rules")
    test_freeze_pieces(checks)
    test_statistics_rules(checks)
    if checks.failed:
        say(f"self-test FAILED: {len(checks.failed)} of {checks.count} checks")
        return 1
    say(f"self-test passed: {checks.count} checks")
    return 0


# Command line

def not_ready(name):
    say(f"{name} is not implemented yet")
    return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description="Final evaluation of the Stage 3 arms on the test markets.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test", help="hand-made checks, no test market and no batch outputs")
    probe = commands.add_parser("probe", help="checks on the b01 final models on the development market")
    probe.add_argument("--id", default="p01", help="probe id pNN (default p01)")
    freeze = commands.add_parser("freeze", help="writes the freeze record before the test run")
    freeze.add_argument("--probe", required=True, help="id pNN of the passed probe on this evaluator")
    run = commands.add_parser("run", help="the one evaluation on the test markets")
    run.add_argument("--id", required=True, help="evaluation id tNN")
    args = parser.parse_args(argv)
    try:
        if args.command == "self-test":
            return run_self_test()
        if args.command == "probe":
            return run_probe(args.id)
        if args.command == "freeze":
            return run_freeze(args.probe)
        return not_ready(args.command)
    except CheckError as problem:
        say(f"refused: {problem}")
        return 1
    except KeyboardInterrupt:
        say("stopped by Ctrl+C")
        return 1


if __name__ == "__main__":
    sys.exit(main())
