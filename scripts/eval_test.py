"""Final evaluation of the Stage 3 arms on the held-out test markets (Module 6).

    python -B scripts/eval_test.py self-test
    python -B scripts/eval_test.py probe
    python -B scripts/eval_test.py freeze
    python -B scripts/eval_test.py run --id t01

This first part holds the command line, the loading of one final model, its quote table on the full grid and
the exact J_1 and J_0.99 of that table (dp_reference). probe, freeze and run come in the next commits.
Exit codes: 0 finished, 1 a failed check or an error, 2 a command that is not ready yet.
"""

import argparse
import math
import os
import sys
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


def dp_baseline_j1():
    """J_1 of the DP policy for gamma = 1, the yardstick of the gap."""
    solution = dp.solve_dp(1.0)
    return exact_j(solution["bid"], solution["ask"])[1.0]


def evaluate_model(lib, root, record):
    """Load, quote table, cell check and exact J of one final model."""
    arm = record["arm"]
    model = load_final(lib, root, record)
    table, table32 = quote_table(lib, model, arm, record["final"]["grid_quote_sha256"])
    cells = cell_check(lib, model, arm, table32)
    return {"arm": arm, "seed": record["seed"], "cells_checked": cells, "J": table_j(table)}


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
    commands.add_parser("probe", help="checks on the b01 final models on the development market")
    commands.add_parser("freeze", help="writes the freeze record before the test run")
    run = commands.add_parser("run", help="the one evaluation on the test markets")
    run.add_argument("--id", required=True, help="evaluation id tNN")
    args = parser.parse_args(argv)
    try:
        if args.command == "self-test":
            return run_self_test()
        return not_ready(args.command)
    except KeyboardInterrupt:
        say("stopped by Ctrl+C")
        return 1


if __name__ == "__main__":
    sys.exit(main())
