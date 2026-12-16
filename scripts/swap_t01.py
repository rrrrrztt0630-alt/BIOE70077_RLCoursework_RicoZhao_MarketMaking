"""Descriptive quote swap check on the saved t01 quote tables (Lab Notebook, 2026-12-16).

    python -B scripts/swap_t01.py
    python -B scripts/swap_t01.py --tables POLICY_TABLES --exact EXACT_CSV --output-dir FOLDER

Reads saved files only: policy_tables.csv.gz and exact.csv of results/raw/stage3-test/b01/t01/. It never plays a
market, loads a model or trains. For each of the 10 paired training seeds it builds six combined quote tables that
keep the centre c = (ask - bid) / 2 of one policy and take the half-spread m = (bid + ask) / 2 of another, on all
steps or on the last 20 steps k = 80 to 99 only. The swapped m is limited to [|c|, h - |c|]. Each table is evaluated
from the uniform start on -4 to 4 with the exact evaluation and the Bellman regret of scripts/eval_test.py.
Before any swap, the 20 unchanged C and D tables must match exact.csv within 1e-9.
Outputs go to results/analysis/stage3/swap_t01/ (or the given folder), swap.json last; an existing folder is refused.
No interval and no test is computed: the check is descriptive and decides nothing.
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if __name__ == "__main__":
    # The same start as eval_test.py: one thread before numpy is imported, src from the repository root.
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
import scripts.eval_test as eval_test  # noqa: E402
import scripts.report_stage3 as report  # noqa: E402
import src.run_ledger as ledger  # noqa: E402

TABLES_REL = "results/raw/stage3-test/b01/t01/policy_tables.csv.gz"
EXACT_REL = "results/raw/stage3-test/b01/t01/exact.csv"
OUTPUT_REL = "results/analysis/stage3/swap_t01"
SOURCE_REL = "scripts/swap_t01.py"
SCHEMA = "stage3_swap_t01"

SEEDS = report.SEEDS
N_STEPS = report.N_STEPS
CORE = report.CORE
DP_ID = "dp_gamma_1"
H = 4.605170249938965
ANCHOR_TOLERANCE = 1e-9
ROUNDING = 1e-12
CHECK_TOLERANCE = eval_test.IDENTITY_TOLERANCE
FIRST_LATE_STEP = N_STEPS - eval_test.LAST_STEPS
WINDOWS = {"all": 0, "last_20": FIRST_LATE_STEP}
DIAGNOSTIC = "diagnostic with optimal-policy information; not an improvement achieved by PPO"

# (number, policy whose centre is kept and which is the reference, source of the swapped half-spread, window)
SWAPS = ((1, "C", "D", "all"), (2, "C", "D", "last_20"), (3, "D", "C", "all"), (4, "D", "C", "last_20"),
         (5, "C", DP_ID, "all"), (6, "C", DP_ID, "last_20"))

ANCHOR_COLUMNS = ("policy_id", "J_1_exact_csv", "J_1_rebuilt", "abs_difference")
SEED_COLUMNS = ("swap", "window", "centre", "half_spread", "reference", "seed", "J_1_combined", "J_1_reference",
                "J_1_difference", "regret_first_80_combined", "regret_last_20_combined",
                "regret_first_80_reference", "regret_last_20_reference", "projection_share", "projection_share_core",
                "label")
SUMMARY_MEASURES = SEED_COLUMNS[6:15]
SUMMARY_COLUMNS = ("swap", "window", "centre", "half_spread", "reference", "measure", "n", "mean", "sd", "label")
BIAS_COLUMNS = ("k", "q", "n", "mean_m_C_minus_m_DP", "sd")

need = eval_test.need
CheckError = eval_test.CheckError


def policy_id(seed, arm):
    return arm if arm == DP_ID else f"s{seed:05d}_{arm}"


def half_spread_centre(table):
    """m = (bid + ask) / 2 and c = (ask - bid) / 2 of a [k, q + 100, side] table, both float64."""
    return (table[:, :, 0] + table[:, :, 1]) / 2, (table[:, :, 1] - table[:, :, 0]) / 2


def to_bounds(depth):
    """A rebuilt depth below 0 or above h by at most 1e-12 (float rounding) is set to the bound; a larger
    violation is an error. Returns the depths and the number of cells set."""
    low = (depth < 0.0) & (depth >= -ROUNDING)
    high = (depth > H) & (depth <= H + ROUNDING)
    need(bool(np.all((depth >= -ROUNDING) & (depth <= H + ROUNDING))), "a rebuilt depth is outside [0, h] by more "
         "than 1e-12")
    return np.where(low, 0.0, np.where(high, H, depth)), int(low.sum() + high.sum())


def combine(centre_table, spread_table, first_step):
    """The centre table with the half-spread of spread_table on the steps first_step to 99. The swapped m is
    limited to [|c|, h - |c|] with c kept, so bid = m - c and ask = m + c stay in [0, h]. Returns the table (float64,
    not cast back to float32), the mask of the swapped cells whose raw m lies strictly outside the interval (an
    endpoint does not count) and the number of depths set to a bound by to_bounds."""
    _, centre = half_spread_centre(centre_table[first_step:])
    raw, _ = half_spread_centre(spread_table[first_step:])
    low, high = np.abs(centre), H - np.abs(centre)
    need(bool(np.all(low <= high)), "a kept centre leaves no valid half-spread")
    changed = (raw < low) | (raw > high)
    m = np.minimum(np.maximum(raw, low), high)
    bid, set_bid = to_bounds(m - centre)
    ask, set_ask = to_bounds(m + centre)
    table = centre_table.copy()
    table[first_step:, :, 0] = bid
    table[first_step:, :, 1] = ask
    return table, changed, set_bid + set_ask


def measures(table, solution, dp_table, dp_occupancy):
    """Exact J_1 and the Bellman regret V* - Q* against DP gamma 1 under the policy's own occupancy before the
    action, split into the first 80 and the last 20 steps, through eval_test.exact_measures (the t01 code, with
    its check that the regret adds up to J_1(DP) - J_1). Also returns the own occupancy."""
    row, policy = eval_test.exact_measures(table, solution, dp_table, dp_occupancy)
    late = row["regret_last_20"]
    return {"J_1": row["J_1"], "first_80": row["regret_total"] - late, "last_20": late}, eval_test.occupancy(policy)


def projection_share(own, changed, first_step, columns=slice(None)):
    """Share of the combined policy's own occupancy before the action, over the replaced steps, on the cells where
    the projection changed the swapped half-spread (all cells of the window are in the denominator)."""
    weights = own[first_step:, columns]
    return float((weights * changed[:, columns]).sum() / weights.sum())


def read_inputs(tables_path, exact_path):
    """The 43 tables through the reader of report_stage3.py, and J_1 of exact.csv by policy_id."""
    need(Path(tables_path).is_file(), f"{tables_path} is missing")
    need(Path(exact_path).is_file(), f"{exact_path} is missing")
    _, raw = eval_dev.read_text(tables_path)
    tables = report.read_policy_tables(raw, report.MODEL_IDS + report.TABLE_BASELINES)
    saved = {row["policy_id"]: float(row["J_1"]) for row in dp.read_csv_rows(exact_path)}
    return tables, saved


def anchor(tables, saved, solution, dp_table, dp_occupancy):
    """Exact J_1 of the 20 unchanged C and D tables against exact.csv; any difference above 1e-9 stops the check.
    Returns the anchor rows and the measures of the 20 reference tables."""
    rows, reference = [], {}
    for seed in SEEDS:
        for arm in ("C", "D"):
            key = policy_id(seed, arm)
            need(key in saved, f"exact.csv has no row for {key}")
            reference[key], _ = measures(tables[key], solution, dp_table, dp_occupancy)
            gap = abs(reference[key]["J_1"] - saved[key])
            rows.append({"policy_id": key, "J_1_exact_csv": saved[key], "J_1_rebuilt": reference[key]["J_1"],
                         "abs_difference": gap})
            need(gap <= ANCHOR_TOLERANCE, f"anchor: {key} differs from exact.csv by {gap!r}")
    return rows, reference


def swap_rows(tables, reference, solution, dp_table, dp_occupancy):
    """The six combinations for each seed, the difference combined minus reference, and the implementation check of
    the last-20 swaps: the first-80 regret equals the reference's, and the J_1 difference equals the reference's
    late regret minus the combined late regret."""
    rows, set_cells, worst = [], 0, 0.0
    for number, kept, source, window in SWAPS:
        first_step = WINDOWS[window]
        for seed in SEEDS:
            ref_id = policy_id(seed, kept)
            table, changed, count = combine(tables[ref_id], tables[policy_id(seed, source)], first_step)
            set_cells += count
            found, own = measures(table, solution, dp_table, dp_occupancy)
            ref = reference[ref_id]
            difference = found["J_1"] - ref["J_1"]
            if first_step > 0:
                errors = (abs(found["first_80"] - ref["first_80"]),
                          abs(difference - (ref["last_20"] - found["last_20"])))
                worst = max(worst, *errors)
                need(max(errors) <= CHECK_TOLERANCE, f"swap {number}, seed {seed}: the last-20 check fails by "
                     f"{max(errors)!r}")
            rows.append({"swap": number, "window": window, "centre": kept, "half_spread": source,
                         "reference": kept, "seed": seed, "J_1_combined": found["J_1"], "J_1_reference": ref["J_1"],
                         "J_1_difference": difference, "regret_first_80_combined": found["first_80"],
                         "regret_last_20_combined": found["last_20"], "regret_first_80_reference": ref["first_80"],
                         "regret_last_20_reference": ref["last_20"],
                         "projection_share": projection_share(own, changed, first_step),
                         "projection_share_core": projection_share(own, changed, first_step, CORE),
                         "label": DIAGNOSTIC if source == DP_ID else ""})
    return rows, set_cells, worst


def summary_rows(rows):
    """Mean and sample SD (n - 1) across the 10 seeds of every per-seed value; no interval."""
    out = []
    for number, kept, source, window in SWAPS:
        part = [row for row in rows if row["swap"] == number]
        need(sorted(row["seed"] for row in part) == list(SEEDS), f"swap {number} does not have the ten seeds")
        for measure in SUMMARY_MEASURES:
            values = np.array([row[measure] for row in part])
            out.append({"swap": number, "window": window, "centre": kept, "half_spread": source, "reference": kept,
                        "measure": measure, "n": len(values), "mean": float(values.mean()),
                        "sd": float(values.std(ddof=1)), "label": part[0]["label"]})
    return out


def bias_rows(tables):
    """Signed half-spread bias of C, e_m(k, q) = m_C(k, q) - m_DP(k, q), on the core cells |q| <= 3: per seed, then
    the mean and the sample SD over the 10 seeds at each cell. A positive value means C quotes wider than DP."""
    m_dp, _ = half_spread_centre(tables[DP_ID])
    errors = np.array([half_spread_centre(tables[policy_id(seed, "C")])[0] - m_dp for seed in SEEDS])[:, :, CORE]
    mean, sd = errors.mean(axis=0), errors.std(axis=0, ddof=1)
    inventories = range(-report.CORE_LIMIT, report.CORE_LIMIT + 1)
    return [{"k": k, "q": q, "n": len(SEEDS), "mean_m_C_minus_m_DP": float(mean[k, column]),
             "sd": float(sd[k, column])} for k in range(N_STEPS) for column, q in enumerate(inventories)]


def run(tables_path, exact_path, out_dir):
    started_utc, clock = ledger.utc_now(), time.perf_counter()
    out_dir = Path(out_dir)
    need(not out_dir.exists(), f"{out_dir} already exists; an existing output folder is refused")
    need(dp.DEPTH_MAX == H, f"dp_reference.py has h = {dp.DEPTH_MAX!r}, not {H!r}")
    tables, saved = read_inputs(tables_path, exact_path)
    solution = dp.solve_dp(1.0)
    dp_table = tables[DP_ID]  # the saved DP gamma 1 table as it is, h side at q = -100 and 100 included
    dp_occupancy = eval_test.occupancy(dp.quote_policy(dp_table[:, :, 0], dp_table[:, :, 1]))
    anchors, reference = anchor(tables, saved, solution, dp_table, dp_occupancy)
    print(f"anchor passed: 20 tables, largest difference {max(row['abs_difference'] for row in anchors):.3e}",
          flush=True)
    rows, set_cells, worst = swap_rows(tables, reference, solution, dp_table, dp_occupancy)
    summary = summary_rows(rows)
    out_dir.mkdir(parents=True, exist_ok=False)
    outputs = [eval_dev.publish_table(out_dir, "anchor.csv", eval_test.csv_text(ANCHOR_COLUMNS, anchors)),
               eval_dev.publish_table(out_dir, "swap_seeds.csv", eval_test.csv_text(SEED_COLUMNS, rows)),
               eval_dev.publish_table(out_dir, "swap_summary.csv", eval_test.csv_text(SUMMARY_COLUMNS, summary)),
               eval_dev.publish_table(out_dir, "bias_C_core.csv", eval_test.csv_text(BIAS_COLUMNS,
                                                                                      bias_rows(tables)))]
    eval_dev.publish_json(out_dir, "swap.json", {
        "anchor_max_abs_difference": max(row["abs_difference"] for row in anchors),
        "depths_set_to_bound": set_cells, "finished_utc": ledger.utc_now(), "h": H,
        "inputs": {"exact": {"path": str(exact_path), "sha256": ledger.sha256_file_raw(exact_path)},
                   "policy_tables": {"path": str(tables_path), "sha256": ledger.sha256_file_raw(tables_path)}},
        "last_20_check_max_error": worst, "outputs": outputs, "schema": SCHEMA,
        "source": {name: ledger.sha256_file_raw(ROOT / name)
                   for name in (SOURCE_REL, "scripts/eval_test.py", "scripts/dp_reference.py",
                                "scripts/report_stage3.py")},
        "started_utc": started_utc, "timing_seconds": round(time.perf_counter() - clock, 1), "version": 1})
    print(f"swap check written to {out_dir} in {time.perf_counter() - clock:.1f} s")
    for row in summary:
        if row["measure"] == "J_1_difference":
            print(f"  swap {row['swap']} ({row['centre']} centre, {row['half_spread']} half-spread, {row['window']}): "
                  f"combined - {row['reference']} mean {row['mean']:+.6f}, SD {row['sd']:.6f}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", default=str(ROOT / TABLES_REL), help="policy_tables.csv.gz of the run")
    parser.add_argument("--exact", default=str(ROOT / EXACT_REL), help="exact.csv of the same run")
    parser.add_argument("--output-dir", default=str(ROOT / OUTPUT_REL), help="new folder for the outputs")
    args = parser.parse_args(argv)
    try:
        return run(args.tables, args.exact, args.output_dir)
    except CheckError as problem:
        print(f"swap check refused: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
