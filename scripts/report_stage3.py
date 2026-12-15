"""Stage 3 test report: every table, figure and the verdict from the saved outputs of one test run.

    python -B scripts/report_stage3.py --id t01
    python -B scripts/report_stage3.py --self-test
    python -B scripts/report_stage3.py --id t01 --input-dir RUN_FOLDER --freeze FREEZE_JSON --output-dir FOLDER

Reads saved files only: the run folder results/raw/stage3-test/b01/tNN/ written by scripts/eval_test.py, the freeze
record configs/stage3_test_freeze.json, the e01 hand-off folder (verification.json, curve.csv, moments.json),
configs/stage3_calibration.json and results/raw/dp-reference/policy_evaluation.csv. It never plays a market, loads a
model or solves the DP. The frozen scripts/dp_reference.py is used only to rebuild the exact occupancy of a saved
quote table (quote_policy, propagate, uniform_start).

Tables (CSV and LaTeX) go to results/reports/stage3/b01/tNN/ and figures (PDF and PNG) to figures/stage3/b01/tNN/.
With --input-dir, --freeze and --output-dir the same folders are made under the given output folder; the repository
of the inputs is the folder above the configs folder of the freeze. When the market seeds of the run are not the
registered test seeds, every output is stamped as development markets, and a stamped output is refused in the
official folders. An official request (no folder options) whose seeds are not the test seeds is an error.
"""
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RUN_ROOT_REL = "results/raw/stage3-test/b01"
FREEZE_REL = "configs/stage3_test_freeze.json"
TABLE_OUT_REL = "results/reports/stage3/b01"
FIGURE_OUT_REL = "figures/stage3/b01"
ANCHOR_REL = "results/raw/dp-reference/policy_evaluation.csv"
REGISTRY_REL = "configs/seed_registry.json"
CALIBRATION_REL = "configs/stage3_calibration.json"
DP_SOURCE_REL = "scripts/dp_reference.py"
EVALUATOR_REL = "scripts/eval_test.py"
RUN_SCHEMA = "stage3_test_run"
FREEZE_SCHEMA = "stage3_test_freeze"
HANDOFF_SCHEMA = "stage3_dev_eval_slim"
MOMENTS_SCHEMA = "stage3_dev_eval_moments"
BATCH_ID = "b01"
TRAINING_SOURCE = "training records (e01)"
MATCHED_SOURCE = "step-0 calibration grid (e01)"
TEST_ID_RE = re.compile(r"t(0[1-9]|[1-9][0-9])\Z")
DEV_STAMP = "DEVELOPMENT MARKETS - NOT TEST RESULTS"

# Training seeds, arms and policies of the batch (Plan.md)
SEEDS = tuple(range(6000, 15001, 1000))
ARMS = ("A", "B", "C", "D")
N_SEEDS = len(SEEDS)
MODEL_IDS = tuple(f"s{seed:05d}_{arm}" for seed in SEEDS for arm in ARMS)
BASELINES = ("dp_gamma_1", "cj_clipped", "fixed_1", "random_uniform")
TABLE_BASELINES = ("dp_gamma_1", "cj_clipped", "fixed_1")
BASELINE_MODES = {"dp_gamma_1": "deterministic", "cj_clipped": "deterministic", "fixed_1": "deterministic",
                  "random_uniform": "random"}
BASELINE_LABELS = {"dp_gamma_1": "DP gamma 1", "cj_clipped": "Clipped CJ", "fixed_1": "Fixed depth 1",
                   "random_uniform": "Random U(0, h)"}

# The three seed families of the test (Plan.md), as scripts/eval_test.py registers them
N_TEST_MARKETS = 10
TEST_SEED_STEP = 10_000
TEST_SEED_FAMILIES = {"stage3_test": 60_000_000, "stage3_random_quotes": 80_000_000,
                      "stage3_sampled_action_noise": 81_000_000}
EPISODES_PER_MARKET = 1000

# Grid of the quote tables
N_STEPS = 100
MAX_INVENTORY = 100
N_INVENTORIES = 2 * MAX_INVENTORY + 1
TABLE_ROWS = N_STEPS * N_INVENTORIES
CORE_LIMIT = 3
CORE = slice(MAX_INVENTORY - CORE_LIMIT, MAX_INVENTORY + CORE_LIMIT + 1)
FIGURE_STEP = 50
FIGURE_INVENTORIES = tuple(range(-3, 4))
FIGURE_COLUMNS = slice(MAX_INVENTORY - 3, MAX_INVENTORY + 4)
GRID_LIMIT = 10
GRID_COLUMNS = slice(MAX_INVENTORY - GRID_LIMIT, MAX_INVENTORY + GRID_LIMIT + 1)
OCCUPANCY_TOLERANCE = 1e-9

# Statistics approved before the test (scripts/eval_test.py statistics_rules); the freeze must hold exactly these
T_95_DF9 = 2.262
CONTRAST_ORDER = ("D-A", "B-A", "C-A", "D-B", "D-C", "bounded_map_effect", "symmetry_effect", "interaction")
CONTRAST_LABELS = {"D-A": "D - A", "B-A": "B - A", "C-A": "C - A", "D-B": "D - B", "D-C": "D - C",
                   "bounded_map_effect": "1/2[(B-A)+(D-C)]", "symmetry_effect": "1/2[(C-A)+(D-B)]",
                   "interaction": "(D-B)-(C-A)"}
APPROVED_STATISTICS = {
    "unit": "training seed", "seeds": 10, "t_value": T_95_DF9, "degrees_of_freedom": 9,
    "interval": "mean +/- t * SD / sqrt(10) of the per-seed contrasts, SD with n - 1",
    "contrasts": {
        "D-A": {"A": -1.0, "D": 1.0},
        "B-A": {"A": -1.0, "B": 1.0},
        "C-A": {"A": -1.0, "C": 1.0},
        "D-B": {"B": -1.0, "D": 1.0},
        "D-C": {"C": -1.0, "D": 1.0},
        "bounded_map_effect": {"A": -0.5, "B": 0.5, "C": -0.5, "D": 0.5},
        "symmetry_effect": {"A": -0.5, "B": -0.5, "C": 0.5, "D": 0.5},
        "interaction": {"A": 1.0, "B": -1.0, "C": -1.0, "D": 1.0},
    },
    "confirmatory": {"contrast": "D-A", "metric": "J_1"},
    "decision": {"low > 0": "supported", "high < 0": "contradicted", "else": "inconclusive"},
    "leave_one_out": "range of the contrast means when one seed pair is left out at a time",
    "other_contrasts": "descriptive, nominal 95% intervals, no multiplicity adjustment",
}

# Columns of the saved files (scripts/eval_test.py)
WEIGHTINGS = ("uniform", "own", "dp")
SATURATION_RATES = ("sat_sigmoid_u", "sat_tanh_v")
CLIP_COUNTS = ("bid_below_0", "bid_above_h", "ask_below_0", "ask_above_h")
BOUND_RATES = tuple(f"{side}_{kind}" for side in ("bid", "ask") for kind in ("near_0", "near_h", "at_0", "at_h"))
EXACT_COLUMNS = (("policy_id", "arm", "seed", "J_1", "J_0.99", "dp_gap_J_1", "regret_total", "regret_core",
                  "regret_core_share", "regret_last_20", "regret_last_20_share", "regret_dp_weighted",
                  "regret_identity_error")
                 + tuple(f"{name}_{weighting}" for weighting in WEIGHTINGS
                         for name in ("abs_S", "abs_C", "spread_share"))
                 + BOUND_RATES)
MODEL_COLUMNS = ("policy_id", "arm", "seed", "log_std_0", "log_std_1", "log_std_range", "sd_bid_state_mean",
                 "sd_ask_state_mean", "sd_bid_pooled", "sd_ask_pooled", "cells_checked") + SATURATION_RATES
MARKET_COLUMNS = (("market", "market_seed", "policy_id", "mode", "arm", "seed", "episodes", "reward_mean",
                   "reward_sd", "pnl_mean", "mean_abs_inventory", "abs_terminal_inventory", "identity_max_gap",
                   "cash_bound_hits") + CLIP_COUNTS + ("decisions_per_side",))
VALIDATION_COLUMNS = ("policy_id", "mode", "episodes", "mc_mean", "exact_start_weighted_J_1", "delta", "se", "z")
TABLE_COLUMNS = ("policy_id", "k", "q", "bid", "ask")
TEXT_COLUMNS = ("policy_id", "mode", "arm")
DP_SELF_BLANKS = ("arm", "seed", "regret_core_share", "regret_last_20_share", "spread_share_uniform",
                  "spread_share_own", "spread_share_dp")
RANDOM_BLANKS = tuple(column for column in EXACT_COLUMNS if column not in ("policy_id", "J_1", "J_0.99"))
OUTPUT_FILES = tuple(f"episodes_m{number:02d}.csv.gz" for number in range(N_TEST_MARKETS)) + (
    "policy_tables.csv.gz", "exact.csv", "models.csv", "markets.csv", "validation.csv")
EXPECTED_ROWS = {"exact.csv": 44, "models.csv": 40, "markets.csv": 840, "validation.csv": 44,
                 "policy_tables.csv.gz": 43 * TABLE_ROWS}
LARGE_Z = 3.0

# Metrics per training seed: name and label. MC values are means of the ten market means.
MC_SOURCES = {"mc_reward": "reward_mean", "mc_pnl": "pnl_mean", "mc_mean_abs_q": "mean_abs_inventory",
              "mc_abs_q_T": "abs_terminal_inventory"}
MAIN_METRICS = (("J_1", "Exact J_1"), ("J_0.99", "Exact J_0.99"),
                ("deficit_J_1", "J_1 deficit to DP gamma 1"),
                ("deficit_J_0.99", "J_0.99 deficit to the gamma 0.99 optimum"),
                ("mc_reward", "MC reward"), ("mc_pnl", "MC PnL"), ("mc_mean_abs_q", "MC mean |q|"),
                ("mc_abs_q_T", "MC |q_T|"), ("sampled_reward", "MC reward, sampled policy (descriptive)"))
DIAGNOSTIC_METRICS = (
    tuple((f"abs_S_{w}", f"Spread error E|S|, {w} weights") for w in WEIGHTINGS)
    + tuple((f"abs_C_{w}", f"Centre error E|C|, {w} weights") for w in WEIGHTINGS)
    + tuple((f"spread_share_{w}", f"Spread share of squared error, {w} weights") for w in WEIGHTINGS)
    + (("fig3_mae_cj", "Figure 3 MAE vs clipped CJ (k = 50, |q| <= 3)"),
       ("fig3_abs_S", "Figure 3 cells: mean |S| vs DP"), ("fig3_abs_C", "Figure 3 cells: mean |C| vs DP"),
       ("asym_mean_own", "Reflection asymmetry, mean (own occupancy)"),
       ("asym_mean_uniform", "Reflection asymmetry, mean (uniform)"),
       ("asym_max", "Reflection asymmetry, max (unweighted)"),
       ("centre_q0_own", "Mean |c(k, 0)| (own occupancy at q = 0)"))
    + tuple((name, f"Boundary rate {name.replace('_', ' ')}") for name in BOUND_RATES)
    + (("sat_sigmoid_u", "sigmoid(u): the map reached its float32 endpoint"),
       ("sat_tanh_v", "tanh(v): the map reached its float32 endpoint"))
    + tuple((f"clip_{name}", f"Sampled clipping rate {name.replace('_', ' ')}") for name in CLIP_COUNTS)
    + (("regret_total", "Regret, total"), ("regret_core", "Regret, core |q| <= 3"),
       ("regret_non_core", "Regret, non-core (total - core)"), ("regret_last_20", "Regret, last 20 steps"),
       ("regret_first_80", "Regret, first 80 steps (total - last 20)"),
       ("regret_core_share", "Regret share, core"), ("regret_last_20_share", "Regret share, last 20 steps"),
       ("regret_dp_weighted", "Regret weighted by DP occupancy")))
MODEL_METRICS = (("log_std_0", "Final latent log SD, coordinate 0"), ("log_std_1", "Final latent log SD, coordinate 1"),
                 ("log_std_range", "Latent log SD range over the grid"),
                 ("sd_bid_state_mean", "Executed bid SD (state mean)"),
                 ("sd_ask_state_mean", "Executed ask SD (state mean)"),
                 ("sd_bid_pooled", "Executed bid SD (pooled)"), ("sd_ask_pooled", "Executed ask SD (pooled)"))
ALL_METRICS = MAIN_METRICS + DIAGNOSTIC_METRICS + MODEL_METRICS
COLOURS = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#D55E00"}
NOTES = {
    "random": "random_uniform has no deterministic quote table, so its regret, S/C split, bound rates and quote "
              "diagnostics are n/a; its J_1 deficit is derived as J_1(DP gamma 1) - J_1(random).",
    "intervals": "PPO arms: mean, sample SD and 95% t interval across ten training seeds on the same markets "
                 "(t = 2.262, df 9). Fixed baselines, MC metrics: sample SD and 95% t interval across the ten "
                 "market means (market-to-market sampling). Exact baseline values have no sampling interval. The "
                 "two kinds of interval reflect different sources of variation; their overlap says nothing about a "
                 "difference between arms. Arm comparisons use the paired-difference interval.",
    "descriptive": "Descriptive; nominal 95% intervals; no multiplicity adjustment. Only D - A on exact J_1 is "
                   "confirmatory.",
    "saturation": "Saturation is defined for Arms B and D only (the bounded map); clipping for Arms A and C only.",
}


class ReportError(RuntimeError):
    """A saved input that the report cannot accept."""


def need(condition, message):
    if not condition:
        raise ReportError(message)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def lf_sha256(path):
    return sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def read_json(path):
    need(Path(path).is_file(), f"{path} is missing")
    return json.loads(Path(path).read_bytes())


def inside(path, folder):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


# Statistics (the small formulas of scripts/eval_test.py, copied so no model code is imported)

def summary(values):
    """Mean, sample SD (n - 1) and the 95% t interval with 9 degrees of freedom of ten values."""
    values = np.asarray(values, dtype=np.float64)
    need(values.shape == (N_SEEDS,), f"an interval needs {N_SEEDS} values, not {values.size}")
    need(np.isfinite(values).all(), "an interval got a blank or non-finite value")
    centre = float(values.mean())
    sd = float(math.sqrt(((values - centre) ** 2).sum() / (N_SEEDS - 1)))
    half = T_95_DF9 * sd / math.sqrt(N_SEEDS)
    return {"n": N_SEEDS, "mean": centre, "sd": sd, "low": centre - half, "high": centre + half}


def decision(low, high):
    if low > 0:
        return "supported"
    if high < 0:
        return "contradicted"
    return "inconclusive"


def leave_one_out_range(differences):
    total, n = sum(differences.values()), len(differences)
    means = [(total - value) / (n - 1) for value in differences.values()]
    return min(means), max(means)


def arm_state(values):
    """'complete' when all ten seeds have a value, 'undefined' when none has; a partial set is refused."""
    present = [seed for seed in SEEDS if seed in values and np.isfinite(values[seed])]
    if len(present) == N_SEEDS:
        return "complete"
    need(not present, f"only {len(present)} of {N_SEEDS} seeds have a value")
    return "undefined"


def contrast(values, weights):
    """Per-seed contrast sum_arm w * value, paired by training seed. values maps arm -> {seed: value}. Only arms
    with a non-zero weight are used, and each needs ten complete seeds."""
    used = [arm for arm in ARMS if weights.get(arm, 0.0) != 0.0]
    for arm in used:
        need(arm_state(values.get(arm, {})) == "complete", f"arm {arm} has no complete set of ten seeds")
    differences = {seed: float(sum(weights[arm] * values[arm][seed] for arm in used)) for seed in SEEDS}
    row = summary([differences[seed] for seed in SEEDS])
    row["loo_min"], row["loo_max"] = leave_one_out_range(differences)
    return row, differences


def contrast_defined(values, weights):
    return all(arm_state(values.get(arm, {})) == "complete" for arm in ARMS if weights.get(arm, 0.0) != 0.0)


# Run folder, freeze and seeds

class Paths:
    """Where the inputs are and where the outputs go."""

    def __init__(self, test_id, input_dir=None, freeze=None, output_dir=None):
        need(TEST_ID_RE.match(test_id or "") is not None, f"the test id {test_id!r} is not tNN")
        self.test_id = test_id
        given = [option is not None for option in (input_dir, freeze, output_dir)]
        need(all(given) or not any(given), "give --input-dir, --freeze and --output-dir together, or none of them")
        self.official = not any(given)
        if self.official:
            self.root = ROOT
            self.run_dir = ROOT / RUN_ROOT_REL / test_id
            self.freeze_path = ROOT / FREEZE_REL
            out = ROOT
        else:
            self.run_dir = Path(input_dir).resolve()
            self.freeze_path = Path(freeze).resolve()
            need(self.freeze_path.parent.name == "configs", "the freeze file must sit in the configs folder of a copy")
            self.root = self.freeze_path.parents[1]
            out = Path(output_dir).resolve()
        self.out = out
        self.tables = out / TABLE_OUT_REL / test_id
        self.figures = out / FIGURE_OUT_REL / test_id

    def official_folders(self):
        return [base / rel for base in {ROOT, self.root} for rel in (TABLE_OUT_REL, FIGURE_OUT_REL)]


def test_seeds():
    return {role: [base + TEST_SEED_STEP * i for i in range(N_TEST_MARKETS)]
            for role, base in TEST_SEED_FAMILIES.items()}


def seed_status(families):
    """True when the three families are the registered test seeds, False for any other complete set."""
    need(isinstance(families, dict) and sorted(families) == sorted(TEST_SEED_FAMILIES),
         "the run does not record the three seed families")
    for role, seeds in families.items():
        need(isinstance(seeds, list) and len(seeds) == N_TEST_MARKETS
             and all(isinstance(seed, int) for seed in seeds), f"the family {role} is not ten integer seeds")
    return families == test_seeds()


def registry_problems(root):
    """Each test family must be its registry role, shared with no other role."""
    data = read_json(Path(root) / REGISTRY_REL)
    roles = {role["role"]: role for role in data["roles"]}
    problems = []
    for role, seeds in test_seeds().items():
        entry = roles.get(role)
        if entry is None or entry.get("seeds") != seeds or entry.get("shared_with"):
            problems.append(f"the registry role {role} is not the test seeds or is shared")
    return problems


def run_problems(run, test_id, folder_name):
    problems = []
    for name, wanted in (("schema", RUN_SCHEMA), ("version", 1), ("status", "passed"), ("error", None),
                         ("test_id", test_id), ("batch_id", BATCH_ID), ("on_pin", True)):
        if run.get(name) != wanted:
            problems.append(f"run.json {name} is {run.get(name)!r}, not {wanted!r}")
    if folder_name != test_id:
        problems.append(f"the run folder is {folder_name}, not {test_id}")
    return problems


def freeze_problems(run, freeze, freeze_sha, root, warnings):
    """The run must name this freeze file, its evaluator and hand-off, and the frozen source files. A recorded
    clean: false is a disclosed warning when the source files equal the frozen ones; a mismatch refuses."""
    problems = []
    if freeze.get("schema") != FREEZE_SCHEMA or freeze.get("version") != 1:
        return ["the freeze file is not a stage3_test_freeze record"]
    if run.get("freeze", {}).get("sha256") != freeze_sha:
        problems.append("run.json names another freeze file")
    if run.get("evaluator", {}).get("sha256") != freeze.get("evaluator", {}).get("sha256"):
        problems.append("the evaluator SHA-256 of the run is not the frozen one")
    handoff_sha = freeze.get("handoff", {}).get("sha256")
    if run.get("handoff", {}).get("sha256") != handoff_sha:
        problems.append("the hand-off SHA-256 of the run is not the frozen one")
    handoff_path = Path(root) / freeze.get("handoff", {}).get("path", "")
    if not handoff_path.is_file() or sha256_bytes(handoff_path.read_bytes()) != handoff_sha:
        problems.append("the e01 verification.json is missing or differs from the frozen hand-off")
    source, frozen = run.get("source") or {}, freeze.get("source") or {}
    files = source.get("files") or {}
    if not files or files != frozen.get("files"):
        problems.append("the source files of the run differ from the frozen source files")
    elif files.get(EVALUATOR_REL, {}).get("raw_sha256") != run["evaluator"]["sha256"]:
        problems.append("the recorded evaluator file is not the evaluator of the run")
    elif source.get("clean") is not True or source.get("dirty"):
        warnings.append(f"run.json records clean: {source.get('clean')!r}, dirty: {source.get('dirty')!r}; the "
                        "source files equal the frozen ones, so this is disclosed, not refused")
    if source.get("mbt_gym_commit") != frozen.get("mbt_gym_commit") or source.get("mbt_gym_clean") is not True:
        problems.append("mbt_gym is not clean at the frozen commit")
    if run.get("seeds") != freeze.get("seeds"):
        problems.append("the seeds of the run are not the frozen seeds")
    if freeze.get("statistics") != APPROVED_STATISTICS:
        problems.append("the frozen statistics rules are not the approved contrasts, t value and decision rule")
    dp_entry = (frozen.get("files") or {}).get(DP_SOURCE_REL, {})
    dp_path = Path(root) / DP_SOURCE_REL
    if not dp_path.is_file() or lf_sha256(dp_path) != dp_entry.get("lf_sha256"):
        problems.append(f"{DP_SOURCE_REL} is missing or not the frozen file")
    anchor = Path(root) / ANCHOR_REL
    if not anchor.is_file() or sha256_bytes(anchor.read_bytes()) != freeze.get("dp_reference", {}).get(
            "anchor", {}).get("sha256"):
        problems.append(f"{ANCHOR_REL} is missing or not the frozen anchor file")
    problems += freeze_model_problems(freeze)
    return problems


def freeze_model_problems(freeze):
    models = freeze.get("models") or []
    keys = [entry.get("key") for entry in models]
    problems = []
    if len(keys) != len(set(keys)) or set(keys) != set(MODEL_IDS):
        problems.append("the frozen models are not the 40 keys of seeds 6000 to 15000 and arms A to D")
    for entry in models:
        key = entry.get("key", "")
        if key in MODEL_IDS and (entry.get("arm") != key[-1] or entry.get("seed") != int(key[1:6])):
            problems.append(f"the frozen model {key} has another arm or seed")
    modes = {(entry["policy_id"], entry["mode"]) for entry in freeze.get("policies", {}).get("modes", [])}
    if modes != set(expected_modes()):
        problems.append("the frozen policy modes are not the 84 modes")
    return problems


def expected_modes():
    return [(key, mode) for key in MODEL_IDS for mode in ("deterministic", "sampled")] + list(BASELINE_MODES.items())


def record_problems(entry, data):
    """One file of run.json outputs: bytes, raw SHA-256, SHA-256 of the decompressed text and the row count."""
    problems = []
    name = entry.get("file", "?")
    text = gzip.decompress(data) if name.endswith(".gz") else data
    if len(data) != entry.get("bytes"):
        problems.append(f"{name} has {len(data)} bytes, not {entry.get('bytes')}")
    if sha256_bytes(data) != entry.get("file_sha256"):
        problems.append(f"{name} does not have the recorded SHA-256")
    if sha256_bytes(text) != entry.get("text_sha256"):
        problems.append(f"the text of {name} does not have the recorded SHA-256")
    if entry.get("rows") is not None and text.count(b"\n") - 1 != entry["rows"]:
        problems.append(f"{name} does not have {entry['rows']} rows")
    return problems, text


def output_texts(run_dir, outputs):
    """Checks every recorded output file and returns the decompressed text of the five files the report reads."""
    names = [entry.get("file") for entry in outputs]
    need(len(names) == len(set(names)) and set(names) == set(OUTPUT_FILES),
         "run.json does not list the 15 output files of a test run")
    texts = {}
    for entry in outputs:
        path = Path(run_dir) / entry["file"]
        need(path.is_file(), f"{entry['file']} is missing")
        problems, text = record_problems(entry, path.read_bytes())
        need(not problems, "; ".join(problems))
        if entry["file"] in EXPECTED_ROWS:
            need(entry["rows"] == EXPECTED_ROWS[entry["file"]],
                 f"{entry['file']} has {entry['rows']} rows, not {EXPECTED_ROWS[entry['file']]}")
            texts[entry["file"]] = text
    return texts


# Saved CSV files: blanks and keys

def parse_frame(name, text, columns):
    """Text columns stay text; a blank numeric cell becomes NaN and is checked against the blank rules later."""
    raw = pd.read_csv(io.BytesIO(text), dtype=str, keep_default_na=False)
    need(tuple(raw.columns) == tuple(columns), f"{name} does not have the expected columns")
    blank = raw == ""
    data = pd.DataFrame(index=raw.index)
    for column in columns:
        if column in TEXT_COLUMNS:
            data[column] = raw[column]
            continue
        try:
            data[column] = [float(cell) if cell != "" else math.nan for cell in raw[column]]
        except ValueError:
            raise ReportError(f"{name}: the column {column} holds a value that is not a number") from None
    return data, blank


def expected_blanks(name, data):
    """True where a cell must be blank (scripts/eval_test.py writes None as an empty cell)."""
    expected = pd.DataFrame(False, index=data.index, columns=data.columns)
    ids = data["policy_id"]
    if "arm" in data:
        expected.loc[ids.isin(BASELINES), ["arm", "seed"]] = True
    if name == "exact.csv":
        expected.loc[ids == "dp_gamma_1", list(DP_SELF_BLANKS)] = True
        expected.loc[ids == "random_uniform", list(RANDOM_BLANKS)] = True
    elif name == "models.csv":
        expected.loc[data["arm"].isin(["A", "C"]), list(SATURATION_RATES)] = True
    elif name == "markets.csv":
        clipped = (data["mode"] == "sampled") & data["arm"].isin(["A", "C"])
        expected.loc[~clipped, list(CLIP_COUNTS) + ["decisions_per_side"]] = True
    return expected


def check_blanks(name, data, blank):
    """An unexpected blank refuses, and so does an unexpected filled cell; a filled numeric cell must be finite."""
    expected = expected_blanks(name, data)
    if name == "validation.csv":
        zero_se = data["se"] == 0.0
        expected.loc[zero_se, "z"] = blank.loc[zero_se, "z"]
    wrong = (blank != expected).to_numpy()
    if wrong.any():
        rows, columns = np.nonzero(wrong)
        cells = [f"{data['policy_id'].iloc[r]} {data.columns[c]} "
                 f"({'blank' if blank.iat[r, c] else 'filled'})" for r, c in zip(rows[:5], columns[:5])]
        raise ReportError(f"{name}: unexpected cells: {cells}")
    for column in data.columns:
        if column not in TEXT_COLUMNS:
            values = data.loc[~blank[column], column].to_numpy(dtype=np.float64)
            need(np.isfinite(values).all(), f"{name}: the column {column} holds a non-finite value")


def check_model_columns(name, data):
    rows = data[data["policy_id"].isin(MODEL_IDS)]
    for _, row in rows.iterrows():
        need(row["arm"] == row["policy_id"][-1] and row["seed"] == int(row["policy_id"][1:6]),
             f"{name}: {row['policy_id']} has another arm or seed")


def check_keys(frames, families):
    exact, models, markets, validation = (frames[name] for name in ("exact.csv", "models.csv", "markets.csv",
                                                                    "validation.csv"))
    need(len(exact) == 44 and exact["policy_id"].is_unique and set(exact["policy_id"]) == set(MODEL_IDS + BASELINES),
         "exact.csv is not one row per policy for the 40 models and 4 baselines")
    need(len(models) == 40 and models["policy_id"].is_unique and set(models["policy_id"]) == set(MODEL_IDS),
         "models.csv is not one row per final model")
    keys = list(zip(markets["market"].astype(int), markets["policy_id"], markets["mode"]))
    need(len(markets) == 840 and len(set(keys)) == 840, "markets.csv is not 84 modes x 10 markets with unique keys")
    modes = set(zip(markets["policy_id"], markets["mode"]))
    need(modes == set(expected_modes()), "markets.csv does not hold the 84 policy modes")
    for (policy_id, mode), group in markets.groupby(["policy_id", "mode"]):
        need(sorted(group["market"].astype(int)) == list(range(N_TEST_MARKETS)),
             f"markets.csv: {policy_id} {mode} does not have the markets 0 to 9")
    need((markets["episodes"] == EPISODES_PER_MARKET).all(), "markets.csv: a market does not have 1,000 episodes")
    wanted = [families["stage3_test"][int(market)] for market in markets["market"]]
    need(markets["market_seed"].tolist() == wanted, "markets.csv: a market seed is not the seed of the run")
    deterministic = [key for key in expected_modes() if key[1] != "sampled"]
    vkeys = list(zip(validation["policy_id"], validation["mode"]))
    need(len(validation) == 44 and len(set(vkeys)) == 44 and set(vkeys) == set(deterministic),
         "validation.csv is not one row per deterministic mode and the random quotes")
    need((validation["episodes"] == N_TEST_MARKETS * EPISODES_PER_MARKET).all(),
         "validation.csv: a mode does not have 10,000 episodes")
    for name in ("exact.csv", "models.csv", "markets.csv"):
        check_model_columns(name, frames[name])


# Quote tables: one shared reader for all 43 policies

def read_policy_tables(text, expected_ids):
    """Builds the [k, q + 100, side] float64 array of every policy from policy_tables.csv.gz. k and q must be
    integers with 0 <= k <= 99 and -100 <= q <= 100 before they are used as indices (a negative index would wrap),
    then each policy needs 20,100 unique cells. Bid and ask are selected by column name."""
    data = pd.read_csv(io.BytesIO(text) if isinstance(text, bytes) else io.StringIO(text),
                       dtype={"policy_id": str}, float_precision="round_trip")
    need(sorted(data.columns) == sorted(TABLE_COLUMNS), "policy_tables.csv.gz does not have the expected columns")
    k, q = data["k"].to_numpy(), data["q"].to_numpy()
    need(k.dtype.kind in "iu" and q.dtype.kind in "iu", "policy_tables.csv.gz: k and q are not all integers")
    need(bool(((k >= 0) & (k < N_STEPS)).all()), "policy_tables.csv.gz: a time index k is outside 0 to 99")
    need(bool(((q >= -MAX_INVENTORY) & (q <= MAX_INVENTORY)).all()),
         "policy_tables.csv.gz: an inventory q is outside -100 to 100")
    bid, ask = data["bid"].to_numpy(dtype=np.float64), data["ask"].to_numpy(dtype=np.float64)
    need(bool(np.isfinite(bid).all() and np.isfinite(ask).all()),
         "policy_tables.csv.gz: a depth is blank or not finite")
    tables = {}
    for policy_id, index in data.groupby("policy_id", sort=False).indices.items():
        need(len(index) == TABLE_ROWS, f"the table of {policy_id} has {len(index)} rows, not {TABLE_ROWS}")
        rows, columns = k[index], q[index] + MAX_INVENTORY
        need(np.unique(rows * N_INVENTORIES + columns).size == TABLE_ROWS,
             f"the table of {policy_id} repeats a cell")
        table = np.empty((N_STEPS, N_INVENTORIES, 2))
        table[rows, columns, 0] = bid[index]
        table[rows, columns, 1] = ask[index]
        tables[policy_id] = table
    need(sorted(tables) == sorted(expected_ids), "policy_tables.csv.gz does not hold the expected policies")
    return tables


def grid_hash(table32):
    """SHA-256 of the float32 quotes in the order of the training grid hash: [q, k, side], contiguous."""
    need(table32.dtype == np.float32 and table32.shape == (N_STEPS, N_INVENTORIES, 2), "not a float32 quote table")
    return sha256_bytes(np.ascontiguousarray(table32.transpose(1, 0, 2)).tobytes())


def model_table_problems(tables, freeze_models):
    """The 40 PPO tables are float32 depths whose grid hash is the frozen one, matched by key. The three baseline
    tables are not covered by these hashes; fixed_1 must be exactly 1.0 on every cell of each side."""
    frozen = {}
    for entry in freeze_models:
        frozen[entry.get("key")] = entry.get("grid_quote_sha256")
    problems = []
    for key in MODEL_IDS:
        wanted = frozen.get(key)
        if not isinstance(wanted, str) or len(wanted) != 64:
            problems.append(f"the freeze has no grid hash for {key}")
            continue
        single = tables[key].astype(np.float32)
        if not np.array_equal(single.astype(np.float64), tables[key]):
            problems.append(f"the table of {key} does not hold float32 depths")
        elif grid_hash(single) != wanted:
            problems.append(f"the table of {key} does not have the frozen grid hash")
    if not fixed_table_ok(tables["fixed_1"]):
        problems.append("fixed_1 is not 1.0 on every cell of each side")
    return problems


def fixed_table_ok(table):
    return bool(np.all(table == 1.0))


def load_dp(root):
    """The frozen scripts/dp_reference.py of the input repository (its SHA-256 is checked against the freeze)."""
    spec = importlib.util.spec_from_file_location("dp_reference_frozen", Path(root) / DP_SOURCE_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(module.N_STEPS == N_STEPS and module.MAX_INVENTORY == MAX_INVENTORY and module.N_STATES == N_INVENTORIES
         and module.FIGURE_STEP == FIGURE_STEP and tuple(module.FIGURE_INVENTORIES) == FIGURE_INVENTORIES,
         "dp_reference.py does not have the grid of this report")
    return module


def occupancy(dp, table):
    """Exact distribution of the inventory before the action at each decision step from the uniform start on
    -4 to 4, shape (100, 201): the step-k row is recorded, then the transition of step k is applied."""
    policy = dp.quote_policy(table[:, :, 0], table[:, :, 1])
    p = dp.uniform_start()
    rows = []
    for k in range(N_STEPS):
        rows.append(p)
        p = dp.propagate(p, policy["pb"][k], policy["pa"][k])
    return np.array(rows)


def spread_error(table, dp_table, own):
    """E|S| over the 700 core cells with own occupancy normalised in the core (as exact.csv abs_S_own)."""
    weights = own[:, CORE] / own[:, CORE].sum()
    errors = (table - dp_table)[:, CORE]
    return float((weights * np.abs((errors[..., 0] + errors[..., 1]) / 2)).sum())


def reflection(table, own):
    """|bid(k, q) - ask(k, -q)| over the core: mean with own occupancy normalised in the core, uniform mean and
    unweighted maximum; and the mean of |c(k, 0)| = |ask(k, 0) - bid(k, 0)| / 2 weighted by the own occupancy at
    q = 0, normalised over all k."""
    gap = np.abs(table[:, CORE, 0] - table[:, CORE, 1][:, ::-1])
    weights = own[:, CORE] / own[:, CORE].sum()
    at_zero = own[:, MAX_INVENTORY] / own[:, MAX_INVENTORY].sum()
    centre = np.abs(table[:, MAX_INVENTORY, 1] - table[:, MAX_INVENTORY, 0]) / 2
    return {"asym_mean_own": float((weights * gap).sum()), "asym_mean_uniform": float(gap.mean()),
            "asym_max": float(gap.max()), "centre_q0_own": float((at_zero * centre).sum())}


def figure3_cells(table):
    """The 7 x 2 depths at the integer step k = 50 (t = 0.5) for q = -3 to 3; never selected by a float time."""
    return table[FIGURE_STEP, FIGURE_COLUMNS, :]


def figure3_measures(table, dp_table, cj_table):
    cells, dp_cells = figure3_cells(table), figure3_cells(dp_table)
    errors = cells - dp_cells
    return {"fig3_mae_cj": float(np.abs(cells - figure3_cells(cj_table)).mean()),
            "fig3_abs_S": float(np.abs((errors[:, 0] + errors[:, 1]) / 2).mean()),
            "fig3_abs_C": float(np.abs((errors[:, 1] - errors[:, 0]) / 2).mean())}


def table_measures(dp, tables, exact):
    """Quote diagnostics of the 43 saved tables, with the abs_S_own cross-check on the 40 models (it confirms that
    the occupancy rebuild, the core slice and the normalisation are those of scripts/eval_test.py)."""
    dp_table, cj_table = tables["dp_gamma_1"], tables["cj_clipped"]
    saved = exact.set_index("policy_id")["abs_S_own"]
    measures, largest = {}, 0.0
    for policy_id, table in tables.items():
        own = occupancy(dp, table)
        need(np.allclose(own.sum(axis=1), 1.0, atol=1e-12, rtol=0.0), f"the occupancy of {policy_id} is not 1")
        row = reflection(table, own)
        row.update(figure3_measures(table, dp_table, cj_table))
        if policy_id in MODEL_IDS:
            gap = abs(spread_error(table, dp_table, own) - saved[policy_id])
            need(gap <= OCCUPANCY_TOLERANCE, f"{policy_id}: the rebuilt abs_S_own differs from exact.csv by {gap!r}")
            largest = max(largest, gap)
        measures[policy_id] = row
    return measures, largest


def policy_grid_stats(tables):
    """Per arm, cell (k, |q| <= 10) and side: mean over the ten seeds of the executed depth minus the DP gamma 1
    depth, and the across-seed sample SD. Never used for J, MAE or asymmetry."""
    dp_cells = tables["dp_gamma_1"][:, GRID_COLUMNS]
    stats = {}
    for arm in ARMS:
        stack = np.stack([tables[f"s{seed:05d}_{arm}"][:, GRID_COLUMNS] - dp_cells for seed in SEEDS])
        stats[arm] = {"mean": stack.mean(axis=0), "sd": stack.std(axis=0, ddof=1)}
    return stats


# MC metrics per policy mode

def mode_means(markets):
    """Per (policy_id, mode): the mean of the ten market means and their sample SD, the cash-bound hits and, for
    the sampled rows of Arms A and C, the clipping rates (sum of counts / sum of decisions per side)."""
    rows = []
    for (policy_id, mode), group in markets.groupby(["policy_id", "mode"], sort=False):
        group = group.sort_values("market")
        row = {"policy_id": policy_id, "mode": mode, "arm": group["arm"].iloc[0], "seed": group["seed"].iloc[0],
               "markets": len(group), "cash_bound_hits": int(group["cash_bound_hits"].sum())}
        for name, column in MC_SOURCES.items():
            values = summary(group[column].to_numpy(dtype=np.float64))
            row[name], row[f"{name}_sd_markets"] = values["mean"], values["sd"]
            row[f"{name}_low_markets"], row[f"{name}_high_markets"] = values["low"], values["high"]
        decisions = group["decisions_per_side"].to_numpy(dtype=np.float64).sum()
        for name in CLIP_COUNTS:
            row[f"clip_{name}"] = group[name].to_numpy(dtype=np.float64).sum() / decisions
        rows.append(row)
    return pd.DataFrame(rows)


def join_validation(modes, validation):
    """Left join on (policy_id, mode), so the sampled rows with no validation row are kept."""
    keys = set(zip(modes["policy_id"], modes["mode"]))
    need(set(zip(validation["policy_id"], validation["mode"])) <= keys, "validation.csv has a mode with no MC rows")
    right = validation.rename(columns={"episodes": "validation_episodes"})
    return modes.merge(right, on=["policy_id", "mode"], how="left", validate="one_to_one")


# Values per training seed and their statistics

def per_seed_frame(exact, models, modes, measures, optimum_099):
    ex, mo = exact.set_index("policy_id"), models.set_index("policy_id")
    md = modes.set_index(["policy_id", "mode"])
    rows = []
    for key in MODEL_IDS:
        row = {"policy_id": key, "arm": key[-1], "seed": int(key[1:6])}
        for column in EXACT_COLUMNS[3:]:
            row[column] = ex.at[key, column]
        row["deficit_J_1"] = ex.at[key, "dp_gap_J_1"]
        row["deficit_J_0.99"] = optimum_099 - ex.at[key, "J_0.99"]
        row["regret_non_core"] = ex.at[key, "regret_total"] - ex.at[key, "regret_core"]
        row["regret_first_80"] = ex.at[key, "regret_total"] - ex.at[key, "regret_last_20"]
        for column in MODEL_COLUMNS[3:]:
            row[column] = mo.at[key, column]
        for name in MC_SOURCES:
            row[name] = md.at[(key, "deterministic"), name]
        row["sampled_reward"] = md.at[(key, "sampled"), "mc_reward"]
        for name in CLIP_COUNTS:
            row[f"clip_{name}"] = md.at[(key, "sampled"), f"clip_{name}"]
        row.update(measures[key])
        rows.append(row)
    return pd.DataFrame(rows)


def arm_values(per_seed, metric):
    """{arm: {seed: value}}; a blank stays NaN and is never read as 0."""
    values = {arm: {} for arm in ARMS}
    for arm, seed, value in zip(per_seed["arm"], per_seed["seed"], per_seed[metric]):
        values[arm][int(seed)] = float(value)
    return values


def arm_summaries(per_seed):
    """Mean, sample SD and 95% t interval across the ten training seeds, per arm and metric."""
    rows = []
    for metric, label in ALL_METRICS:
        values = arm_values(per_seed, metric)
        for arm in ARMS:
            row = {"metric": metric, "label": label, "arm": arm, "interval": "across training seeds, same markets"}
            if arm_state(values[arm]) == "complete":
                row.update(summary([values[arm][seed] for seed in SEEDS]))
            else:
                row.update(n=0, note="not defined for this arm")
            rows.append(row)
    return pd.DataFrame(rows)


def contrast_tables(per_seed, weights_by_name):
    """Every contrast on every metric where all arms with a non-zero weight are defined. Only D - A on J_1 is
    confirmatory. Returns the summary rows, the per-seed differences and the confirmatory row."""
    rows, seed_rows, confirm = [], [], None
    for metric, label in ALL_METRICS:
        values = arm_values(per_seed, metric)
        for name in CONTRAST_ORDER:
            weights = weights_by_name[name]
            role = "confirmatory" if (name, metric) == ("D-A", "J_1") else "descriptive"
            row = {"metric": metric, "label": label, "contrast": name, "contrast_label": CONTRAST_LABELS[name],
                   "role": role}
            if not contrast_defined(values, weights):
                missing = [arm for arm in ARMS if weights.get(arm, 0.0) and arm_state(values[arm]) != "complete"]
                row.update(n=0, note="not defined: arm " + ", ".join(missing) + " has no such quantity")
                rows.append(row)
                continue
            stats, differences = contrast(values, weights)
            row.update(stats)
            if role == "confirmatory":
                row["decision"] = decision(stats["low"], stats["high"])
                confirm = dict(row, differences=differences)
            rows.append(row)
            seed_rows += [{"metric": metric, "contrast": name, "seed": seed, "difference": differences[seed]}
                          for seed in SEEDS]
    need(confirm is not None, "the confirmatory contrast D - A on J_1 could not be computed")
    return pd.DataFrame(rows), pd.DataFrame(seed_rows), confirm


def baseline_rows(exact, modes, measures, optimum_099):
    """The four baselines: exact values without an interval; MC metrics with the sample SD and 95% t interval
    across the ten market means (market-to-market sampling)."""
    ex = exact.set_index("policy_id")
    md = modes.set_index(["policy_id", "mode"])
    labels = dict(ALL_METRICS)
    rows = []
    for policy_id in BASELINES:
        has_table = policy_id in TABLE_BASELINES

        def add(metric, value, note="", interval="exact, no sampling interval", **extra):
            rows.append(dict({"policy_id": policy_id, "metric": metric, "label": labels[metric], "mean": value,
                              "interval": interval, "note": note}, **extra))

        add("J_1", ex.at[policy_id, "J_1"])
        add("J_0.99", ex.at[policy_id, "J_0.99"])
        if has_table:
            add("deficit_J_1", ex.at[policy_id, "dp_gap_J_1"])
        else:
            add("deficit_J_1", ex.at["dp_gamma_1", "J_1"] - ex.at[policy_id, "J_1"],
                note="derived: J_1(DP gamma 1) - J_1(random)")
        add("deficit_J_0.99", optimum_099 - ex.at[policy_id, "J_0.99"])
        mode = md.loc[(policy_id, BASELINE_MODES[policy_id])]
        for name in MC_SOURCES:
            add(name, mode[name], interval="across the ten market means (market-to-market sampling)",
                n=N_TEST_MARKETS, sd=mode[f"{name}_sd_markets"], low=mode[f"{name}_low_markets"],
                high=mode[f"{name}_high_markets"])
        for metric, _ in DIAGNOSTIC_METRICS:
            if metric.startswith(("sat_", "clip_")):
                continue
            if not has_table:
                add(metric, math.nan, note="no deterministic quote table (random quotes)")
            elif metric in measures[policy_id]:
                add(metric, measures[policy_id][metric])
            elif metric == "regret_non_core":
                add(metric, ex.at[policy_id, "regret_total"] - ex.at[policy_id, "regret_core"])
            elif metric == "regret_first_80":
                add(metric, ex.at[policy_id, "regret_total"] - ex.at[policy_id, "regret_last_20"])
            else:
                value = ex.at[policy_id, metric]
                add(metric, value, note="zero denominator: the DP policy is its own reference"
                    if np.isnan(value) else "")
    return pd.DataFrame(rows)


# e01 hand-off: learning curves, training time, matched start

def e01_files(root, handoff_rel, verification, dev, notes):
    """verification.json is the frozen hand-off. curve.csv and moments.json must match the bytes and SHA-256 that
    it records. A development copy may lack them; the report then says so and leaves those outputs out."""
    need(verification.get("schema") == HANDOFF_SCHEMA and verification.get("verdict") == "PASS",
         "the e01 verification.json is not a passed hand-off")
    records = verification.get("records") or []
    need(sorted(record.get("key") for record in records) == sorted(MODEL_IDS), "e01 does not list the 40 runs")
    listed = {entry["file"]: entry for entry in verification.get("outputs", [])}
    folder = (Path(root) / handoff_rel).parent
    found = {}
    for name in ("curve.csv", "moments.json"):
        need(name in listed, f"the e01 verification.json does not list {name}")
        path = folder / name
        if not path.is_file():
            need(dev, f"the e01 file {name} is missing")
            notes.append(f"e01 {name} is not in this development copy; its outputs were not made")
            continue
        problems, text = record_problems(listed[name], path.read_bytes())
        need(not problems, "; ".join(problems))
        found[name] = text
    return records, found


def training_time_rows(records):
    """Wall-clock training window per run (1 s resolution; runs trained in parallel, so the sum is not the
    elapsed time of the batch), and the guard seconds."""
    rows = []
    for record in sorted(records, key=lambda r: (r["arm"], r["seed"])):
        timing = record.get("training_time") or {}
        need(isinstance(timing.get("train_window_seconds"), (int, float)), f"{record['key']} has no training time")
        rows.append({"policy_id": record["key"], "arm": record["arm"], "seed": record["seed"],
                     "train_window_seconds": float(timing["train_window_seconds"]),
                     "guard_seconds": float(timing.get("guard_seconds", math.nan)),
                     "max_workers_configured": timing.get("max_workers_configured"),
                     "window_resolution_seconds": timing.get("window_resolution_seconds")})
    frame = pd.DataFrame(rows)
    arms = []
    for arm in ARMS:
        values = frame.loc[frame["arm"] == arm, "train_window_seconds"].to_numpy()
        arms.append(dict(summary(values), arm=arm, min=float(values.min()), max=float(values.max())))
    return frame, pd.DataFrame(arms)


def curve_summary(text):
    """Mean and sample SD across the ten seeds of reward_mean (the mean development reward of each run) at each
    checkpoint, per arm. The per-episode reward_sd of a run is not used for the band."""
    curve = pd.read_csv(io.BytesIO(text), float_precision="round_trip")
    need({"seed", "arm", "timesteps", "reward_mean"} <= set(curve.columns), "curve.csv lacks a needed column")
    keys = list(zip(curve["seed"], curve["arm"], curve["timesteps"]))
    need(len(keys) == len(set(keys)), "curve.csv repeats a point")
    runs = {f"s{int(seed):05d}_{arm}" for seed, arm in zip(curve["seed"], curve["arm"])}
    need(runs == set(MODEL_IDS), "curve.csv does not hold the 40 runs")
    steps = sorted(set(curve["timesteps"]))
    need(len(curve) == len(steps) * len(MODEL_IDS), "curve.csv does not have every checkpoint of every run")
    rows = []
    for arm in ARMS:
        for step in steps:
            values = curve.loc[(curve["arm"] == arm) & (curve["timesteps"] == step)].sort_values("seed")
            stats = summary(values["reward_mean"].to_numpy(dtype=np.float64))
            rows.append({"arm": arm, "timesteps": int(step), "seeds": stats["n"], "reward_mean": stats["mean"],
                         "reward_sd_across_seeds": stats["sd"]})
    return pd.DataFrame(rows)


MOMENT_KEYS = ("mean_bid", "mean_ask", "sd_bid", "sd_ask", "correlation")
BOUNDARY_KEYS = tuple(f"{side}_{place}" for side in ("bid", "ask")
                      for place in ("at_zero", "near_zero", "at_h", "near_h"))
PROBE_STATES = 900
PROBE_PAIRS_PER_SIDE = 921_600


def boundary_row(seed, arm, record):
    """Initial deterministic depths and boundary frequencies of one seed and arm on the fixed step-0 probe. The
    deterministic rates are over 900 states per side and the sampled rates over 921,600 draws per side. A near rate
    already holds the exact hits."""
    where = f"moments.json: seed {seed} arm {arm}"
    depths = record.get("deterministic_depths") or {}
    counts = depths.get("counts") or {}
    need(depths.get("states") == PROBE_STATES, f"{where}: the deterministic depths are not over {PROBE_STATES} states")
    sampled = record.get("sampled_boundary_by_end") or {}
    rates = sampled.get("rates") or {}
    need(sampled.get("pairs_per_side", PROBE_PAIRS_PER_SIDE) == PROBE_PAIRS_PER_SIDE,
         f"{where}: the sampled rates are not over {PROBE_PAIRS_PER_SIDE} draws per side")
    row = {}
    for side in ("bid", "ask"):
        stats = depths.get(side) or {}
        for key in ("mean", "min", "max"):
            need(isinstance(stats.get(key), (int, float)), f"{where} lacks the deterministic {side} depth {key}")
            row[f"det_{side}_{key}"] = float(stats[key])
    for key in BOUNDARY_KEYS:
        need(isinstance(counts.get(key), int), f"{where} lacks the deterministic count {key}")
        need(isinstance(rates.get(key), (int, float)), f"{where} lacks the sampled rate {key}")
        row[f"det_rate_{key}"] = counts[key] / PROBE_STATES
        row[f"sampled_rate_{key}"] = float(rates[key])
    return row


def matched_start_rows(moments, tolerance):
    """Step-0 moments of every seed and arm from e01 moments.json, the differences against Arm A of the same seed,
    and per arm the largest |difference| and the number of seeds above the e01 tolerance. Also per arm, Arm A
    included, the mean and sample SD over the ten seeds of the initial depths and boundary frequencies."""
    need(moments.get("schema") == MOMENTS_SCHEMA, "moments.json is not an e01 moments record")
    entries = moments.get("seeds") or []
    need(sorted(entry.get("seed") for entry in entries) == list(SEEDS), "moments.json does not hold the ten seeds")
    rows = []
    for entry in sorted(entries, key=lambda e: e["seed"]):
        for arm in ARMS:
            stats = entry["arms"][arm]["statistics"]
            row = {"seed": entry["seed"], "arm": arm}
            row.update({key: float(stats[key]) for key in MOMENT_KEYS})
            difference = entry.get("differences", {}).get(arm)
            need((difference is None) == (arm == "A"), f"moments.json: seed {entry['seed']} arm {arm} difference")
            for key in MOMENT_KEYS:
                row[f"diff_{key}"] = float(difference[key]) if difference else math.nan
            row.update(boundary_row(entry["seed"], arm, entry["arms"][arm]))
            row["flags"] = json.dumps(entry.get("flags") or [], sort_keys=True)
            rows.append(row)
    frame = pd.DataFrame(rows)
    totals = []
    for arm in ARMS[1:]:
        part = frame[frame["arm"] == arm]
        row = {"arm": arm}
        for key in MOMENT_KEYS:
            values = part[f"diff_{key}"].to_numpy()
            row[f"max_abs_diff_{key}"] = float(np.abs(values).max())
            row[f"seeds_above_{key}"] = int((np.abs(values) > tolerance).sum())
        totals.append(row)
    columns = [column for column in frame.columns if column.startswith(("det_", "sampled_rate_"))]
    boundary = []
    for arm in ARMS:
        part = frame[frame["arm"] == arm].sort_values("seed")
        row = {"arm": arm, "seeds": len(part)}
        for column in columns:
            stats = summary(part[column].to_numpy(dtype=np.float64))
            row[f"{column}_mean"], row[f"{column}_sd"] = stats["mean"], stats["sd"]
        boundary.append(row)
    return frame, pd.DataFrame(totals), pd.DataFrame(boundary)


def calibration_gaps(data, freeze):
    """max_abs_gap of Arms B, C and D from configs/stage3_calibration.json, which must be the frozen file."""
    record = (freeze.get("source") or {}).get("files", {}).get(CALIBRATION_REL, {})
    need(record.get("lf_sha256") == sha256_bytes(data.replace(b"\r\n", b"\n")),
         f"{CALIBRATION_REL} is not the frozen file")
    gaps = json.loads(data).get("max_abs_gap")
    need(isinstance(gaps, dict) and all(isinstance(gaps.get(arm), (int, float)) and math.isfinite(gaps[arm])
                                        for arm in ARMS[1:]),
         f"{CALIBRATION_REL} lacks a finite max_abs_gap for Arms B, C and D")
    return {arm: float(gaps[arm]) for arm in ARMS[1:]}


# Output: CSV, LaTeX, text and figures

def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}g}"


def tex_escape(text):
    replace = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "|": r"\textbar{}",
               "<": r"\textless{}", ">": r"\textgreater{}"}
    return "".join(replace.get(char, char) for char in str(text))


class Writer:
    """Writes every output file. With development markets each file name starts with DEV_, each CSV says
    'development' in its market_set column, each LaTeX caption and figure carries the stamp. Otherwise the
    market_set column names the source of the table: the test markets unless another source is given."""

    def __init__(self, tables_dir, figures_dir, dev):
        self.tables, self.figures, self.dev = Path(tables_dir), Path(figures_dir), dev
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.written = []

    def name(self, base):
        return ("DEV_" if self.dev else "") + base

    def keep(self, path):
        self.written.append(path)
        return path

    def csv(self, base, frame, source="test"):
        frame = frame.copy()
        frame.insert(0, "market_set", "development" if self.dev else source)
        path = self.tables / self.name(f"{base}.csv")
        frame.to_csv(path, index=False, float_format="%.17g", na_rep="", lineterminator="\n")
        self.keep(path)

    def tex(self, base, caption, header, rows, notes=()):
        caption = (DEV_STAMP + ". " if self.dev else "") + caption
        lines = ([f"% {DEV_STAMP}"] if self.dev else []) + [
            r"\begin{table}[htbp]", r"\centering", r"\small", rf"\caption{{{tex_escape(caption)}}}",
            r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\hline",
            " & ".join(tex_escape(cell) for cell in header) + r" \\", r"\hline"]
        lines += [" & ".join(tex_escape(cell) for cell in row) + r" \\" for row in rows]
        lines += [r"\hline", r"\end{tabular}"]
        lines += [rf"\par\footnotesize {tex_escape(note)}" for note in notes]
        lines.append(r"\end{table}")
        path = self.tables / self.name(f"{base}.tex")
        path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
        self.keep(path)

    def text(self, base, text):
        if self.dev:
            text = f"{DEV_STAMP}\n\n{text}"
        path = self.tables / self.name(base)
        path.write_text(text, encoding="ascii", newline="\n")
        self.keep(path)

    def json(self, base, obj):
        obj = dict(obj, stamp=DEV_STAMP if self.dev else None)
        path = self.tables / self.name(base)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="ascii", newline="\n")
        self.keep(path)

    def figure(self, fig, base, title=None, dpi=200):
        if self.dev:
            fig.text(0.5, 0.5, DEV_STAMP, ha="center", va="center", rotation=25, fontsize=26, color="red",
                     alpha=0.3)
        lines = ([DEV_STAMP] if self.dev else []) + ([title] if title else [])
        if lines:
            fig.suptitle("\n".join(lines), color="red" if self.dev else "black", fontsize=10)
        for suffix in ("pdf", "png"):
            path = self.figures / self.name(f"{base}.{suffix}")
            metadata = {"CreationDate": None} if suffix == "pdf" else None
            fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata=metadata)
            self.keep(path)
        plt.close(fig)


def interval_cell(row):
    return "n/a" if not row.get("n") else f"[{fmt(row['low'])}, {fmt(row['high'])}]"


def mean_sd_cell(row):
    return "n/a" if not row.get("n") else f"{fmt(row['mean'])} ({fmt(row['sd'], 2)})"


def lookup(frame, **keys):
    part = frame
    for column, value in keys.items():
        part = part[part[column] == value]
    need(len(part) == 1, f"one row was expected for {keys}")
    return part.iloc[0].to_dict()


def arms_table_rows(arm_sum, base_rows, metrics):
    """Two LaTeX lines per metric: mean (SD) and the 95% interval; baselines beside the arms."""
    rows = []
    for metric, label in metrics:
        first, second = [label], [""]
        for arm in ARMS:
            row = lookup(arm_sum, metric=metric, arm=arm)
            first.append(mean_sd_cell(row))
            second.append(interval_cell(row))
        for policy_id in BASELINES:
            part = base_rows[(base_rows["policy_id"] == policy_id) & (base_rows["metric"] == metric)]
            if part.empty:
                first.append("n/a")
                second.append("")
                continue
            row = part.iloc[0].to_dict()
            if row.get("n") == N_TEST_MARKETS:
                first.append(mean_sd_cell(row))
                second.append(interval_cell(row))
            else:
                first.append(fmt(row["mean"]))
                second.append("")
        rows += [first, second]
    return rows


def write_tables(writer, data):
    arm_sum, base_rows, contrasts = data["arm_sum"], data["base_rows"], data["contrasts"]
    header = ["Metric"] + [f"Arm {arm}" for arm in ARMS] + [BASELINE_LABELS[name] for name in BASELINES]
    writer.csv("arms_table", pd.concat([arm_sum.rename(columns={"arm": "policy"}),
                                        base_rows.rename(columns={"policy_id": "policy"})], ignore_index=True))
    writer.tex("arms_table", "Four arms and baselines: exact J, deficits and MC metrics (deterministic policies; "
               "the sampled-policy reward is shown separately)", header,
               arms_table_rows(arm_sum, base_rows, MAIN_METRICS), [NOTES["intervals"], NOTES["random"]])
    against_a = contrasts[contrasts["contrast"].isin(["B-A", "C-A", "D-A"])]
    writer.csv("paired_vs_A", against_a)
    rows = []
    for metric, label in MAIN_METRICS + MODEL_METRICS:
        row = [label]
        for name in ("B-A", "C-A", "D-A"):
            found = lookup(contrasts, metric=metric, contrast=name)
            row.append("n/a" if not found.get("n") else f"{fmt(found['mean'])} {interval_cell(found)}")
        rows.append(row)
    writer.tex("paired_vs_A", "Paired differences against Arm A by training seed: mean [95% t interval]",
               ["Metric", "B - A", "C - A", "D - A"], rows, [NOTES["descriptive"]])
    writer.csv("contrasts", contrasts)
    writer.csv("contrast_seeds", data["contrast_seeds"])
    rows = []
    for name in CONTRAST_ORDER:
        found = lookup(contrasts, metric="J_1", contrast=name)
        rows.append([CONTRAST_LABELS[name], fmt(found["mean"]), fmt(found["sd"], 3), interval_cell(found),
                     f"[{fmt(found['loo_min'])}, {fmt(found['loo_max'])}]", found["role"]])
    writer.tex("contrasts_J1", "Contrasts on exact J_1, paired by training seed (10 pairs, t = 2.262, df 9)",
               ["Contrast", "Mean", "SD", "95% interval", "Leave-one-out range", "Role"], rows,
               [NOTES["descriptive"]])
    writer.csv("per_seed", data["per_seed"])
    writer.csv("diagnostics", pd.concat([arm_sum[arm_sum["metric"].isin(dict(DIAGNOSTIC_METRICS + MODEL_METRICS))]
                                         .rename(columns={"arm": "policy"}),
                                         base_rows[base_rows["metric"].isin(dict(DIAGNOSTIC_METRICS))]
                                         .rename(columns={"policy_id": "policy"})], ignore_index=True))
    rows = []
    for metric, label in DIAGNOSTIC_METRICS + MODEL_METRICS:
        row = [label] + [mean_sd_cell(lookup(arm_sum, metric=metric, arm=arm)) for arm in ARMS]
        for policy_id in BASELINES:
            part = base_rows[(base_rows["policy_id"] == policy_id) & (base_rows["metric"] == metric)]
            row.append("n/a" if part.empty else fmt(part.iloc[0]["mean"]))
        rows.append(row)
    writer.tex("diagnostics", "Diagnostics: arm mean (SD across ten training seeds); baselines exact", header, rows,
               [NOTES["saturation"], NOTES["random"],
                "dp_gamma_1 shares are n/a: zero denominator, the DP policy is its own reference."])
    writer.csv("figure3_cells", data["figure3_cells"])
    writer.csv("regret_regions", data["per_seed"][["policy_id", "arm", "seed", "regret_total", "regret_core",
                                                   "regret_non_core", "regret_last_20", "regret_first_80",
                                                   "regret_core_share", "regret_last_20_share",
                                                   "regret_dp_weighted"]])
    writer.csv("policy_modes", data["joined"])
    validation = data["joined"][data["joined"]["mode"] != "sampled"]
    rows = [[row.policy_id, row.mode, fmt(row.mc_mean, 6), fmt(row.exact_start_weighted_J_1, 6), fmt(row.delta, 3),
             fmt(row.se, 3), fmt(row.z, 3), "*" if abs(row.z) > LARGE_Z else ""] for row in validation.itertuples()]
    writer.tex("mc_validation", "MC validation: mean over 10,000 episodes against the start-weighted exact J_1",
               ["Policy", "Mode", "MC mean", "Exact", "Difference", "Stratified SE", "z", "|z| > 3"], rows,
               ["Report only: a large gap means look for a bug; it never changes a metric or selects a model."])
    writer.csv("policy_grid_stats", data["grid_frame"])
    if data.get("training") is not None:
        runs, arms = data["training"]
        writer.csv("training_time_runs", runs, TRAINING_SOURCE)
        writer.csv("training_time", arms, TRAINING_SOURCE)
        rows = [[f"Arm {row.arm}", fmt(row.mean, 5), fmt(row.sd, 3), fmt(row.min, 5), fmt(row.max, 5)]
                for row in arms.itertuples()]
        writer.tex("training_time", "Wall-clock training window per run (seconds), per arm over ten seeds",
                   ["Arm", "Mean", "SD", "Min", "Max"], rows,
                   ["Runs trained in parallel (4 workers); timestamps have 1 s resolution, so the windows are not "
                    "summed into a batch time."])
    if data.get("curve") is not None:
        writer.csv("learning_curve_values", data["curve"], f"development market {data['curve_seed']} (e01)")
    if data.get("matched") is not None:
        frame, totals, boundary, gaps, tolerance = data["matched"]
        writer.csv("matched_start", frame, MATCHED_SOURCE)
        writer.csv("matched_start_summary", totals.assign(calibration_max_abs_gap=totals["arm"].map(gaps)),
                   MATCHED_SOURCE)
        rows = [[f"Arm {row['arm']}"] + [f"{fmt(row[f'max_abs_diff_{key}'], 3)} ({row[f'seeds_above_{key}']})"
                                          for key in MOMENT_KEYS] + [fmt(gaps.get(row["arm"]), 3)]
                for row in totals.to_dict("records")]
        writer.tex("matched_start", "Matched start: largest |step-0 moment - Arm A| over ten seeds (seeds above "
                   f"{tolerance:g})", ["Arm", "Mean bid", "Mean ask", "SD bid", "SD ask", "Correlation",
                                       "Calibration gap"], rows,
                   ["From e01 moments.json (900 states x 1,024 draws per seed); calibration gap from "
                    "configs/stage3_calibration.json."])
        writer.csv("matched_start_boundary", boundary, MATCHED_SOURCE)
        rows = []
        for side in ("bid", "ask"):
            rows.append([f"Deterministic {side} depth, mean"] + [
                f"{fmt(row[f'det_{side}_mean_mean'], 3)} ({fmt(row[f'det_{side}_mean_sd'], 2)})"
                for row in boundary.to_dict("records")])
        for key in BOUNDARY_KEYS:
            side, place = key.split("_", 1)
            label = {"at_zero": "exactly 0", "near_zero": "near 0", "at_h": "exactly h", "near_h": "near h"}[place]
            for kind, name in (("det", "deterministic"), ("sampled", "sampled")):
                rows.append([f"{side.capitalize()} {label}, {name}"] + [
                    f"{fmt(row[f'{kind}_rate_{key}_mean'], 3)} ({fmt(row[f'{kind}_rate_{key}_sd'], 2)})"
                    for row in boundary.to_dict("records")])
        writer.tex("matched_start_boundary", "Matched start: initial depths and boundary frequencies per arm, "
                   "mean (SD) over ten seeds", ["Quantity"] + [f"Arm {arm}" for arm in ARMS], rows,
                   ["Fixed step-0 probe frequencies from e01 moments.json, not weighted by market occupancy. "
                    "Deterministic rates are over 900 states per side, sampled rates over 921,600 draws per side.",
                    "Near includes the exact hits. Arm A's exact mass at depth 0 cannot be reproduced by the smooth "
                    "map of Arms B and D and is reported as a known difference."])


def contrast_axis(axis, names, seed_frame, contrasts):
    for position, name in enumerate(names):
        part = seed_frame[(seed_frame["metric"] == "J_1") & (seed_frame["contrast"] == name)].sort_values("seed")
        offsets = position + np.linspace(-0.18, 0.18, N_SEEDS)
        axis.scatter(offsets, part["difference"], s=14, color="0.45", zorder=2,
                     label="training seed" if position == 0 else None)
        row = lookup(contrasts, metric="J_1", contrast=name)
        axis.errorbar(position + 0.3, row["mean"], yerr=[[row["mean"] - row["low"]], [row["high"] - row["mean"]]],
                      fmt="o", color="#D55E00", capsize=4, zorder=3, label="mean, 95% t interval" if position == 0
                      else None)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels([CONTRAST_LABELS[name] for name in names], rotation=20, ha="right")
    axis.grid(axis="y", alpha=0.3)


def figure_contrasts(writer, seed_frame, contrasts):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 4]}, constrained_layout=True)
    contrast_axis(axes[0], ["D-A"], seed_frame, contrasts)
    contrast_axis(axes[1], [name for name in CONTRAST_ORDER if name != "D-A"], seed_frame, contrasts)
    axes[0].set_ylabel("Paired difference in exact J_1")
    axes[0].set_title("Confirmatory: D - A")
    axes[1].set_title("Descriptive contrasts (nominal 95% intervals)")
    axes[0].legend(loc="best", fontsize=8)
    writer.figure(fig, "fig5_contrasts_J1")


def figure_learning(writer, curve, market_seed):
    fig, axis = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    for arm in ARMS:
        part = curve[curve["arm"] == arm].sort_values("timesteps")
        x = part["timesteps"].to_numpy() / 1e6
        mean, sd = part["reward_mean"].to_numpy(), part["reward_sd_across_seeds"].to_numpy()
        axis.plot(x, mean, color=COLOURS[arm], label=f"Arm {arm}")
        axis.fill_between(x, mean - sd, mean + sd, color=COLOURS[arm], alpha=0.18, linewidth=0)
    axis.set_xlabel("Environment interactions (millions)")
    axis.set_ylabel("Mean episode reward (development market)")
    axis.set_title(f"Learning curves on the development market {market_seed:,}: mean +/- SD over ten seeds",
                   fontsize=9)
    axis.grid(alpha=0.3)
    axis.legend()
    writer.figure(fig, "fig6_learning_curves")


def figure_quotes(writer, tables, per_seed):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    q = np.array(FIGURE_INVENTORIES)
    for column, side in enumerate(("bid", "ask")):
        axis = axes[0, column]
        for arm in ARMS:
            cells = np.array([figure3_cells(tables[f"s{seed:05d}_{arm}"])[:, column] for seed in SEEDS])
            for line in cells:
                axis.plot(q, line, color=COLOURS[arm], alpha=0.2, linewidth=0.8)
            axis.plot(q, cells.mean(axis=0), color=COLOURS[arm], linewidth=2, label=f"Arm {arm} (seed mean)")
        axis.plot(q, figure3_cells(tables["dp_gamma_1"])[:, column], "k--", label="DP gamma 1")
        axis.plot(q, figure3_cells(tables["cj_clipped"])[:, column], ":", color="0.4", label="Clipped CJ")
        axis.set_xlabel("Inventory q")
        axis.set_ylabel(f"{side.capitalize()} depth at t = 0.5")
        axis.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    panels = ((axes[1, 0], ("abs_S_own", "abs_C_own"), ("Spread |S|", "Centre |C|"),
               "Core error vs DP (own occupancy)"),
              (axes[1, 1], ("regret_core", "regret_non_core", "regret_last_20", "regret_first_80"),
               ("Core", "Non-core", "Last 20", "First 80"), "Bellman regret by region"))
    for axis, metrics, labels, ylabel in panels:
        width = 0.8 / len(ARMS)
        for index, arm in enumerate(ARMS):
            part = per_seed[per_seed["arm"] == arm]
            for position, metric in enumerate(metrics):
                values = part[metric].to_numpy(dtype=np.float64)
                stats = summary(values)
                x = position - 0.4 + width * (index + 0.5)
                axis.scatter(np.full(N_SEEDS, x), values, s=8, color=COLOURS[arm], alpha=0.5)
                axis.errorbar(x, stats["mean"], yerr=[[stats["mean"] - stats["low"]], [stats["high"] - stats["mean"]]],
                              fmt="_", color="black", capsize=3, label="mean, 95% t interval"
                              if index == 0 and position == 0 else None)
        axis.set_xticks(range(len(metrics)))
        axis.set_xticklabels(labels)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.3)
    for arm in ARMS:
        axes[1, 0].scatter([], [], color=COLOURS[arm], label=f"Arm {arm} seeds")
    axes[1, 0].legend(fontsize=8)
    writer.figure(fig, "fig7_quotes_errors_regret")


def figure_policy_grid(writer, stats):
    """Supplementary: per-cell statistics of ten trained policies per arm. The mean scale is shared by the four
    arms and centred at zero; the SD scale is shared and starts at zero."""
    mean_limit = max(float(np.abs(stats[arm]["mean"]).max()) for arm in ARMS) or 1.0
    sd_limit = max(float(stats[arm]["sd"].max()) for arm in ARMS) or 1.0
    fig, axes = plt.subplots(len(ARMS), 4, figsize=(14, 12), sharex=True, sharey=True, constrained_layout=True)
    extent = (0.0, N_STEPS / 100, -GRID_LIMIT - 0.5, GRID_LIMIT + 0.5)
    images = {}
    for row, arm in enumerate(ARMS):
        for column, (kind, side) in enumerate((("mean", 0), ("mean", 1), ("sd", 0), ("sd", 1))):
            values = stats[arm][kind][:, :, side].T
            axis = axes[row, column]
            if kind == "mean":
                images[kind] = axis.imshow(values, origin="lower", aspect="auto", extent=extent, cmap="RdBu_r",
                                           vmin=-mean_limit, vmax=mean_limit)
            else:
                images[kind] = axis.imshow(values, origin="lower", aspect="auto", extent=extent, cmap="viridis",
                                           vmin=0.0, vmax=sd_limit)
            name = ("bid", "ask")[side]
            axis.set_title(f"Arm {arm}: {name} " + ("mean minus DP" if kind == "mean" else "SD across seeds"),
                           fontsize=9)
            if row == len(ARMS) - 1:
                axis.set_xlabel("Time t")
            if column == 0:
                axis.set_ylabel("Inventory q")
    fig.colorbar(images["mean"], ax=axes[:, :2], shrink=0.6, label="Mean executed depth minus DP gamma 1 depth")
    fig.colorbar(images["sd"], ax=axes[:, 2:], shrink=0.6, label="Across-seed sample SD of the executed depth")
    writer.figure(fig, "supp_policy_grid_over_time", title="Per-cell statistics of ten trained policies; J, MAE and "
                  "asymmetry are never computed from the averaged table")


def grid_frame(stats):
    rows = []
    for arm in ARMS:
        for k in range(N_STEPS):
            for column, q in enumerate(range(-GRID_LIMIT, GRID_LIMIT + 1)):
                for side, name in enumerate(("bid", "ask")):
                    rows.append((arm, k, q, name, float(stats[arm]["mean"][k, column, side]),
                                 float(stats[arm]["sd"][k, column, side])))
    return pd.DataFrame(rows, columns=["arm", "k", "q", "side", "mean_minus_dp", "sd_across_seeds"])


def figure3_frame(tables):
    dp_cells, cj_cells = figure3_cells(tables["dp_gamma_1"]), figure3_cells(tables["cj_clipped"])
    rows = []
    for policy_id in MODEL_IDS + TABLE_BASELINES:
        cells = figure3_cells(tables[policy_id])
        arm, seed = (policy_id[-1], int(policy_id[1:6])) if policy_id in MODEL_IDS else ("", "")
        for index, q in enumerate(FIGURE_INVENTORIES):
            rows.append({"policy_id": policy_id, "arm": arm, "seed": seed, "k": FIGURE_STEP, "q": q,
                         "bid": cells[index, 0], "ask": cells[index, 1], "dp_bid": dp_cells[index, 0],
                         "dp_ask": dp_cells[index, 1], "cj_bid": cj_cells[index, 0], "cj_ask": cj_cells[index, 1]})
    return pd.DataFrame(rows)


def verdict_text(confirm, warnings, notes):
    m, low, high = confirm["mean"], confirm["low"], confirm["high"]
    lines = ["Confirmatory analysis: D - A on exact J_1, paired by training seed.",
             f"Mean {m:.6g}, sample SD {confirm['sd']:.6g}, 95% paired t interval [{low:.6g}, {high:.6g}] "
             f"(t = {T_95_DF9}, df 9, {N_SEEDS} seed pairs).",
             f"Leave-one-out range of the mean: [{confirm['loo_min']:.6g}, {confirm['loo_max']:.6g}].",
             "Per-seed differences: " + ", ".join(f"{seed}: {value:.6g}"
                                                  for seed, value in confirm["differences"].items()) + ".",
             f"Verdict: {confirm['decision']}."]
    if confirm["decision"] == "inconclusive":
        lines.append(f"The interval is compatible with effects from {low:.6g} to {high:.6g}. A gain larger than "
                     f"{high:.6g} or a loss larger than {abs(low):.6g} is not supported by the data. This is not "
                     "evidence that the arms are equal.")
    lines += ["", NOTES["descriptive"], "The interval assumes independent seeds and normal differences."]
    if warnings:
        lines += ["", "Warnings (reported, no rerun, no model dropped):"] + [f"- {item}" for item in warnings]
    if notes:
        lines += ["", "Notes:"] + [f"- {item}" for item in notes]
    return "\n".join(lines) + "\n"


# The report

def read_optimum_099(root):
    """J_0.99 of the gamma 0.99 optimum from the frozen Stage 2 anchor file (its SHA-256 is checked)."""
    anchor = pd.read_csv(Path(root) / ANCHOR_REL, float_precision="round_trip")
    row = anchor[anchor["policy_id"] == "dp_gamma_0.99"]
    need(len(row) == 1, f"{ANCHOR_REL} has no single dp_gamma_0.99 row")
    value = float(row["J_0.99_uniform_start"].iloc[0])
    need(math.isfinite(value), "the gamma 0.99 optimum is blank")
    return value


def run_warnings(run, markets, validation):
    """Cash-bound hits and |z| > 3 are written into the report; they never trigger a rerun or drop a model."""
    warnings = []
    checks = run.get("checks") or {}
    if checks.get("cash_bound_hits", 0) or markets["cash_bound_hits"].sum() > 0:
        hit = markets[markets["cash_bound_hits"] > 0].groupby(["policy_id", "mode"])["cash_bound_hits"].sum()
        warnings.append(f"cash-bound hits: {int(markets['cash_bound_hits'].sum())} in total "
                        f"({', '.join(f'{p} {m}: {int(v)}' for (p, m), v in hit.items())}); the exact J_1 "
                        "assumption is broken there (Plan P:89): reported and to investigate, no rerun")
    large = validation[validation["z"].abs() > LARGE_Z]
    if checks.get("z_to_investigate") or len(large):
        warnings.append("|z| > 3 in the MC validation: " + ", ".join(
            f"{row.policy_id} {row.mode} (z = {row.z:.3g})" for row in large.itertuples())
                        + ". Investigate the flagged cases. Metrics and model selection are unchanged.")
    return warnings


def report(paths):
    run = read_json(paths.run_dir / "run.json")
    problems = run_problems(run, paths.test_id, paths.run_dir.name)
    need(not problems, "; ".join(problems))
    need(paths.freeze_path.is_file(), f"{paths.freeze_path} is missing")
    freeze_bytes = paths.freeze_path.read_bytes()
    freeze, freeze_sha = json.loads(freeze_bytes), sha256_bytes(freeze_bytes)
    warnings, notes = [], []
    problems = freeze_problems(run, freeze, freeze_sha, paths.root, warnings)
    need(not problems, "; ".join(problems[:6]))
    families = run["seeds"]["families"]
    dev = not seed_status(families)
    if paths.official:
        need(not dev, "an official report needs the registered test seeds, and this run has other market seeds")
        problems = registry_problems(paths.root)
        need(not problems, "; ".join(problems))
    if dev:
        need(not any(inside(folder, official) for folder in (paths.tables, paths.figures)
                     for official in paths.official_folders()),
             "development output is refused in the official report folders")
    texts = output_texts(paths.run_dir, run["outputs"])
    frames = {}
    for name, columns in (("exact.csv", EXACT_COLUMNS), ("models.csv", MODEL_COLUMNS),
                          ("markets.csv", MARKET_COLUMNS), ("validation.csv", VALIDATION_COLUMNS)):
        data, blank = parse_frame(name, texts[name], columns)
        check_blanks(name, data, blank)
        frames[name] = data
    check_keys(frames, families)
    exact, models, markets, validation = (frames[name] for name in ("exact.csv", "models.csv", "markets.csv",
                                                                    "validation.csv"))
    warnings += run_warnings(run, markets, validation)

    tables = read_policy_tables(texts.pop("policy_tables.csv.gz"), MODEL_IDS + TABLE_BASELINES)
    problems = model_table_problems(tables, freeze["models"])
    need(not problems, "; ".join(problems[:6]))
    dp = load_dp(paths.root)
    measures, occupancy_gap = table_measures(dp, tables, exact)
    optimum_099 = read_optimum_099(paths.root)

    modes = mode_means(markets)
    joined = join_validation(modes, validation)
    per_seed = per_seed_frame(exact, models, modes, measures, optimum_099)
    arm_sum = arm_summaries(per_seed)
    weights = freeze["statistics"]["contrasts"]
    contrasts, contrast_seeds, confirm = contrast_tables(per_seed, weights)
    base_rows = baseline_rows(exact, modes, measures, optimum_099)
    stats = policy_grid_stats(tables)
    data = {"arm_sum": arm_sum, "base_rows": base_rows, "contrasts": contrasts, "contrast_seeds": contrast_seeds,
            "per_seed": per_seed, "joined": joined, "figure3_cells": figure3_frame(tables),
            "grid_frame": grid_frame(stats)}

    handoff_rel = freeze["handoff"]["path"]
    verification = read_json(paths.root / handoff_rel)
    records, found = e01_files(paths.root, handoff_rel, verification, dev, notes)
    data["training"] = training_time_rows(records)
    if "curve.csv" in found:
        data["curve"] = curve_summary(found["curve.csv"])
        data["curve_seed"] = int(verification["protocol"]["dev_curve_seed"])
    if "moments.json" in found:
        tolerance = float(verification["protocol"]["moment_tolerance"])
        calibration = paths.root / CALIBRATION_REL
        need(calibration.is_file(), f"{calibration} is missing")
        frame, totals, boundary = matched_start_rows(json.loads(found["moments.json"]), tolerance)
        data["matched"] = (frame, totals, boundary, calibration_gaps(calibration.read_bytes(), freeze), tolerance)

    writer = Writer(paths.tables, paths.figures, dev)
    write_tables(writer, data)
    figure_contrasts(writer, contrast_seeds, contrasts)
    if "curve" in data:
        figure_learning(writer, data["curve"], int(verification["protocol"]["dev_curve_seed"]))
    figure_quotes(writer, tables, per_seed)
    figure_policy_grid(writer, stats)
    writer.text("verdict.txt", verdict_text(confirm, warnings, notes))
    checks = {
        "test_id": paths.test_id, "markets": "development" if dev else "test", "official": paths.official,
        "run_json_sha256": sha256_bytes((paths.run_dir / "run.json").read_bytes()), "freeze_sha256": freeze_sha,
        "evaluator_sha256": run["evaluator"]["sha256"], "handoff_sha256": run["handoff"]["sha256"],
        "seed_families": families, "outputs_checked": len(run["outputs"]),
        "grid_hashes_matched": len(MODEL_IDS), "grid_hash_note": "the 40 hashes cover the 40 model tables only",
        "fixed_1_all_one": True, "abs_S_own_max_difference": occupancy_gap,
        "identity_max_gap": run["checks"].get("identity_max_gap"),
        "regret_identity_max_error": run["checks"].get("regret_identity_max_error"),
        "confirmatory": {key: confirm[key] for key in ("mean", "sd", "low", "high", "loo_min", "loo_max",
                                                        "decision")},
        "warnings": warnings, "notes": notes,
        "written": [str(path.relative_to(paths.out)) for path in writer.written]}
    writer.json("checks.json", checks)
    print(f"report {paths.test_id}: {'DEVELOPMENT MARKETS' if dev else 'test markets'}; "
          f"{len(writer.written)} files written to {paths.tables} and {paths.figures}")
    for item in warnings + notes:
        print(f"  note: {item}")
    return 0


# Self-test on hand-made data (no run folder, no market, no seed of the test)

class Checks:
    def __init__(self):
        self.failed, self.count = [], 0

    def expect(self, condition, name):
        self.count += 1
        print(f"  {'ok  ' if condition else 'FAIL'} {name}")
        if not condition:
            self.failed.append(name)

    def refuses(self, action, name):
        try:
            action()
        except ReportError:
            self.expect(True, name)
        else:
            self.expect(False, name)


def toy_code(k, q):
    return 1000 * k + (q + MAX_INVENTORY)


def toy_csv(policy_ids, shuffle=True, change=None):
    """Shuffled rows of asymmetric toy tables: time, inventory and side each change the value in a known way
    (bid = 1000 k + q + 100 + 0.125 + p, ask = -(1000 k + q + 100) - 0.5 - p for policy number p)."""
    rows = []
    for p, policy_id in enumerate(policy_ids):
        for q in range(-MAX_INVENTORY, MAX_INVENTORY + 1):
            for k in range(N_STEPS):
                rows.append([policy_id, str(k), str(q), repr(toy_code(k, q) + 0.125 + p),
                             repr(-toy_code(k, q) - 0.5 - p)])
    if change is not None:
        change(rows)
    if shuffle:
        rows = [rows[i] for i in np.random.default_rng(7).permutation(len(rows))]
    return ",".join(TABLE_COLUMNS) + "\n" + "\n".join(",".join(row) for row in rows) + "\n"


def physical_rows():
    """Float32 quotes in the order of the training grid (inventory outer, time inner) for the grid hash."""
    rows = [[toy_code(k, q) + 0.125, -toy_code(k, q) - 0.5] for q in range(-MAX_INVENTORY, MAX_INVENTORY + 1)
            for k in range(N_STEPS)]
    return np.array(rows, dtype=np.float32)


def test_reader(checks):
    tables = read_policy_tables(toy_csv(["x", "y"]), ["x", "y"])
    table = tables["x"]
    cells = [(0, -100), (0, 100), (99, -100), (99, 100), (50, -3), (7, 3), (63, -41)]
    checks.expect(all(table[k, q + MAX_INVENTORY, 0] == toy_code(k, q) + 0.125
                      and table[k, q + MAX_INVENTORY, 1] == -toy_code(k, q) - 0.5 for k, q in cells),
                  "shuffled asymmetric table: time, inventory and side restored")
    checks.expect(np.all(tables["y"] - tables["x"] == np.array([1.0, -1.0])), "the second policy keeps its values")
    checks.expect(grid_hash(table.astype(np.float32)) == sha256_bytes(physical_rows().tobytes()),
                  "the grid hash of the analysis array equals the hash in training-grid order")
    flipped = table[:, ::-1, ::-1].astype(np.float32)
    checks.expect(grid_hash(flipped) != grid_hash(table.astype(np.float32)),
                  "q reversed with bid and ask swapped gives another grid hash")
    figure = figure3_cells(table)
    checks.expect(np.array_equal(figure[:, 0], [toy_code(50, q) + 0.125 for q in FIGURE_INVENTORIES]),
                  "Figure 3 cells are read at the integer step k = 50, q = -3 to 3")

    def wrap(rows):
        index = next(i for i, row in enumerate(rows) if row[1] == "99" and row[2] == "100")
        rows[index][1] = "-1"

    def outside(rows):
        rows[5][2] = "101"

    def fractional(rows):
        rows[5][1] = "1.5"

    def repeat(rows):
        rows[1] = list(rows[0])

    checks.refuses(lambda: read_policy_tables(toy_csv(["x"], change=wrap), ["x"]),
                   "k = -1 in place of (99, 100) is refused before indexing (no wrap)")
    checks.refuses(lambda: read_policy_tables(toy_csv(["x"], change=outside), ["x"]), "q = 101 is refused")
    checks.refuses(lambda: read_policy_tables(toy_csv(["x"], change=fractional), ["x"]),
                   "a non-integer k is refused")
    checks.refuses(lambda: read_policy_tables(toy_csv(["x"], change=repeat), ["x"]), "a repeated cell is refused")
    checks.refuses(lambda: read_policy_tables(toy_csv(["x"], change=lambda rows: rows.pop()), ["x"]),
                   "a missing row is refused")
    ones = np.ones((N_STEPS, N_INVENTORIES, 2))
    checks.expect(fixed_table_ok(ones), "fixed_1 check accepts 1.0 everywhere")
    ones[40, 120, 1] = np.nextafter(1.0, 0.0)
    checks.expect(not fixed_table_ok(ones), "fixed_1 check catches one cell below 1.0")


def toy_arm_values(shift=None):
    shift = shift or (lambda seed: 0.0)
    base = {"A": 1.0, "B": 2.0, "C": 4.0, "D": 8.0}
    return {arm: {seed: base[arm] + shift(seed) for seed in SEEDS} for arm in ARMS}


def test_statistics(checks):
    weights = APPROVED_STATISTICS["contrasts"]
    values = toy_arm_values(lambda seed: seed / 1000.0)
    wanted = {"D-A": 7.0, "B-A": 1.0, "C-A": 3.0, "D-B": 6.0, "D-C": 4.0, "bounded_map_effect": 2.5,
              "symmetry_effect": 4.5, "interaction": 3.0}
    results = {name: contrast(values, weights[name])[0] for name in CONTRAST_ORDER}
    checks.expect(all(abs(results[name]["mean"] - wanted[name]) < 1e-12 for name in CONTRAST_ORDER),
                  "the eight contrasts give the hand-computed means")
    checks.expect(all(results[name]["sd"] < 1e-12 for name in CONTRAST_ORDER),
                  "a shift shared by the arms of a seed cancels in every contrast")
    noisy = toy_arm_values()
    for index, seed in enumerate(SEEDS):
        noisy["D"][seed] += [0.5, -0.5, 1.0, -1.0, 0.0, 0.2, -0.2, 0.3, -0.3, 0.0][index]
    row, differences = contrast(noisy, weights["D-A"])
    sd = math.sqrt(sum(x * x for x in [0.5, 0.5, 1.0, 1.0, 0.0, 0.2, 0.2, 0.3, 0.3, 0.0]) / 9)
    checks.expect(abs(row["sd"] - sd) < 1e-12 and abs(row["high"] - 7.0 - T_95_DF9 * sd / math.sqrt(10)) < 1e-12,
                  "paired SD with n - 1 and the t interval 2.262 SD / sqrt(10)")
    total = sum(differences.values())
    means = [(total - value) / 9 for value in differences.values()]
    checks.expect((row["loo_min"], row["loo_max"]) == (min(means), max(means)), "leave-one-out range of the means")
    checks.expect(decision(0.1, 0.2) == "supported" and decision(-0.2, -0.1) == "contradicted"
                  and decision(-0.1, 0.1) == "inconclusive" and decision(0.0, 0.1) == "inconclusive",
                  "decision rule: above 0, below 0, containing 0 (a bound at 0 is inconclusive)")
    missing = toy_arm_values()
    del missing["A"][SEEDS[3]]
    checks.refuses(lambda: contrast(missing, weights["D-A"]), "a contrast with 9 pairs is refused")
    partial = toy_arm_values()
    partial["B"][SEEDS[0]] = math.nan
    checks.refuses(lambda: contrast(partial, weights["D-B"]), "a blank in a used arm is refused, never read as 0")
    clipping = toy_arm_values()
    for arm in ("B", "D"):
        clipping[arm] = {seed: math.nan for seed in SEEDS}
    checks.expect(contrast_defined(clipping, weights["C-A"]) and not contrast_defined(clipping, weights["D-A"]),
                  "a quantity of Arms A and C only allows C - A and nothing with B or D")
    market = summary(np.arange(1.0, 11.0))
    sd = float(np.std(np.arange(1.0, 11.0), ddof=1))
    checks.expect(abs(market["sd"] - sd) < 1e-12 and abs(market["low"] - (5.5 - T_95_DF9 * sd / math.sqrt(10)))
                  < 1e-12, "baseline interval across ten market means")


def toy_markets():
    rows = []
    for policy_id, mode, arm, seed, reward in (("s06000_A", "deterministic", "A", 6000.0, 1.0),
                                               ("s06000_A", "sampled", "A", 6000.0, 100.0),
                                               ("s06000_B", "sampled", "B", 6000.0, 50.0)):
        for market in range(N_TEST_MARKETS):
            clipped = mode == "sampled" and arm == "A"
            row = dict.fromkeys(MARKET_COLUMNS, math.nan)
            row.update(market=float(market), policy_id=policy_id, mode=mode, arm=arm, seed=seed,
                       reward_mean=reward + market, pnl_mean=0.0, mean_abs_inventory=1.0,
                       abs_terminal_inventory=1.0, cash_bound_hits=0.0)
            if clipped:
                row.update({name: 1.0 for name in CLIP_COUNTS}, decisions_per_side=100.0)
            rows.append(row)
    return pd.DataFrame(rows)


def test_tables(checks):
    modes = mode_means(toy_markets()).set_index(["policy_id", "mode"])
    checks.expect(modes.at[("s06000_A", "deterministic"), "mc_reward"] == 5.5
                  and modes.at[("s06000_A", "sampled"), "mc_reward"] == 104.5,
                  "deterministic and sampled rows are aggregated apart")
    checks.expect(modes.at[("s06000_A", "sampled"), "clip_bid_below_0"] == 0.01
                  and math.isnan(modes.at[("s06000_B", "sampled"), "clip_bid_below_0"]),
                  "clipping rate = sum of counts / sum of decisions; blank stays blank for Arm B")
    validation = pd.DataFrame([{"policy_id": "s06000_A", "mode": "deterministic", "episodes": 10000.0,
                                "mc_mean": 5.5, "exact_start_weighted_J_1": 5.4, "delta": 0.1, "se": 0.1, "z": 1.0}])
    joined = join_validation(mode_means(toy_markets()), validation)
    sampled = joined[joined["mode"] == "sampled"]
    checks.expect(len(joined) == 3 and len(sampled) == 2 and sampled["z"].isna().all(),
                  "left join on (policy_id, mode) keeps the sampled rows with a blank validation")
    exact = pd.DataFrame([dict.fromkeys(EXACT_COLUMNS, 1.0) for _ in range(3)])
    exact["policy_id"] = ["s06000_A", "dp_gamma_1", "random_uniform"]
    exact["arm"] = ["A", "", ""]
    blank = pd.DataFrame(False, index=exact.index, columns=exact.columns)
    blank.loc[1, list(DP_SELF_BLANKS)] = True
    blank.loc[2, list(RANDOM_BLANKS)] = True
    exact[blank] = math.nan
    exact["policy_id"] = ["s06000_A", "dp_gamma_1", "random_uniform"]
    exact["arm"] = ["A", "", ""]
    try:
        check_blanks("exact.csv", exact, blank)
        checks.expect(True, "the expected blanks of dp_gamma_1 and random_uniform are accepted")
    except ReportError:
        checks.expect(False, "the expected blanks of dp_gamma_1 and random_uniform are accepted")
    wrong = blank.copy()
    wrong.loc[0, "J_1"] = True
    checks.refuses(lambda: check_blanks("exact.csv", exact, wrong), "an unexpected blank is refused")
    filled = blank.copy()
    filled.loc[2, "regret_total"] = False
    checks.refuses(lambda: check_blanks("exact.csv", exact, filled), "a filled cell that must be blank is refused")
    mirrored = np.empty((N_STEPS, N_INVENTORIES, 2))
    for k in range(N_STEPS):
        for column in range(N_INVENTORIES):
            q = column - MAX_INVENTORY
            mirrored[k, column] = [toy_code(k, q) / 1e5, toy_code(k, -q) / 1e5]
    own = np.ones((N_STEPS, N_INVENTORIES))
    checks.expect(all(value == 0.0 for value in reflection(mirrored, own).values()),
                  "a reflected table has zero asymmetry and zero centre at q = 0")
    shifted = mirrored.copy()
    shifted[:, :, 1] += 0.5
    found = reflection(shifted, own)
    checks.expect(abs(found["asym_mean_own"] - 0.5) < 1e-12 and abs(found["asym_max"] - 0.5) < 1e-12
                  and abs(found["centre_q0_own"] - 0.25) < 1e-12, "a shifted ask gives the known asymmetry")


def test_inputs(checks):
    test = test_seeds()
    development = {role: [seed - 40_000_000 for seed in seeds] for role, seeds in test.items()}
    checks.expect(seed_status(test) and not seed_status(development),
                  "the registered test seeds are recognised; other seeds mean development markets")
    checks.refuses(lambda: seed_status({"stage3_test": test["stage3_test"]}), "an incomplete seed record is refused")
    text = b"a,b\n1,2\n"
    entry = {"file": "x.csv", "bytes": len(text), "file_sha256": sha256_bytes(text),
             "text_sha256": sha256_bytes(text), "rows": 1}
    checks.expect(not record_problems(entry, text)[0], "a recorded file with its bytes and SHA-256 passes")
    checks.expect(bool(record_problems(entry, b"a,b\n1,3\n")[0]), "one changed byte is caught")
    packed = gzip.compress(text)
    entry = {"file": "x.csv.gz", "bytes": len(packed), "file_sha256": sha256_bytes(packed),
             "text_sha256": sha256_bytes(text), "rows": 1}
    checks.expect(not record_problems(entry, packed)[0], "a gzip file is checked on raw and decompressed bytes")
    checks.expect(inside("/x/results/reports/stage3/b01/t01", "/x/results/reports/stage3/b01")
                  and not inside("/y/out", "/x/results/reports/stage3/b01"), "official-folder test")
    checks.expect(tex_escape("dp_gamma_1 & 5% |q|") == r"dp\_gamma\_1 \& 5\% \textbar{}q\textbar{}"
                  and fmt(math.nan) == "n/a",
                  "LaTeX escaping and n/a for blanks")


def test_e01(checks):
    rows = ["seed,arm,timesteps,reward_mean"]
    for seed in SEEDS:
        for arm in ARMS:
            for step in range(0, 1_100_000, 100_000):
                rows.append(f"{seed},{arm},{step},{seed / 1000 + step / 1e6 + ARMS.index(arm)}")
    curve = curve_summary(("\n".join(rows) + "\n").encode())
    point = curve[(curve["arm"] == "C") & (curve["timesteps"] == 500_000)].iloc[0]
    checks.expect(len(curve) == 44 and abs(point["reward_mean"] - (10.5 + 0.5 + 2)) < 1e-12
                  and abs(point["reward_sd_across_seeds"] - float(np.std(np.arange(6, 16), ddof=1))) < 1e-12,
                  "learning curve: mean and SD across the ten seeds at each checkpoint")
    checks.refuses(lambda: curve_summary(("\n".join(rows[:-1]) + "\n").encode()), "a missing curve point is refused")
    seeds = []
    for seed in SEEDS:
        stats = {}
        for index, arm in enumerate(ARMS):
            zero = 90 if arm == "A" else 0
            counts = {key: 0 for key in BOUNDARY_KEYS}
            counts.update(bid_at_zero=zero, bid_near_zero=zero + 30, ask_at_zero=zero, ask_near_zero=zero + 30)
            depths = {side: {"mean": 0.4 + 0.1 * index, "min": 0.0, "max": 1.5} for side in ("bid", "ask")}
            stats[arm] = {"statistics": {key: 0.3 + 0.01 * index for key in MOMENT_KEYS},
                          "deterministic_depths": dict(depths, counts=counts, states=PROBE_STATES),
                          "sampled_boundary_by_end": {"pairs_per_side": PROBE_PAIRS_PER_SIDE,
                                                      "rates": {key: 0.001 * index for key in BOUNDARY_KEYS}}}
        differences = {arm: {key: 0.01 * index for key in MOMENT_KEYS} for index, arm in enumerate(ARMS) if arm != "A"}
        seeds.append({"seed": seed, "arms": stats, "differences": differences, "flags": []})
    seeds[0]["differences"]["D"]["sd_bid"] = 0.07
    seeds[0]["arms"]["A"]["deterministic_depths"]["counts"]["bid_at_zero"] = 99
    moments = {"schema": MOMENTS_SCHEMA, "seeds": seeds}
    frame, totals, boundary = matched_start_rows(moments, 0.05)
    d_row = totals[totals["arm"] == "D"].iloc[0]
    checks.expect(len(frame) == 40 and d_row["seeds_above_sd_bid"] == 1 and d_row["max_abs_diff_sd_bid"] == 0.07,
                  "matched start: largest difference and seeds above the tolerance")
    first = frame[(frame["seed"] == SEEDS[0]) & (frame["arm"] == "A")].iloc[0]
    checks.expect(first["det_rate_bid_at_zero"] == 99 / 900 and first["det_rate_bid_near_zero"] == 120 / 900
                  and first["sampled_rate_ask_near_h"] == 0.0 and first["det_ask_mean"] == 0.4
                  and len([column for column in frame.columns if column.startswith(("det_", "sampled_rate_"))]) == 22,
                  "matched start: initial depths and boundary rates over 900 states and the sampled draws")
    a_row = boundary[boundary["arm"] == "A"].iloc[0]
    checks.expect(list(boundary["arm"]) == list(ARMS) and abs(a_row["det_rate_bid_at_zero_mean"] - 0.101) < 1e-12
                  and abs(a_row["det_rate_ask_near_zero_mean"] - 120 / 900) < 1e-12
                  and a_row["det_rate_ask_near_zero_sd"] == 0.0,
                  "boundary summary: Arm A included, near is not added to exact")

    def broken(change):
        changed = json.loads(json.dumps(moments))
        change(changed["seeds"][3]["arms"]["B"])
        return lambda: matched_start_rows(changed, 0.05)

    checks.refuses(broken(lambda arm: arm["deterministic_depths"]["bid"].pop("min")),
                   "a missing deterministic depth is refused")
    checks.refuses(broken(lambda arm: arm["deterministic_depths"]["counts"].pop("ask_near_h")),
                   "a missing boundary count is refused")
    checks.refuses(broken(lambda arm: arm["deterministic_depths"].update(states=899)),
                   "deterministic depths not over 900 states are refused")
    checks.refuses(broken(lambda arm: arm["sampled_boundary_by_end"].update(pairs_per_side=1024)),
                   "sampled rates not over 921,600 draws per side are refused")
    def frozen(data):
        return {"source": {"files": {CALIBRATION_REL: {"lf_sha256": sha256_bytes(data)}}}}

    text = b'{\n"max_abs_gap": {"B": 0.006, "C": 0.00003, "D": 0.006}\n}\n'
    checks.expect(calibration_gaps(text.replace(b"\n", b"\r\n"), frozen(text))["C"] == 0.00003,
                  "the frozen calibration file gives the gaps of Arms B, C and D")
    checks.refuses(lambda: calibration_gaps(text.replace(b"0.006", b"0.007", 1), frozen(text)),
                   "a calibration file that is not the frozen one is refused")
    for name, other in (("a missing max_abs_gap is refused", b'{"gap": {}}'),
                        ("a missing gap of Arm C is refused", text.replace(b'"C": 0.00003, ', b"")),
                        ("a non-finite max_abs_gap is refused", text.replace(b"0.006", b"NaN", 1))):
        checks.refuses(lambda: calibration_gaps(other, frozen(other)), name)


def self_test():
    checks = Checks()
    print("report self-test")
    for test in (test_reader, test_statistics, test_tables, test_inputs, test_e01):
        test(checks)
    print(f"{checks.count - len(checks.failed)} of {checks.count} checks passed")
    return 0 if not checks.failed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--id", dest="test_id", help="the test run tNN (required for a report)")
    parser.add_argument("--self-test", action="store_true", help="checks on hand-made data only")
    parser.add_argument("--input-dir", help="run folder of a copy (with --freeze and --output-dir)")
    parser.add_argument("--freeze", help="freeze JSON of that copy, in its configs folder")
    parser.add_argument("--output-dir", help="folder that receives the report folders of that copy")
    args = parser.parse_args(argv)
    if args.self_test:
        if any(value is not None for value in (args.test_id, args.input_dir, args.freeze, args.output_dir)):
            parser.error("--self-test takes no other option")
        return self_test()
    if args.test_id is None:
        parser.error("--id tNN is required")
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    try:
        return report(Paths(args.test_id, args.input_dir, args.freeze, args.output_dir))
    except ReportError as problem:
        print(f"report refused: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
