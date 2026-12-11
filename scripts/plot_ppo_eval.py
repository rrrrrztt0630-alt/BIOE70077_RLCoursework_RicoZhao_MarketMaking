"""Plot the held-out PPO evaluation: the Figure 3 quote curves, the quote grid over time, and the test reward with the gamma comparison.

    python scripts/plot_ppo_eval.py
    python scripts/plot_ppo_eval.py --input-dir results/raw/ppo-eval/test/main/attempt-001 --output-dir figures/ppo-eval --dpi 300

Reads the files written by scripts/ppo_eval.py in test mode:
  metadata.json           run status
  checks.json             result of the checks of the run
  quotes_figure3.csv      deterministic clipped bid and ask depths at t = 0.5, inventories -3 to 3, with the CJ depths
  policy_grid.csv.gz      deterministic clipped depths of the trained models, and the CJ depths, for t = 0.00 to 0.99
                          and inventories -10 to 10
  policy_summary.csv      mean test reward and other metrics of every policy
  figure3_summary.json    tau and the Figure 3 verdicts
  gamma_pairs.csv         paired gamma 1 minus gamma 0.99 differences per training seed
  gamma_comparison.json   mean, standard deviation and 95% paired t-interval of the paired differences
and writes three figures, each as .png and .pdf:
  figure3_ppo_vs_cj       bid and ask depths against inventory at t = 0.5: CJ, and the seeds and their mean for each gamma
  policy_grid_over_time   heatmaps over time and inventory: CJ, the PPO mean for gamma 0.99, and PPO minus CJ, for bid and ask
  eval_reward_and_gamma   paired reward and paired Figure 3 MAE of gamma 0.99 and gamma 1 for each training seed

The script stops before plotting unless the run is completed, all its checks passed, and the Figure 3 tables come from
the trained models and not from synthetic fixtures. --allow-fixture lifts only the fixture condition, for a probe run.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SEEDS = [1000, 2000, 3000, 4000, 5000]
EXPECTED_GAMMAS = [0.99, 1.0]
FIGURE3_INVENTORIES = np.arange(-3, 4)
CJ_TOLERANCE = 1e-12
# Colour-blind safe pair, as in scripts/make_figures.py: blue for gamma 0.99, vermilion for gamma 1
COLOUR = {0.99: "#0072B2", 1.0: "#D55E00"}
CJ_COLOUR = "#000000"
LABEL = {0.99: r"PPO, $\gamma = 0.99$", 1.0: r"PPO, $\gamma = 1$"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default="results/raw/ppo-eval/test/main/attempt-001",
                        help="folder with the outputs of scripts/ppo_eval.py")
    parser.add_argument("--output-dir", default="figures/ppo-eval", help="folder for the figures")
    parser.add_argument("--dpi", type=int, default=300, help="resolution of the .png files")
    parser.add_argument("--allow-fixture", action="store_true",
                        help="plot a run whose Figure 3 tables come from synthetic fixtures (probe runs)")
    return parser.parse_args()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise SystemExit(f"Input check failed: {message}")


def same_gamma(values, gamma):
    return np.isclose(values.to_numpy(dtype=float), gamma)


def identical_cj_rows(frame, keys, columns, name):
    """Check that every repeated CJ row for the same key has the same values."""
    for key, group in frame.groupby(keys if len(keys) > 1 else keys[0]):
        values = group[columns].to_numpy(dtype=float)
        check(np.allclose(values, values[0], rtol=0, atol=CJ_TOLERANCE),
              f"{name}: CJ values differ between rows for {keys} = {key}")


# ---------------------------------------------------------------- input
def load(input_dir, allow_fixture):
    data = {
        "metadata": read_json(input_dir / "metadata.json"),
        "checks": read_json(input_dir / "checks.json"),
        "figure3": read_json(input_dir / "figure3_summary.json"),
        "gamma_stats": read_json(input_dir / "gamma_comparison.json"),
        "quotes": pd.read_csv(input_dir / "quotes_figure3.csv"),
        "grid": pd.read_csv(input_dir / "policy_grid.csv.gz"),
        "policies": pd.read_csv(input_dir / "policy_summary.csv"),
        "pairs": pd.read_csv(input_dir / "gamma_pairs.csv"),
    }
    check(data["metadata"].get("status") == "completed", f"metadata status is {data['metadata'].get('status')!r}, not 'completed'")
    check(data["checks"].get("all_passed") is True, "not all checks of this run passed")
    if data["figure3"].get("fixture_derived") is not False:
        check(allow_fixture, "the Figure 3 tables are derived from synthetic fixtures; use --allow-fixture to plot them")
        print("Warning: plotting Figure 3 tables derived from synthetic fixtures")

    quotes, grid = data["quotes"], data["grid"]
    seeds = sorted(int(s) for s in quotes.training_seed.unique())
    gammas = sorted(float(g) for g in quotes.gamma.unique())
    check(seeds == EXPECTED_SEEDS, f"training seeds {seeds} are not {EXPECTED_SEEDS}")
    check(len(gammas) == 2 and all(np.isclose(a, b) for a, b in zip(gammas, EXPECTED_GAMMAS)),
          f"gamma values {gammas} are not {EXPECTED_GAMMAS}")
    data["seeds"], data["gammas"] = seeds, EXPECTED_GAMMAS

    expected = {(g, s) for g in EXPECTED_GAMMAS for s in seeds}
    for name, frame in (("quotes_figure3.csv", quotes), ("policy_grid.csv.gz", grid)):
        found = {(g, int(s)) for g in EXPECTED_GAMMAS for s in frame.loc[
            [any(np.isclose(v, g) for g in EXPECTED_GAMMAS) for v in frame.gamma], "training_seed"]}
        pairs = set()
        for g, s in zip(frame.gamma, frame.training_seed):
            match = [e for e in EXPECTED_GAMMAS if np.isclose(g, e)]
            if match:
                pairs.add((match[0], int(s)))
        check(pairs == expected, f"{name}: trained policies {sorted(pairs)} are not the expected {sorted(expected)}")
        check(not frame.duplicated(["policy_id", "inventory"] + (["time_index"] if "time_index" in frame else [])).any(),
              f"{name}: duplicate (policy_id, inventory[, time_index]) rows")

    for (g, s), rows in quotes.groupby(["gamma", "training_seed"]):
        check(np.array_equal(np.sort(rows.inventory.to_numpy()), FIGURE3_INVENTORIES),
              f"quotes_figure3.csv: gamma {g}, seed {s} does not have inventories -3 to 3")
    identical_cj_rows(quotes, ["inventory"], ["cj_bid", "cj_ask"], "quotes_figure3.csv")

    times = np.sort(grid.time_index.unique())
    inventories = np.sort(grid.inventory.unique())
    cells = len(times) * len(inventories)
    for policy, rows in grid.groupby("policy_id"):
        check(len(rows) == cells, f"policy_grid.csv.gz: {policy} has {len(rows)} cells, expected {cells}")
    identical_cj_rows(grid, ["inventory", "time_index"],
                     ["cj_raw_bid", "cj_raw_ask", "cj_clipped_bid", "cj_clipped_ask"], "policy_grid.csv.gz")

    pair_seeds = sorted(int(s) for s in data["pairs"].training_seed)
    check(pair_seeds == seeds, f"gamma_pairs.csv seeds {pair_seeds} differ from {seeds}")
    return data


def save(fig, output_dir, name, dpi):
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    })


# ---------------------------------------------------------------- Figure 3 at t = 0.5
def plot_figure3(data, output_dir, dpi):
    quotes = data["quotes"]
    seeds, gammas = data["seeds"], data["gammas"]
    tau = data["figure3"]["tau"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharex=True, sharey=True)
    for ax, side, symbol in zip(axes, ("bid", "ask"), (r"$\delta^b$", r"$\delta^a$")):
        for gamma in gammas:
            curves = []
            for seed in seeds:
                rows = quotes[same_gamma(quotes.gamma, gamma) & (quotes.training_seed == seed)].sort_values("inventory")
                inventory = rows.inventory.to_numpy()
                check(np.array_equal(inventory, FIGURE3_INVENTORIES),
                      f"gamma {gamma}, seed {seed}: inventories {inventory.tolist()} are not -3 to 3")
                curves.append(rows[side].to_numpy())
                ax.plot(inventory, rows[side], color=COLOUR[gamma], lw=0.8, alpha=0.4, zorder=2)
            ax.plot(FIGURE3_INVENTORIES, np.mean(curves, axis=0), color=COLOUR[gamma], lw=2.0,
                    marker="s" if gamma == 0.99 else "^", ms=4.5, ls="-" if gamma == 0.99 else "--", zorder=3)
        cj = quotes.drop_duplicates("inventory").sort_values("inventory")
        ax.plot(cj.inventory, cj["cj_" + side], color=CJ_COLOUR, lw=1.6, marker="o", ms=4.5,
                markerfacecolor="white", markeredgewidth=1.2, zorder=5)
        ax.set_title(f"{'Bid' if side == 'bid' else 'Ask'} depth {symbol}")
        ax.set_xlabel("Inventory $q$")
        ax.set_xticks(FIGURE3_INVENTORIES)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Quoted depth")

    thin = tuple(Line2D([], [], color=COLOUR[g], lw=0.9, alpha=0.6) for g in gammas)
    handles = [
        Line2D([], [], color=CJ_COLOUR, lw=1.6, marker="o", ms=4.5, markerfacecolor="white", markeredgewidth=1.2,
               label="Cartea and Jaimungal (CJ)"),
        Line2D([], [], color=COLOUR[0.99], lw=2.0, marker="s", ms=4.5,
               label=LABEL[0.99] + f", mean of {len(seeds)} seeds"),
        Line2D([], [], color=COLOUR[1.0], lw=2.0, ls="--", marker="^", ms=4.5,
               label=LABEL[1.0] + f", mean of {len(seeds)} seeds"),
        thin,
    ]
    fig.legend(handles=handles, labels=[h.get_label() if not isinstance(h, tuple) else "individual seeds (thin)"
                                        for h in handles],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.6, columnspacing=1.4)
    g = data["figure3"]["gammas"]
    n = len(seeds)
    fig.suptitle("Quoted depths at $t = 0.5$ for inventories $-3$ to $3$", y=1.0, fontsize=11)
    fig.text(0.5, 0.925,
             rf"Direction 6/6: {g['0.99']['models_with_6_of_6']}/{n} models ($\gamma = 0.99$), "
             rf"{g['1']['models_with_6_of_6']}/{n} models ($\gamma = 1$).   "
             rf"MAE $\leq \tau = {tau:.4f}$: {g['0.99']['models_with_mae_at_most_tau']}/{n} and "
             rf"{g['1']['models_with_mae_at_most_tau']}/{n}.",
             ha="center", va="top", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    save(fig, output_dir, "figure3_ppo_vs_cj", dpi)


# ---------------------------------------------------------------- quote grid over time and inventory
def grid_matrices(grid, gamma):
    """Mean clipped depths over the seeds of one gamma, and the CJ clipped depths, as (inventory, time) matrices."""
    sub = grid[same_gamma(grid.gamma, gamma)]
    times = np.sort(sub.time.unique())
    inventories = np.sort(sub.inventory.unique())

    def matrix(frame, column):
        table = frame.pivot(index="inventory", columns="time", values=column)
        return table.reindex(index=inventories, columns=times).to_numpy()

    out = {}
    for side in ("bid", "ask"):
        ppo = sub.groupby(["inventory", "time"])["clipped_" + side].mean().unstack("time")
        out["ppo_" + side] = ppo.reindex(index=inventories, columns=times).to_numpy()
        cj = sub.drop_duplicates(["inventory", "time"]).pivot(index="inventory", columns="time",
                                                              values="cj_clipped_" + side)
        out["cj_" + side] = cj.reindex(index=inventories, columns=times).to_numpy()
    for values in out.values():
        check(np.isfinite(values).all(), "policy_grid.csv.gz: missing grid cells")
    return times, inventories, out


def figure3_slice(ax, colour):
    """Thin vertical line at t = 0.50 from q = -3 to 3, with short horizontal end ticks."""
    ax.plot([0.5, 0.5], [-3, 3], color=colour, lw=0.9, ls=":", zorder=3)
    for q in (-3, 3):
        ax.plot([0.47, 0.53], [q, q], color=colour, lw=0.9, zorder=3)


def plot_grid(data, output_dir, dpi):
    times, inventories, m = grid_matrices(data["grid"], 0.99)
    n_seeds = len(data["seeds"])
    dt = float(np.median(np.diff(times)))
    dq = float(np.median(np.diff(inventories)))
    extent = (times[0] - dt / 2, times[-1] + dt / 2, inventories[0] - dq / 2, inventories[-1] + dq / 2)

    depth_max = max(m[k].max() for k in ("cj_bid", "cj_ask", "ppo_bid", "ppo_ask"))
    diffs = {"bid": m["ppo_bid"] - m["cj_bid"], "ask": m["ppo_ask"] - m["cj_ask"]}
    limit = max(np.abs(d).max() for d in diffs.values())
    diff_norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    # columns: CJ, PPO mean, gap, PPO - CJ; left margin holds the row labels and "Inventory q"
    fig = plt.figure(figsize=(9.6, 6.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.30, 1], wspace=0.16, hspace=0.10,
                          left=0.115, right=0.98, top=0.88, bottom=0.20)
    depth_image = diff_image = None
    col_axes = {}
    for row, side in enumerate(("bid", "ask")):
        panels = [
            (0, m["cj_" + side], "viridis", None, dict(vmin=0, vmax=depth_max)),
            (1, m["ppo_" + side], "viridis", None, dict(vmin=0, vmax=depth_max)),
            (3, diffs[side], "RdBu_r", diff_norm, {}),
        ]
        for col, values, cmap, norm, kw in panels:
            ax = fig.add_subplot(gs[row, col])
            col_axes[(row, col)] = ax
            image = ax.imshow(values, origin="lower", aspect="auto", extent=extent, cmap=cmap, norm=norm,
                              interpolation="nearest", **kw)
            if col < 3:
                depth_image = image
            else:
                diff_image = image
            figure3_slice(ax, "white" if col < 3 else "black")
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(["0.0", "0.5", "1.0"])
            ax.set_yticks(range(-10, 11, 2))
            if row == 1:
                ax.set_xlabel("Time $t$")
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel("Inventory $q$")
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title({0: "CJ (clipped)", 1: LABEL[0.99] + f", mean of {n_seeds} seeds",
                              3: "PPO mean $-$ clipped CJ"}[col])
        # row label to the left of the y tick labels
        pos = col_axes[(row, 0)].get_position()
        fig.text(0.018, (pos.y0 + pos.y1) / 2, f"{'Bid' if side == 'bid' else 'Ask'} depth",
                 rotation=90, ha="center", va="center", fontsize=10)

    # horizontal colour bars under the columns they belong to
    def cbar_below(image, cols, label):
        left = col_axes[(1, cols[0])].get_position()
        right = col_axes[(1, cols[-1])].get_position()
        x0 = left.x0 + 0.12 * left.width
        x1 = right.x1 - 0.12 * right.width
        cax = fig.add_axes([x0, 0.105, x1 - x0, 0.022])
        cb = fig.colorbar(image, cax=cax, orientation="horizontal")
        cb.set_label(label)
        cb.ax.tick_params(labelsize=7.5)

    cbar_below(depth_image, [0, 1], "Quote depth")
    cbar_below(diff_image, [3], "PPO mean $-$ clipped CJ depth")

    fig.suptitle("Quoted depths over time and inventory", fontsize=11, y=0.965)
    fig.text(0.5, 0.02, "Vertical line: Figure 3 slice ($t = 0.50$, $q = -3$ to $3$). Raw CJ can give a negative "
             "one-sided depth for some states with $|q| \\geq 4$; both policies are shown on executable bounds.",
             ha="center", va="bottom", fontsize=7.5)
    save(fig, output_dir, "policy_grid_over_time", dpi)


# ---------------------------------------------------------------- test reward and paired gamma comparison
def plot_reward_gamma(data, output_dir, dpi):
    seeds = data["seeds"]
    pairs = data["pairs"].set_index("training_seed").loc[seeds]
    policies = data["policies"]
    tau = data["figure3"]["tau"]
    stats = data["gamma_stats"]
    x = np.arange(len(seeds))

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 4.2))

    # left: paired mean test reward
    by_id = policies.set_index("policy_id")
    cj_clipped = by_id.loc["cj_clipped", "mean_reward"]
    cj_raw = by_id.loc["cj_raw", "mean_reward"]
    left.axhline(cj_clipped, color=CJ_COLOUR, lw=1.2, ls="-")
    left.axhline(cj_raw, color=CJ_COLOUR, lw=1.0, ls=(0, (4, 2)))
    for i, seed in enumerate(seeds):
        left.plot([i - 0.12, i + 0.12], [pairs.loc[seed, "reward_gamma_0.99"], pairs.loc[seed, "reward_gamma_1"]],
                  color="#888888", lw=0.9, zorder=1)
    left.scatter(x - 0.12, pairs["reward_gamma_0.99"], color=COLOUR[0.99], marker="s", s=32, zorder=3, label=LABEL[0.99])
    left.scatter(x + 0.12, pairs["reward_gamma_1"], color=COLOUR[1.0], marker="^", s=36, zorder=3, label=LABEL[1.0])
    left.set_ylabel("Mean undiscounted episode reward (10,000 episodes)")
    left.set_title("Mean reward per training seed")
    values = np.concatenate([pairs["reward_gamma_0.99"], pairs["reward_gamma_1"], [cj_clipped, cj_raw]])
    span = values.max() - values.min()
    left.set_ylim(values.min() - 0.10 * span, values.max() + 0.40 * span)
    left.text(-0.45, cj_clipped + 0.012 * span, f"CJ clipped {cj_clipped:.3f}", ha="left", va="bottom", fontsize=7.5)
    left.text(-0.45, cj_raw - 0.012 * span, f"CJ raw {cj_raw:.3f}", ha="left", va="top", fontsize=7.5)
    r = stats["reward"]
    left.text(0.98, 0.97, rf"$\gamma = 1$ minus $\gamma = 0.99$: {r['mean']:.4f}" "\n"
              rf"95% paired $t$-interval (df = 4): [{r['interval_95'][0]:.4f}, {r['interval_95'][1]:.4f}]",
              transform=left.transAxes, ha="right", va="top", fontsize=7.5)

    # right: paired Figure 3 MAE
    right.axhline(tau, color=CJ_COLOUR, lw=1.0, ls=(0, (4, 2)))
    for i, seed in enumerate(seeds):
        right.plot([i - 0.12, i + 0.12], [pairs.loc[seed, "mae_gamma_0.99"], pairs.loc[seed, "mae_gamma_1"]],
                   color="#888888", lw=0.9, zorder=1)
    right.scatter(x - 0.12, pairs["mae_gamma_0.99"], color=COLOUR[0.99], marker="s", s=32, zorder=3, label=LABEL[0.99])
    right.scatter(x + 0.12, pairs["mae_gamma_1"], color=COLOUR[1.0], marker="^", s=36, zorder=3, label=LABEL[1.0])
    right.set_ylabel("Figure 3 MAE against CJ")
    right.set_title("Figure 3 MAE per training seed")
    mae_values = np.concatenate([pairs["mae_gamma_0.99"], pairs["mae_gamma_1"], [tau]])
    mae_span = mae_values.max() - mae_values.min()
    right.set_ylim(mae_values.min() - 0.25 * mae_span, mae_values.max() + 0.30 * mae_span)
    # label under the middle of the tau line, clear of the seed markers
    right.text(2.0, tau - 0.03 * mae_span, rf"$\tau = {tau:.4f}$", ha="center", va="top", fontsize=7.5)
    m = stats["mae"]
    right.text(0.98, 0.97, rf"$\gamma = 1$ minus $\gamma = 0.99$: {m['mean']:+.4f}" "\n"
               rf"95% paired $t$-interval (df = 4): [{m['interval_95'][0]:+.4f}, {m['interval_95'][1]:+.4f}]",
               transform=right.transAxes, ha="right", va="top", fontsize=7.5)

    for ax in (left, right):
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in seeds])
        ax.set_xlabel("Training seed")
        ax.set_xlim(-0.5, len(seeds) - 0.5)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.035))

    fixed = by_id.loc["fixed_1", "mean_reward"]
    random = by_id.loc["random_uniform", "mean_reward"]
    untrained = policies.loc[policies.policy_type == "untrained", "mean_reward"]
    fig.text(0.5, 0.005,
             "Both vertical axes are truncated (they do not start at 0). Other baselines, mean test reward: "
             f"fixed depth 1 (fixed_1) {fixed:.2f};\n"
             f"random quotes (random_uniform) {random:.2f}; untrained {untrained.mean():.2f} "
             f"({len(untrained)} seeds, {untrained.min():.2f} to {untrained.max():.2f}).",
             ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, output_dir, "eval_reward_and_gamma", dpi)


def main():
    args = parse_args()
    input_dir = resolve(args.input_dir)
    output_dir = resolve(args.output_dir)
    data = load(input_dir, args.allow_fixture)
    output_dir.mkdir(parents=True, exist_ok=True)
    style()
    plot_figure3(data, output_dir, args.dpi)
    plot_grid(data, output_dir, args.dpi)
    plot_reward_gamma(data, output_dir, args.dpi)
    print(f"Read {input_dir}")
    for name in ("figure3_ppo_vs_cj", "policy_grid_over_time", "eval_reward_and_gamma"):
        print(f"Wrote {output_dir / name}.png and .pdf")


if __name__ == "__main__":
    main()
