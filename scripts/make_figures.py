"""Make the figures and the summary table from the raw results, so that every number can be traced to logged runs.

    python scripts/make_figures.py

Reads every completed run in results/raw/ (runs whose metadata.json says "completed"), groups the runs by
condition (the "name" in each configuration), and writes:
  figures/learning_curves.pdf and .png   the mean across seeds, with a shaded 95% bootstrap confidence interval
  results/summary.csv and summary.tex    per condition: seeds, mean, standard deviation and 95% bootstrap
                                         confidence interval of the final performance of each run
Edit the settings below for your project. With few runs, or results across several tasks, the rliable library
(Agarwal et al., 2021) gives interval estimates such as stratified bootstrap confidence intervals of the
interquartile mean.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- settings: edit these for your project ----
X = "episode"                                  # logged column for the horizontal axis, for example env_steps
METRICS = ["train_return", "eval_return"]      # logged columns to plot, one panel each
SMOOTH = {"train_return": 10, "eval_return": 5}  # moving-average window applied to each run before averaging
YLIM = {"train_return": (-100, 0)}             # vertical range of a panel; a metric left out fits its data
FINAL = 5                                      # final performance of a run = mean of its last FINAL logged values
LABELS = {"train_return": "Training return", "eval_return": "Greedy-policy return",
          "episode": "Training episode", "env_steps": "Environment steps"}
COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]  # colour-blind safe

ROOT = Path(__file__).resolve().parents[1]


def read_runs(raw):
    runs, other = [], []
    for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
        meta_file = folder / "metadata.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {"status": "unknown"}
        if meta.get("status") != "completed":
            other.append(f"{folder.name} ({meta.get('status')})")
            continue
        with open(folder / "progress.csv", newline="", encoding="utf-8") as f:
            runs.append((meta, list(csv.DictReader(f))))
    return runs, other


def series(rows, metric):
    """The (x, value) pairs of one run, where the metric was logged."""
    points = [(float(r[X]), float(r[metric])) for r in rows if r.get(metric, "") != ""]
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def smooth(values, window):
    if window <= 1:
        return values
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def bootstrap_ci(samples, rng, n_boot=10_000, level=0.95):
    """Percentile bootstrap interval of the mean across seeds (one row of samples per seed)."""
    samples = np.asarray(samples, dtype=float)
    means = samples[rng.integers(0, len(samples), size=(n_boot, len(samples)))].mean(axis=1)
    return np.percentile(means, [50 * (1 - level), 50 * (1 + level)], axis=0)


def latex(text):
    return str(text).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")


def main():
    runs, other = read_runs(ROOT / "results" / "raw")
    if not runs:
        raise SystemExit("No completed runs in results/raw/. Run scripts/run_all.py first.")
    conditions = {}
    for meta, rows in runs:
        conditions.setdefault(meta["name"], {"label": meta.get("label", meta["name"]), "runs": []})["runs"].append((meta["seed"], rows))
    rng = np.random.default_rng(0)  # fixed, so the intervals are the same every time the script runs

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(3.4, 1.9 * len(METRICS) + 0.3), squeeze=False)
    summary = []
    for k, (name, cond) in enumerate(sorted(conditions.items())):
        colour = COLOURS[k % len(COLOURS)]
        for m, metric in enumerate(METRICS):
            curves = [series(rows, metric) for _, rows in sorted(cond["runs"])]
            length = min(len(c[1]) for c in curves)
            if length == 0:
                continue
            window = SMOOTH.get(metric, 1)
            xs = curves[0][0][:length]
            if all(np.allclose(c[0][:length], xs) for c in curves):
                ys = np.array([smooth(c[1][:length], window) for c in curves])
            else:  # the runs logged at different x values: interpolate onto a common grid within their shared range
                xs = np.linspace(max(c[0][0] for c in curves), min(c[0][-1] for c in curves), 200)
                ys = np.array([np.interp(xs, c[0], smooth(c[1], window)) for c in curves])
            ax = axes[m][0]
            ax.plot(xs, ys.mean(axis=0), color=colour, lw=1.2, label=f"{cond['label']} (n = {len(ys)})")
            if len(ys) > 1:
                lo, hi = bootstrap_ci(ys, rng)
                ax.fill_between(xs, lo, hi, color=colour, alpha=0.22, lw=0)
            final = np.array([c[1][:length][-FINAL:].mean() for c in curves])  # from the raw, unsmoothed values
            lo, hi = bootstrap_ci(final, rng) if len(final) > 1 else (np.nan, np.nan)
            summary.append({"condition": name, "label": cond["label"], "metric": metric, "seeds": len(final), "mean": final.mean(),
                            "sd": final.std(ddof=1) if len(final) > 1 else np.nan, "ci_low": lo, "ci_high": hi})
    for m, metric in enumerate(METRICS):
        ax = axes[m][0]
        window = SMOOTH.get(metric, 1)
        ax.set_ylabel(LABELS.get(metric, metric) + (f"\n(moving average of {window})" if window > 1 else ""))
        if metric in YLIM:
            ax.set_ylim(*YLIM[metric])
        ax.grid(alpha=0.25, lw=0.5)
    axes[-1][0].set_xlabel(LABELS.get(X, X))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 3), frameon=False, bbox_to_anchor=(0.5, 1.0))
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"learning_curves.{ext}", dpi=300, bbox_inches="tight")

    out = ROOT / "results"
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    tex = ["\\begin{tabular}{llrrrr}", "\\toprule", "Condition & Metric & Seeds & Mean & SD & 95\\% CI \\\\", "\\midrule"]
    for s in summary:
        tex.append(f"{latex(s['label'])} & {latex(LABELS.get(s['metric'], s['metric']))} & {s['seeds']} & ${s['mean']:.1f}$ & "
                   f"${s['sd']:.1f}$ & $[{s['ci_low']:.1f}, {s['ci_high']:.1f}]$ \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"{len(runs)} completed runs in {len(conditions)} conditions. Final performance = mean of the last {FINAL} logged values:")
    for s in summary:
        print(f"  {s['label']:<14} {s['metric']:<14} n={s['seeds']}  mean {s['mean']:8.1f}  sd {s['sd']:6.1f}  95% CI [{s['ci_low']:.1f}, {s['ci_high']:.1f}]")
    if other:
        print(f"Not included (report these in the paper): {', '.join(other)}")
    print("Wrote figures/learning_curves.pdf and .png, results/summary.csv and results/summary.tex")


if __name__ == "__main__":
    main()
