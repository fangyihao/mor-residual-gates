"""Reproduce the multi-seed comparisons from the paper logs, without rescoring."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from analyze_recursions import DEPTHS, EARLY, LEARNED, read_rows, routing, summarize_early
from experiment_logs import EVALUATION, TRAINING
from plot_gate_results import gate, save

SEEDS = (1234, 2345, 3456)
BASE = ("original_mor", "uniform", "power", *LEARNED)
MATCHED = ("fixed_001", "uniform", "power", "rezero_global", *LEARNED)
TASKS = ("LD", "HS", "PQ", "WG", "ARC", "MMLU")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluations():
    scores, fingerprints = {}, set()
    for path in sorted(EVALUATION.glob("*.step-512.json")):
        data = read_json(path.with_suffix(".data.json"))
        metrics = read_json(path.with_suffix(".benchmarks.json"))
        for run, loss in read_json(path).items():
            if run in scores:
                raise ValueError(f"Duplicate score for {run}")
            meta = data[run]
            fingerprints.add((meta["packed_sequences"], meta["sequence_length"], meta["input_ids_sha256"]))
            acc = np.mean([metrics[run]["metrics"][task] for task in TASKS])
            scores[run] = loss, acc
    if len(fingerprints) != 1 or next(iter(fingerprints))[:2] != (500, 2048):
        raise ValueError("The evaluation inputs do not match")
    return scores


def coefficients(row):
    """Matrix of signed coefficients, one row per extra pass."""
    k, method = row["k"], row["method"]
    if method == "rezero":
        return np.array([[gate(row, j, i) for i in range({3: 10, 4: 8, 6: 5}[k])]
                         for j in range(2, k + 1)])
    if method == "rezero_stage":
        return np.array([[gate(row, j)] for j in range(2, k + 1)])
    if method == "power":
        a = 1.0 / np.arange(2, k + 1)
        return (a / a.sum())[:, None]
    if method == "rezero_global":
        # The same parameter is registered once, on the first extra pass.
        a = gate(row, 2)
    else:
        a = {"fixed_001": .01, "uniform": 1 / (k - 1), "full_direct": 1.0, "original_mor": 1.0}[method]
    return np.full((k - 1, 1), a)


def geometry(k, method, seed):
    rows = read_rows(TRAINING, method, k, seed)[:len(EARLY)]
    q = routing(rows)[0]
    measured = np.array([[row[f"router/model.layers.1/depth_{j}/reach_fraction"]
                          for j in range(1, k + 1)] for row in rows])
    np.testing.assert_allclose(q, measured, atol=1e-7)
    depth, strength, total, angle, *_ = summarize_early(rows)
    a = coefficients(rows[-1])
    signed, absolute = (np.average(v.mean(axis=1), weights=q[-1, 1:]) for v in (a, abs(a)))
    return [depth, signed, absolute, strength, angle, total]


def shape(points):
    """Separate three-point tail slopes and quadratic endpoint slopes."""
    x, y = points[points[:, 0].argsort()].T
    if len(x) not in (6, 7) or x[2] == x[3] or x[-4] == x[-3]:
        raise ValueError("Expected six or seven methods without boundary ties")
    low, high = [np.polyfit(x[s], y[s], 1)[0] for s in (slice(3), slice(-3, None))]
    a, b, _ = np.polyfit(x, y, 2)
    left, right = 2 * a * x[[0, -1]] + b
    vertex = -b / (2 * a) if left < 0 < right else np.nan
    return np.array([low, high, left, right, vertex])


def main():
    scores = evaluations()
    np.set_printoptions(precision=7, suppress=True)
    for m in LEARNED:
        full = []
        for seed in SEEDS:
            src = EVALUATION / f"paper_mor_token_fineweb_seed{seed}.full-step-14161.paper.json"
            row, = [r for r in read_json(src)["local_runs"] if r["method"] == m]
            totals = row["metrics"]
            full.append([row["forward_work"]["total"] / 1e18, totals["fineweb_nll"],
                         *(totals[t] for t in TASKS), totals["Avg"], totals["ARC-E"], totals["ARC-C"]])
        print("Full: work, NLL,", *TASKS, "avg, ARC-E, ARC-C")
        report(m, np.array(full))

    for k in DEPTHS:
        print("K =", k, "early NLL, difference from weighted MoR")
        methods = BASE + (("fixed_001", "rezero_global") if k == 6 else ()) + ("full_direct",)
        runs = {}
        for m in methods:
            rows = []
            for seed in SEEDS:
                name = f"paper_mor_token_k{k}_{m}_seed{seed}"
                if m == "full_direct" and name not in scores:
                    loss, acc = np.nan, np.nan
                else:
                    loss, acc = scores[name]
                depth, signed, absolute, strength, angle, total = geometry(k, m, seed)
                rows.append([depth, signed, absolute, strength, angle, loss, acc, total])
            runs[m] = np.array(rows)
        for m in BASE:
            losses = runs[m][:, 5]
            delta = losses - runs["original_mor"][:, 5]
            print(m, "NLL mean, SD, difference", losses.mean(), losses.std(ddof=1), delta.mean())
            print("Paired differences", delta)
        print("Depth, signed coefficient, absolute coefficient, S, S_theta, NLL, accuracy, U")
        for m, values in runs.items():
            report(m, values)
        if k == 6:
            check_strength(runs)
            plot_strength(runs)


def report(label, values):
    print(label, "by seed", *SEEDS)
    print(values)
    print("mean", np.nanmean(values, axis=0))
    print("sample SD", [round(float(np.std(col, ddof=1)), 7) if np.isfinite(col).all() else None
                        for col in values.T])


def check_strength(runs):
    weak, middle, strong = (runs[m][:, 5] for m in ("fixed_001", "uniform", "full_direct"))
    gamma, learned = runs["rezero_global"][:, [1, 5]].T
    for label, series in (("D_low", weak - middle), ("D_high", strong - middle),
                          ("abs(gamma - .01)", abs(gamma - .01)), ("Global minus .01", learned - weak),
                          ("Layer minus .01", runs["rezero"][:, 5] - weak),
                          ("Recursion minus .01", runs["rezero_stage"][:, 5] - weak)):
        if np.isfinite(series).all():
            print(label, series, "mean", series.mean(), "sample SD", series.std(ddof=1))
        else:
            print(label, series, "incomplete, no three-seed summary")
    diff = weak - middle
    margin = t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    print("Paired t interval for D_low", diff.mean() - margin, diff.mean() + margin)
    for m in LEARNED:
        signed, absolute = runs[m][:, [1, 2]].T
        print(m, "mean negative mass (%)", np.mean(50 * (1 - signed / absolute)))
    print("Predictor: low slope, high slope, left derivative, right derivative, interior minimum")
    for col, name in ((2, "absolute"), (1, "signed"), (3, "S"), (4, "S_theta")):
        points = np.stack([runs[m][:, [col, 5]] for m in MATCHED])
        print(name, "six method means", shape(points.mean(axis=1)))
        by_seed, leave_out = [], []
        for i, seed in enumerate(SEEDS):
            by_seed.append(shape(points[:, i]))
            leave_out.append(shape(np.delete(points, i, axis=1).mean(axis=1)))
            print(seed, by_seed[-1], "omit seed", leave_out[-1])
            direct = runs["full_direct"][i, [col, 5]]
            if np.isfinite(direct).all():
                print("Including full strength", seed, shape(np.vstack((points[:, i], direct))))
        print("Counts with opposite slopes (by seed, leave one out)",
              [sum(1 for lo, hi, *_ in group if lo < 0 < hi) for group in (by_seed, leave_out)])


def plot_strength(runs):
    """Contrast the same two constants within seed with exploratory method-level fits."""
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#62717a",
                         "axes.titleweight": "bold", "axes.titlesize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.48))
    fig.subplots_adjust(left=.105, bottom=.20, top=.94, right=.975, hspace=.63, wspace=.36)
    for ax in axes.flat:
        ax.set_ylabel("FineWeb NLL")
        ax.grid(axis="y", color="#e1e5e8", lw=.65)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    ax.set_title("A   Fixed coefficients by seed", loc="left")
    for i, (seed, color, marker) in enumerate(zip(SEEDS, ("#135c91", "#0c7167", "#b65420"), "os^")):
        pair = [runs[m][i, 5] for m in ("fixed_001", "uniform")]
        ax.plot([.01, .20], pair, marker=marker, color=color, lw=1.45, ms=5, mfc='white', mew=1.4)
        ax.text(.212, pair[1] + [.005, 0, -.006][i], str(seed), color=color, va="center", fontsize=8)
    ax.set(xticks=[.01, .20], xticklabels=["0.01", "0.20"], xlim=(-.012, .263),
           ylim=(3.965, 4.172), xlabel="Coefficient during training")
    styles = [("Fixed 0.01", "o", "#343f4a"), ("Uniform", "s", "#687485"),
              ("Power law", "^", "#0c7167"), ("Global", "P", "#7d4b96"),
              ("Layer & recursion", "D", "#135c91"), ("Recursion", "v", "#b65420")]
    for ax, col, title, label in [
        (axes[0, 1], 2, "B   Absolute coefficient", "Reach-weighted mean"),
        (axes[1, 0], 3, "C   Relative update", r"Strength per extra visit $S$ (%)"),
        (axes[1, 1], 4, "D   Input–output angle", r"Angle per extra visit $S_\theta$ (degrees)"),
    ]:
        x, y = np.array([runs[m][:, [col, 5]].mean(axis=0) for m in MATCHED]).T
        grid = np.linspace(x.min(), x.max(), 200)
        ax.plot(grid, np.polyval(np.polyfit(x, y, 2), grid), color="#64727e", ls="--", lw=1.3)
        for xi, yi, (name, marker, color) in zip(x, y, styles):
            ax.plot(xi, yi, marker, ms=6.7, mec="white", mew=.55, color=color, label=name)
        ax.set_title(title + " by method", loc="left")
        ax.set(ylim=(4.003, 4.128), yticks=[4.02, 4.05, 4.08, 4.11], xlabel=label)
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, handletextpad=.25, columnspacing=1.6)
    save(fig, Path(__file__).resolve().parent / "figures" / "strength_comparison.pdf")


if __name__ == "__main__":
    main()
