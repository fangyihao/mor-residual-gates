"""Relate single-pass gate interventions to relative updates and input–output angles."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import pearsonr, spearmanr

from analyze_recursions import EARLY, read_rows, routing
from experiment_logs import INTERVENTIONS, SEEDS, TRAINING
from plot_effective_depth import BUDGETS, GATES, load_reports, msd
from plot_gate_results import layer_summary, save


def observations(training, interventions, seeds=SEEDS):
    """One row per extra pass. Updates are percentages, angles degrees, and reach a fraction."""
    reports = load_reports(interventions, seeds)
    values = [row for seed in seeds for row in seed_observations(training, reports, seed)]
    return np.rec.fromrecords(values, names=(
        "seed,step,method,k,j,cost,q,r,qr,theta,qtheta,eval_qr,eval_qtheta,"
        "median_r,median_qr,median_theta,median_qtheta"))


def seed_observations(training, reports, seed):
    for method in GATES:
        for k in sorted({k for _, k in BUDGETS}):
            logs = read_rows(training, method, k, seed)
            reach = routing(logs)[0]
            steps = [r["step"] for r in logs]
            for step, depth in BUDGETS:
                if depth != k:
                    continue
                i = steps.index(step)
                masks = reports[step, k, method, seed]
                # Appendix E samples the first microbatch of the report.
                # Pair reach with both layer medians from the same interval.
                r, theta = layer_summary(logs[i])[2:]
                q = reach[i]
                if not np.isfinite([r, theta]).all() or not np.all((q >= 0) & (q <= 1 + 1e-10)):
                    raise ValueError(f"Incomplete interval for {method}, K={k}, step={step}")
                if step == EARLY[-1]:
                    # (intervals, measures, passes). Weight within each interval first.
                    history = np.array([layer_summary(row)[2:] for row in logs[:i + 1]])
                    mr, mt = np.median(history, axis=0)
                    mqr, mqt = np.median(reach[:i + 1, None, :] * history, axis=0)
                else:
                    mr = mqr = mt = mqt = np.full(k, np.nan)
                for j in range(2, k + 1):
                    single = masks[(j,)]
                    cost = single["nll"] - masks[()]["nll"]
                    q_eval = masks[()]["retained_depth"] - single["retained_depth"]
                    idx = j - 1
                    yield (seed, step, method, k, j, cost, q[idx], r[idx], q[idx] * r[idx],
                           theta[idx], q[idx] * theta[idx], q_eval * r[idx], q_eval * theta[idx],
                           mr[idx], mqr[idx], mt[idx], mqt[idx])


def correlations(data):
    """Compute every correlation within one training seed and budget."""
    early = data[data.step == EARLY[-1]]
    groups = [("Early", early), *((m, early[early.method == m]) for m in GATES),
              ("Early j>=3", early[early.j >= 3]), ("Full", data[data.step == 14161])]
    for label, rows in groups:
        for corr in (pearsonr, spearmanr):
            values = [corr(x, rows.cost).statistic for x in (rows.q, rows.r, rows.qr, rows.theta, rows.qtheta)]
            yield (label, len(rows), corr.__name__), values
    for field in ("median_r", "median_qr", "eval_qr", "median_theta", "median_qtheta", "eval_qtheta"):
        yield (field, len(early), "pearsonr"), [pearsonr(early[field], early.cost).statistic]
    yield ("theta vs. r", len(early), "pearsonr"), [pearsonr(early.theta, early.r).statistic]


def summarize(data):
    for p in data:
        print(f"{p.seed} {p.step:5} {p.method:12} K={p.k} j={p.j}  q={p.q:.7f}  r={p.r:.7f}%"
              f"  qr={p.qr:.7f}%  theta={p.theta:.7f} deg  qtheta={p.qtheta:.7f} deg  C={p.cost:+.9f}")
    stats = {}
    print("Seed, subset, pairs, statistic, q, r, qr, theta, qtheta")
    for seed in np.unique(data.seed):
        for key, values in correlations(data[data.seed == seed]):
            stats.setdefault(key, []).append(values)
            print(seed, *key, *(f"{v:.6f}" for v in values))
    print("Subset, pairs per seed, statistic, q, r, qr, theta, qtheta (mean ± sample SD)")
    for key, values in stats.items():
        print(*key, *(msd(column) for column in zip(*values)))


def plot(data, path):
    early = data[data.step == EARLY[-1]]
    colors = {"rezero": "#135c91", "rezero_stage": "#b65420"}
    shapes = {3: "o", 4: "s", 6: "^"}
    plt.rcParams.update({"font.size": 8.7, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#84919a"})
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.9), sharey="row")
    fig.subplots_adjust(left=.102, right=.98, bottom=.115, top=.825, wspace=.105, hspace=.35)
    for row, points in enumerate((early, early[early.j >= 3])):
        for col, field in enumerate(("r", "qr")):
            ax = axes[row, col]
            ax.grid(axis="y", lw=.6, color="#dce1e6")
            ax.axhline(0, color="#89969f", lw=.65)
            for p in points:
                x, y = p[field], p.cost * 1000
                ax.scatter(x, y, s=24, alpha=.78, color=colors[p.method], marker=shapes[p.k],
                           edgecolor="white", lw=.55, zorder=3)
            ax.set_xlim(-.04 * points[field].max(), 1.07 * points[field].max())
            ax.set_ylim((-.35, 2.5) if row else (-4, 55))
            ax.set_yticks([0, .5, 1, 1.5, 2] if row else [0, 10, 20, 30, 40, 50])
            ax.tick_params(length=2.5)
            if col == 0:
                ax.set_ylabel(r"$C_j$ ($10^{-3}$ nats)")
            if row == 0:
                ax.set_title([r"Relative update $r_j$ (%)", r"Reach-weighted update $q_j r_j$ (%)"][col],
                             fontsize=9.5, weight="bold")
            ax.text(.025, .95, r"$j\geq 3$" if row else r"$j\geq 2$", va="top", transform=ax.transAxes)
    keys = [Line2D([], [], color=colors[m], lw=3, label=GATES[m]) for m in GATES]
    keys += [Line2D([], [], color="#414c54", marker=shapes[k], markersize=5, ls="", label=f"K={k}")
             for k in shapes]
    fig.legend(handles=keys, ncol=5, loc="upper center", frameon=False, fontsize=8.3,
               columnspacing=1.3, handlelength=1.2, handletextpad=.5)
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, nargs="?", default=TRAINING, help="Training results directory")
    parser.add_argument("interventions", type=Path, nargs="?", default=INTERVENTIONS,
                        help="Gate intervention results directory")
    parser.add_argument("--seed", type=int, help="Use only this training seed")
    args = parser.parse_args()
    data = observations(args.training, args.interventions, SEEDS if args.seed is None else (args.seed,))
    summarize(data)
    plot(data, Path(__file__).parent / "figures" / "pass_importance.pdf")
