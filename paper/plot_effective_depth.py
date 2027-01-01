"""Reproduce the depth tables and figure from the eight gate intervention reports."""
import argparse
from itertools import combinations
import json
from math import isclose
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment_logs import INTERVENTIONS

GATES = {"rezero": "Layer-and-recursion-specific ReZero", "rezero_stage": "Recursion-specific ReZero"}
BUDGETS = [(512, 3), (512, 4), (512, 6), (14161, 3)]
TOLERANCES = (0.001, 0.005, 0.010, 0.020)


def load_reports(directory):
    reports = {}
    fingerprints = set()
    if (directory / "gate_skips").is_dir():
        directory = directory / "gate_skips"
    for path in sorted(directory.glob("*_seed1234.step-*.all.n500.json")):
        if not path.name.endswith(("_seed1234.step-512.all.n500.json", "_seed1234.step-14161.all.n500.json")):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        key = data["step"], data["k"], data["method"]
        if key in reports or (data["seed"], data["packed_sequences"], data["sequence_length"]) != (1234, 500, 2048):
            raise ValueError(f"Unexpected report: {path}")
        fingerprints.add(data["input_ids_sha256"])
        rows = {tuple(r["skipped"]): r for r in data["results"]}
        k = data["k"]
        expected = {m for n in range(k) for m in combinations(range(2, k + 1), n)}
        if set(rows) != expected or len(data["results"]) != len(expected):
            raise ValueError(f"Missing or repeated intervention: {path}")
        for mask, row in rows.items():
            depth = sum(q for j, q in enumerate(data["reach"], 1) if j not in mask)
            change = row["nll"] - rows[()]["nll"]
            if not (isclose(depth, row["retained_depth"]) and isclose(change, row["delta_nll"], abs_tol=1e-10)):
                raise ValueError(f"Inconsistent depth or NLL: {path}, {mask}")
        reports[key] = rows
    if len(fingerprints) != 1 or set(reports) != {(s, k, m) for s, k in BUDGETS for m in GATES}:
        raise ValueError("Expected the eight paper checkpoints on the same packed sequences")
    return reports


def summarize(reports):
    for step, k in BUDGETS:
        for method in GATES:
            rows = reports[step, k, method]
            print(f"\n{method}, K={k}, step={step}, routed depth={rows[()]['retained_depth']:.3f}")
            for tol in TOLERANCES:
                best = min((r for r in rows.values() if r["delta_nll"] <= tol),
                           key=lambda r: (r["retained_depth"], r["nll"]))
                print(f"  tolerance {tol:.3f}   depth {best['retained_depth']:.3f}   disabled {best['skipped']}")
            for mask, r in rows.items():
                lo, hi = r["delta_nll_ci95"]
                print(f"  {str(mask):18s} {r['retained_depth']:.6f}  {r['delta_nll']:+.8f}  [{lo:+.8f}, {hi:+.8f}]")


def plot(reports, path):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#84919a"})
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.92), sharey=True)
    fig.subplots_adjust(left=.095, right=.987, bottom=.19, top=.76, wspace=.10)
    styles = [("#087567", "o", "Pass 2 enabled"), ("#754591", "D", "Pass 2 disabled")]
    for ax, method in zip(axes, GATES):
        ax.set_title(GATES[method], fontsize=9.5, fontweight="bold", pad=7)
        ax.set(xlim=(.90, 3.65), ylim=(-.004, .083), xticks=[1, 1.5, 2, 2.5, 3, 3.5],
               yticks=[0, .02, .04, .06, .08], xlabel=r"Retained depth $d_{\mathrm{keep}}(M)$")
        ax.grid(axis="y", color="#e1e5e8", lw=.65)
        ax.axhline(.005, color="#47596a", lw=.85, ls="--")
        for mask, row in reports[512, 6, method].items():
            color, marker, _ = styles[2 in mask]
            x, y = row["retained_depth"], row["delta_nll"]
            ax.scatter(x, y, s=18, marker=marker, facecolor=color, edgecolor="white", lw=.45, zorder=3)
            if mask in [(2,), (4, 5)]:
                ax.scatter(x, y, marker=marker, s=53, facecolor="none", edgecolor=color, lw=.95, zorder=4)
                ax.annotate(r"$M=\{2\}$" if mask == (2,) else r"$M=\{4,5\}$",
                            (x, y), xytext=(3.54, y + .013), ha="right", color=color, fontsize=8.4,
                            arrowprops=dict(arrowstyle="-", color=color, shrinkB=5, lw=.75))
    axes[0].set_ylabel(r"$\Delta$NLL (nats per token)")
    keys = [Line2D([], [], color=c, marker=m, ls="", ms=5, label=s) for c, m, s in styles]
    keys.append(Line2D([], [], color="#47596a", ls="--", lw=.85, label=r"Tolerance $\eta = 0.005$"))
    fig.legend(handles=keys, ncol=3, loc="upper center", frameon=False, handletextpad=.5)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interventions", type=Path, nargs="?", default=INTERVENTIONS,
                        help="Gate intervention results directory")
    args = parser.parse_args()
    reports = load_reports(args.interventions)
    summarize(reports)
    plot(reports, Path(__file__).parent / "figures" / "effective_depth.pdf")
