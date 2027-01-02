"""Reproduce the effective depth tables and figure across training seeds."""
import argparse
from itertools import combinations
import json
from math import isclose
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiment_logs import INTERVENTIONS, SEEDS

GATES = {"rezero": "Layer-and-recursion-specific ReZero", "rezero_stage": "Recursion-specific ReZero"}
BUDGETS = [(512, 3), (512, 4), (512, 6), (14161, 3)]
TOLERANCES = (0.001, 0.005, 0.010, 0.020)


def optimal(rows, tol):
    """Select a subset within a checkpoint, before averaging over training seeds."""
    return min((r for r in rows.values() if r["delta_nll"] <= tol),
               key=lambda r: (r["retained_depth"], r["nll"]))


def load_reports(directory, seeds=SEEDS):
    reports = {}
    fingerprints = set()
    if (directory / "gate_skips").is_dir():
        directory = directory / "gate_skips"
    for seed in seeds:
        for step, k in BUDGETS:
            for method in GATES:
                run = f"paper_mor_token_k{k}_{method}_seed{seed}"
                path = directory / f"{run}.step-{step}.all.n500.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                key = step, k, method, seed
                if (data["step"], data["k"], data["method"], data["seed"]) != key or (
                        data["run"], data["packed_sequences"], data["sequence_length"]) != (run, 500, 2048):
                    raise ValueError(f"Unexpected report: {path}")
                fingerprints.add(data["input_ids_sha256"])
                rows = {tuple(r["skipped"]): r for r in data["results"]}
                expected = {m for n in range(k) for m in combinations(range(2, k + 1), n)}
                if set(rows) != expected or len(data["results"]) != len(expected):
                    raise ValueError(f"Missing or repeated intervention: {path}")
                reach = data["reach"]
                if (len(reach) != k or reach[0] != 1 or not isclose(sum(reach), data["routed_depth"])
                        or any(not 0 <= y <= x for x, y in zip(reach, reach[1:]))):
                    raise ValueError(f"Unexpected reach: {path}")
                for mask, row in rows.items():
                    depth = sum(q for j, q in enumerate(reach, 1) if j not in mask)
                    change = row["nll"] - rows[()]["nll"]
                    if not (isclose(depth, row["retained_depth"])
                            and isclose(change, row["delta_nll"], abs_tol=1e-10)):
                        raise ValueError(f"Inconsistent depth or NLL: {path}, {mask}")
                saved = data.get("effective_depth_by_tolerance", {})
                for tol in TOLERANCES:
                    if str(tol) in saved and saved[str(tol)] != optimal(rows, tol):
                        raise ValueError(f"Inconsistent minimum at {tol}: {path}")
                reports[key] = rows
    if len(fingerprints) != 1:
        raise ValueError("Expected the same packed sequences across all checkpoints")
    return reports


def msd(values, digits=3):
    values = np.asarray(values)
    result = f"{values.mean():.{digits}f}"
    if len(values) > 1:
        result += f"±{values.std(ddof=1):.{digits}f}"
    return result


def summarize(reports):
    seeds = sorted({key[-1] for key in reports})
    print("Seed order:", seeds, "  Checkpoints:", len(reports),
          "  Scores:", sum(len(rows) for rows in reports.values()))
    early = [(mask, r["delta_nll"]) for (step, _, _, _), rows in reports.items()
             if step == 512 for mask, r in rows.items()]
    for disabled in (False, True):
        costs = [cost for mask, cost in early if (2 in mask) == disabled]
        print("Pass 2 disabled:", disabled, "n:", len(costs), "range:", min(costs), max(costs))
    for step, k in BUDGETS:
        for method in GATES:
            cohort = [reports[step, k, method, seed] for seed in seeds]
            print(f"\n{method}, K={k}, step={step}")
            for tol in TOLERANCES:
                best = [optimal(rows, tol) for rows in cohort]
                print(f"  tolerance {tol:.3f}   depth", msd([b["retained_depth"] for b in best]),
                      "disabled", [b["skipped"] for b in best])
            for mask in cohort[0]:
                depth = [rows[mask]["retained_depth"] for rows in cohort]
                cost = [rows[mask]["delta_nll"] for rows in cohort]
                print(f"  {str(mask):18s} depth {msd(depth)}   delta {msd(cost, 6)}",
                      "nats x 1000", msd(np.array(cost) * 1000, 2))
            tail = tuple(range(3, k + 1))
            for seed, rows in zip(seeds, cohort):
                r = rows[tail]
                print("  Disable after pass 2:", seed, r["delta_nll"], r["delta_nll_ci95"])
            if k == 3:
                print("  Pass 3 reach:", msd([rows[()]["retained_depth"] - rows[3,]["retained_depth"]
                                              for rows in cohort], 4))
                print("  Pass 3 cost with pass 2 disabled:",
                      msd([rows[2, 3]["nll"] - rows[2,]["nll"] for rows in cohort], 5))


def plot(reports, path):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#84919a"})
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.92), sharey=True)
    fig.subplots_adjust(left=.095, right=.987, bottom=.19, top=.76, wspace=.10)
    styles = [("#087567", "o", "Pass 2 enabled"), ("#754591", "D", "Pass 2 disabled")]
    seeds = sorted({key[-1] for key in reports})
    for ax, method in zip(axes, GATES):
        ax.set_title(GATES[method], fontsize=9.5, fontweight="bold", pad=7)
        ax.set(xlim=(.90, 3.65), ylim=(-.004, .083), xticks=[1, 1.5, 2, 2.5, 3, 3.5],
               yticks=[0, .02, .04, .06, .08], xlabel=r"Retained depth $d_{\mathrm{keep}}(M)$")
        ax.grid(axis="y", color="#e1e5e8", lw=.65)
        ax.axhline(.005, color="#47596a", lw=.85, ls="--")
        for seed in seeds:
            for mask, row in reports[512, 6, method, seed].items():
                color, marker, _ = styles[2 in mask]
                x, y = row["retained_depth"], row["delta_nll"]
                ax.scatter(x, y, s=15, marker=marker, facecolor=color, alpha=.75,
                           edgecolor="white", lw=.35, zorder=3)
                if mask in [(2,), (4, 5)]:
                    ax.scatter(x, y, marker=marker, s=48, facecolor="none", edgecolor=color,
                               lw=.9, zorder=4)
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
    parser.add_argument("--seed", type=int, help="Use only this training seed")
    args = parser.parse_args()
    reports = load_reports(args.interventions, SEEDS if args.seed is None else (args.seed,))
    summarize(reports)
    plot(reports, Path(__file__).parent / "figures" / "effective_depth.pdf")
