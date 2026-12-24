"""Reproduce the supplementary depth, gradient and prediction comparisons."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from plot_gate_results import METHODS, layer_summary, save

EARLY = list(range(100, 511, 10)) + [512]
DEPTHS = (3, 4, 6)
LEARNED = ("rezero", "rezero_stage")


def read_rows(archive, method, k):
    name = f"paper_mor_token_k{k}_{method}_seed1234"
    with archive.open(f"pretrain/{name}/training_metrics.jsonl") as stream:
        rows = [r for r in map(json.loads, stream) if "lm_loss" in r and r["step"] >= 100]
    steps = [r["step"] for r in rows]
    if steps != sorted(set(steps)) or steps[:len(EARLY)] != EARLY:
        raise ValueError(f"Missing or repeated intervals in {name}")
    if [r["interval_optimizer_steps"] for r in rows[:len(EARLY)]] != [10] * 42 + [2]:
        raise ValueError(f"Mismatched reporting periods in {name}")
    if any(r["run"] != name or r["method"] != method or r["k"] != k for r in rows):
        raise ValueError(f"Unexpected method or depth in {name}")
    return rows


def routing(rows):
    k = rows[0]["k"]
    f = np.array([[r[f"router/model.layers.1/depth_{j}/exit_fraction"]
                   for j in range(1, k + 1)] for r in rows])
    q = f[:, ::-1].cumsum(axis=1)[:, ::-1]
    np.testing.assert_allclose(q[:, 0], 1)
    imbalance = 1 + (f * np.log(np.where(f > 0, f, 1))).sum(axis=1) / np.log(k)
    g = np.array([r["grad_norm"] for r in rows])
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("Expected positive finite gradient norms")
    return q, imbalance, g


def summarize_early(rows):
    q, imbalance, g = routing(rows)
    # Per interval and pass, layer medians of relative update (%) and angle (degrees).
    measures = np.array([layer_summary(r)[2:] for r in rows])
    depth = q.sum(axis=1)
    if not np.isfinite(measures).all() or (depth <= 1).any():
        raise ValueError("Incomplete early layer samples or no extra visits")
    # Exclude pass one. Compute both per-visit means before taking interval medians.
    total = (measures[:, :, 1:] * q[:, None, 1:]).sum(axis=2)
    u, u_theta = np.median(total, axis=0)
    s, s_theta = np.median(total / (depth[:, None] - 1), axis=0)
    # exp(abs(log G_t - log G_prev)) preserves ranks and ties without
    # subtracting rounded logarithms of individual gradient norms.
    changes = np.maximum(g[1:], g[:-1]) / np.minimum(g[1:], g[:-1])
    return (np.median(depth), s, u, s_theta, u_theta,
            np.median(imbalance), np.median(g), np.quantile(g, .95),
            spearmanr(imbalance, g).statistic, spearmanr(imbalance[1:], changes).statistic)


def fmt_early(stats):
    d, s, u, s_theta, u_theta, i, g, g95, rho, rho_v = stats
    mantissa, exponent = f"{i:.2e}".split("e")
    return (f"{d:.3f} & {s:.2f} & {u:.2f} & {s_theta:.2f} & {u_theta:.2f} & "
            f"\\({mantissa}{{\\times}}10^{{{int(exponent)}}}\\) & "
            f"{g:.3f} & {g95:.3f} & \\({rho:+.3f}\\) & \\({rho_v:+.3f}\\)")


def gradient_figure(full, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.85), sharey=True)
    fig.subplots_adjust(left=.086, right=.98, top=.845, bottom=.23, wspace=.13)
    for ax, method in zip(axes, LEARNED):
        rows = full[method]
        if len(rows) != 1374 or rows[-1]["step"] != 14161:
            raise ValueError(f"Incomplete full run for {method}")
        _, i, g = routing(rows)
        if (i <= 0).any():
            raise ValueError("Logarithmic axis requires strictly positive imbalance")
        rho = spearmanr(i, g).statistic
        large = g > 1
        print(method, "post-512 rho", round(rho, 4), "G>1", large.sum(), "of", len(g))
        for pct in (90, 95, 99):
            cutoff = np.percentile(i, pct)
            tail = i >= cutoff
            print(f"  top {100 - pct}%:", int(tail.sum()), "intervals,",
                  int(large[tail].sum()), "above 1 inside,", int(large[~tail].sum()), "outside")
        regular = np.array([r["interval_optimizer_steps"] == 10 for r in rows])
        regular_tail = regular & (i >= np.percentile(i[regular], 95))
        print("  ten-step intervals:", int(regular.sum()), "rho", round(spearmanr(
            i[regular], g[regular]).statistic, 4), "above 1 in top 5%:", int(large[regular_tail].sum()),
            "of", int(large[regular].sum()))
        cutoff = np.percentile(i, 95)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-10, 1)
        ax.set_ylim(.045, 22)
        if not (ax.get_xlim()[0] < i.min() and i.max() < ax.get_xlim()[1]
                and ax.get_ylim()[0] < g.min() and g.max() < ax.get_ylim()[1]):
            raise ValueError("Unexpected range for the paper figure")
        ax.set_xticks([10.**n for n in range(-10, 1, 2)])
        ax.set_yticks([.1, .3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.45, color="#dce3e6")
        ax.axvspan(cutoff, 1, color="#e6f0f4", zorder=0)
        ax.axvline(cutoff, lw=.85, color="#447888", ls="--")
        ax.axhline(1, lw=.9, color="#8d543c", ls="--")
        ax.scatter(i[~large], g[~large], s=6, edgecolors="none", alpha=.32, color="#135c91")
        ax.scatter(i[large], g[large], s=17, edgecolors="white", linewidths=.35,
                   color="#c04b12", zorder=3)
        ax.set_title(METHODS[method], fontsize=9.2, weight="bold", pad=6)
        ax.text(.035, .961, f"$\\rho_s = {rho:.3f}$", fontsize=8.5, transform=ax.transAxes, va="top")
        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, width=.7, length=3)
        ax.set_xlabel("Exit imbalance (1 − normalized entropy)", fontsize=8.5)
    axes[0].set_ylabel("Global gradient norm", fontsize=9)
    save(fig, output)


def predictions(results, early):
    def unique(suffix):
        matches = [n for n in results.namelist() if n.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one evaluation file ending in {suffix}")
        return json.loads(results.read(matches[0]))

    scores = unique(".step-512.json")
    meta = unique(".step-512.data.json")
    reference = None
    for method in METHODS:
        nll, losses = [], []
        for k in DEPTHS:
            rows = early[method, k]
            run = rows[-1]["run"]
            m = meta[run]
            ident = (m["packed_sequences"], m["sequence_length"], m["input_ids_sha256"])
            if reference is None:
                reference = ident
            if ident != reference or ident[:2] != (500, 2048):
                raise ValueError("Mismatched FineWeb inputs")
            nll.append(scores[run])
            losses.append(np.array([r["lm_loss"] for r in rows]))
        diffs = [nll[1] - nll[0], nll[2] - nll[1], nll[2] - nll[0]]
        delta = losses[2] - losses[0]
        print(METHODS[method], " & ".join(f"{d:+.4f}" for d in diffs),
              "higher training loss", (delta > 0).sum(), "of", len(delta),
              "median delta", f"{np.median(delta):+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    early, full = {}, {}
    print("K method & depth & S (%) & U (%) & S_theta (deg) & U_theta (deg) & I & G & G95 & rho_G & rho_delta")
    with ZipFile(args.logs) as archive:
        for k in DEPTHS:
            for method in METHODS:
                rows = read_rows(archive, method, k)
                early[method, k] = rows[:len(EARLY)]
                print(k, METHODS[method], "&", fmt_early(summarize_early(early[method, k])))
                if k == 3 and method in LEARNED:
                    full[method] = rows[len(EARLY):]
    with ZipFile(args.evaluation) as archive:
        predictions(archive, early)
    dest = Path(__file__).resolve().parent / "figures" / "imbalance_gradients.pdf"
    dest.parent.mkdir(exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42
    gradient_figure(full, dest)


if __name__ == "__main__":
    main()
