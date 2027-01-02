"""Reproduce the multi-seed comparisons from the paper logs, without rescoring."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, t, ttest_1samp

from analyze_recursions import DEPTHS, EARLY, LEARNED, routing, summarize_early
from experiment_logs import EVALUATION, SEEDS, TRAINING, training_rows
from plot_gate_results import gate, layer_summary, save

BASE = ("original_mor", "uniform", "power", *LEARNED)
CONTROLS = ("full_direct", "rezero_stage_weighted", "rezero_init1", "rezero_stage_init1")
MATCHED = ("fixed_001", "uniform", "power", "rezero_global", *LEARNED, "full_direct")
TASKS = ("LD", "HS", "PQ", "WG", "ARC", "MMLU")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluations():
    """Index each checkpoint once and check the shared evaluation protocol."""
    scores, fingerprints = {}, set()
    for step, suffix in ((512, "step-512"), (14161, "full-step-14161")):
        for path in sorted(EVALUATION.glob(f"*.{suffix}.json")):
            data = read_json(path.with_suffix(".data.json"))
            metrics = read_json(path.with_suffix(".benchmarks.json"))
            for run, loss in read_json(path).items():
                if (step, run) in scores:
                    raise ValueError(f"Duplicate score for {run} at step {step}")
                meta = data[run]
                fingerprints.add((meta["packed_sequences"], meta["sequence_length"], meta["input_ids_sha256"]))
                if set(metrics[run]["n_shot"].values()) != {0}:
                    raise ValueError(f"Expected zero-shot results for {run}")
                m = metrics[run]["metrics"]
                tasks = [m[task] for task in TASKS]
                np.testing.assert_allclose([np.mean(tasks), (m["ARC-E"] + m["ARC-C"]) / 2],
                                           [m["Avg"], m["ARC"]])
                scores[step, run] = [loss, *tasks, np.mean(tasks), m["ARC-E"], m["ARC-C"]]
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


def training_stats(rows):
    work = sum(r["executed_token_layers"] for r in rows) / sum(r["input_tokens"] for r in rows)
    depth = routing(rows[-1:])[0].sum()
    return [np.mean([r["lm_loss"] for r in rows[-4:]]), depth, work]


def early_stats(rows):
    q, _, _ = routing(rows)
    k = rows[-1]["k"]
    measured = [[r[f"router/model.layers.1/depth_{j}/reach_fraction"]
                 for j in range(1, k + 1)] for r in rows]
    np.testing.assert_allclose(q, measured, atol=1e-7)
    depth, strength, total, angle, total_angle, *grad = summarize_early(rows)
    a = coefficients(rows[-1])
    signed, absolute = (np.average(v.mean(axis=1), weights=q[-1, 1:]) for v in (a, abs(a)))
    stats = np.array([layer_summary(r) for r in rows])
    exits = [rows[-1][f"router/model.layers.1/depth_{j}/exit_fraction"] * 100 for j in range(1, k + 1)]
    result = dict(geometry=[depth, signed, absolute, strength, angle, total, total_angle],
                  passes=np.median(stats, axis=0), reach=100 * np.median(q, axis=0), exits=exits,
                  gradients=grad, gates=a)
    if k == 6:
        result["increases"] = np.count_nonzero(stats[:, 1, 5] > stats[:, 1, 4])
        if rows[-1]["method"] == "rezero_stage":
            result["negative"] = sum(gate(r, 6) < 0 for r in rows)
    return result


def full_stats(rows):
    post = [r for r in rows if r["step"] > 512]
    stats = np.array([layer_summary(r) for r in post])
    valid = np.isfinite(stats).all(axis=(1, 2))
    complete = stats[valid]
    _, imbalance, norm = routing(post)
    large = norm > 1
    tail = imbalance >= np.percentile(imbalance, 95)
    print(rows[-1]["run"], "missing samples", [r["step"] for r, ok in zip(post, valid) if not ok])
    return dict(passes=stats[-1], gates=coefficients(rows[-1]),
                counts=[len(complete), *(complete[:, :2, 2] < complete[:, :2, 1]).sum(axis=0)],
                tail=[spearmanr(imbalance, norm).statistic, len(post), tail.sum(),
                      large.sum(), large[tail].sum(), large[~tail].sum()])


def collect():
    """Reduce intervals within runs before stacking equally weighted training seeds."""
    scores = evaluations()
    results = {}
    for k in DEPTHS:
        methods = BASE + CONTROLS + (("fixed_001", "rezero_global") if k == 6 else ())
        for m in methods:
            for seed in SEEDS:
                rows = list(training_rows(TRAINING, m, k, seed))
                run = f"paper_mor_token_k{k}_{m}_seed{seed}"
                expected = [512, 14161] if k == 3 and m in LEARNED else [512]
                steps = [r["step"] for r in rows]
                if (steps != sorted(set(steps)) or steps[-1] != expected[-1]
                        or any(r["run"] != run or r["method"] != m or r["k"] != k or r["seed"] != seed
                               for r in rows)):
                    raise ValueError(f"Unexpected trajectory for {run}")
                for step in expected:
                    history = [r for r in rows if r["step"] <= step]
                    if history[-1]["step"] != step or sum(r["input_tokens"] for r in history) != step * 2097152:
                        raise ValueError(f"Unexpected training budget for {run}")
                    result = dict(eval=scores.pop((step, run)), train=training_stats(history))
                    if step == 14161:
                        result.update(full_stats(history))
                        src = EVALUATION / f"paper_mor_token_fineweb_seed{seed}.full-step-14161.paper.json"
                        row, = [r for r in read_json(src)["local_runs"] if r["method"] == m]
                        result["flops"] = row["forward_work"]["total"] / 1e18
                    elif m in BASE or m in MATCHED:
                        early = [r for r in history if r["step"] >= 100]
                        if ([r["step"] for r in early] != EARLY
                                or [r["interval_optimizer_steps"] for r in early] != [10] * 42 + [2]):
                            raise ValueError(f"Unexpected reporting intervals for {run}")
                        result.update(early_stats(early))
                    bucket = results.setdefault((step, k, m), {})
                    for key, value in result.items():
                        bucket.setdefault(key, []).append(value)
    if scores:
        raise ValueError(f"Unmatched scores: {list(scores)}")
    return {key: {name: np.array(v) for name, v in stats.items()} for key, stats in results.items()}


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
    results = collect()
    np.set_printoptions(precision=7, suppress=True)
    print("eval: NLL,", *TASKS, "mean, ARC-E, ARC-C. train: LM loss, exit depth, work")
    print("geometry: depth, signed, absolute, S, S_theta, U, U_theta. gradients: I, G, G95, rho_G, rho_delta")
    print("passes: raw, applied, relative, angle. counts: complete, raw and applied smaller on pass 3")
    print("tail: rho, reports, top 5%, total above 1, inside, outside")
    for (step, k, m), data in results.items():
        print(step, k, m)
        for key, values in data.items():
            report(key, values)
    for k in DEPTHS:
        loss = {m: d["eval"][:, 0] for (step, depth, m), d in results.items() if depth == k and step == 512}
        for m in BASE[1:] + ("full_direct",):
            report(f"K={k} {m} minus MoR", loss[m] - loss["original_mor"])
        report("Shared gates, direct minus weighted", loss["rezero_stage"] - loss["rezero_stage_weighted"])
        report("Shared minus full, direct", loss["rezero_stage"] - loss["full_direct"])
        report("Shared minus full, weighted", loss["rezero_stage_weighted"] - loss["original_mor"])
        for m in LEARNED:
            report(f"{m} initial 1 minus fixed 1", loss[m + "_init1"] - loss["full_direct"])
            report(f"{m} initial 0 minus 1", loss[m] - loss[m + "_init1"])
    runs = {}
    for m in MATCHED:
        d = results[512, 6, m]
        runs[m] = np.column_stack((d["geometry"][:, :5], d["eval"][:, [0, 7]]))
    check_strength(runs)
    plot_strength(runs)


def report(label, values):
    print(label, "by seed", *SEEDS)
    print(values)
    print("mean", values.mean(axis=0), "sample SD", values.std(axis=0, ddof=1))


def check_strength(runs):
    weak, middle, strong = (runs[m][:, 5] for m in ("fixed_001", "uniform", "full_direct"))
    gamma, learned = runs["rezero_global"][:, [1, 5]].T
    for label, series in (("D_low", weak - middle), ("D_high", strong - middle),
                          ("abs(gamma - .01)", abs(gamma - .01)), ("Global minus .01", learned - weak),
                          ("Layer minus .01", runs["rezero"][:, 5] - weak),
                          ("Recursion minus .01", runs["rezero_stage"][:, 5] - weak)):
        report(label, series)
    p_values = []
    for diff in (weak - middle, strong - middle):
        margin = t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        p_values.append(ttest_1samp(diff, 0, alternative="greater").pvalue)
        print("Paired t interval", diff.mean() - margin, diff.mean() + margin)
    print("One-sided p-values", p_values, "intersection-union p", max(p_values))
    for m in LEARNED:
        signed, absolute = runs[m][:, [1, 2]].T
        report(m + " negative mass (%)", 50 * (1 - signed / absolute))
    print("Predictor: low slope, high slope, left derivative, right derivative, interior minimum")
    for col, name in ((2, "absolute"), (1, "signed"), (3, "S"), (4, "S_theta")):
        points = np.stack([runs[m][:, [col, 5]] for m in MATCHED])
        print(name, "seven method means", shape(points.mean(axis=1)))
        print("Without full strength", shape(points[:-1].mean(axis=1)))
        by_seed, leave_out = [], []
        for i, seed in enumerate(SEEDS):
            by_seed.append(shape(points[:, i]))
            leave_out.append(shape(np.delete(points, i, axis=1).mean(axis=1)))
            print(seed, by_seed[-1], "omit seed", leave_out[-1])
        report("Tail slopes", np.array(by_seed)[:, :2])
        print("Counts with opposite slopes (by seed, leave one out)",
              [sum(1 for lo, hi, *_ in group if lo < 0 < hi) for group in (by_seed, leave_out)])


def plot_strength(runs):
    """Compare fixed settings within seed and the seven method means."""
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#62717a",
                         "axes.titleweight": "bold", "axes.titlesize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.3))
    fig.subplots_adjust(left=.088, bottom=.21, top=.935, right=.983, hspace=.67, wspace=.33)
    for ax in axes.flat:
        ax.set_ylabel("FineWeb NLL")
        ax.grid(axis="y", color="#e1e5e8", lw=.65)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    ax.set_title("A   Fixed coefficients by seed", loc="left")
    for i, (seed, color, marker) in enumerate(zip(SEEDS, ("#135c91", "#0c7167", "#b65420"), "os^")):
        losses = [runs[m][i, 5] for m in ("fixed_001", "uniform", "full_direct")]
        ax.plot([.01, .20, 1.], losses, marker=marker, color=color, lw=1.35, ms=4.5,
                mfc="white", mew=1.2)
        ax.text(1.04, losses[2] + [.025, 0, -.031][i], str(seed), color=color, va="center", fontsize=8)
    ax.set(xticks=[.01, .20, 1.], xticklabels=["0.01", "0.20", "1.00"], xlim=(-.04, 1.25),
           ylim=(3.91, 4.59), xlabel="Coefficient during training")
    styles = [("Fixed 0.01", "o", "#343f4a"), ("Uniform", "s", "#687485"),
              ("Power law", "^", "#0c7167"), ("Global", "P", "#7d4b96"),
              ("Layer & recursion", "D", "#135c91"), ("Recursion", "v", "#b65420"),
              ("Full strength", "X", "#8e3544")]
    for ax, col, title, label in [
        (axes[0, 1], 2, "B   Absolute coefficient", "Reach-weighted mean"),
        (axes[1, 0], 3, "C   Relative update", r"Strength per extra visit $S$ (%)"),
        (axes[1, 1], 4, "D   Input–output angle", r"Angle per extra visit $S_\theta$ (degrees)"),
    ]:
        values = np.array([runs[m][:, [col, 5]] for m in MATCHED])
        x, y = values.mean(axis=1).T
        sx, sy = values.std(axis=1, ddof=1).T
        grid = np.linspace(x.min(), x.max(), 200)
        ax.plot(grid, np.polyval(np.polyfit(x, y, 2), grid), color="#64727e", ls="--", lw=1.15)
        zoom = ax.inset_axes([.175, .61, .40, .37])
        for i, (name, marker, color) in enumerate(styles):
            ax.errorbar(x[i], y[i], xerr=sx[i], yerr=sy[i], fmt=marker, color=color, ms=5.8,
                        mec="white", mew=.55, elinewidth=.85, capsize=2.2, label=name)
            if MATCHED[i] in ("fixed_001", "rezero_global", *LEARNED):
                zoom.plot(x[i], y[i], marker, color=color, ms=5.5, mec="white", mew=.4)
        zoom.set_ylim(4.017, 4.038)
        zoom.tick_params(labelsize=6.5, length=2, pad=1.5)
        zoom.set_yticks([4.02, 4.03])
        zoom.set_xticks({2: [.01, .14], 3: [.1, .8], 4: [.06, .37]}[col])
        zoom.margins(x=.10)
        ax.set_title(title + " by method", loc="left")
        ax.set(ylim=(3.91, 4.59), yticks=[4., 4.2, 4.4], xlabel=label)
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, handletextpad=.15, columnspacing=1.1, fontsize=8.4)
    save(fig, Path(__file__).resolve().parent / "figures" / "strength_comparison.pdf")


if __name__ == "__main__":
    main()
