"""Rebuild all manuscript figures from the training_metrics.jsonl ZIP (seed 1234)."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def trajectory(archive, method):
    name = f"pretrain/paper_mor_token_k3_{method}_seed1234/training_metrics.jsonl"
    with archive.open(name) as stream:
        rows = [r for r in map(json.loads, stream) if "lm_loss" in r]
    steps = [r["step"] for r in rows]
    tokens = np.cumsum([r["input_tokens"] for r in rows])
    if steps != sorted(set(steps)) or steps[-1] != 14161 or tokens[-1] != 29697769472:
        raise ValueError(f"Expected the complete, ordered full-budget trajectory in {name}")
    return tokens / 1e9, rows


def gate(row, stage, block=None):
    key = f"gate/model.layers.1.block_list.{stage - 1}."
    return row[key + ("0.stage_gate" if block is None else str(block)) + ".recursive_gate"]


def ablations(archive, dest):
    """Compare logged LM losses at the same update and depth, after warmup."""
    styles = [("uniform", "Uniform", "#58636e", ":"),
              ("power", "Power law", "#0c7167", "-."),
              ("rezero", METHODS["rezero"], "#135c91", "-"),
              ("rezero_stage", METHODS["rezero_stage"], "#b65420", "--")]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.96), sharey=True)
    fig.subplots_adjust(left=.105, right=.972, top=.68, bottom=.21, wspace=.29)
    for k, ax in zip((3, 4, 6), axes):
        def losses(method):
            name = f"pretrain/paper_mor_token_k{k}_{method}_seed1234/training_metrics.jsonl"
            with archive.open(name) as stream:
                return {r["step"]: r["lm_loss"] for r in map(json.loads, stream)
                        if "lm_loss" in r and 100 <= r["step"] <= 512}

        baseline = losses("original_mor")
        steps = sorted(baseline)
        ax.axhline(0, lw=.9, color="#273039", label=METHODS["original_mor"])
        for method, label, color, style in styles:
            scores = losses(method)
            if scores.keys() != baseline.keys() or steps[-1] != 512:
                raise ValueError(f"Unmatched training intervals for K={k}, {method}")
            delta = [scores[s] - baseline[s] for s in steps]
            ax.plot(steps, delta, label=label, color=color, ls=style, lw=1.55)
        ax.set_title(f"$K={k}$", pad=5)
        ax.set_xticks([100, 200, 300, 400, 512])
        ax.set_xlim(100, 512)
        ax.grid(axis="y", color="#e1e5e8", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("LM loss difference (nats)")
    fig.supxlabel("Optimizer step", fontsize=9, y=.035)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3,
               columnspacing=1.15, handletextpad=.5, handlelength=1.9)
    save(fig, dest)


METHODS = {"original_mor": "Token-choice MoR", "uniform": "Uniform", "power": "Power law",
           "rezero": "Layer-and-recursion-specific ReZero", "rezero_stage": "Recursion-specific ReZero"}


def short_endpoints(archive):
    rows = {}
    for k in (3, 4, 6):
        for method in METHODS:
            name = f"pretrain/paper_mor_token_k{k}_{method}_seed1234/training_metrics.jsonl"
            with archive.open(name) as stream:
                row = next((r for r in map(json.loads, stream)
                            if r["step"] == 512 and "lm_loss" in r), None)
            if row is None or row["input_tokens"] != 2 * 2097152:
                raise ValueError(f"Expected the interval ending at step 512 in {name}")
            rows[k, method] = row
    return rows


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def cells(ax, values, labels, columns, cmap, limits, fmt, separators=()):
    """Label every measured cell. Unavailable depths stay blank."""
    ax.imshow(values, aspect="auto", cmap=cmap, vmin=limits[0], vmax=limits[1])
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(labels) - 1):
        ax.axhline(i + .5, color="white", lw=5 if i + 1 in separators else 1)
    for j in range(len(columns) - 1):
        ax.axvline(j + .5, color="white", lw=1)
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            rgb = cmap((v - limits[0]) / (limits[1] - limits[0]))[:3]
            ink = "white" if np.dot(rgb, [.2126, .7152, .0722]) < .52 else "#142333"
            ax.text(j, i, format(v, fmt).replace("-", "−"), ha="center", va="center",
                    fontsize=9, color=ink)


def exit_map(rows, dest):
    fig, ax = plt.subplots(figsize=(7.25, 3.75))
    fig.subplots_adjust(left=.436, right=.867, top=.906, bottom=.022)
    values = np.full((15, 6), np.nan)
    for i, ((k, _), row) in enumerate(rows.items()):
        p = [row[f"router/model.layers.1/depth_{j}/exit_fraction"] for j in range(1, k + 1)]
        if not np.isclose(sum(p), 1) or min(p) < 0:
            raise ValueError("Invalid exit fractions")
        values[i, :k] = 100 * np.array(p)
        ax.text(6.39, i, f"{np.dot(p, np.arange(1, k + 1)):.2f}", ha="center", va="center")
    cmap = LinearSegmentedColormap.from_list("exits", ["#f6fbff", "#a6d3e5", "#387bac", "#10365e"])
    cells(ax, values, list(METHODS.values()) * 3, [f"Exit {j}" for j in range(1, 7)],
          cmap, (0, 55), ".1f", (5, 10))
    ax.text(6.39, -.80, "Mean depth", ha="center", va="bottom")
    for i, k in enumerate((3, 4, 6)):
        ax.text(-6.07, i * 5 + 2, f"$K={k}$", ha="center", va="center", fontsize=11)
    save(fig, dest)


def deep_gates(rows, dest):
    stages = range(2, 7)
    matrix = [[gate(rows[6, "rezero"], j, i) for j in stages] for i in range(5)]
    matrix.append([gate(rows[6, "rezero_stage"], j) for j in stages])
    for method in ("uniform", "power"):
        matrix.append([rows[6, method][f"epsilon/stage_{j}"] for j in stages])
    fig, ax = plt.subplots(figsize=(7.25, 2.35))
    fig.subplots_adjust(left=.345, right=.98, top=.85, bottom=.02)
    labels = [f"Layer {i}" for i in range(1, 6)] + [METHODS["rezero_stage"], "Uniform", "Power law"]
    ax.text(-1.22, 2, METHODS["rezero"].replace("-specific", "-\nspecific"), ha="right", va="center")
    cmap = LinearSegmentedColormap.from_list("signed", ["#a8491c", "#fffaf4", "#125889"])
    cells(ax, np.array(matrix), labels, [f"Recursion {j}" for j in stages], cmap, (-.5, .5), ".3f", (5, 6))
    save(fig, dest)


def residual_profiles(layer, shared, dest):
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.15), sharey=True)
    fig.subplots_adjust(left=.085, right=.975, top=.76, bottom=.17, wspace=.14)
    for ax, row, title in zip(axes, (layer[-1], shared[-1]), (METHODS["rezero"], METHODS["rezero_stage"])):
        for stage, color in [(2, "#135c91"), (3, "#b65420")]:
            for field, label, style in [("raw_update_rms", "raw", "--o"), ("update_rms", "applied", "-s")]:
                rms = [row[f"hidden/model.layers.1.block_list.{stage - 1}.{i}/{field}"] for i in range(10)]
                ax.plot(range(1, 11), rms, style, color=color, lw=1.35, ms=4,
                        markerfacecolor="white" if label == "raw" else color, label=f"Recursion {stage}, {label}")
        ax.set_title(title)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Physical layer")
        ax.set_ylim(0, 25)
        ax.grid(axis="y", color="#e1e5e8", lw=.6)
    axes[0].set_ylabel("Residual RMS")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=4,
               columnspacing=1.25, handletextpad=.45)
    save(fig, dest)


def spike_window(layer, shared, dest):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.72))
    fig.subplots_adjust(left=.065, right=.978, top=.71, bottom=.23, wspace=.34)
    series = [("lm_loss", "LM loss (nats)", 1), ("grad_norm", "Gradient norm", 1),
              ("router/model.layers.1/depth_3/exit_fraction", "Exit at depth 3 (%)", 100)]
    for ax, (key, title, scale) in zip(axes, series):
        ax.axvline(9660, lw=.9, ls=":", color="#495865")
        for rows, label, color, style in [(layer, METHODS["rezero"], "#135c91", "-o"),
                                          (shared, METHODS["rezero_stage"], "#b65420", "--s")]:
            window = [r for r in rows if 9600 <= r["step"] <= 9720]
            ax.plot([r["step"] for r in window], [scale * r[key] for r in window],
                    style, lw=1.35, ms=3.3, color=color, label=label)
        ax.set_xticks([9600, 9660, 9720], ["9,600", "9,660", "9,720"])
        ax.set_title(title)
        ax.grid(axis="y", color="#e1e5e8", lw=.6)
    axes[2].set_ylim(30, 36)
    fig.supxlabel("Optimizer step", fontsize=9, y=.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, dest)


def layer_summary(row):
    """Median over physical layers per pass. Leave incomplete passes missing."""
    k = row["k"]
    body = {3: 10, 4: 8, 6: 5}[k]
    keys = [[f"hidden/model.layers.1.block_list.{j}.{i}" for i in range(body)]
            for j in range(k)]

    def rms(field):
        return np.array([[row.get(f"{prefix}/{field}_rms", np.nan) for prefix in stage]
                         for stage in keys])

    x, y, raw, applied = map(rms, ("input", "output", "raw_update", "update"))
    # Polarization for the concatenated samples within each layer call.
    # Compute 1 - cos first to retain precision for small angles.
    with np.errstate(invalid="ignore", divide="ignore"):
        distance = (applied**2 - (y - x)**2) / (2 * x * y)
        angle = np.degrees(np.arccos(np.clip(1 - distance, -1, 1)))
        relative = 100 * applied / x
    return np.median([raw, applied, relative, angle], axis=2)


def full_diagnostics(rows):
    """Print the full-budget table and counts, excluding unobserved passes."""
    post = [r for r in rows if r["step"] > 512]
    stats = np.array([layer_summary(r) for r in post])
    valid = np.isfinite(stats[:, :3, 1:]).all(axis=(1, 2))
    subset = stats[valid]
    print(rows[-1]["method"], "missing steps:", [r["step"] for r, ok in zip(post, valid) if not ok])
    print("Complete observations:", len(subset), "pass 3 < pass 2 (raw, applied, relative):",
          (subset[:, :3, 2] < subset[:, :3, 1]).sum(axis=0))
    print("Final pass medians (raw, applied, relative %, degrees):", stats[-1].T.round(5))


def routing_updates(archive, dest):
    """Summarize the same 43 reporting intervals as the early loss curves."""
    profiles = {}
    for k in (3, 4, 6):
        for method in METHODS:
            name = f"pretrain/paper_mor_token_k{k}_{method}_seed1234/training_metrics.jsonl"
            with archive.open(name) as stream:
                rows = [r for r in map(json.loads, stream) if "lm_loss" in r and 100 <= r["step"] <= 512]
            if [r["step"] for r in rows] != list(range(100, 511, 10)) + [512]:
                raise ValueError(f"Unexpected reporting intervals in {name}")
            branches = [f"router/model.layers.1/depth_{j}" for j in range(1, k + 1)]
            f = np.array([[r[b + "/exit_fraction"] for b in branches] for r in rows])
            q = np.array([[r[b + "/reach_fraction"] for b in branches] for r in rows])
            np.testing.assert_allclose(q, f[:, ::-1].cumsum(axis=1)[:, ::-1], atol=1e-7)
            entropy = -(f * np.log(np.where(f > 0, f, 1))).sum(axis=1) / np.log(k)
            print(k, method, "median normalized exit entropy:", round(np.median(entropy), 6))
            # layer_summary takes the median over layers within each report.
            # Compute the median over reports separately for each metric.
            stats = np.array([layer_summary(r) for r in rows])
            if not np.isfinite(stats).all():
                raise ValueError(f"Missing layer measurements in {name}")
            medians = np.median(stats, axis=0)
            reach = 100 * np.median(q, axis=0)
            for j, (raw, applied, relative, angle) in enumerate(medians.T, start=1):
                print(f"K={k} | pass={j} | {METHODS[method]} | raw={raw:.2f} | "
                      f"applied={applied:.2f} | relative={relative:.2f}% | "
                      f"angle_deg={angle:.2f} | reach={reach[j - 1]:.2f}%")
            if k == 6:
                # Compare layer medians within each report before counting.
                increases = np.count_nonzero(stats[:, 1, 5] > stats[:, 1, 4])
                print(f"{method}: applied RMS larger on pass 6 than pass 5 "
                      f"in {increases}/{len(rows)} reports")
                if method == "rezero_stage":
                    negatives = sum(gate(row, 6, None) < 0 for row in rows)
                    print(f"Negative shared gate on pass 6 at {negatives}/{len(rows)} report ends")
                profiles[method] = np.vstack([reach, medians[[0, 2, 3]]])[:, 1:]
                print("Reach %, proposal, relative %, degrees:", profiles[method].round(5))

    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.76))
    fig.subplots_adjust(left=.08, right=.986, top=.786, bottom=.108, wspace=.22, hspace=.51)
    styles = [("#303843", "-", "s"), ("#775498", ":", "^"), ("#087c69", "-.", "D"),
              ("#135c91", "-", "o"), ("#b65420", "--", "v")]
    titles = ["A   Tokens reaching each pass (%)", "B   Raw update RMS",
              "C   Relative update (%)", "D   Input–output angle (degrees)"]
    for i, (ax, title) in enumerate(zip(axes.flat, titles)):
        for (method, data), (color, style, marker) in zip(profiles.items(), styles):
            ax.plot(range(2, 7), data[i], color=color, ls=style, marker=marker,
                    lw=1.5, ms=4.2, label=METHODS[method])
        ax.set_title(title, loc="left", fontsize=9.5, pad=5)
        ax.set_xticks(range(2, 7))
        ax.set_xlim(1.86, 6.14)
        if i >= 2:
            ax.set_yscale("log")
            ax.set_yticks([.03, .1, .3, 1, 3], [".03", ".1", ".3", "1", "3"])
            ax.set_ylim(.02, 8 if i == 2 else 5)
            ax.minorticks_off()
            ax.set_xlabel("Recursion step")
        elif i == 0:
            ax.set_ylim(0, 90)
            ax.text(3.42, 72, "All four scaling methods", fontsize=8, color="#504653")
        else:
            ax.set_ylim(4, 9.6)
        ax.grid(axis="y", color="#e1e5e8", lw=.6)
        ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", frameon=False,
               ncol=3, columnspacing=1.15, handletextpad=.5, handlelength=1.9)
    save(fig, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    with ZipFile(args.logs) as archive:
        x, layer = trajectory(archive, "rezero")
        y, shared = trajectory(archive, "rezero_stage")

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#243443",
                         "axes.edgecolor": "#84919a", "axes.titleweight": "bold",
                         "axes.titlesize": 10, "axes.titlepad": 8})
    blue, orange = "#135c91", "#b65420"
    fig = plt.figure(figsize=(7.25, 4.22))
    grid = fig.add_gridspec(2, 2, left=.092, right=.977, top=.91, bottom=.063,
                            height_ratios=[2.25, 1], wspace=.26, hspace=.95)
    loss, gates, heat = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    for ax in (loss, gates):
        ax.set_xscale("log")
        ax.set_xlim(.019, 34)
        ax.set_xticks([.03, .1, .3, 1, 3, 10, 30], ["0.03", "0.1", "0.3", "1", "3", "10", "30"])
        ax.set_xlabel("Training tokens (billions, log scale)")
        ax.tick_params(which="minor", bottom=False)
        ax.grid(axis="y", color="#e1e5e8", lw=.6)
        ax.set_axisbelow(True)
    loss.set_title("A   Training language-model loss", loc="left")
    loss.plot(x, [r["lm_loss"] for r in layer], color=blue, lw=1.7, label=METHODS["rezero"])
    loss.plot(y, [r["lm_loss"] for r in shared], color=orange, lw=1.2, ls="--", label=METHODS["rezero_stage"])
    loss.set_ylabel("Loss (nats)")
    loss.legend(frameon=False, fontsize=8, loc="upper right")
    peak = next(i for i, r in enumerate(layer) if r["step"] == 9660)
    loss.annotate("Step 9,660", (x[peak], layer[peak]["lm_loss"]), xytext=(1.05, 5.8),
                  fontsize=8, color=blue, arrowprops={"arrowstyle": "->", "color": blue, "lw": .9})
    gates.set_title("B   Recursion-specific ReZero gates", loc="left")
    for stage, color, style in [(2, "#0c7167", "-"), (3, "#76509a", "--")]:
        gates.plot(y, [gate(r, stage) for r in shared], color=color, ls=style, lw=1.65, label=f"Recursion {stage}")
    gates.set_ylabel("Gate value")
    gates.set_ylim(-.10, .61)
    gates.legend(frameon=False, fontsize=8, loc="upper left")
    heat.set_title("C   Final signed coefficients by physical layer", loc="left", pad=26)
    values = np.array([[gate(layer[-1], j, i) for i in range(10)] + [gate(shared[-1], j)] for j in (2, 3)])
    cmap = LinearSegmentedColormap.from_list("signed", ["#a8491c", "#fffaf4", "#125889"])
    heat.imshow(values, cmap=cmap, vmin=-.62, vmax=.62, aspect="auto")
    heat.set_xticks(range(11), [str(i) for i in range(1, 11)] + ["Shared"])
    heat.set_yticks([0, 1], [r"$j=2$", r"$j=3$"])
    heat.xaxis.tick_top()
    heat.tick_params(length=0, pad=5)
    for edge in heat.spines.values():
        edge.set_visible(False)
    for i in range(10):
        heat.axvline(i + .5, lw=4 if i == 9 else 1, color="white")
    heat.axhline(.5, lw=1, color="white")
    for (i, j), v in np.ndenumerate(values):
        heat.text(j, i, f"{v:.3f}".replace("-", "−"), ha="center", va="center",
                  fontsize=8.4, color="white" if abs(v) >= .39 else "#17212b")
    dest = Path(__file__).resolve().parent / "figures" / "gate_dynamics.pdf"
    dest.parent.mkdir(exist_ok=True)
    save(fig, dest)
    with ZipFile(args.logs) as archive:
        ablations(archive, dest.with_name("early_training.pdf"))
        short = short_endpoints(archive)
        routing_updates(archive, dest.with_name("routing_updates.pdf"))
    full_diagnostics(layer)
    full_diagnostics(shared)
    exit_map(short, dest.with_name("exit_depths.pdf"))
    deep_gates(short, dest.with_name("deep_gates.pdf"))
    residual_profiles(layer, shared, dest.with_name("residual_profiles.pdf"))
    spike_window(layer, shared, dest.with_name("loss_spike.pdf"))


if __name__ == "__main__":
    main()
