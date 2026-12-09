"""Rebuild both manuscript figures from the training_metrics.jsonl ZIP (seed 1234)."""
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
              ("rezero", "Layer-specific", "#135c91", "-"),
              ("rezero_stage", "Stage-shared", "#b65420", "--")]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.64), sharey=True)
    fig.subplots_adjust(left=.105, right=.972, top=.73, bottom=.23, wspace=.29)
    for k, ax in zip((3, 4, 6), axes):
        def losses(method):
            name = f"pretrain/paper_mor_token_k{k}_{method}_seed1234/training_metrics.jsonl"
            with archive.open(name) as stream:
                return {r["step"]: r["lm_loss"] for r in map(json.loads, stream)
                        if "lm_loss" in r and 100 <= r["step"] <= 512}

        native = losses("original_mor")
        steps = sorted(native)
        ax.axhline(0, lw=.9, color="#273039")
        for method, label, color, style in styles:
            scores = losses(method)
            if scores.keys() != native.keys() or steps[-1] != 512:
                raise ValueError(f"Unmatched training intervals for K={k}, {method}")
            delta = [scores[s] - native[s] for s in steps]
            ax.plot(steps, delta, label=label, color=color, ls=style, lw=1.55)
        ax.set_title(f"$K={k}$", pad=5)
        ax.set_xticks([100, 200, 300, 400, 512])
        ax.set_xlim(100, 512)
        ax.grid(axis="y", color="#e1e5e8", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("LM loss minus native (nats)")
    fig.supxlabel("Optimizer step", fontsize=9, y=.035)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=4)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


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
    loss.plot(x, [r["lm_loss"] for r in layer], color=blue, lw=1.7, label="Layer-specific")
    loss.plot(y, [r["lm_loss"] for r in shared], color=orange, lw=1.2, ls="--", label="Stage-shared")
    loss.set_ylabel("Loss (nats)")
    loss.legend(frameon=False, fontsize=8, loc="upper right")
    peak = next(i for i, r in enumerate(layer) if r["step"] == 9660)
    loss.annotate("Step 9,660", (x[peak], layer[peak]["lm_loss"]), xytext=(1.05, 5.8),
                  fontsize=8, color=blue, arrowprops={"arrowstyle": "->", "color": blue, "lw": .9})
    gates.set_title("B   Stage-shared coefficients", loc="left")
    for stage, color, style in [(2, "#0c7167", "-"), (3, "#76509a", "--")]:
        gates.plot(y, [gate(r, stage) for r in shared], color=color, ls=style, lw=1.65, label=f"Stage {stage}")
    gates.set_ylabel("Gate value")
    gates.set_ylim(-.10, .61)
    gates.legend(frameon=False, fontsize=8, loc="upper left")
    heat.set_title("C   Final signed coefficients by physical block", loc="left", pad=26)
    values = np.array([[gate(layer[-1], j, i) for i in range(10)] + [gate(shared[-1], j)] for j in (2, 3)])
    cmap = LinearSegmentedColormap.from_list("signed", ["#a8491c", "#fffaf4", "#125889"])
    heat.imshow(values, cmap=cmap, vmin=-.62, vmax=.62, aspect="auto")
    heat.set_xticks(range(11), [str(i) for i in range(1, 11)] + ["Shared"])
    heat.set_yticks([0, 1], ["Stage 2", "Stage 3"])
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
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    with ZipFile(args.logs) as archive:
        ablations(archive, dest.with_name("early_training.pdf"))


if __name__ == "__main__":
    main()
