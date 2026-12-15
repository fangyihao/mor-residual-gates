# Learning the Strength of Recursive Updates in Token-Choice Mixture-of-Recursions

## Build the manuscript

Run the following command from the directory containing this file. All seven vector figures are included. Compiling the paper requires no training data.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error recursive_residual_gates.tex
```

## Reproduce the figures and diagnostics

The plotting script uses NumPy and Matplotlib. It expects a ZIP with the original 15 seed-1234 runs, each stored as `pretrain/<run>/training_metrics.jsonl`. Run the following command from this directory with the path to the archive.

```bash
python plot_gate_results.py /path/to/training-logs.zip
```

The script regenerates all seven PDFs in `figures/` and prints the quantitative checks for Table 4, Section 4.5 and Appendix C. It uses the existing detailed training logs. It does not start training or change checkpoints.

- The early comparison uses 43 reporting intervals ending at steps 100, 110, …, 510 and 512. Exit entropy uses the pooled hard assignments in each interval.
- For the new routing and update figure, the script takes a median over the five physical layers at each pass, followed by a median over intervals. The angle is computed from the pooled input, output and displacement second moments.
- Both full trajectories must extend to step 14,161. The script reports missing observations and excludes them from paired comparisons after step 512. The original Recursion-specific ReZero run has no third-pass hidden samples at step 6,380.

Training logs are separate from the LaTeX source bundle.
