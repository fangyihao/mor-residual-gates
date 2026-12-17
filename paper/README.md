# Learning the Strength of Recursive Updates in Token-Choice Mixture-of-Recursions

## Build the manuscript

From the directory containing this file, run

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error recursive_residual_gates.tex
```

All eight vector figures are included. The manuscript builds without the original logs.

## Reproduce figures and statistics

Use the original seed-1234 training ZIP with one `pretrain/<run>/training_metrics.jsonl` per run. All 15 runs need the reporting intervals ending at steps 100, 110, …, 510 and 512. Both full runs must extend to step 14,161. The evaluation ZIP should contain the original `.step-512.json` and `.step-512.data.json` files with the FineWeb scores and evaluation input metadata.

```bash
python -m pip install numpy matplotlib scipy
python plot_gate_results.py /path/to/mor-residual-gates-log-20261208.zip
python analyze_recursions.py /path/to/mor-residual-gates-log-20261208.zip /path/to/mor-residual-gates-eval-20261209.zip
```

- `plot_gate_results.py` generates Figures 1–2 and 4–8. For Table 5 it prints one line per method, maximum depth K and pass j, including the ungated first pass (65 lines). Each line reports raw and applied RMS, relative update magnitude (%), input–output angle (degrees) and the fraction of tokens reaching the pass (%). The script computes ratios and angles from each layer's pooled RMS values, takes medians across layers within each report, then takes medians over the 43 reports. Reach is the median of the 43 reported fractions.
  - At K = 6, the script compares the layer medians of applied RMS on passes 5 and 6 within each report. It also counts negative shared gates on pass 6 at report ends. Hidden states are sampled on the first microbatch of each interval. Gate parameters are logged at the end.
  - For Table 6 in Appendix C, the script prints the final per-pass medians and counts of complete post-512 observations for both full runs. The Recursion-specific ReZero interval ending at step 6,380 has no third-pass hidden sample and is excluded from paired comparisons.
- `analyze_recursions.py` generates Figure 3. It prints depth and update statistics (Section 4.4, Table 4) and gradient diagnostics (Section 4.6 and Appendix D, Table 7). It uses all post-512 reports for gradient diagnostics, including the one with a missing hidden sample. It verifies that the early checkpoints used identical packed evaluation inputs.

The scripts write PDFs in `figures/` and print the statistics used in the manuscript. They leave the logs, training code and LaTeX source unchanged. The original log archives are separate from the source bundle.
