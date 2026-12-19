# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers

## Build the manuscript

From the directory containing this file, run

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error recursive_residual_gates.tex
```

Keep `references.bib` and `mor-unsrtnat.bst` beside `recursive_residual_gates.tex`. The command above runs BibTeX automatically. The bundled style adapts `natbib`’s `unsrtnat` to make reference titles clickable without printing the URLs. All eight vector figures are included. The manuscript builds without the original logs.

The manuscript uses `\nocite{*}` to preserve the original citation numbers in database order. Append new references to the end of `references.bib` and include only works cited in the manuscript.

## Reproduce figures and statistics

Use the original seed-1234 training ZIP with one `pretrain/<run>/training_metrics.jsonl` per run. All 15 runs need the reporting intervals ending at steps 100, 110, …, 510 and 512. Both full runs must extend to step 14,161. The evaluation ZIP should contain the original `.step-512.json` and `.step-512.data.json` files with the FineWeb scores and evaluation input metadata.

```bash
python -m pip install numpy matplotlib scipy
python plot_gate_results.py /path/to/mor-residual-gates-log-20261208.zip
python analyze_recursions.py /path/to/mor-residual-gates-log-20261208.zip /path/to/mor-residual-gates-eval-20261209.zip
```

- `plot_gate_results.py` generates Figures 1–4 and 6–8. For Table 6 in Appendix F.1, it prints one line per method, maximum depth K and pass j, including the ungated first pass (65 lines). Each line reports raw and applied RMS, relative update magnitude (%), input–output angle (degrees) and the fraction of tokens reaching the pass (%). The script computes ratios and angles from each layer's pooled RMS values, takes medians across layers within each report, then takes medians over the 43 reports. Reach is the median of the 43 reported fractions.
  - At K = 6, the script compares the layer medians of applied RMS on passes 5 and 6 within each report. It also counts negative shared gates on pass 6 at report ends. Hidden states are sampled on the first microbatch of each interval. Gate parameters are logged at the end.
  - For Table 7 in Appendix F.2, the script prints the final per-pass medians and counts of complete post-512 observations for both full runs. The Recursion-specific ReZero interval ending at step 6,380 has no third-pass hidden sample and is excluded from paired comparisons.
- `analyze_recursions.py` generates Figure 5. It prints depth and update statistics (Section 5.1, Table 4) and gradient diagnostics (Section 5.4 and Appendix G.1, Table 8). It uses all post-512 reports for gradient diagnostics, including the one with a missing hidden sample. It verifies that the early checkpoints used identical packed evaluation inputs.
- Table 5 brings together the K = 6 early-training results from Tables 3, 4 and 9. It uses the median of the interval mean depths from Table 4. The Exit column in Table 9 covers the final interval alone.

The scripts write PDFs in `figures/` and print the statistics used in the manuscript. They leave the logs, training code and LaTeX source unchanged. The original log archives are separate from the source bundle.
