# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers

## Build the manuscript

From the directory containing this file, run

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error recursive_residual_gates.tex
```

Keep `references.bib` and `mor-unsrtnat.bst` beside `recursive_residual_gates.tex`. The command above runs BibTeX automatically. The bundled style adapts `natbib`’s `unsrtnat` to make reference titles clickable without printing the URLs. All ten vector figures are included. The manuscript builds without the original logs.

The manuscript uses `\nocite{*}` to preserve the original citation numbers in database order. Append new references to the end of `references.bib` and include only works cited in the manuscript.

## Reproduce figures and statistics

The [logs directory](logs/) contains the three original seed-1234 archives. The scripts read them directly. You can reproduce the figures and statistics without downloading model checkpoints or rerunning training.

| Archive | Contents |
| --- | --- |
| [mor-residual-gates-train-seed1234.zip](logs/mor-residual-gates-train-seed1234.zip) | 15 training logs under `pretrain/<run>/training_metrics.jsonl`. All runs include step 512. The two full runs continue through step 14,161. |
| [mor-residual-gates-eval-seed1234.zip](logs/mor-residual-gates-eval-seed1234.zip) | Nine evaluation files covering early and full-budget FineWeb scores, evaluation metadata and full-budget downstream results. |
| [mor-residual-gates-skips-seed1234.zip](logs/mor-residual-gates-skips-seed1234.zip) | Eight checkpoint reports with 96 FineWeb scores covering all subsets of extra passes, including each unmodified baseline. |

Run the following commands from the `paper/` directory.

```bash
python -m pip install numpy matplotlib scipy
python plot_gate_results.py logs/mor-residual-gates-train-seed1234.zip
python analyze_recursions.py logs/mor-residual-gates-train-seed1234.zip logs/mor-residual-gates-eval-seed1234.zip
python plot_effective_depth.py logs/mor-residual-gates-skips-seed1234.zip
python plot_pass_importance.py logs/mor-residual-gates-train-seed1234.zip logs/mor-residual-gates-skips-seed1234.zip
```

- `plot_gate_results.py` generates Figures 1–3 and 6–9. For Table 8 in Appendix F.1, it prints one line per method, maximum depth K and pass j, including the ungated first pass (65 lines). Each line reports raw and applied RMS, relative update magnitude (%), input–output angle (degrees) and the fraction of tokens reaching the pass (%). The script computes ratios and angles from each layer's pooled RMS values, takes medians across layers within each report, then takes medians over the 43 reports. Reach is the median of the 43 reported fractions.
  - At K = 6, the script compares the layer medians of applied RMS on passes 5 and 6 within each report. It also counts negative shared gates on pass 6 at report ends. Hidden states are sampled on the first microbatch of each interval. Gate parameters are logged at the end.
  - For Table 9 in Appendix F.2, the script prints the final per-pass medians and counts of complete post-512 observations for both full runs. The Recursion-specific ReZero interval ending at step 6,380 has no third-pass hidden sample and is excluded from paired comparisons.
- `analyze_recursions.py` generates Figure 4. It prints depth, relative update and angle statistics (Sections 5.1–5.2, Tables 4 and 7) and gradient diagnostics (Section 5.4 and Appendix G.1, Table 10). It uses all post-512 reports for gradient diagnostics, including the one with a missing hidden sample. It verifies that the early checkpoints used identical packed evaluation inputs.
- `plot_effective_depth.py` checks the paired input fingerprints and all 96 scores, prints the data for Tables 5 and 12, and generates Figure 10 (Section 5.5 and Appendix I). It uses the mean NLL change to select the minimum retained depth for each tolerance. The paired intervals describe each fixed intervention.
- `plot_pass_importance.py` generates Figure 5 and prints the per-pass values, the Pearson and Spearman correlations in Table 6 (Section 5.6), and the sensitivity checks in Appendix F.5. It computes the pooled input–output angle in degrees for each layer using the logged RMS values. It then takes the median across layers and reports both the angle and its product with token reach. Each extra pass contributes one signed NLL change from disabling that pass alone. The script matches it to the training interval ending at the checkpoint and analyzes steps 512 and 14,161 separately.
- Table 7 (Section 5.7) brings together the K = 6 early-training results from Tables 3, 4 and 11. For each of the 43 early intervals, `analyze_recursions.py` multiplies each extra pass’s median angle across layers by the fraction of tokens reaching it. The sum is U_theta. Dividing by mean depth minus one gives S_theta. Table 7 reports the median of the interval values of S_theta in degrees, alongside the depth and update summaries from Table 4. The Exit column in Table 11 covers the final interval alone.

The scripts write PDFs in `figures/` and print the statistics used in the manuscript. They leave the logs, training code and LaTeX source unchanged.

To archive your own seed-1234 intervention reports, run this command from the repository root.

```bash
zip -j mor-residual-gates-skips-seed1234.zip results/gate_skips/paper_mor_token_k*_rezero*_seed1234.step-{512,14161}.all.n500.json
```
