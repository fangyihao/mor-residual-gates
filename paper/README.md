# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers

## Build the manuscript

The manuscript uses the [official ACL pdfLaTeX template](https://github.com/acl-org/acl-style-files/blob/d5adc823ff0f80f98c80405ca0ab66c68e684409/acl_latex.tex). The bundled `acl.sty` and `acl_natbib.bst` match [the upstream revision](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) byte for byte. Compile with a current TeX Live installation including `latexmk`, pdfLaTeX and BibTeX. Run these commands in `paper/`.

| Version | Command | Output |
| --- | --- | --- |
| Anonymous review | `latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex` | `acl_latex.pdf` |
| Named version | `latexmk -pdf -interaction=nonstopmode -halt-on-error acl_final.tex` | `acl_final.pdf` |

Edit `acl_latex.tex` for both versions. The named entry point `acl_final.tex` supplies the author details and acknowledgments and selects ACL final mode. The old `recursive_residual_gates.tex` entry point forwards to the anonymous review version. For an anonymous build, use `acl_latex.tex`, `acl.sty`, `acl_natbib.bst`, `references.bib` and the ten PDFs in `figures/`. Keep the named entry point and the repository history out of anonymous materials.

The main text through the conclusion fits the eight-page long-paper review limit. Limitations follows the conclusion. The unnumbered acknowledgments appear immediately before the references in the named version. Appendices follow the references. After edits, recheck pagination and anonymity against the [ACL guidelines](https://acl-org.github.io/ACLPUB/formatting.html) and [ARR call for papers](https://aclrollingreview.org/cfp).

The fixed 0.01 and globally shared gate runs are planned. Their unmeasured results and the corresponding statistical estimates remain marked with dashes. N/A denotes missing training measurements for the direct-exit MoR control. Check the status of those comparisons before submission.

## Reproduce figures and statistics

The [logs directory](logs/) contains the seed-1234 results as individual files and ZIP archives. The scripts read the ZIP archives directly. They reproduce the figures and the statistics listed below without model checkpoints or retraining. The original archives omit the training logs of the later exit-rule and initialization controls.

| Browse files | Download | Contents |
| --- | --- | --- |
| [Training logs](logs/mor-residual-gates-train-seed1234/pretrain/) | [ZIP](logs/mor-residual-gates-train-seed1234.zip) | 15 training logs under `pretrain/<run>/`. All runs include step 512. The two full runs continue through step 14,161. |
| [Evaluation results](logs/mor-residual-gates-eval-seed1234/) | [ZIP](logs/mor-residual-gates-eval-seed1234.zip) | Nine evaluation files covering early and full-budget FineWeb scores, evaluation metadata and full-budget downstream results. |
| [Gate interventions](logs/mor-residual-gates-skips-seed1234/gate_skips/) | [ZIP](logs/mor-residual-gates-skips-seed1234.zip) | Eight checkpoint reports with 96 FineWeb scores covering all subsets of extra passes, including each unmodified baseline. |

The extracted [layer-and-recursion-specific ReZero log at K=3](logs/mor-residual-gates-train-seed1234/pretrain/paper_mor_token_k3_rezero_seed1234/) has two parts, split after step 7,000. To recover the original file, run `cat training_metrics.part-*.jsonl > training_metrics.jsonl` in that run's directory. The training ZIP contains the complete file, so the scripts below need no preparation.

Run the following commands from the `paper/` directory.

```bash
python -m pip install numpy matplotlib scipy
python plot_gate_results.py logs/mor-residual-gates-train-seed1234.zip
python analyze_recursions.py logs/mor-residual-gates-train-seed1234.zip logs/mor-residual-gates-eval-seed1234.zip
python plot_effective_depth.py logs/mor-residual-gates-skips-seed1234.zip
python plot_pass_importance.py logs/mor-residual-gates-train-seed1234.zip logs/mor-residual-gates-skips-seed1234.zip
```

- `plot_gate_results.py` generates Figures 1, 2, 4–6, 8 and 9. For Table 11 in Appendix F.3, it prints one line per method, maximum depth K and pass j, including the ungated first pass (65 lines). Each line reports raw and applied RMS, relative update magnitude (%), input–output angle (degrees) and the fraction of tokens reaching the pass (%). The script computes ratios and angles from each layer's pooled RMS values, takes medians across layers within each report, then takes medians over the 43 reports. Reach is the median of the 43 reported fractions.
  - At K = 6, the script compares the layer medians of applied RMS on passes 5 and 6 within each report. It also counts negative shared gates on pass 6 at report ends. Hidden states are sampled on the first microbatch of each interval. Gate parameters are logged at the end.
  - For Table 12 in Appendix F.4, the script prints the final per-pass medians and counts of complete post-512 observations for both full runs. The Recursion-specific ReZero interval ending at step 6,380 has no third-pass hidden sample and is excluded from paired comparisons.
- `analyze_recursions.py` generates Figure 7. It prints depth, relative update and angle statistics (Sections 5.1–5.2, Tables 6 and 9) and gradient diagnostics (Section 5.4 and Appendix G.1, Table 13). It uses all post-512 reports for gradient diagnostics, including the one with a missing hidden sample. It verifies that the early checkpoints used identical packed evaluation inputs.
- `plot_effective_depth.py` checks the paired input fingerprints and all 96 scores, prints the data for Tables 7 and 17, and generates Figure 10 (Section 5.5 and Appendix I). It uses the mean NLL change to select the minimum retained depth for each tolerance. The paired intervals describe each fixed intervention.
- `plot_pass_importance.py` generates Figure 3 and prints the per-pass values, the Pearson and Spearman correlations in Table 8 (Section 5.6), and the sensitivity checks in Appendix F.1. It computes the pooled input–output angle in degrees for each layer using the logged RMS values. It then takes the median across layers and reports both the angle and its product with token reach. Each extra pass contributes one signed NLL change from disabling that pass alone. The script matches it to the training interval ending at the checkpoint and analyzes steps 512 and 14,161 separately.
- Table 9 (Appendix F.2) compares K = 6 models with direct exits. For each of the 43 early intervals, `analyze_recursions.py` multiplies each extra pass’s median angle across layers by the fraction of tokens reaching it. The sum is U_theta. Dividing by mean depth minus one gives S_theta. Table 9 reports the median of the interval values of S_theta in degrees, alongside the depth and update summaries from Table 6. The Exit column in Table 14 covers the final interval alone.

The scripts write PDFs in `figures/` and print the statistics used in the manuscript. They leave the logs, training code and LaTeX source unchanged.

To archive your own seed-1234 intervention reports, run this command from the repository root.

```bash
zip -j mor-residual-gates-skips-seed1234.zip results/gate_skips/paper_mor_token_k*_rezero*_seed1234.step-{512,14161}.all.n500.json
```
