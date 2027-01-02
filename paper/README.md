# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers

## Build the manuscript

The manuscript uses the [official ACL pdfLaTeX template](https://github.com/acl-org/acl-style-files/blob/d5adc823ff0f80f98c80405ca0ab66c68e684409/acl_latex.tex). The bundled `acl.sty` and `acl_natbib.bst` match [the upstream revision](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) byte for byte. Compile with a current TeX Live installation including `latexmk`, pdfLaTeX and BibTeX. Run these commands in `paper/`.

| Version | Command | Output |
| --- | --- | --- |
| Anonymous review | `latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex` | `acl_latex.pdf` |
| Named version | `latexmk -pdf -interaction=nonstopmode -halt-on-error acl_final.tex` | `acl_final.pdf` |

Edit `acl_latex.tex` for both versions. The named entry point `acl_final.tex` supplies the author details and acknowledgments and selects ACL final mode. The old `recursive_residual_gates.tex` entry point forwards to the anonymous review version. For an anonymous build, use `acl_latex.tex`, `acl.sty`, `acl_natbib.bst`, `references.bib` and the eleven PDFs in `figures/`. Keep the named entry point and the repository history out of anonymous materials.

The main text through the conclusion fits the eight-page long-paper review limit. Limitations follows the conclusion. The unnumbered acknowledgments appear immediately before the references in the named version. Appendices follow the references. After edits, recheck pagination and anonymity against the [ACL guidelines](https://acl-org.github.io/ACLPUB/formatting.html) and [ARR call for papers](https://aclrollingreview.org/cfp).

## Reproduce figures and statistics

The analyses read the [experiment logs](logs/) without rescoring checkpoints. The main comparisons use seeds 1234, 2345 and 3456. The pass interventions, associated training trajectories and exit-rule and initialization comparisons use seed 1234, which has complete evaluations for those experiments.

| Directory | Contents |
| --- | --- |
| [Training logs](logs/pretrain/) | 87 runs across seeds 1234, 2345 and 3456. Each seed has 15 main and ablation runs, six exit-rule controls, six initialization controls and two K=6 runs comparing fixed 0.01 with globally shared ReZero. All reach step 512, and two runs per seed continue through step 14,161. |
| [Evaluation results](logs/eval/) | 42 files covering FineWeb and downstream evaluation at steps 512 and 14,161 for seeds 1234, 2345 and 3456. Step 512 also includes the K=6 comparison of fixed 0.01 and globally shared ReZero for all three seeds, plus exit-rule and initialization controls for seed 1234. |
| [Gate interventions](logs/gate_skips/) | Eight checkpoint reports with 96 FineWeb scores covering all subsets of extra passes, including each unmodified baseline. |

For [Layer-and-recursion-specific ReZero at K=3](logs/pretrain/paper_mor_token_k3_rezero_seed1234/), each seed has two files. `training_metrics.part-01.jsonl` covers steps through 7,000 and `training_metrics.part-02.jsonl` continues through step 14,161. The scripts read both parts in order. If a run has a complete `training_metrics.jsonl`, the scripts use that file alone.

Run the following commands from the `paper/` directory.

```bash
python -m pip install numpy matplotlib scipy
python plot_gate_results.py
python analyze_recursions.py
python analyze_strength.py
python plot_effective_depth.py
python plot_pass_importance.py
```

- `plot_gate_results.py` generates Figures 1, 2, 4–6, 8 and 9. For Table 11 in Appendix F.3, it prints one line per method, maximum depth K and pass j, including the ungated first pass (65 lines). Each line reports raw and applied RMS, relative update magnitude (%), input–output angle (degrees) and the fraction of tokens reaching the pass (%). The script computes ratios and angles from each layer's pooled RMS values, takes medians across layers within each report, then takes medians over the 43 reports. Reach is the median of the 43 reported fractions.
  - At K = 6, the script compares the layer medians of applied RMS on passes 5 and 6 within each report. It also counts negative shared gates on pass 6 at report ends. Hidden states are sampled on the first microbatch of each interval. Gate parameters are logged at the end.
  - For Table 12 in Appendix F.4, the script prints the final per-pass medians and counts of complete post-512 observations for both full runs. The Recursion-specific ReZero interval ending at step 6,380 has no third-pass hidden sample and is excluded from paired comparisons.
- `analyze_recursions.py` generates Figure 7. It prints seed-1234 depth, relative update and angle statistics (Sections 5.1–5.2) and gradient diagnostics (Section 5.4 and Appendix G.1, Table 13). It uses all post-512 reports for gradient diagnostics, including the one with a missing hidden sample. It verifies that the early checkpoints used identical packed evaluation inputs.
- `plot_effective_depth.py` checks the paired input fingerprints and all 96 scores, prints the data for Tables 7 and 17, and generates Figure 10 (Section 5.5 and Appendix I). It uses the mean NLL change to select the minimum retained depth for each tolerance. The paired intervals describe each fixed intervention.
- `plot_pass_importance.py` generates Figure 3 and prints the per-pass values, the Pearson and Spearman correlations in Table 8 (Section 5.6), and the sensitivity checks in Appendix F.1. It computes the pooled input–output angle in degrees for each layer using the logged RMS values. It then takes the median across layers and reports both the angle and its product with token reach. Each extra pass contributes one signed NLL change from disabling that pass alone. The script matches it to the training interval ending at the checkpoint and analyzes steps 512 and 14,161 separately.
- `analyze_strength.py` generates Figure 11 and prints the three-seed comparisons for Tables 2, 3, 6, 9, 10 and 18–20. It checks the packed step-512 inputs and the agreement between reported reach and cumulative exit fractions. It computes depth, relative update and angle medians over 43 intervals separately for each run. The signed and absolute gate means use step-512 coefficients weighted by reach in the last interval. Each seed receives equal weight.

### Interpreting the strength analysis

At K=6, Table 9 includes three training logs per method. The full-strength direct-exit control has held-out scores for seed 1234 alone. The three-seed fits use the six other direct-exit methods, with one point per method. Table 20 also checks the slopes separately by seed and with each seed omitted in turn. The script prints a seven-method check for seed 1234.

Table 18 pairs the fixed 0.01 and 0.20 models by training seed. The paired t interval describes variation across seeds on one test set. The full-strength contrast is available for one seed, so the paper gives no joint U-shape p-value. The lower depths lack the 0.01 and global gate controls and appear separately in Table 19.

The scripts write PDFs in `figures/` and print the statistics used in the manuscript. They leave the logs, training code and LaTeX source unchanged.

### Use your own seed-1234 results

To override the input directories, run these commands from the repository root. They assume training logs under `results/pretrain/`, intervention reports under `results/gate_skips/`, and the two files `paper_mor_token_fineweb_seed1234.step-512.json` and `paper_mor_token_fineweb_seed1234.step-512.data.json` in the current directory.

```bash
python paper/plot_gate_results.py results/
python paper/analyze_recursions.py results/ .
python paper/plot_effective_depth.py results/gate_skips/
python paper/plot_pass_importance.py results/ results/gate_skips/
```
