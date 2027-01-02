# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers

## Build the manuscript

The manuscript uses the [official ACL pdfLaTeX template](https://github.com/acl-org/acl-style-files/blob/d5adc823ff0f80f98c80405ca0ab66c68e684409/acl_latex.tex). The bundled `acl.sty` and `acl_natbib.bst` match [the upstream revision](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) byte for byte. Compile with a current TeX Live installation including `latexmk`, pdfLaTeX and BibTeX. Run these commands in `paper/`.

| Version | Command | Output |
| --- | --- | --- |
| Anonymous review | `latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex` | [acl_latex.pdf](acl_latex.pdf) |
| Named version | `latexmk -pdf -interaction=nonstopmode -halt-on-error acl_final.tex` | [acl_final.pdf](acl_final.pdf) |

Edit `acl_latex.tex` for both versions. The named entry point `acl_final.tex` supplies the author details and acknowledgments and selects ACL final mode. For an anonymous build, use `acl_latex.tex`, `acl.sty`, `acl_natbib.bst`, `references.bib` and the eleven PDFs in `figures/`. Keep the named source, named PDF and repository history out of anonymous materials.

The main text through the conclusion fits the eight-page long-paper review limit. Limitations follows the conclusion. The unnumbered acknowledgments appear immediately before the references in the named version. Appendices follow the references. After edits, recheck pagination and anonymity against the [ACL guidelines](https://acl-org.github.io/ACLPUB/formatting.html) and [ARR call for papers](https://aclrollingreview.org/cfp).

## Reproduce figures and statistics

The analyses read the [experiment logs](logs/) without rescoring checkpoints. All 29 training configurations have FineWeb and zero-shot scores for seeds 1234, 2345 and 3456. We compute each summary within a run and report the mean and sample standard deviation across the three seeds. Paired differences use matching seeds before aggregation. For pass interventions we select the minimum retained depth within each checkpoint and calculate correlations within each seed before averaging.

| Directory | Contents |
| --- | --- |
| [Training logs](logs/pretrain/) | 87 runs across seeds 1234, 2345 and 3456. Each seed has 15 main and ablation runs, six exit-rule controls, six initialization controls and two K=6 runs comparing fixed 0.01 with globally shared ReZero. All reach step 512, and two runs per seed continue through step 14,161. |
| [Evaluation results](logs/eval/) | 50 files with 87 evaluations at step 512, including the exit-rule and initialization controls for all three seeds, and six evaluations at step 14,161. |
| [Gate interventions](logs/gate_skips/) | 24 checkpoint reports with 288 FineWeb scores covering all subsets of extra passes, including 24 unmodified baselines. Each seed contributes six early checkpoints and two full-budget checkpoints. |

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

- `plot_gate_results.py` generates Figures 1, 2, 4–6, 8 and 9. It aggregates run summaries across the three seeds and plots the step-9,660 loss increase for seed 1234 separately in Figure 8. The printed per-pass diagnostics are in seed order. Each run uses layer medians within each report and then medians over the 43 early reports. Hidden states are sampled on the first microbatch of each interval and gate parameters are recorded at the end.
- `analyze_recursions.py` generates the seed-1234 example in Figure 7 and prints the diagnostics for that seed. The Recursion-specific ReZero interval ending at step 6,380 has no third-pass hidden sample. That interval contributes to the gradient statistics and is excluded from paired update comparisons.
- `plot_effective_depth.py` verifies the shared inputs and all 288 scores, prints the values for Tables 7 and 17, and generates Figure 10 (Section 5.4 and Appendix I). It selects subsets using unrounded NLL changes within each checkpoint. Table 7 expresses changes in thousandths of a nat and Table 17 in nats. Paired bootstrap intervals describe sequence variation for a fixed checkpoint and subset. The tables report variation across training seeds.
- `plot_pass_importance.py` generates Figure 3 and prints the per-pass values, the Pearson and Spearman correlations in Table 8 (Section 5.5), and the sensitivity checks in Appendix F.1. It computes the pooled input–output angle in degrees for each layer using the logged RMS values. It then takes the median across layers and reports both the angle and its product with token reach. Each extra pass contributes one signed NLL change from disabling that pass alone. The script matches each intervention to the training interval ending at that checkpoint for the same seed. It computes correlations separately for the 20 early pairs and four full-budget pairs per seed, then reports means and sample standard deviations across seeds.
- `analyze_strength.py` generates Figure 11 and prints per-seed values, means and sample standard deviations for Tables 2–6, 9–16 and 18–20. It checks the shared FineWeb inputs, zero-shot protocol, budgets and early reach fractions. For Table 11 the four rows of each pass array give raw RMS, applied RMS, relative magnitude (%) and angle (degrees). For Table 14, LM loss averages the final four reports at the chosen budget. Work includes padding over the full training history up to that point.

### Interpreting the strength analysis

Table 9 compares seven direct-exit methods at K=6. The signed and absolute coefficient means weight the final gates by reach over the last reporting interval. Each run contributes the medians of its 43 interval summaries for depth, relative strength and angle. The unit-initialized controls are reported separately in Table 5.

Table 18 pairs the 0.01, 0.20 and 1.00 fixed settings by seed. The script prints paired t intervals and the intersection–union test for whether 0.20 has lower NLL than both endpoints. The tests quantify variation over training seeds on the same test text. Table 19 reports the smaller depths, where the 0.01 and global gate controls were absent.

Table 20 fits the outer three points on each side and a quadratic to all seven method means. The script also fits slopes for each seed and each pair of seeds, and checks how the quadratic changes when full strength is omitted. These fits describe differences across methods with different update rules.

The scripts write PDFs in `figures/` and print the statistics used in the manuscript. They leave the logs, training code and LaTeX source unchanged.

### Use your own seed-1234 results

To generate single-seed figures, run these commands from the repository root. They overwrite the corresponding PDFs in `paper/figures/`. Rerun the commands above with the bundled logs to restore the paper figures. They assume training logs under `results/pretrain/`, intervention reports under `results/gate_skips/`, and the two files `paper_mor_token_fineweb_seed1234.step-512.json` and `paper_mor_token_fineweb_seed1234.step-512.data.json` in the current directory.

```bash
python paper/plot_gate_results.py results/
python paper/analyze_recursions.py results/ .
python paper/plot_effective_depth.py results/gate_skips/ --seed 1234
python paper/plot_pass_importance.py results/ results/gate_skips/ --seed 1234
```
