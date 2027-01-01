# MoR comparison

| Source | Method | Seeds | Training tokens | Forward FLOPs (10^18) | FineWeb NLL ↓ | LD | HS | PQ | WG | ARC | MMLU | Avg ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bae et al., Table 3 | MoR (token) | — | 30B (reported) | 16.5 (reported) | 2.9163 | 27.6 | 34.1 | 63.8 | 50.6 | 37.4 | 26.8 | 40.0 |
| Local training | rezero | 1 | 29,697,769,472 | 18.3 (est.) | 2.8679 | 28.0 | 35.3 | 65.9 | 50.5 | 38.8 | 27.2 | 41.0 |
| Local training | rezero_stage | 1 | 29,697,769,472 | 18.2 (est.) | 2.8615 | 27.8 | 35.2 | 65.3 | 52.2 | 39.6 | 27.2 | 41.2 |

Local NLL uses 500 packed sequences. Accuracy is reported in percent. Local entries show the mean and sample standard deviation across available training seeds.

The accompanying JSON records training work, protocol differences and paired seed-level contrasts.

Local forward-only estimate. Two FLOPs per multiply-accumulate for Q/K/V/O, the three MLP projections, causal QK and AV, linear routers and the vocabulary projection. Excludes elementwise operations (including gates), backward passes and checkpoint recomputation.

Table 3 rows: Paired training seeds 1234.

Local harness shot counts observed across tasks: [0]. Per-task counts are in the JSON. The published paper does not enumerate the counts for each task.

[Published reference and evaluation details](https://papers.nips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf)
