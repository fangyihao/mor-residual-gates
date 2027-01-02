"""Paths and training records for the paper analyses."""
import json
from pathlib import Path


SEEDS = (1234, 2345, 3456)
LOGS = Path(__file__).resolve().parent / "logs"
TRAINING = LOGS / "pretrain"
EVALUATION = LOGS / "eval"
INTERVENTIONS = LOGS / "gate_skips"


def training_rows(root, method, k, seed=1234):
    """Read one run in order, using either its complete file or both parts."""
    pretrain = root / "pretrain" if (root / "pretrain").is_dir() else root
    run = pretrain / f"paper_mor_token_k{k}_{method}_seed{seed}"
    full = run / "training_metrics.jsonl"
    # Some checkouts also contain a manually joined copy. Never read both forms.
    if full.is_file():
        files = [full]
    else:
        files = [run / f"training_metrics.part-{i:02}.jsonl" for i in (1, 2)]
        for part in files:
            if not part.is_file():
                raise FileNotFoundError(f"Expected {full} or both log parts. Missing {part.name}")
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if "lm_loss" in row:
                    yield row
