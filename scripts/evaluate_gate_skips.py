"""Measure the FineWeb NLL effect of zeroing whole ReZero passes at evaluation time."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
from itertools import combinations, islice
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_fineweb_test as fineweb
from scripts.run_residual_suite import DEFAULT_ABLATION_KS, PAPER_METHODS, PAPER_PRESETS, plan_depth, seed_list
from util.resume import weights_at_step


def skip_sets(k, mode="all", skip=None):
    """Always score the unmodified checkpoint first. Pass numbers start at one."""
    if skip is not None:
        if not skip or len(set(skip)) != len(skip) or not all(2 <= j <= k for j in skip):
            raise ValueError(f"--skip requires distinct passes in 2..{k}")
        return [(), tuple(sorted(skip))]
    return [()] + [s for n in range(1, k) for s in combinations(range(2, k + 1), n)
                   if mode == "all" or n == 1 or (mode == "contiguous" and s[-1] - s[0] + 1 == n)]


@contextmanager
def zero_passes(blocks, skipped):
    """Back up each scalar once, including gates shared across physical layers."""
    saved = {}
    with torch.no_grad():
        for j in skipped:
            if not 2 <= j <= len(blocks):
                raise ValueError(f"Cannot disable pass {j}")
            gates = [p for name, p in blocks[j - 1].named_parameters() if name.endswith(".recursive_gate")]
            if not gates:
                raise ValueError(f"No learned gates on pass {j}")
            saved.update({gate: gate.clone() for gate in gates})
        try:
            for gate in saved:
                gate.zero_()
            yield
        finally:
            for gate, value in saved.items():
                gate.copy_(value)


def summarize(masks, losses, reach):
    # Resample paired sequences, with the same bootstrap draws for every mask.
    nll = losses.mean(axis=1)
    n = losses.shape[1]
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000)
    bounds = np.quantile(draws @ (losses - losses[0]).T / n, [0.025, 0.975], axis=0)
    rows = [dict(skipped=mask, nll=nll[i], delta_nll=nll[i] - nll[0],
                 delta_nll_ci95=bounds[:, i].tolist(),
                 retained_depth=sum(q for j, q in enumerate(reach, 1) if j not in mask))
            for i, mask in enumerate(masks)]
    best = {str(tol): min((row for row in rows if row["delta_nll"] <= tol),
                          key=lambda row: (row["retained_depth"], row["nll"]))
            for tol in (0.001, 0.005, 0.010, 0.020)}
    return dict(reach=reach, routed_depth=sum(reach), results=rows, effective_depth_by_tolerance=best)


@torch.no_grad()
def score_masks(model, samples, size, state, masks):
    router = model.model.layers[1]
    if (model.training or getattr(router, "mor_type", None) != "token" or router.exit_rule != "direct"
            or router.cfg.recursive.sharing != "middle_cycle" or router.cfg.mor.rand_router
            or router.cfg.kv_sharing.enable):
        raise ValueError("Expected a token-choice Middle-Cycle ReZero model with direct exits and no KV sharing")
    blocks = router.block_list
    indices = range(state.process_index, size, state.num_processes)
    if len(samples) != len(indices):
        raise ValueError(f"FineWeb has fewer than {size} packed samples")
    losses = torch.zeros(len(masks), size, device=state.device, dtype=torch.float32)
    counts = [0] * len(blocks)

    # The scorer forwards one packed sequence at a time. With recursion-wise
    # caching each pass's first layer sees exactly the tokens reaching that pass.
    def count(j, inputs):
        counts[j] += inputs[0].shape[1]

    for i, mask in enumerate(masks):
        with zero_passes(blocks, mask), ExitStack() as hooks:
            if not mask:
                for j, block in enumerate(blocks):
                    hooks.enter_context(block[0].register_forward_pre_hook(
                        lambda module, inputs, j=j: count(j, inputs)))
            for idx, sample in zip(indices, samples):
                losses[i, idx] = fineweb.score_sample(model, sample, state.device)
        if state.num_processes > 1:
            torch.distributed.all_reduce(losses[i])
        state.print(f"[{i+1}/{len(masks)}] zeroed={mask} NLL={losses[i].mean().item():.6f}", flush=True)
    counts = torch.tensor(counts, device=state.device, dtype=torch.long)
    if state.num_processes > 1:
        torch.distributed.all_reduce(counts)
    values = losses.cpu().double().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite FineWeb loss")
    if state.is_main_process:
        counts = counts.tolist()
        return summarize(masks, values, [v / counts[0] for v in counts])


def evaluate(run, step, masks, size, state):
    weights = weights_at_step(Path(fineweb.SAVE_DIR, "pretrain", run.directory), step)
    cfg, model, dataset = fineweb.prepare_evaluation(run.directory, state, weights_dir=weights, strict=True)
    k = run.config.recursive.num_recursion
    if (cfg.seed, cfg.recursive.num_recursion, cfg.recursive.residual.mode) != (run.seed, k, run.mode):
        raise ValueError(f"Saved configuration does not match {run.directory}")
    digest = hashlib.sha256()
    prefix = fineweb.fingerprint_prefix(dataset, size, digest)
    samples = list(islice(prefix, state.process_index, size, state.num_processes))
    report = score_masks(model, samples, size, state, masks)
    if state.is_main_process:
        report.update(run=run.directory, seed=run.seed, method=run.mode, k=k, step=step,
                      packed_sequences=size, sequence_length=cfg.max_length, input_ids_sha256=digest.hexdigest())
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=seed_list, default=[1234])
    parser.add_argument("--ablation-ks", type=seed_list, default=DEFAULT_ABLATION_KS)
    parser.add_argument("--steps", type=seed_list, help="Exact saved steps, comma-separated (default 512 plus full K=3)")
    parser.add_argument("--method", choices=PAPER_METHODS, help="Default: both ReZero variants")
    parser.add_argument("--sample-number", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=Path(fineweb.SAVE_DIR, "gate_skips"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-mode", choices=("all", "single", "contiguous"), default="all")
    group.add_argument("--skip", type=seed_list, help="One joint mask, e.g. 4,5")
    args = parser.parse_args()
    if args.sample_number < 1 or any(k not in PAPER_PRESETS for k in args.ablation_ks):
        parser.error("Use a positive sample count and preset depths 2,3,4,6")
    try:
        masks = {k: skip_sets(k, args.skip_mode, args.skip) for k in args.ablation_ks}
    except ValueError as exc:
        parser.error(str(exc))
    tag = args.skip_mode if args.skip is None else "skip-" + "-".join(map(str, sorted(args.skip)))
    state = fineweb.evaluation_state()
    fingerprint = None
    for k in args.ablation_ks:
        runs = plan_depth(PAPER_PRESETS[k], [], args.seeds, None, None, False)
        for step in args.steps or ([512, runs[0].config.num_train_steps] if k == 3 else [512]):
            for run in runs:
                if args.method and run.mode != args.method:
                    continue
                report = evaluate(run, step, masks[k], args.sample_number, state)
                if state.is_main_process:
                    fingerprint = fingerprint or report["input_ids_sha256"]
                    if fingerprint != report["input_ids_sha256"]:
                        raise ValueError("Checkpoints received different packed FineWeb tokens")
                    args.output_dir.mkdir(parents=True, exist_ok=True)
                    path = args.output_dir / f"{run.directory}.step-{step}.{tag}.n{args.sample_number}.json"
                    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
