"""Evaluate recursive update strength on frozen token-choice FineWeb checkpoints."""
import argparse
from contextlib import ExitStack, contextmanager
from copy import copy
import csv
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_fineweb_test as fineweb
from scripts.run_residual_suite import DEFAULT_ABLATION_KS, PAPER_METHODS, PAPER_PRESETS, plan_depth, seed_list
from scripts.strength_stats import CALIBRATION, reference_scale, summarize, test_grid
from util.resume import weights_at_step

METHODS = ("original_mor", "uniform", "power", *PAPER_METHODS)


@contextmanager
def scale_updates(blocks, multiplier):
    """Scale the coefficient inside the decoder's lerp, once per distinct gate."""
    with torch.no_grad(), ExitStack() as stack:
        seen = set()
        if multiplier == 1:
            yield
            return
        for block in list(blocks)[1:]:
            for layer in block:
                owner = getattr(layer, "stage_gate", layer)
                gate = getattr(owner, "recursive_gate", None)
                if isinstance(gate, torch.Tensor):
                    if gate not in seen:
                        seen.add(gate)
                        stack.callback(gate.copy_, gate.clone())
                        gate.mul_(multiplier)
                elif gate is None:  # Native MoR uses unit coefficients and keeps its original exit.
                    layer.recursive_gate = multiplier
                    stack.callback(delattr, layer, "recursive_gate")
                else:
                    stack.callback(setattr, layer, "recursive_gate", gate)
                    layer.recursive_gate = multiplier * gate
        yield


def pack_blocks(dataset, skip, count, size):
    """Start every block at a new document. Never carry a fragment across splits."""
    source = copy(dataset)
    source.global_shuffling = source.local_shuffling = source.continuous = False
    source.buffer_size = source.max_length
    seen = set()

    def documents():
        for doc in dataset.dataset:
            key = hashlib.sha256(doc["text"].encode()).digest()
            if key not in seen:
                seen.add(key)
                yield doc

    source.dataset = documents()

    def take(n):
        digest = hashlib.sha256()
        samples = list(fineweb.fingerprint_prefix(source, n, digest))
        if len(samples) != n:
            raise ValueError("FineWeb exhausted before completing independent blocks")
        return digest.hexdigest(), samples

    if skip:
        take(skip)
    for _ in range(count):
        yield take(size)


def geometry(sums, reach):
    # Pooled squared Frobenius norms of X, Y and Y-X, before exit weighting.
    active = reach > 0
    if not active.any():
        raise ValueError("No extra visits in this block. Increase --block-size.")
    xx, yy, dd = sums[active].transpose(2, 0, 1)
    if np.any(xx <= 0) or np.any(yy <= 0):
        raise ValueError("Undefined input-output angle for a zero norm")
    r = np.median(100 * np.sqrt(dd / xx), axis=1)
    cosine = (xx + yy - dd) / (2 * np.sqrt(xx * yy))
    theta = np.median(np.degrees(np.arccos(cosine.clip(-1, 1))), axis=1)
    return np.average([r, theta], axis=1, weights=reach[active])


@torch.no_grad()
def measure(model, blocks, samples, device, measure_geometry):
    # One unpadded packed sequence per forward. Cache positions identify exactly
    # which tokens reach each extra pass, even when a whole pass is empty.
    routes, moments, targets, losses = [], [], [], []
    reach = np.zeros(len(blocks) - 1, dtype=int)

    def observe(j, layer, module, inputs, kwargs, outputs):
        if layer == 0:
            positions = kwargs["cache_routing"][1]
            routes.append((len(losses), j, positions))
            reach[j] += positions.numel()
        if measure_geometry:
            x, y = inputs[0].float(), outputs[0].float()
            moments.append(torch.stack([z.square().sum() for z in (x, y, y - x)]))

    with ExitStack() as stack:
        for j, block in enumerate(list(blocks)[1:]):
            for layer, module in enumerate(block if measure_geometry else block[:1]):
                stack.enter_context(module.register_forward_hook(partial(observe, j, layer), with_kwargs=True))
        for sample in samples:
            targets.append(int((sample["labels"][1:] != -100).sum()))
            losses.append(fineweb.score_sample(model, sample, device))

    digest = hashlib.sha256()
    for i, j, positions in routes:
        digest.update(np.array([i, j, positions.numel()], dtype="<i8").tobytes())
        digest.update(positions.cpu().numpy().astype("<i8", copy=False).tobytes())
    row = dict(route_id=digest.hexdigest(), tokens=sum(targets),
               loss_sum=float(torch.stack(losses).cpu().double().numpy() @ targets))
    if measure_geometry:
        width = len(blocks[0])
        sums = np.zeros((len(reach), width, 3))
        if moments:
            pooled = torch.stack(moments).cpu().double().numpy().reshape(-1, width, 3)
            for (_, j, _), value in zip(routes, pooled, strict=True):
                sums[j] += value
        row["S_pct"], row["S_theta_deg"] = geometry(sums, reach)
    if not all(np.isfinite(v) for k, v in row.items() if k != "route_id"):
        raise ValueError("Non-finite evaluation statistic")
    return row


def gather(state, obj):
    if state.num_processes == 1:
        return [obj]
    parts = [None] * state.num_processes
    torch.distributed.all_gather_object(parts, obj)
    return parts


def sweep(model, batches, scales, state, test):
    router = model.model.layers[1]
    if (model.training or getattr(router, "mor_type", None) != "token"
            or router.cfg.recursive.sharing != "middle_cycle" or router.cfg.mor.rand_router
            or router.cfg.kv_sharing.enable):
        raise ValueError("Expected deterministic token-choice Middle-Cycle evaluation without KV sharing")
    baseline, rows = {}, []
    for scale in [1.] + [s for s in scales if s != 1]:
        local = []
        with scale_updates(router.block_list, scale):
            for block, samples in batches:
                row = measure(model, router.block_list, samples, state.device, test)
                if baseline.setdefault(block, row["route_id"]) != row["route_id"]:
                    raise ValueError(f"Token routes changed at multiplier {scale}")
                local.append(dict(block=block, multiplier=scale, **row))
        scored = [row for part in gather(state, local) for row in part]
        rows.extend(sorted(scored, key=lambda x: x["block"]))
        nll = sum(r["loss_sum"] for r in scored) / sum(r["tokens"] for r in scored)
        state.print(f"{'Test' if test else 'Calibration'} multiplier={scale:g} NLL={nll:.7f}", flush=True)
    return rows


def evaluate(run, args, state, expected):
    path = weights_at_step(Path(fineweb.SAVE_DIR, "pretrain", run.directory), args.step)
    cfg, model, dataset = fineweb.prepare_evaluation(
        run.directory, state, weights_dir=path, strict=True, native_mor=run.mode == "original_mor")
    k = run.config.recursive.num_recursion
    mode = (cfg.recursive.get("residual") or {}).get("mode", "original_mor")
    if (cfg.seed, cfg.recursive.num_recursion, mode) != (run.seed, k, run.mode):
        raise ValueError(f"Saved configuration does not match {run.directory}")
    n = args.calibration_blocks
    data = list(pack_blocks(dataset, args.skip_samples, n + args.test_blocks, args.block_size))
    ids = [digest for digest, _ in data]
    if len(set(ids)) != len(ids) or any(b != ids for b in gather(state, ids)) or (expected and expected != ids):
        raise ValueError("FineWeb blocks must be distinct and identical across workers and checkpoints")
    key = f"{run.directory}.step-{args.step}"
    prefix = args.output_dir / f"{key}.skip{args.skip_samples}.cal{n}.test{args.test_blocks}.b{args.block_size}"

    def collect(split, batches, scales):
        local = batches[state.process_index::state.num_processes]
        rows = sweep(model, local, scales, state, split == "test")
        if state.is_main_process:
            with open(f"{prefix}.{split}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["checkpoint", *rows[0]])
                writer.writeheader()
                writer.writerows(dict(checkpoint=key, **r) for r in rows)
        return rows

    cal = collect("calibration", data[:n], CALIBRATION)
    center, curve = reference_scale(cal)
    report = dict(checkpoint=key, method=run.mode, seed=run.seed, k=k, step=args.step,
                  exit_rule=model.model.layers[1].exit_rule, calibration=curve,
                  reference=center, boundary=center in (min(CALIBRATION), max(CALIBRATION)))
    if report["boundary"]:
        state.print("Boundary minimum. No two-sided test.")
    else:
        rows = collect("test", data[n:], test_grid(center))
        if state.is_main_process:
            report.update(summarize(rows, center))
    if state.is_main_process:
        Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {prefix}.json", flush=True)
    state.wait_for_everyone()
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=seed_list, default=[1234])
    parser.add_argument("--ablation-ks", type=seed_list, default=DEFAULT_ABLATION_KS)
    parser.add_argument("--method", choices=METHODS, help="Default: all five methods")
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--calibration-blocks", type=int, default=25)
    parser.add_argument("--test-blocks", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=10, help="Packed sequences per independent block")
    parser.add_argument("--skip-samples", type=int, default=500, help="Exclude the previously evaluated prefix")
    parser.add_argument("--output-dir", type=Path, default=Path(fineweb.SAVE_DIR, "strength"))
    args = parser.parse_args()
    if (args.step < 1 or args.skip_samples < 0 or args.block_size < 1 or args.calibration_blocks < 1
            or args.test_blocks < 2 or any(k not in PAPER_PRESETS for k in args.ablation_ks)):
        parser.error("Use a preset K, positive step and block sizes, nonnegative skip and at least two test blocks")
    state = fineweb.evaluation_state()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    ids = None
    for k in args.ablation_ks:
        for run in plan_depth(PAPER_PRESETS[k], [], args.seeds, 512, None, True):
            if args.method is None or run.mode == args.method:
                ids = evaluate(run, args, state, ids)


if __name__ == "__main__":
    main()
