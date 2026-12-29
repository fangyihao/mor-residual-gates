"""Fixed-grid, paired analysis of held-out recursive strength interventions."""
import numpy as np


CALIBRATION = [i / 8 for i in range(11)] + [1.5, 2.]
DRAWS = 20_000


def reference_scale(rows):
    curve = {}
    for scale in CALIBRATION:
        part = [r for r in rows if r["multiplier"] == scale]
        curve[scale] = sum(r["loss_sum"] for r in part) / sum(r["tokens"] for r in part)
    return min(curve, key=lambda s: (curve[s], abs(s - 1), s)), curve


def test_grid(center):
    return sorted({0., 1., *(round(center * i / 10, 8) for i in range(4, 17))})


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan), where=y != 0)


def statistics(curve, idx, default):
    """Rows are complete paired curves. Omit the center and off-grid controls from both lines."""
    loss = curve[:, :, 0]
    mid = idx[6]
    result = {"under": loss[:, idx[4]] - loss[:, mid], "over": loss[:, idx[8]] - loss[:, mid],
              "default_gain": loss[:, default] - loss[:, mid]}
    # Remove the common NLL offset before fitting. Otherwise roundoff alone can
    # produce a significant-looking minimum on a perfectly flat curve.
    y = loss[:, idx] - loss[:, mid, None]
    for col, name in enumerate(("S_pct", "S_theta_deg"), 1):
        x = curve[:, idx, col]
        result[name + "_lower_gap"] = x[:, 6] - x[:, 4]
        result[name + "_upper_gap"] = x[:, 8] - x[:, 6]
        for side, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
            dx = x[:, sl] - x[:, sl][:, :1]
            dy = y[:, sl] - y[:, sl][:, :1]
            dx -= dx.mean(1, keepdims=True)
            dy -= dy.mean(1, keepdims=True)
            xx, xy, yy = (a.sum(1) for a in (dx * dx, dx * dy, dy * dy))
            result[f"{name}_slope_{side}"] = ratio(xy, xx)
            result[f"{name}_pearson_{side}"] = ratio(xy, np.sqrt(xx * yy))

        # Quadratic sensitivity check. Center the predictor for numerical stability.
        origin = x.mean(1)
        dx = x - origin[:, None]
        design = np.stack([np.ones_like(dx), dx, dx**2], axis=-1)
        _, b, c = (np.linalg.pinv(design) @ y[..., None])[:, :, 0].T
        noise = 1e3 * np.finfo(float).eps * np.abs(loss).max(1)
        c[np.abs(c) * np.ptp(x, axis=1)**2 <= noise] = 0.
        c[np.linalg.matrix_rank(design) < 3] = np.nan
        result[name + "_quadratic"] = c
        result[name + "_vertex"] = origin - ratio(b, 2 * c)
        result[name + "_endpoint_left"] = b + 2 * c * dx.min(1)
        result[name + "_endpoint_right"] = b + 2 * c * dx.max(1)
    return result


def summarize(rows, center, draws=DRAWS):
    scales = test_grid(center)
    blocks = sorted({r["block"] for r in rows})
    lookup = {(r["block"], r["multiplier"]): r for r in rows}
    if len(rows) != len(lookup) or set(lookup) != {(b, s) for b in blocks for s in scales}:
        raise ValueError("Expected one row per block and multiplier")
    fields = ["loss_sum", "tokens", "S_pct", "S_theta_deg"]
    data = np.array([[[lookup[b, s][v] for v in fields] for s in scales] for b in blocks])
    idx = [scales.index(round(center * i / 10, 8)) for i in range(4, 17)]

    def pooled(batch):
        total = batch[:, :, :, :2].sum(axis=1)
        return np.dstack((total[:, :, 0] / total[:, :, 1], np.median(batch[:, :, :, 2:], axis=1)))

    curve = pooled(data[None])
    point = statistics(curve, idx, scales.index(1.))
    # Resample entire blocks jointly across doses, including both geometry measurements.
    rng = np.random.default_rng(4417)
    boot = []
    for start in range(0, draws, 128):
        chosen = rng.integers(len(blocks), size=(min(128, draws - start), len(blocks)))
        boot.append(statistics(pooled(data[chosen]), idx, scales.index(1.)))
    estimates, p = {}, {}
    for key, (value,) in point.items():
        sample = np.concatenate([r[key] for r in boot])
        if not np.isfinite(value) or not np.isfinite(sample).all():
            estimates[key] = None
            continue
        estimates[key] = dict(value=value, ci95=np.quantile(sample, [.025, .975]).tolist())
        # One-sided centered bootstrap tests. A U requires BOTH signs.
        sign = -1 if key.endswith("_left") else 1
        p[key] = (1 + np.count_nonzero(sign * (sample - value) >= sign * value)) / (draws + 1)
    tests = {}
    for name in ("S_pct", "S_theta_deg"):
        for model in ("slope", "endpoint"):
            pair = [p.get(f"{name}_{model}_{side}") for side in ("left", "right")]
            tests[f"{name}_{model}"] = None if None in pair else max(pair)
    # Three penalties, four ordering checks and four linear slopes per checkpoint.
    primary = [k for k in point if k in ("under", "over", "default_gain") or "_slope_" in k or k.endswith("_gap")]
    adjusted = {k: min(1., p[k] * len(primary)) if k in p else None for k in primary}
    return dict(curve=[dict(multiplier=s, nll=v[0], S_pct=v[1], S_theta_deg=v[2])
                       for s, v in zip(scales, curve[0])],
                estimates=estimates, bootstrap_draws=draws, u_p_unadjusted=tests, directional_p_bonferroni=adjusted)
