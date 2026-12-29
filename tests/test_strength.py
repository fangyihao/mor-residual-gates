"""CPU checks for the evaluation-only strength intervention and statistical tests."""
from types import SimpleNamespace

import pytest
import torch

from evaluate_fineweb_test import score_sample
from lm_dataset.language_modeling_dataset import LanguageModelingDataset
from scripts import evaluate_strength as experiment
from scripts import strength_stats as stats
from scripts.evaluate_strength import pack_blocks, scale_updates, sweep
from test_recursive_residual import gates, tiny_model


@pytest.mark.parametrize("mode", [None, "uniform", "power", "rezero", "rezero_stage"])
def test_strength_preserves_default_and_routes(mode):
    model, _ = tiny_model(mode, router="token", gate_init=.75)
    model.eval()
    router = model.model.layers[1]

    class Depths(torch.nn.Module):
        def forward(self, x):
            return torch.eye(3).repeat(2, 1).unsqueeze(0)

    router.mor_router = Depths()
    samples = [dict(input_ids=x, labels=x, attention_mask=torch.ones_like(x)) for x in torch.arange(12).view(2, 6)]
    state = SimpleNamespace(device="cpu", num_processes=1, print=print)
    baseline = sum(float(score_sample(model, s, "cpu").detach()) * 5 for s in samples)
    exit_rule = router.exit_rule
    with pytest.raises(RuntimeError, match="interrupt"):
        with scale_updates(router.block_list, .5):
            assert not hasattr(router.block_list[0][0], "recursive_gate")
            assert all(g.item() == .375 for g in gates(model))
            raise RuntimeError("interrupt")
    rows = sweep(model, [("block", samples)], [0., 1., 1.5], state, True)
    default, off, amplified = rows
    assert len({r["route_id"] for r in rows}) == 1
    assert default["tokens"] == 10 and default["loss_sum"] == baseline
    assert off["S_pct"] == off["S_theta_deg"] == 0
    assert amplified["S_pct"] > default["S_pct"] > 0
    assert router.exit_rule == exit_rule
    assert all(g.item() == .75 for g in gates(model))
    assert sum(float(score_sample(model, s, "cpu").detach()) * 5 for s in samples) == baseline


def test_disjoint_packing():
    class Tokenizer:
        padding_side, eos_token_id, eos_token = "right", 0, "!"

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(x[0])] * 6 for x in texts]}

    docs = [{"text": str(i) * 4} for i in (1, 2, 2, 3)]
    data = LanguageModelingDataset(docs, Tokenizer(), max_length=4, continuous=False)
    batches = list(pack_blocks(data, 1, 2, 1))
    assert [s[0]["input_ids"].tolist() for _, s in batches] == [[2]*4, [3]*4]
    with pytest.raises(ValueError, match="exhausted"):
        list(pack_blocks(data, 1, 3, 1))


@pytest.mark.parametrize("profile", ["u", "monotone", "flat"])
def test_strength_statistics(profile):
    def loss(s):
        return {"u": 4 + (s - .75)**2, "monotone": 4 + s, "flat": 4}[profile]

    center, _ = stats.reference_scale([dict(multiplier=s, tokens=1, loss_sum=loss(s)) for s in stats.CALIBRATION])
    assert center == {"u": .75, "monotone": 0, "flat": 1}[profile]
    rows = [dict(block=b, multiplier=s, loss_sum=loss(s) + b, tokens=1, S_pct=s, S_theta_deg=2*s)
            for b in range(5) for s in stats.test_grid(.75)]
    report = stats.summarize(rows, .75, draws=100)
    effects = report["estimates"]
    if profile == "u":
        assert effects["S_pct_vertex"]["value"] == pytest.approx(.75)
        assert effects["under"]["value"] == pytest.approx(.15**2)
        assert effects["over"]["value"] == pytest.approx(.15**2)
        assert max(report["u_p_unadjusted"].values()) < .05
    else:
        assert min(report["u_p_unadjusted"].values()) >= .05
        assert effects["S_pct_vertex"] is None
    with pytest.raises(ValueError, match="one row"):
        stats.summarize(rows[:-1], .75, draws=100)

def test_worker_shards_match_serial_sweep(monkeypatch):
    model, _ = tiny_model("rezero_stage", router="token", gate_init=.5)
    model.eval()
    data = [(str(i), [dict(input_ids=x, labels=x, attention_mask=torch.ones_like(x))])
            for i, x in enumerate(torch.arange(36).view(3, 12))]
    state = SimpleNamespace(device="cpu", num_processes=1, print=lambda *a, **kw: None)
    grid = [0., .75, 1.]
    expected = sweep(model, data, grid, state, True)
    remote = sweep(model, data[1::2], grid, state, True)
    state.num_processes = 2
    monkeypatch.setattr(experiment, "gather", lambda state, local: [
        local, [r for r in remote if r["multiplier"] == local[0]["multiplier"]]])
    assert sweep(model, data[::2], grid, state, True) == expected
