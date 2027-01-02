"""CPU regression tests using tiny real decoder blocks and deterministic routes."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM as HFLlamaForCausalLM, TrainingArguments

from model.base_model.modeling_llama import LlamaDecoderLayer
from model.mor_model.modeling_llama import MoRLlamaForCausalLM
from model.recursive_model.modeling_llama import LlamaForCausalLM
from model.recursive_residual import stage_scales
from model.sharing_strategy.llama import sharing_strategy
from util.checkpoint import load_model_weights
from util.trainer_pt import MoRTrainer

PRESET = Path(__file__).resolve().parents[1] / "conf/pretrain/recursive_residual.yaml"


def tiny_model(mode="rezero", router="expert", sharing="middle_cycle", k=3, share_kv=False, exit_rule=None,
               gate_init=None, coefficient=0.01):
    cfg = OmegaConf.load(PRESET)
    cfg.precision = "fp32"
    cfg.gradient_accumulation_steps = 1
    cfg.recursive.update(num_recursion=k, sharing=sharing, base_depth=2, initialization="stepwise")
    if mode is None:
        del cfg.recursive.residual
    else:
        cfg.recursive.residual.mode = mode
        if mode == "fixed":
            cfg.recursive.residual.coefficient = coefficient
        if gate_init is not None:
            cfg.recursive.residual.gate_init = gate_init
    cfg.mor.enable = router is not None
    cfg.mor.type = router
    if exit_rule is not None:
        cfg.mor.token.exit_rule = exit_rule
    cfg.mor.capacity = ",".join(str((k - i) / k) for i in range(k))
    cfg.kv_sharing.update(enable=share_kv, num_recursion=k, sharing=sharing)
    torch.manual_seed(2026)
    config = LlamaConfig(
        vocab_size=48, hidden_size=16, intermediate_size=24,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        num_hidden_layers=2 * k + 2 * sharing.startswith("middle"), use_cache=False,
    )
    config._attn_implementation = "eager"
    model_cls = MoRLlamaForCausalLM if router else LlamaForCausalLM
    model, _ = sharing_strategy(cfg, model_cls(config))
    if share_kv:
        model.set_kv_sharing_config(cfg)
    if router:
        getattr(model, "transform_layer_to_mor_" + router)(cfg)
    return model, cfg


def gates(model):
    return [param for name, param in model.named_parameters() if name.endswith(".recursive_gate")]


@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_fixed_schedules(k):
    assert stage_scales("full", k) == [1.0] * (k - 1)
    uniform = stage_scales("uniform", k, 2.5)
    assert uniform == stage_scales("power", k, 2.5, 0)
    for zeta in (0.5, 2.0, 1e5):
        power = stage_scales("power", k, 2.5, zeta)
        assert sum(power) == pytest.approx(2.5 if k > 1 else 0.0)
        if k > 1 and zeta < 10:
            weights = [j ** -zeta for j in range(2, k + 1)]
            assert power == pytest.approx([2.5 * w / sum(weights) for w in weights])
    assert stage_scales("power", k, 0.0) == [0.0] * (k - 1)


@pytest.mark.parametrize("args", [("bad", 2), ("power", 0), ("power", 3, -1), ("power", 3, 1, -1),
                                  ("fixed", 3), ("fixed", 3, 1, 1, float("-inf")), ("fixed", 3, 1, 1, float("nan"))])
def test_invalid_schedule(args):
    with pytest.raises(ValueError):
        stage_scales(*args)


@pytest.mark.parametrize("sharing", ["cycle", "sequence", "middle_cycle", "middle_sequence"])
@pytest.mark.parametrize("mode", ["rezero", "rezero_stage"])
def test_dense_layout_and_checkpoints(mode, sharing, tmp_path):
    model, _ = tiny_model(mode, router=None, sharing=sharing)
    offset = int(sharing.startswith("middle"))
    gates_by_stage = [[], [], []]
    for physical in range(2):
        for stage in range(3):
            pos = stage * 2 + physical if sharing.endswith("cycle") else physical * 3 + stage
            layer = model.model.layers[offset + pos]
            layer_gates = gates(layer) if mode == "rezero_stage" else list(layer.parameters(recurse=False))
            assert len(layer_gates) == int(stage > 0)
            gates_by_stage[stage].extend(layer_gates)
    assert len(gates(model)) == (2 if mode == "rezero_stage" else 4)
    for a, b in gates_by_stage[1:]:
        assert (a is b) == (mode == "rezero_stage")
    for i, gate in enumerate(gates(model)):
        gate.data.fill_(i - 1.5)
    ids = torch.arange(12).view(2, 6)
    model.eval()
    model.save_pretrained(tmp_path)
    loaded = LlamaForCausalLM.from_pretrained(tmp_path, attn_implementation="eager")
    torch.testing.assert_close(loaded(ids).logits, model(ids).logits, rtol=0, atol=0)
    if mode == "rezero_stage":
        assert len(gates(loaded.to("meta"))) == 2


@pytest.mark.parametrize("mode", ["rezero", "rezero_stage", "rezero_global", "fixed"])
def test_k_one_has_no_gate(mode):
    model, _ = tiny_model(mode, router=None, sharing="cycle", k=1)
    assert not gates(model)


@pytest.mark.parametrize("mode", ["full", "uniform", "power", "rezero", "fixed"])
def test_whole_block_equation(mode):
    model, _ = tiny_model(mode, router=None, sharing="sequence")
    torch.manual_seed(543)
    x = torch.randn(2, 6, 16)
    positions = model.model.rotary_emb(x, torch.arange(6)[None])
    scales = stage_scales(mode, 3, coefficient=0.01)
    for i in range(3):
        layer = model.model.layers[i]
        raw = deepcopy(layer)
        if hasattr(raw, "recursive_gate"):
            del raw.recursive_gate
        expected_full = raw(x, position_embeddings=positions)[0]
        values = [-0.75, 0.0, 1.0, 1.5] if mode == "rezero" and i else [1.0 if i == 0 else scales[i - 1]]
        for value in values:
            if mode == "rezero" and i:
                layer.recursive_gate.data.fill_(value)
            actual = layer(x, position_embeddings=positions)[0]
            torch.testing.assert_close(actual, x + value * (expected_full - x))


class FixedDepthRouter(nn.Module):
    """Row zero exits after one pass. Other rows exercise different exit positions."""
    def forward(self, x):
        b, s, _ = x.shape
        depths = torch.arange(s, device=x.device).expand(b, s).clone() % 3
        depths[0] = 0
        return torch.nn.functional.one_hot(depths, num_classes=3).to(x.dtype)


def set_depth_router(model):
    for module in model.modules():
        if getattr(module, "mor_type", None) == "token":
            module.mor_router = FixedDepthRouter()


@pytest.mark.parametrize("mode", ["rezero", "rezero_stage"])
def test_gate_skips_restore_even_on_failure(mode):
    from scripts.evaluate_gate_skips import zero_passes

    model, _ = tiny_model(mode, router="token", k=6, gate_init=-0.25)
    blocks = model.eval().model.layers[1].block_list
    with pytest.raises(RuntimeError, match="interrupted"):
        with zero_passes(blocks, (4, 5)):
            assert not gates(blocks[0])
            for j, block in enumerate(blocks[1:], 2):
                assert all(p.item() == (0 if j in (4, 5) else -0.25) for p in gates(block))
            raise RuntimeError("interrupted")
    assert all(p.item() == -0.25 for p in gates(model))
    with pytest.raises(ValueError), zero_passes(blocks, (2, 1)):
        pass
    assert all(p.item() == -0.25 for p in gates(model))


def test_skip_sets():
    from scripts.evaluate_gate_skips import skip_sets

    assert [len(skip_sets(k)) for k in (3, 4, 6)] == [4, 8, 32]
    assert len(skip_sets(6, "single")) == 6
    assert len(skip_sets(6, "contiguous")) == 16
    assert (2, 4) not in skip_sets(6, "contiguous")
    assert skip_sets(6, skip=[5, 4]) == [(), (4, 5)]
    for bad in ([1], [2, 2], [7]):
        with pytest.raises(ValueError):
            skip_sets(6, skip=bad)


@pytest.mark.parametrize("mode", ["rezero", "rezero_stage"])
def test_paired_skip_nll(mode):
    from types import SimpleNamespace
    from scripts.evaluate_gate_skips import score_masks, skip_sets
    from evaluate_fineweb_test import score_sample

    model, _ = tiny_model(mode, router="token", gate_init=0.75)
    model.eval()
    class Depths(nn.Module):
        def forward(self, x):
            return torch.eye(3, device=x.device).repeat(2, 1).unsqueeze(0)

    model.model.layers[1].mor_router = Depths()
    samples = [dict(input_ids=x, labels=x, attention_mask=torch.ones_like(x)) for x in torch.arange(18).view(3, 6)]
    state = SimpleNamespace(device="cpu", process_index=0, num_processes=1, is_main_process=True, print=print)
    report = score_masks(model, samples, 3, state, skip_sets(3))
    assert report["reach"] == pytest.approx([1, 2/3, 1/3])
    assert report["routed_depth"] == pytest.approx(2)
    base, second, third, both = report["results"]
    assert base["delta_nll_ci95"] == [0, 0]
    assert base["nll"] == pytest.approx(sum(score_sample(model, s, "cpu").item() for s in samples) / 3)
    assert second["delta_nll"] != 0 and third["delta_nll"] != 0
    assert both["retained_depth"] == 1
    for gate in gates(model):
        gate.data.zero_()
    assert both["nll"] == pytest.approx(sum(score_sample(model, s, "cpu").item() for s in samples) / 3)
    assert both["delta_nll"] == pytest.approx(both["nll"] - base["nll"])


@pytest.mark.parametrize("mode", ["full", "rezero_stage"])
def test_token_exit_controls(mode):
    direct, _ = tiny_model(mode, router="token", k=6, exit_rule="direct")
    weighted, _ = tiny_model(mode, router="token", k=6, exit_rule="weighted")
    ids = torch.arange(24).view(3, 8)
    outputs = []
    for model in (direct, weighted):
        layer = model.model.layers[1]
        layer.cfg.mor.token.update(router_func="softmax", alpha=1.0)
        model.activation_checkpointing_enable({"use_reentrant": False})
        def capture(module, args, out):
            outputs.append((args[0].detach(), out.hidden_state.detach()))
        with layer.register_forward_hook(capture):
            model.train()(ids, labels=ids, num_items_in_batch=torch.tensor(21)).loss.backward()
        grad = layer.mor_router.router.weight.grad
        assert (grad is None) == (model is direct)
        if model is weighted:
            assert grad.norm() > 0
        assert len(gates(model)) == (5 if mode == "rezero_stage" else 0)
        assert all(p.grad is not None and p.grad.abs() > 0 for p in gates(model))
    (x, chosen), (original, combined) = outputs
    torch.testing.assert_close(x, original)
    probability = layer.mor_router(x).softmax(-1).amax(-1, keepdim=True)
    torch.testing.assert_close(combined, x + probability * chosen)


def test_invalid_token_exit():
    with pytest.raises(ValueError, match="mor.token.exit_rule"):
        tiny_model(router="token", exit_rule="unknown")


@pytest.mark.parametrize("router", ["expert", "token"])
@pytest.mark.parametrize("sharing", ["cycle", "middle_cycle"])
@pytest.mark.parametrize("share_kv", [False, True])
def test_zero_gates_match_single_pass(router, sharing, share_kv):
    model, _ = tiny_model(router=router, sharing=sharing, share_kv=share_kv)
    one_pass = deepcopy(model)
    layers = one_pass.model.layers
    middle = sharing.startswith("middle")
    wrapper = layers[int(middle)]
    first_pass = wrapper.block if router == "expert" else wrapper.block_list[0]
    one_pass.model.layers = nn.ModuleList(
        ([layers[0]] if middle else []) + list(first_pass) + ([layers[-1]] if middle else [])
    )
    model.eval()
    if router == "token":
        set_depth_router(model)
    ids = torch.arange(24).view(3, 8)
    expected = one_pass.eval()(ids).logits
    actual = model(ids, use_cache=share_kv).logits
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("router", ["expert", "token"])
def test_sparse_routes_match_fixed_ablations(router):
    model, _ = tiny_model(router=router)
    models = [tiny_model(mode, router=router)[0] for mode in ("full", "uniform", "power")]
    ids = torch.arange(24).view(3, 8)
    for candidate in [model] + models:
        candidate.eval()
        if router == "token":
            set_depth_router(candidate)
    for mode, reference in zip(("full", "uniform", "power"), models):
        for gate, scale in zip(gates(model), [s for s in stage_scales(mode, 3) for _ in range(2)]):
            gate.data.fill_(scale)
        torch.testing.assert_close(model(ids).logits, reference(ids).logits)
        assert not gates(reference)


@pytest.mark.parametrize("router", ["expert", "token", None])
@pytest.mark.parametrize("mode", ["rezero", "rezero_stage", "rezero_global", "fixed", "full", "uniform", "power", None])
def test_checkpoint_replays_only_decoder_blocks_and_preserves_gradients(router, mode):
    reference, cfg = tiny_model(mode=mode, router=router)
    cfg.mor.z_loss = True
    reference.get_input_embeddings().weight.requires_grad_(False)
    for module in reference.modules():
        if isinstance(module, LlamaDecoderLayer):
            module.self_attn.attention_dropout = 0.125
    checkpointed = deepcopy(reference)
    checkpointed.activation_checkpointing_enable({"use_reentrant": False})
    ids = torch.arange(24).view(3, 8)
    batch_tokens = torch.tensor(ids.numel() - len(ids))

    def run(model):
        calls = []
        hooks = [
            block.register_forward_pre_hook(lambda mod, args: calls.append(mod))
            for block in model.modules() if isinstance(block, LlamaDecoderLayer)
        ]
        torch.manual_seed(17)
        result = model(ids, labels=ids, num_items_in_batch=batch_tokens)
        forward_count = len(calls)
        forward_calls = Counter(calls)
        loss = result.loss
        if router:
            loss = loss + result.sampling_loss + result.balancing_loss + result.router_z_loss
        loss.backward()
        for hook in hooks:
            hook.remove()
        assert forward_calls
        backward_calls = Counter(calls[forward_count:])
        assert backward_calls == (forward_calls if model.is_activation_checkpointing else Counter())
        assert all(m.training_step == 1 for m in model.modules() if getattr(m, "mor", False))
        return result

    expected, actual = run(reference), run(checkpointed)
    fields = ["logits", "loss"]
    if router:
        fields += ["sampling_loss", "balancing_loss", "balancing_ratio", "router_z_loss"]
    for field in fields:
        torch.testing.assert_close(actual[field], expected[field], atol=0, rtol=0)
    expected_params = dict(reference.named_parameters())
    for name, param in checkpointed.named_parameters():
        torch.testing.assert_close(param.grad, expected_params[name].grad, atol=0, rtol=0, msg=name)


@pytest.mark.parametrize("router", ["expert", "token", None])
def test_checkpointing_cache_is_training_only(router):
    model, _ = tiny_model(router=router)
    model.activation_checkpointing_enable({"use_reentrant": False})
    ids = torch.arange(8).view(1, -1)
    with torch.no_grad():
        prefix = model.eval()(ids, use_cache=True)
        suffix = model(ids[:, :1], past_key_values=prefix.past_key_values, use_cache=True)
    assert suffix.past_key_values.get_seq_length() == 9
    model.train()
    with pytest.raises(ValueError, match="past_key_values"):
        model(ids, past_key_values=suffix.past_key_values)
    assert suffix.past_key_values.get_seq_length() == 9
    result = model(ids, use_cache=True, num_items_in_batch=torch.tensor(7))
    assert result.past_key_values is None


@pytest.mark.parametrize("mode", ["rezero", "rezero_stage"])
def test_unit_gates_start_at_full_strength(mode):
    model, _ = tiny_model(mode, router="token", gate_init=1.0)
    full, _ = tiny_model("full", router="token")
    ids = torch.arange(24).view(3, 8)
    for candidate in (model, full):
        set_depth_router(candidate)
    torch.testing.assert_close(model.eval()(ids).logits, full.eval()(ids).logits)


@pytest.mark.parametrize("router", ["expert", "token"])
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("sharing", ["middle_cycle", "sequence"])
@pytest.mark.parametrize("mode", ["rezero", "rezero_stage", "rezero_global"])
@pytest.mark.parametrize("gate_init", [None, 1.0])
def test_gate_gradients_groups_and_reload(mode, router, checkpointing, sharing, gate_init, tmp_path):
    model, cfg = tiny_model(mode, router=router, sharing=sharing, gate_init=gate_init)
    if checkpointing:
        model.activation_checkpointing_enable({"use_reentrant": False})
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, weight_decay=0.1, report_to=[])
    trainer = MoRTrainer(model=model, cfg=cfg, args=args)
    optimizer = trainer.create_optimizer()
    gate_group, = [group for group in optimizer.param_groups if group.get("name") == "recursive_gates"]
    assert gate_group["weight_decay"] == 0
    assert len(gate_group["params"]) == {"rezero": 4, "rezero_stage": 2, "rezero_global": 1}[mode]
    assert {id(p) for p in gate_group["params"]} == {id(p) for p in gates(model)}
    initial = 0.0 if gate_init is None else gate_init
    assert all(p.ndim == 0 and p.item() == initial for p in gates(model))
    ids = torch.arange(24).view(3, 8)
    result = model(ids, labels=ids, num_items_in_batch=torch.tensor(ids.numel() - len(ids)))
    (result.loss + result.sampling_loss + result.balancing_loss).backward()
    assert all(p.grad is not None and p.grad.abs() > 0 for p in gates(model))
    optimizer.step()
    assert all(p.item() != initial for p in gates(model))
    assert all(m.training_step == 1 for m in model.modules() if getattr(m, "mor", False))
    model.save_pretrained(tmp_path)
    reloaded, _ = tiny_model(mode, router=router, sharing=sharing)
    load_model_weights(reloaded, tmp_path)
    native_reload = MoRLlamaForCausalLM.from_pretrained(tmp_path, attn_implementation="eager")
    assert sum(p.numel() for p in native_reload.parameters()) == sum(p.numel() for p in model.parameters())
    torch.testing.assert_close(native_reload.eval()(ids).logits, model.eval()(ids).logits, atol=0, rtol=0)
    torch.testing.assert_close(reloaded.eval()(ids).logits, model.eval()(ids).logits, atol=0, rtol=0)


@pytest.mark.parametrize("k,coefficient", [(3, 0.01), (4, 0.01), (6, 0.01), (6, -0.01), (6, -0.1)])
def test_global_and_fixed_with_token_choice(k, coefficient):
    shared, _ = tiny_model("rezero_global", router="token", k=k, exit_rule="direct")
    fixed, _ = tiny_model("fixed", router="token", k=k, exit_rule="direct", coefficient=coefficient)
    gate, = gates(shared)
    assert gate.item() == 0.0
    assert not gates(fixed)
    for model, expected in [(shared, gate), (fixed, coefficient)]:
        layers = [layer for layer in model.modules() if isinstance(layer, LlamaDecoderLayer)]
        assert len(layers) == 2 * k + 2
        for i, layer in enumerate(layers):
            if i < 3 or i == len(layers) - 1:  # Outer layers and first pass
                assert not hasattr(layer, "stage_gate") and not hasattr(layer, "recursive_gate")
            elif model is shared:
                assert layer.stage_gate["recursive_gate"] is expected
            else:
                assert layer.recursive_gate == expected
    with torch.no_grad():
        gate.fill_(coefficient)
        ids = torch.arange(24).view(3, 8)
        torch.testing.assert_close(shared.eval()(ids).logits, fixed.eval()(ids).logits)


@pytest.mark.parametrize("router", ["expert", "token"])
@pytest.mark.parametrize("mode,values", [("rezero_stage", [-0.5, 1.25]), ("rezero_global", [-0.5])])
def test_shared_gate_gradient_sums_physical_layer_gradients(router, mode, values):
    shared, _ = tiny_model(mode, router=router, sharing="sequence")
    separate, _ = tiny_model("rezero", router=router, sharing="sequence")
    gradients = {}
    with torch.no_grad():
        for gate, value in zip(gates(shared), values, strict=True):
            gate.fill_(value)
            gradients[gate] = []
        separate_params = dict(separate.named_parameters())
        for name, gate in shared.named_parameters(remove_duplicate=False):
            if name.endswith(".stage_gate.recursive_gate"):
                independent = separate_params[name.replace(".stage_gate.recursive_gate", ".recursive_gate")]
                independent.copy_(gate)
                gradients[gate].append(independent)
    ids = torch.arange(24).view(3, 8)
    outputs = [m(ids, labels=ids, num_items_in_batch=torch.tensor(21)) for m in (shared, separate)]
    torch.testing.assert_close(outputs[0].logits, outputs[1].logits, atol=0, rtol=0)
    for output in outputs:
        (output.loss + output.sampling_loss + output.balancing_loss).backward()
    for gate, independent in gradients.items():
        assert len(independent) == (4 if mode == "rezero_global" else 2)
        reference = sum(p.grad for p in independent if p.grad is not None)
        torch.testing.assert_close(gate.grad, reference)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_executed_token_layers_per_training_interval(tmp_path, checkpointing):
    model, cfg = tiny_model("rezero_stage", router="expert")
    cfg.track_token_layers = True
    cfg.plot_states = True
    cfg.name = "stage_shared_test"
    ids = torch.arange(6)
    args = TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, per_device_train_batch_size=2, gradient_accumulation_steps=2,
        max_steps=3, logging_steps=2, save_strategy="no", report_to=[], activation_checkpointing=checkpointing,
    )
    trainer = MoRTrainer(model=model, cfg=cfg, args=args, train_dataset=[{"input_ids": ids, "labels": ids}] * 12)
    trainer.train()
    rows = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert len(rows) == 2
    for row, examples in zip(rows, [8, 4], strict=True):
        assert row["input_tokens"] == examples * 6
        # Two middle layers see 6, 4 and 2 tokens each. Both bookends see all 6.
        assert row["executed_token_layers"] == examples * (2 * (6 + 4 + 2) + 2 * 6)
        assert row["executed_causal_pairs"] == examples * (2 * (21 + 10 + 3) + 2 * 21)

        assert row["loss"] == pytest.approx(row["lm_loss"] + row["weighted_aux_loss"], abs=1e-4)
        assert [row[f"depth/{j}/fraction"] for j in (1, 2, 3)] == pytest.approx([1/3] * 3)
        assert len([key for key in row if key.startswith("gate/")]) == 2
        assert len([key for key in row if key.startswith("gate_grad/")]) == 2
        assert any(key.startswith("hidden/") and value > 0 for key, value in row.items())
        assert row["optimizer/recursive_gates/weight_decay"] == 0
    # The first sample precedes any optimizer update. An extra stage can have a
    # nonzero raw residual while its zero-initialized gate writes back exactly zero.
    assert rows[0]["hidden/model.layers.2.block.0/raw_update_rms"] > 0
    assert rows[0]["hidden/model.layers.2.block.0/update_rms"] == 0
    assert rows[0]["router/model.layers.2/writeback_rms"] == 0
    assert rows[-1]["cumulative_input_tokens"] == 72
    path = tmp_path / "training_metrics.jsonl"
    def records():
        return [json.loads(line) for line in path.read_text().splitlines()]
    original = records()
    assert [r["step"] for r in original if r["event"] == "train"] == [2, 3]
    assert all(r["k"] == 3 and r["method"] == "rezero_stage" for r in original)
    with path.open("a") as f:
        f.write('{"partial":')
    trainer.plot.on_train_begin(args, trainer.state, trainer.control)
    assert records() == original
    assert not (tmp_path / "training.log").exists()


@pytest.mark.parametrize("mode,detailed", [("rezero", True), ("rezero", False), ("rezero_global", True), ("fixed", True)])
def test_token_choice_log_per_layer(tmp_path, mode, detailed):
    model, cfg = tiny_model(mode=mode, router="token", sharing="sequence")
    cfg.plot_states = detailed
    set_depth_router(model)
    # Two independent routers: layer 0 always chooses depth 3 during warmup.
    model.model.layers[0].bal_warmup_step = 100
    ids = torch.arange(6)
    example = {"input_ids": ids, "labels": ids, "attention_mask": torch.tensor([1, 1, 1, 1, 0, 0])}
    args = TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, per_device_train_batch_size=2, gradient_accumulation_steps=2,
        max_steps=2, logging_steps=2, save_strategy="no", report_to=[], activation_checkpointing=True,
    )
    trainer = MoRTrainer(model=model, cfg=cfg, args=args, train_dataset=[example] * 8)
    trainer.train()
    records = [json.loads(line) for line in (tmp_path / "training_metrics.jsonl").read_text().splitlines()]
    row, = [entry for entry in records if entry["event"] == "train"]
    assert row["step"] == 2
    assert "loss" in row
    if mode == "rezero_global":
        assert sum(key.startswith("gate/") for key in row) == 1
        assert sum(key.startswith("gate_grad/") for key in row) == 1
    if mode == "fixed":
        assert not any(key.startswith("gate/") for key in row)
        assert {key: row[key] for key in row if key.startswith("epsilon/")} == {
            "epsilon/stage_2": 0.01, "epsilon/stage_3": 0.01}
    assert not (tmp_path / "training.log").exists()
    for layer, exits in enumerate(([0, 0, 32], [24, 4, 4])):
        for j, count in enumerate(exits, 1):
            prefix = f"router/model.layers.{layer}/depth_{j}"
            assert row[f"{prefix}/exit_tokens"] == count
            assert row[f"{prefix}/exit_fraction"] == count / 32
            assert row[f"{prefix}/reach_tokens"] == sum(exits[j - 1:])
            assert row[f"{prefix}/reach_fraction"] == sum(exits[j - 1:]) / 32

@pytest.mark.parametrize("router", ["expert", "token"])
@pytest.mark.parametrize("sharing", ["sequence", "middle_sequence", "cycle", "middle_cycle"])
@pytest.mark.parametrize("share_kv", [False, True])
@pytest.mark.parametrize("mode", ["rezero", "rezero_stage"])
def test_preserves_entire_pretrained_model(mode, router, sharing, share_kv, tmp_path):
    cfg = OmegaConf.load(PRESET)
    cfg.recursive.residual.mode = mode
    cfg.recursive.sharing = sharing
    cfg.mor.type = router
    cfg.mor.capacity = "1,0.6,0.3"
    cfg.kv_sharing.update(enable=share_kv, sharing=sharing, num_recursion=3)
    cfg.precision = "fp32"
    torch.manual_seed(39)
    config = LlamaConfig(vocab_size=48, num_hidden_layers=4, hidden_size=12, intermediate_size=24,
                         num_attention_heads=3, num_key_value_heads=1, max_position_embeddings=32)
    config._attn_implementation = "eager"
    dense = HFLlamaForCausalLM(config).eval()
    dense.save_pretrained(tmp_path)
    model = MoRLlamaForCausalLM.from_pretrained(tmp_path, attn_implementation="eager")
    model, _ = sharing_strategy(cfg, model)
    physical_depth = 4 - 2 * sharing.startswith("middle")
    assert len(model.model.layers) == 4 + 2 * physical_depth
    assert len({id(layer.mlp.up_proj.weight) for layer in model.model.layers}) == 4
    if share_kv:
        model.set_kv_sharing_config(cfg)
    getattr(model, "transform_layer_to_mor_" + router)(cfg)
    assert len(gates(model)) == (2 if mode == "rezero_stage" else 2 * physical_depth)
    if router == "token":
        set_depth_router(model)
    ids = torch.arange(24).view(3, 8)
    torch.testing.assert_close(model.eval()(ids, use_cache=share_kv).logits,
                               dense(ids, use_cache=False).logits, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("router", ["token", "expert"])
@torch.no_grad()
def test_cached_sparse_decode_matches_individual_rows(backend, router):
    model, _ = tiny_model(router=router, sharing="sequence")
    model.eval().set_attn_implementation(backend)
    for gate in gates(model):
        gate.fill_(0.7)
    sequences = torch.tensor([[1, 4, 3, 2, 18, 22], [3, 2, 9, 8, 14, 6], [8, 11, 6, 1, 7, 20]])

    def decode(tokens):
        out = model(tokens[:, :4], use_cache=True)
        torch.testing.assert_close(out.logits, model(tokens[:, :4], use_cache=False).logits,
                                   atol=2e-6, rtol=1e-5)
        logits = []
        for pos in range(4, 6):
            out = model(tokens[:, pos:pos + 1], past_key_values=out.past_key_values, use_cache=True)
            logits.append(out.logits)
            if router == "token":
                # Token-choice decisions depend only on each token's causal hidden state.
                reference = model(tokens[:, :pos + 1], use_cache=False).logits[:, -1:]
                torch.testing.assert_close(out.logits, reference, atol=2e-6, rtol=1e-5)
        return torch.cat(logits, dim=1)

    batched = decode(sequences)
    individual = torch.cat([decode(row[None]) for row in sequences])
    torch.testing.assert_close(batched, individual, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_formats_and_shards(tmp_path, legacy):
    source, _ = tiny_model(router="token")
    with torch.no_grad():
        for gate in gates(source):
            gate.fill_(-1.25)
    if legacy:
        torch.save(source.state_dict(), tmp_path / "pytorch_model.bin")
    else:
        source.save_pretrained(tmp_path, max_shard_size="4KB")
        assert (tmp_path / "model.safetensors.index.json").is_file()
    target, _ = tiny_model(router="token")
    load_model_weights(target, tmp_path)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value, atol=0, rtol=0)


@pytest.mark.parametrize("mode", [None, "rezero", "rezero_stage"])
@pytest.mark.parametrize("router", ["expert", "token"])
def test_table3_forward_flops_against_executed_module_shapes(mode, router):
    from contextlib import ExitStack
    from scripts.paper_table3 import forward_work

    model, _ = tiny_model(mode, router=router)
    batch, length = 2, 11
    counts = Counter()

    def count(module, args):
        x = args[0]
        if isinstance(module, nn.Linear):
            counts["matrix"] += 2 * x.numel() * module.out_features
        else:
            b, s, _ = x.shape
            counts["token_layers"] += b * s
            pairs = s * (s + 1) // 2
            counts["pairs"] += b * pairs
            counts["attention"] += b * pairs * 4 * module.self_attn.q_proj.out_features

    with ExitStack() as hooks, torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.Linear, LlamaDecoderLayer)):
                hooks.enter_context(module.register_forward_pre_hook(count))
        model.eval()(input_ids=torch.arange(length).repeat(batch, 1), use_cache=False)
    cfg = model.config.to_dict()
    work = forward_work(cfg, length, batch * length, counts["token_layers"], counts["pairs"])
    assert work["total"] == counts["matrix"] + counts["attention"]
    assert work["components"]["causal_attention"] == counts["attention"]
    if router == "expert":
        assert work["tokens_per_stage"] == [11, 7, 3]
    else:
        assert forward_work(cfg, length, batch * length, counts["token_layers"]) is None
    assert forward_work(cfg, length, batch * length, counts["token_layers"] + 1) is None
