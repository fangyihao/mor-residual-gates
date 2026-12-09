"""The historical reference, optional author checkpoint and locally paired ReZero measurements."""
import csv
import json
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from scripts.paper_benchmarks import TASKS, shot_overrides, table_metrics, task_specs
from scripts.paper_comparison import PUBLISHED, RELEASED_CONFIGS, paired_results, recipe_changes, write_report
from scripts.run_residual_suite import PAPER_METHODS, ROOT, plan, training_target, write_ablation_csv


@pytest.mark.parametrize("router", ["token", "expert"])
def test_paper_recipes_and_control_budgets(router):
    methods = (*PAPER_METHODS, "uniform", "power", "original_mor")
    runs = plan("paper_mor", [] if router == "token" else ["mor.type=expert"], [1234], 512)
    assert {(r.config.recursive.num_recursion, r.mode) for r in runs} == {
        (k, method) for k in (3, 4, 6) for method in methods}
    assert len(runs) == 15
    for run in runs:
        cfg = run.config
        k = cfg.recursive.num_recursion
        released = RELEASED_CONFIGS[router]
        reference = OmegaConf.to_container(OmegaConf.load(ROOT / "conf/pretrain" / (released + ".yaml")))
        with initialize_config_dir(config_dir=str(ROOT / "conf/pretrain"), version_base=None):
            assert compose(run.preset, overrides=run.overrides) == cfg
        assert cfg.seed == 1234 and cfg.paper_method == run.mode
        prefix = "paper_mor_token" if router == "token" else "paper_mor"
        assert cfg.name == f"{prefix}_k{k}_{run.mode}_seed1234"
        assert cfg.mor.type == router
        if k == 4:
            geometry_file = RELEASED_CONFIGS["expert"].replace("_rec3_", "_rec4_")
            geometry = OmegaConf.load(ROOT / "conf/pretrain" / (geometry_file + ".yaml"))
            for field in ("recursive", "model_config", "num_train_steps", "lr_scheduler_kwargs"):
                reference[field] = geometry[field]
        if k == 6:
            # K=6 inherits every scientific setting from K=3 except the depth.
            reference["recursive"]["num_recursion"] = 6
        assert not recipe_changes(cfg, reference)
        assert cfg.use_pretrained_weights is False and cfg.recursive.sharing == "middle_cycle"
        if run.mode == "original_mor":
            assert cfg.recursive.residual is None
        else:
            assert cfg.recursive.residual.mode == run.mode
        assert cfg.num_train_steps == {3: 14161, 4: 14216, 6: 14161}[k]
        if k == 4:
            assert cfg.model_config.num_hidden_layers == 34
        assert cfg.ablation_checkpoint_step == 512
        assert training_target(cfg) == (14161 if k == 3 and run.mode in PAPER_METHODS else 512)
    with pytest.raises(ValueError, match="full budget"):
        plan("paper_mor", [], [1234], 512, "none")


def test_select_ablation_depths_and_pair_csv(tmp_path):
    runs = plan("paper_mor", ["name=pilot_${paper_method}_${seed}"], [31], 128, ablation_ks=[4, 6])
    assert len({r.directory for r in runs}) == 12
    assert all(r.config.get("ablation_checkpoint_step") is None for r in runs[:2])
    assert all(training_target(r.config) == 128 for r in runs[2:])
    base = dict(k=3, seed=31, step=128, input_tokens=131072, executed_token_layers=2000000, run="pilot")
    rows = [dict(base, method="rezero", fineweb_nll=3.5), dict(base, method="original_mor", fineweb_nll=4),
            dict(base, method="power", k=4, fineweb_nll=3.0),
            dict(base, method="uniform", input_tokens=None, fineweb_nll=3.9)]
    path = tmp_path / "ablations.csv"
    write_ablation_csv(path, rows)
    with path.open() as f:
        assert [r["nll_minus_native"] for r in csv.DictReader(f)] == ["-0.5", "0", "", ""]


def test_conflicting_paper_router_overrides():
    with pytest.raises(ValueError, match="must select the same routing method"):
        plan("paper_mor", ["paper_router=expert", "mor.type=token"], [1234])


def test_existing_k2_ablations_remain_addressable():
    runs = plan("paper_mor", ["paper_router=expert"], [1234], 256, ablations_only=True, ablation_ks=[2])
    assert len(runs) == 5
    assert all(r.preset == "paper_mor_k2" and r.directory == f"paper_mor_k2_{r.mode}_seed1234" for r in runs)


def test_benchmark_metrics():
    raw = {"groups": {"mmlu_continuation": {"acc,none": 0.3}}, "results": {}}
    for task, (_, metric) in TASKS.items():
        if task != "mmlu_continuation":
            raw["results"][task] = {metric + ",none": 0.1 if task == "arc_challenge" else 0.5}
    metrics = table_metrics(raw)
    assert metrics["ARC"] == 30 and metrics["MMLU"] == 30
    assert metrics["Avg"] == pytest.approx((50 * 4 + 30 * 2) / 6)
    specs = task_specs(shot_overrides("mmlu_continuation=5,piqa=2"))
    assert {"task": "piqa", "num_fewshot": 2, "normalize_choice_by_bytes": True} in specs
    assert {"task": "mmlu_continuation", "num_fewshot": 5} in specs
    assert "lambada_openai" in specs
    del raw["results"]["hellaswag"]
    with pytest.raises(KeyError):
        table_metrics(raw)


def test_report_keeps_historical_and_paired_estimates_distinct(tmp_path):
    (tmp_path / "conf").symlink_to(ROOT / "conf", target_is_directory=True)
    runs = plan("paper_mor", ["stop_steps=2"], [1, 2])
    losses = {"authors_checkpoint_rescored": 2.9}
    manifests = {}
    for run in runs:
        directory = tmp_path / "results/pretrain" / run.directory
        run.weights = directory / "checkpoint-2"
        run.weights.mkdir(parents=True)
        OmegaConf.save(run.config, directory / "training_config.yaml", resolve=True)
        (run.weights / "trainer_state.json").write_text(json.dumps({"global_step": 2, "log_history": [
            {"loss": 3.0, "input_tokens": 10, "executed_token_layers": 100}]}))
        losses[run.directory] = 2 + (run.seed * 0.1 if run.mode == "rezero_stage" else 0)
        manifests[run.directory] = {"packed_sequences": 4, "input_ids_sha256": "test hash"}
    output = tmp_path / "scores.json"
    output.write_text(json.dumps(losses))
    output.with_suffix(".data.json").write_text(json.dumps(manifests))
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"abc")
    write_report(tmp_path, runs, output, {}, weights)
    report = json.loads(output.with_suffix(".paper.json").read_text())
    assert report["released_recipe_input_tokens"] == 29_697_769_472
    assert report["published_reference"]["metrics"] == PUBLISHED["token"]["metrics"]
    assert report["authors_checkpoint_rescored"]["weight_sha256"]["model.safetensors"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert report["authors_checkpoint_rescored"]["metrics"] == {"fineweb_nll": 2.9}
    assert all(not row["released_token_budget_reached"] for row in report["local_runs"])
    delta = report["paired_local_differences"]["rezero_minus_rezero_stage"]
    assert delta["summary"]["fineweb_nll"]["mean"] == pytest.approx(-0.15)
    assert delta["summary"]["fineweb_nll"]["n"] == 2
    assert "Modified recipe or training budget" in output.with_suffix(".paper.md").read_text()
    assert set(report["paired_local_differences"]) == {"rezero_minus_rezero_stage"}
    assert "modified training recipe or token budget" in output.with_suffix(".table3-rows.tex").read_text()
    rows = report["local_runs"]
    next(r for r in rows if r["seed"] == 1 and r["method"] == "rezero_stage")["input_tokens"] = 11
    assert paired_results(rows)["rezero_minus_rezero_stage"]["summary"]["fineweb_nll"]["n"] == 1

def test_normalized_choice_uses_utf8_bytes_only_when_requested():
    from lm_eval.api.task import ConfigurableTask

    config = SimpleNamespace(process_results=None, normalize_choice_by_bytes=True)
    task = SimpleNamespace(config=config, OUTPUT_TYPE="multiple_choice", _metric_fn_list={"acc": None, "acc_norm": None},
                           doc_to_choice=lambda doc: ["a", "é"], count_bytes=ConfigurableTask.count_bytes,
                           multiple_input=False, multiple_target=False, doc_to_target=lambda doc: 1)
    results = [(-0.9, False), (-1.0, False)]
    assert ConfigurableTask.process_results(task, {}, results) == {"acc": 0, "acc_norm": 1}
    config.normalize_choice_by_bytes = False
    assert ConfigurableTask.process_results(task, {}, results)["acc_norm"] == 0


def test_fewshot_override_reaches_every_mmlu_continuation_subject(monkeypatch):
    from datasets import Dataset, DatasetDict
    from lm_eval.tasks import TaskManager, get_task_dict

    data = Dataset.from_list([{"question": "Which?", "choices": ["a", "b", "c", "d"], "answer": 0}])
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: DatasetDict({"test": data, "dev": data}))
    tree = get_task_dict([{"task": "mmlu_continuation", "num_fewshot": 1}], TaskManager())

    def subjects(group):
        for node in group.values():
            if isinstance(node, dict):
                yield from subjects(node)
            else:
                yield node.get_config("num_fewshot")

    assert list(subjects(tree)) == [1] * 57


@pytest.mark.parametrize("router", ["token", "expert"])
def test_table3_latex_emits_only_paired_full_budget_rows(tmp_path, router):
    from scripts.paper_comparison import method_summaries
    from scripts.paper_table3 import LABELS, METRICS, write_table3

    # Independent synthetic measurements in the published table's units.
    rows = [{"method": method, "seed": seed, "step": 14161, "input_tokens": 29_697_769_472,
             "executed_token_layers": 1000, "recipe_changes": {}, "released_token_budget_reached": True,
             "parameters": {"non_embedding": 118_000_020}, "forward_work": {"total": 17_700_000_000_000_000_000},
             "metrics": {k: (2.71 if k == "fineweb_nll" else 50) + 0.2 * seed for k in METRICS}}
            for method in LABELS for seed in (1, 2)]
    report = {"router_type": router, "local_runs": rows, "local_summary": method_summaries(rows),
              "evaluation_data": {"local": {"packed_sequences": 500}},
              "benchmark_protocol": {"local": {"n_shot": {"test": 0}}}}
    path = tmp_path / "table3-rows.tex"
    if router == "token":
        rows[-1]["executed_token_layers"] += 10
        rows[-1]["forward_work"]["total"] += 10**17
    write_table3(path, report)
    body = [line for line in path.read_text().splitlines() if not line.startswith("%")]
    assert len(body) == 2
    for row, label in zip(body, LABELS.values(), strict=True):
        assert row.endswith(r"\\")
        fields = row[:-2].strip().split(" & ")
        display_flops = "17.8" if router == "token" and label == LABELS["rezero_stage"] else "17.7"
        assert fields == [label, router.title(), "Cache", "M-Cyc", "3", "118M", display_flops + "$^{*}$", "29.70B", "3.0100",
                          *(["50.3"] * 7)]
    rows[-1]["metrics"].pop("HS")
    assert "incomplete" in write_table3(path, report)
    assert all(line.startswith("%") for line in path.read_text().splitlines())
    rows.pop()
    assert "same set of training seeds" in write_table3(path, report)


def test_author_checkpoint_uses_native_architecture_without_training_a_baseline(tmp_path, monkeypatch):
    from util.config import load_scoring_config

    monkeypatch.setenv("WORLD_SIZE", "1")
    run = plan("paper_mor", ["save_interval=null", "save_steps=1"], [1234])[0]
    path = tmp_path / "training_config.yaml"
    OmegaConf.save(run.config, path, resolve=True)
    local = load_scoring_config(path)
    native = load_scoring_config(path, native_mor=True)
    assert local.recursive.residual.mode == "rezero"
    assert native.recursive.residual is None and native.paper_method == "original_mor"
    assert local.mor == native.mor and local.kv_sharing == native.kv_sharing
    assert local.recursive.num_recursion == native.recursive.num_recursion == 3
    assert local.model_name_or_path == native.model_name_or_path


def test_local_piqa_uses_validation_and_fails_closed(tmp_path, monkeypatch):
    from datasets import Dataset
    from lm_eval.tasks import TaskManager, get_task_dict
    from scripts.prepare_paper_data import REPOS

    assert "baber/piqa" in REPOS
    monkeypatch.setenv("MOR_BENCHMARK_DIR", str(tmp_path))
    manager = TaskManager()
    with pytest.raises(FileNotFoundError, match="Missing local benchmark"):
        get_task_dict(["piqa"], manager)
    directory = tmp_path / "baber/piqa"
    directory.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        Dataset.from_list([{"goal": split, "sol1": "a", "sol2": "b", "label": 1}]).to_parquet(
            directory / f"piqa_{split}.parquet")
    task = get_task_dict(["piqa"], manager)["piqa"]
    doc = task.eval_docs[0]
    assert task.doc_to_text(doc) == "Question: validation\nAnswer:"
    assert task.doc_to_choice(doc) == ["a", "b"]
    assert int(task.doc_to_target(doc)) == 1
    assert task.training_docs()[0]["goal"] == "train"


def test_reuse_fineweb_checks_panel_and_weights(tmp_path, capsys):
    from scripts.paper_comparison import weight_digests
    from scripts.run_residual_suite import reusable_fineweb

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"original")
    output = tmp_path / "scores.json"
    manifest = output.with_suffix(".data.json")
    args = (output, ["a", "b"], [tmp_path, tmp_path], 500, SimpleNamespace(max_length=2048, tokenizer="smollm"))
    output.write_text(json.dumps({"a": 2.9, "b": 2.8}))
    assert not reusable_fineweb(*args)
    row = dict(packed_sequences=500, sequence_length=2048, tokenizer="smollm", input_ids_sha256="a" * 64)
    manifest.write_text(json.dumps({"a": row, "b": row}))
    assert reusable_fineweb(*args)
    assert "lack weight hashes" in capsys.readouterr().out
    for change in (dict(packed_sequences=499), dict(input_ids_sha256="b" * 64), dict(tokenizer="other")):
        manifest.write_text(json.dumps({"a": row, "b": {**row, **change}}))
        with pytest.raises(ValueError, match="Cannot reuse"):
            reusable_fineweb(*args)
    row["weight_sha256"] = weight_digests(tmp_path)
    manifest.write_text(json.dumps({"a": row, "b": row}))
    assert reusable_fineweb(*args)
    weights.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="Checkpoint weights differ"):
        reusable_fineweb(*args)
