"""Check the all-experiments matrix, device launchers, evaluation and exit status."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from hydra import compose, initialize_config_dir

from scripts.run_residual_suite import DEFAULT_SEEDS, MODES, ROOT, plan


def test_default_matrix_and_names():
    runs = plan("recursive_residual", [], None)
    assert [(r.seed, r.mode) for r in runs] == [(seed, mode) for seed in DEFAULT_SEEDS for mode in MODES]
    for r in runs:
        assert r.directory == f"mor_token_sequence_k8_{r.mode}_seed{r.seed}"
        assert {"recursive.num_recursion=8", "gradient_checkpointing=true", "track_token_layers=true"} <= set(r.overrides)


def test_custom_directories_match_hydra():
    overrides = ["seed=77", 'name="my experiment"', "output_dir=group/ablations", "recursive.num_recursion=4"]
    runs = plan("recursive_residual", overrides, None)
    assert len(runs) == len(MODES)
    with initialize_config_dir(config_dir=str(ROOT / "conf/pretrain"), version_base=None):
        for run in runs:
            cfg = compose("recursive_residual", overrides=run.overrides)
            assert cfg.name == f"my experiment_{run.mode}_seed77" == run.name
            assert cfg.output_dir == f"group/ablations_{run.mode}_seed77" == run.directory
            assert (cfg.recursive.num_recursion, cfg.recursive.residual.mode, cfg.seed) == (4, run.mode, 77)


@pytest.fixture
def launch(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    (repo / "util").symlink_to(ROOT / "util", target_is_directory=True)
    (repo / "conf").symlink_to(ROOT / "conf", target_is_directory=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    stub = bin_dir / "python"
    stub.write_text(f"#!{sys.executable}\n" + '''
import json, os, runpy, sys
from pathlib import Path
args = sys.argv[1:]
if args[0].endswith("run_residual_suite.py"):
    # Keep GPU torchrun behind the same recorder as Accelerate, DeepSpeed and NPU torchrun.
    sys.executable = sys.argv[0]
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
    sys.exit(0)
with Path(os.environ["CALLS"]).open("a") as stream:
    print(json.dumps([Path(sys.argv[0]).name, args, os.environ.get("CUDA_VISIBLE_DEVICES")]), file=stream)
if "recursive.residual.mode=" + os.environ.get("FAIL_MODE", "none") in args:
    sys.exit(37)
if "scripts/paper_benchmarks.py" in args:
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "0"
    Path(args[args.index("--output") + 1]).write_text("{}")
if "evaluate_fineweb_test.py" in args:
    names = args[args.index("--exp_names") + 1:args.index("--sample_number")]
    path = Path(args[args.index("--output_file") + 1])
    path.write_text(json.dumps(dict.fromkeys(names, 3.0)))
    if "--data-manifest" in args:
        path.with_suffix(".data.json").write_text(json.dumps(dict.fromkeys(names, {"packed_sequences": 4})))
    for name in ([] if "--checkpoint-dirs" in args else names):
        run = Path("results/pretrain") / name
        run.mkdir(parents=True, exist_ok=True)
        (run / "model.safetensors").write_bytes(b"weights")
        (run / "trainer_state.json").write_text('{"log_history":[{"loss":3,"input_tokens":20,"executed_token_layers":40}]}')
''')
    stub.chmod(0o755)
    for command in ("accelerate", "deepspeed"):
        (bin_dir / command).symlink_to(stub)

    def invoke(backend, options, **extra_env):
        if backend == "npu":
            args = ["scripts/run_npu.sh", "all", "0,1"]
        else:
            args = ["scripts/pretrain.sh", backend, "offline", "0,1", "all", "--"]
        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CALLS=str(calls), NNODES="1",
                   NODE_RANK="0", CONFIG_NAME="recursive_residual", **extra_env)
        result = subprocess.run(["bash", *args, *options], cwd=repo, env=env, text=True, capture_output=True, timeout=40)
        return result, [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
    invoke.repo = repo
    return invoke


@pytest.mark.parametrize("backend", ["npu", "accelerate", "deepspeed"])
def test_suite_launch_and_eval(launch, backend):
    result, calls = launch(backend, ["--seeds", "19,23", "--sample-number", "4", "name=smoke", "max_length=128"])
    assert result.returncode == 0, result.stderr
    assert len(calls) == 11
    directories = []
    for (_, argv, _), (seed, mode) in zip(calls[:-1], [(i, m) for i in (19, 23) for m in MODES], strict=True):
        directory = f"smoke_{mode}_seed{seed}"
        directories.append(directory)
        assert {f"seed={seed}", f"recursive.residual.mode={mode}", "max_length=128",
                f'output_dir="{directory}"'} <= set(argv)
    _, evaluation, visible = calls[-1]
    assert evaluation[evaluation.index("--exp_names") + 1:evaluation.index("--sample_number")] == directories
    assert Path(evaluation[evaluation.index("--output_file") + 1]).name == "residual_suite_token_fineweb_seeds19-23.json"
    assert "--strict" in evaluation and evaluation[evaluation.index("--sample_number") + 1] == "4"
    if backend != "npu":
        assert "--nproc-per-node=2" in evaluation and visible == "0,1"
    assert result.stdout.count("layer-specific minus stage-shared") == 2
    assert result.stdout.count("tokens=20  executed_token_layers=40") == 10


@pytest.mark.parametrize("backend", ["accelerate", "npu"])
def test_suite_propagates_training_failure(launch, backend):
    result, calls = launch(backend, ["seed=12"], FAIL_MODE="full")
    assert result.returncode == 37
    assert len(calls) == 3 and all("pretrain.py" in call[1] for call in calls)


def test_suite_train_only(launch):
    result, calls = launch("npu", ["--train-only", "seed=1234"])
    assert result.returncode == 0, result.stderr
    assert len(calls) == len(MODES) and all("pretrain.py" in call[1] for call in calls)


def test_completed_and_interrupted_runs(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from scripts import run_residual_suite as suite

    run = plan("recursive_residual", ["name=test", "num_train_steps=8", "stop_steps=3"], [1])[0]
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    directory = tmp_path / "results/pretrain" / run.directory
    (directory / "checkpoint-2").mkdir(parents=True)
    OmegaConf.save(run.config, directory / "training_config.yaml", resolve=True)
    assert not suite.completed(run)
    state = directory / "trainer_state.json"
    state.write_text(json.dumps({"global_step": 3}))
    assert not suite.completed(run)
    (directory / "model.safetensors").write_bytes(b"weights")
    assert suite.completed(run)
    state.write_text(json.dumps({"global_step": 2}))
    assert not suite.completed(run)
    run.config.recursive.residual.lambda_r = 0.5
    with pytest.raises(ValueError, match="fresh name="):
        suite.completed(run)

def test_eval_only_from_interrupted_suite(launch):
    run = launch.repo / "results/pretrain/pilot_full_seed19"
    checkpoint = run / "checkpoint-6"
    checkpoint.mkdir(parents=True)
    state = checkpoint / "trainer_state.json"
    state.write_text('{"global_step":6,"log_history":[]}')
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"weights")
    sizes = {p.name: p.stat().st_size for p in checkpoint.iterdir()}
    (checkpoint / "resume.json").write_text(json.dumps(dict(version=1, global_step=6, files=sizes)))
    result, calls = launch("npu", ["--eval-only", "name=pilot", "seed=19"])
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and str(checkpoint) in calls[0][1]
    assert "pretrain.py" not in calls[0][1]
    assert (launch.repo / "residual_suite_token_fineweb_seed19.json").is_file()
    assert "step=6" in result.stdout and "Skipping pilot_rezero" in result.stdout


def test_eval_only_missing_and_exclusive(launch):
    for options in (["--eval-only", "seed=2"], ["--eval-only", "--train-only"]):
        result, calls = launch("npu", options)
        assert result.returncode != 0 and not calls


@pytest.mark.parametrize("control,long_modes", [(None, {"rezero", "rezero_stage"}), ("none", {"rezero"}),
                                               ("full", {"rezero", "full"})])
def test_ablation_budget_preserves_schedule(control, long_modes):
    from scripts.run_residual_suite import training_target

    runs = plan("recursive_residual", ["num_train_steps=1200", "stop_steps=900"], [17, 18], 300, control)
    for run in runs:
        assert run.config.num_train_steps == 1200
        assert run.config.ablation_checkpoint_step == 300
        assert training_target(run.config) == (900 if run.mode in long_modes else 300)
        with initialize_config_dir(config_dir=str(ROOT / "conf/pretrain"), version_base=None):
            assert compose("recursive_residual", overrides=run.overrides) == run.config


@pytest.mark.parametrize("steps", [-1, 0, 8, 9])
def test_invalid_ablation_budget(steps):
    with pytest.raises(ValueError, match="full training target"):
        plan("recursive_residual", ["num_train_steps=12", "stop_steps=8"], [1], steps)
    with pytest.raises(ValueError, match="requires --ablation-steps"):
        plan("recursive_residual", [], [1], full_budget_control="full")


def test_matched_evaluation_only(launch):
    from omegaconf import OmegaConf

    args = ["name=pilot", "seed=19", "num_train_steps=12", "stop_steps=11"]
    runs = plan("recursive_residual", [*args, "attn_implementation=sdpa"], None, 4)
    for run in runs:
        directory = launch.repo / "results/pretrain" / run.directory
        snapshot = directory / "ablation-step-4"
        snapshot.mkdir(parents=True)
        OmegaConf.save(run.config, directory / "training_config.yaml", resolve=True)
        (snapshot / "model.safetensors").write_bytes(b"step 4")
        (snapshot / "trainer_state.json").write_text('{"global_step":4,"log_history":[]}')
        if run.mode in ("rezero", "rezero_stage"):
            (directory / "model.safetensors").write_bytes(b"step 11")
            (directory / "trainer_state.json").write_text('{"global_step":11,"log_history":[]}')
    result, calls = launch("npu", ["--eval-only", "--ablation-steps", "4", *args, "--output-file", "paper.json"])
    assert result.returncode == 0, result.stderr
    early, full = [argv for _, argv, _ in calls]
    assert all("pretrain.py" not in argv for argv in (early, full))
    assert len(early[early.index("--exp_names") + 1:early.index("--sample_number")]) == 5
    assert len(full[full.index("--exp_names") + 1:full.index("--sample_number")]) == 2
    assert all(Path(path).name == "ablation-step-4" for path in early[early.index("--checkpoint-dirs") + 1:-1])
    assert full[full.index("--output_file") + 1].endswith("paper.full-step-11.json")


@pytest.mark.parametrize("options,expected", [
    (["--ablations-only"], ["nll"]),
    (["--ablations-only", "--evaluate-ablations", "--downstream-only"], ["short"]),
    (["--ablation-steps", "512", "--evaluate-ablations"], ["nll", "short", "nll", "full"]),
    (["--ablation-steps", "512", "--downstream-only"], ["full"]),
])
def test_paper_downstream_selection(launch, options, expected):
    from omegaconf import OmegaConf

    runs = plan("paper_mor", ["attn_implementation=sdpa"], [1234], 512)
    for run in runs:
        directory = launch.repo / "results/pretrain" / run.directory
        snapshot = directory / "ablation-step-512"
        snapshot.mkdir(parents=True)
        OmegaConf.save(run.config, directory / "training_config.yaml", resolve=True)
        (snapshot / "model.safetensors").write_bytes(b"early")
        (snapshot / "trainer_state.json").write_text('{"global_step":512,"log_history":[]}')
        if run.config.recursive.num_recursion == 3 and run.mode in ("rezero", "rezero_stage"):
            (directory / "model.safetensors").write_bytes(b"final")
            (directory / "trainer_state.json").write_text('{"global_step":14161,"log_history":[]}')

    result, calls = launch("npu", ["--paper-comparison", "--seeds", "1234", "--eval-only", *options])
    assert result.returncode == 0, result.stderr
    observed = []
    for _, argv, _ in calls:
        if "evaluate_fineweb_test.py" in argv:
            observed.append("nll")
            continue
        assert argv[0] == "scripts/paper_benchmarks.py"
        weights = [Path(p) for p in argv[argv.index("--weights") + 1:argv.index("--output")]]
        output = Path(argv[argv.index("--output") + 1])
        if output.name == "paper_mor_token_fineweb_seed1234.step-512.benchmarks.json":
            observed.append("short")
            assert len(weights) == 15 and all(p.name == "ablation-step-512" for p in weights)
        else:
            observed.append("full")
            assert output.name == "paper_mor_token_fineweb_seed1234.full-step-14161.benchmarks.json"
            assert len(weights) == 2 and all(p.name.startswith("paper_mor_token_k3_rezero") for p in weights)
    assert observed == expected
    if "--downstream-only" in options:
        assert all(p.name.endswith(".benchmarks.json") for p in launch.repo.glob("paper_mor_token*"))


@pytest.mark.parametrize("options", [
    ["--evaluate-ablations"],
    ["--ablations-only", "--downstream-only"],
    ["--downstream-only", "--nll-only"],
    ["--train-only", "--ablations-only", "--evaluate-ablations"],
])
def test_incompatible_downstream_options(launch, options):
    result, calls = launch("npu", ["--paper-comparison", *options])
    assert result.returncode == 2 and not calls


def test_reject_latest_as_missing_ablation(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from scripts import run_residual_suite as suite

    run = plan("recursive_residual", ["name=old_suite"], [19], 12)[0]
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    directory = tmp_path / "results/pretrain" / run.directory
    directory.mkdir(parents=True)
    OmegaConf.save(run.config, directory / "training_config.yaml", resolve=True)
    (directory / "model.safetensors").write_bytes(b"step 18")
    (directory / "trainer_state.json").write_text('{"global_step":18}')
    with pytest.raises(ValueError, match="No saved weights at optimizer step 12"):
        suite.completed(run)


@pytest.mark.parametrize("options,short_step,only", [
    ([], None, False),
    (["--ablation-steps", "128"], 128, False),
    (["--ablations-only"], 512, True),
])
def test_npu_paper_matrix(launch, options, short_step, only):
    result, calls = launch("npu", ["--train-only", "--paper-comparison", "seed=31", *options])
    assert result.returncode == 0, result.stderr
    methods = ["rezero", "rezero_stage"]
    if short_step:
        methods += ["uniform", "power", "original_mor"]
    depths = [3, 4, 6] if short_step else [3]
    pairs = [(k, method) for k in depths for method in methods]
    for (_, args, _), (k, method) in zip(calls, pairs, strict=True):
        assert args[args.index("--config-name") + 1] == ("paper_mor" if k == 3 else f"paper_mor_k{k}")
        assert f"paper_method={method}" in args
        assert ("recursive.residual=null" in args) == (method == "original_mor")
        short = short_step is not None and (only or k != 3 or method not in methods[:2])
        assert (f"stop_steps={short_step}" in args) == short
        assert (f"++ablation_checkpoint_step={short_step}" in args) == bool(short_step)


@pytest.mark.parametrize("options, depths, panel", [
    (["--exit-ablations"], [3, 4, 6], "exit"),
    (["--exit-ablations", "--ablation-ks", "6"], [6], "exit"),
    (["--init-ablations"], [3, 4, 6], "init1_both"),
    (["--init-ablations", "--ablation-ks", "6"], [6], "init1_both"),
    (["--global-ablations"], [3, 4, 6], "global_fixed_001"),
    (["--global-ablations", "--ablation-ks", "4"], [4], "global_fixed_001"),
    (["--global-ablations", "--ablation-ks", "3,6"], [3, 6], "global_fixed_001"),
    (["--fixed-ablations", "0.001", "--ablation-ks", "6"], [6], "fixed_0001"),
    (["--fixed-ablations", "0", "--ablation-ks", "6"], [6], "fixed_0"),
    (["--fixed-ablations", "both", "--ablation-ks", "6"], [6], "fixed_0001-fixed_0"),
    (["--fixed-ablations", "-0.01", "--ablation-ks", "6"], [6], "fixed_neg_001"),
    (["--fixed-ablations", "-0.1", "--ablation-ks", "6"], [6], "fixed_neg_01"),
    (["--fixed-ablations", "negative", "--ablation-ks", "6"], [6], "fixed_neg_001-fixed_neg_01"),
])
def test_npu_token_controls(launch, options, depths, panel):
    from omegaconf import OmegaConf

    result, calls = launch("npu", ["--train-only", *options])
    assert result.returncode == 0, result.stderr
    names = []
    controls = {
        "exit": [("full", "full_direct"), ("rezero_stage", "rezero_stage_weighted")],
        "init1_both": [("rezero", "rezero_init1"), ("rezero_stage", "rezero_stage_init1")],
        "global_fixed_001": [("rezero_global", "rezero_global"), ("fixed", "fixed_001")],
        "fixed_0001": [("fixed", "fixed_0001")],
        "fixed_0": [("fixed", "fixed_0")],
        "fixed_0001-fixed_0": [("fixed", "fixed_0001"), ("fixed", "fixed_0")],
        "fixed_neg_001": [("fixed", "fixed_neg_001")],
        "fixed_neg_01": [("fixed", "fixed_neg_01")],
        "fixed_neg_001-fixed_neg_01": [("fixed", "fixed_neg_001"), ("fixed", "fixed_neg_01")],
    }
    coefficients = {"fixed_001": 0.01, "fixed_0001": 0.001, "fixed_0": 0.0,
                    "fixed_neg_001": -0.01, "fixed_neg_01": -0.1}
    expected = [(k, mode, method) for k in depths for mode, method in controls[panel]]
    for (_, args, _), (k, mode, method) in zip(calls, expected, strict=True):
        start = args.index("--config-name") + 1
        assert args[start] == ("paper_mor" if k == 3 else f"paper_mor_k{k}")
        with initialize_config_dir(config_dir=str(ROOT / "conf/pretrain"), version_base=None):
            cfg = compose(args[start], overrides=args[start + 1:])
        assert cfg.recursive.residual.mode == mode
        assert cfg.recursive.num_recursion == k
        assert cfg.mor.token.exit_rule == ("weighted" if method == "rezero_stage_weighted" else "direct")
        assert cfg.recursive.residual.get("gate_init") == (1.0 if panel == "init1_both" else None)
        assert cfg.recursive.residual.get("coefficient") == coefficients.get(method)
        assert cfg.num_train_steps == (14216 if k == 4 else 14161)
        assert cfg.stop_steps == cfg.ablation_checkpoint_step == 512
        assert cfg.name == f"paper_mor_token_k{k}_{method}_seed1234"
        names.append(cfg.name)
        snapshot = launch.repo / "results/pretrain" / cfg.name / "ablation-step-512"
        snapshot.mkdir(parents=True)
        OmegaConf.save(cfg, snapshot.parent / "training_config.yaml", resolve=True)
        (snapshot / "model.safetensors").write_bytes(b"early")
        (snapshot / "trainer_state.json").write_text('{"global_step":512}')

    result, calls = launch("npu", ["--eval-only", *options])
    assert result.returncode == 0, result.stderr
    _, evaluation, _ = calls[-1]
    assert evaluation[evaluation.index("--exp_names") + 1:evaluation.index("--sample_number")] == names
    tag = "-".join(f"k{k}" for k in depths)
    assert Path(evaluation[evaluation.index("--output_file") + 1]).name == f"paper_mor_token_{panel}_{tag}_fineweb_seed1234.step-512.json"


def test_standalone_fineweb_seed_filenames(tmp_path, monkeypatch):
    import evaluate_fineweb_test as fineweb
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fineweb, "SAVE_DIR", str(tmp_path))
    monkeypatch.setattr(fineweb, "evaluation_state", lambda: SimpleNamespace(is_main_process=True))
    monkeypatch.setattr(fineweb, "evaluate_model", lambda *args, **kwargs: 3.0)
    for name, seed in (("first", 1234), ("second", 2345)):
        directory = tmp_path / "pretrain" / name
        directory.mkdir(parents=True)
        (directory / "training_config.yaml").write_text(f"seed: {seed}\n")
        monkeypatch.setattr(sys, "argv", ["evaluate_fineweb_test.py", "--exp_names", name])
        fineweb.main()
    assert json.loads((tmp_path / "evaluation_results_seed1234.json").read_text()) == {"first": 3.0}
    assert json.loads((tmp_path / "evaluation_results_seed2345.json").read_text()) == {"second": 3.0}
    assert fineweb.default_output_file(["second", "first", "first"]) == "evaluation_results_seeds1234-2345.json"
    assert fineweb.default_output_file(["first", "missing"]) == "evaluation_results_seeds1234-unknown.json"


def test_long_seed_lists_have_distinct_bounded_names():
    from util.evaluation import seed_tag

    seeds = list(range(1000, 1200, 2))
    other = seeds.copy()
    other[50] += 1
    assert seed_tag(reversed(seeds)) == seed_tag(seeds)
    assert seed_tag(seeds) != seed_tag(other)
    assert len(seed_tag(seeds)) < 120
