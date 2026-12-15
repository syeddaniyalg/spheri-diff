import ast
import io
import json
import os
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest
import yaml

from spheridiff.common.config import CONFIG_ROOT, PROJECT_ROOT, load_data_config
from spheridiff.common.seed import DEFAULT_SEED
from spheridiff.data.channels import channel_names
from spheridiff.evaluation.protocol import load_protocol
from spheridiff.evaluation.settings import load_full_settings
from spheridiff.experiments.spec import ExperimentSpec, load_experiment
from spheridiff.smoke.stages import STAGES
from spheridiff.training.settings import load_train_settings

CODE_FOLDERS = ("src", "scripts", "tests")
TEXT_FOLDERS = ("src", "scripts", "tests", "configs", "docs", "notebooks")
FORBIDDEN_NAME = "SI" + "ND"
AUTO_PROGRESS = "tqdm" + ".auto"
EM_DASH = chr(0x2014)
NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_smoke.ipynb"
PILOT_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot.ipynb"
TIMEMATCHED_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_timematched.ipynb"
VARIANTS_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_variants.ipynb"
COOLDOWN_NOTEBOOK = PROJECT_ROOT / "notebooks" / "colab_pilot_cooldown.ipynb"
L31_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_l31.ipynb"
FINETUNE_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_finetune.ipynb"
POOLED_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_pooled.ipynb"
POOLED_FIXES_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_pooled_fixes.ipynb"
NOISE_COEFF_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_pooled_noise_coeff.ipynb"
LOCAL_HYBRID_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_local_hybrid.ipynb"
CHANNEL_MIXING_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_channel_mixing.ipynb"
GRADIENT_MIXING_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_gradient_mixing.ipynb"
GRADIENT_SPACE_TIME_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_gradient_space_time.ipynb"
WIND_25K_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_wind_25k.ipynb"
SCALE_MATCHED_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_scale_matched.ipynb"
SCALE_MATCHED_V3_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_scale_matched_v3.ipynb"
WIENER_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_pilot_wiener.ipynb"
WIENER_COLAB_NOTEBOOK = PROJECT_ROOT / "notebooks" / "colab_pilot_wiener.ipynb"
RANK_NOTEBOOK = PROJECT_ROOT / "notebooks" / "colab_pilot_l31_rank128.ipynb"
NOTEBOOKS = [
    NOTEBOOK,
    PILOT_NOTEBOOK,
    TIMEMATCHED_NOTEBOOK,
    VARIANTS_NOTEBOOK,
    COOLDOWN_NOTEBOOK,
    L31_NOTEBOOK,
    FINETUNE_NOTEBOOK,
    RANK_NOTEBOOK,
]


def python_files():
    for folder in CODE_FOLDERS:
        yield from (PROJECT_ROOT / folder).rglob("*.py")


def text_files():
    for folder in TEXT_FOLDERS:
        for path in (PROJECT_ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".md", ".ipynb", ".toml"}:
                yield path
    yield PROJECT_ROOT / "README.md"


def comment_tokens(source):
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [token for token in tokens if token.type == tokenize.COMMENT]


@pytest.mark.parametrize("path", list(python_files()), ids=lambda path: str(path.relative_to(PROJECT_ROOT)))
def test_python_files_have_no_comments_or_docstrings(path):
    source = path.read_text(encoding="utf-8")
    assert comment_tokens(source) == []
    tree = ast.parse(source)
    nodes = [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert [node for node in nodes if ast.get_docstring(node)] == []
    assert AUTO_PROGRESS not in source


def test_text_files_avoid_the_deprecated_name_and_em_dashes():
    for path in text_files():
        text = path.read_text(encoding="utf-8")
        assert FORBIDDEN_NAME not in text, path
        assert EM_DASH not in text, path


def test_every_source_folder_is_a_package():
    for folder in (PROJECT_ROOT / "src" / "spheridiff").rglob("*"):
        if folder.is_dir() and folder.name != "__pycache__":
            assert (folder / "__init__.py").exists(), folder


def notebook_source(path):
    return "\n".join("".join(cell["source"]) for cell in json.loads(path.read_text())["cells"])


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_is_valid_and_follows_the_style_rules(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code
    for cell in code:
        source = "".join(cell["source"])
        compile(source, "cell", "exec")
        assert comment_tokens(source) == []
        assert AUTO_PROGRESS not in source


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebooks_package_the_results_even_after_a_failure(path):
    source = notebook_source(path)
    run_cell = next(
        "".join(cell["source"])
        for cell in json.loads(path.read_text())["cells"]
        if cell["cell_type"] == "code" and "ParallelRunner(" in "".join(cell["source"])
    )
    assert run_cell.index("try:") < run_cell.index("RUNNER.run()") < run_cell.index("finally:")
    assert run_cell.index("finally:") < run_cell.index("finalise(")
    assert "CUDA_VISIBLE_DEVICES" not in source
    assert ("assign_queues" in source or "place_queues" in source) and "refresh_archive" in source


def test_smoke_notebook_refers_to_existing_files_and_experiments():
    source = notebook_source(NOTEBOOK)
    assert (PROJECT_ROOT / "scripts" / "smoke.py").exists()
    for name in ("smoke_wind_s", "smoke_spheridiff_b4"):
        assert name in source
        assert (CONFIG_ROOT / "experiments" / f"{name}.yaml").exists()
    for stage in STAGES:
        assert f'"{stage}"' in source


def test_cooldown_notebook_refers_to_existing_runs_and_scripts():
    source = notebook_source(COOLDOWN_NOTEBOOK)
    assert (PROJECT_ROOT / "scripts" / "cooldown.py").exists()
    assert "cooldown_job(" in source and "write_cooldown_summary(" in source
    assert "google.colab" in source and "/kaggle" not in source
    for name in ("pilot_spheridiff_b4", "pilot_wind_s", "pilot_wind_m", "pilot_wind_l"):
        assert f'"{name}"' in source
        settings = load_train_settings(load_experiment(name).train)
        for start in (11250, 22500, 33750):
            assert start in settings.milestone_steps


def test_pilot_notebooks_run_the_final_evaluation_after_the_training():
    for path in (PILOT_NOTEBOOK, TIMEMATCHED_NOTEBOOK):
        source = notebook_source(path)
        assert "final_job(" in source and "SESSION_HOURS" not in source
        assert source.index("RUNNER.run()") < source.index("EVALUATOR.run()") < source.index("finally:")
        assert "final_names=" in source and "DEADLINE" not in source
    assert "final_job" not in notebook_source(NOTEBOOK)


def test_the_final_protocol_fields_exist_in_the_channel_set():
    names = channel_names(load_data_config("era5_5p6deg").channels)
    protocol = load_protocol("final_v1")
    assert set(protocol.fields) <= set(names)
    assert protocol.split == "test" and protocol.split not in ("train", "val")


def test_time_matched_notebook_is_separate_and_compares_the_final_errors():
    source = notebook_source(TIMEMATCHED_NOTEBOOK)
    assert "[[train_job(RUN_NAME)]]" in source
    assert 'RUN_NAME = "pilot_wind_l_long"' in source
    assert "pilot_timematched_results.zip" in source
    assert "reference_root=REFERENCE_ROOT" in source and "at_final=True" in source
    assert (CONFIG_ROOT / "experiments" / "pilot_wind_l_long.yaml").exists()
    assert "smoke" not in source


def test_variants_notebook_shares_one_gpu_between_the_small_variants():
    source = notebook_source(VARIANTS_NOTEBOOK)
    for name in ("pilot_spheridiff_xs", "pilot_spheridiff_s", "pilot_spheridiff_m", "pilot_spheridiff_b4_short"):
        assert name in source
        assert (CONFIG_ROOT / "experiments" / f"{name}.yaml").exists()
    assert "place_queues(TRAINING_PLACEMENT, GPUS)" in source
    assert "(0, [train_job(name)]) for name in VARIANT_EXPERIMENTS" in source
    assert "(1, [train_job(TIME_MATCHED_EXPERIMENT)])" in source
    assert "pilot_variants_results.zip" in source and "at_final=True" in source
    assert "DEADLINE" not in source and "smoke" not in source


def test_band_limit_31_notebook_trains_one_run_per_gpu_at_a_time():
    source = notebook_source(L31_NOTEBOOK)
    for size in ("xs", "s", "m", "b4"):
        name = f"pilot_spheridiff_l31_{size}"
        assert f'"{name}"' in source
        assert (CONFIG_ROOT / "experiments" / f"{name}.yaml").exists()
    assert 'FIRST_GPU_EXPERIMENTS = ["pilot_spheridiff_l31_xs", "pilot_spheridiff_l31_b4"]' in source
    assert 'SECOND_GPU_EXPERIMENTS = ["pilot_spheridiff_l31_s", "pilot_spheridiff_l31_m"]' in source
    assert "(0, [train_job(name) for name in FIRST_GPU_EXPERIMENTS])" in source
    assert "(1, [train_job(name) for name in SECOND_GPU_EXPERIMENTS])" in source
    assert "(0, [final_job(name, FINAL_PROTOCOL) for name in FIRST_GPU_EXPERIMENTS])" in source
    assert source.index("RUNNER.run()") < source.index("EVALUATOR.run()") < source.index("finally:")
    assert "pilot_l31_results.zip" in source and "final_names=" in source
    assert "DEADLINE" not in source and "smoke" not in source


def test_finetune_notebook_keeps_wind_and_spheridiff_on_separate_gpus():
    source = notebook_source(FINETUNE_NOTEBOOK)
    for path in (CONFIG_ROOT / "experiments").glob("finetune_*.yaml"):
        if not path.stem.startswith(("finetune_pooled", "finetune_hybrid", "finetune_wind_s_25k", "finetune_wind_m_25k", "finetune_scaled", "finetune_wiener", "finetune_wind_s_12k5")):
            assert f'"{path.stem}"' in source
    assert "PLACEMENT = [(0, queue(WIND_EXPERIMENTS)), (1, queue(SPHERIDIFF_EXPERIMENTS))]" in source
    assert "finetune_job(name, PRETRAINED_ROOT)" in source and "ZERO_SHOT_SUFFIX" in source
    assert "finetune_results.zip" in source and "final_names=ZERO_SHOT_NAMES + RUN_NAMES" in source
    assert (PROJECT_ROOT / "scripts" / "finetune.py").exists()


def test_rank_ablation_notebook_runs_on_colab_with_the_kaggle_data():
    source = notebook_source(RANK_NOTEBOOK)
    assert 'EXPERIMENT = "pilot_spheridiff_l31_b4_r128"' in source
    assert "google.colab" in source and "/kaggle" not in source
    assert 'kagglehub.dataset_download(KAGGLE_DATASET)' in source and "thesyeddaniyal/era5-pilot-6degrees" in source
    assert "JOBS = [train_job(EXPERIMENT), final_job(EXPERIMENT, FINAL_PROTOCOL)]" in source
    assert "RESULTS_ARCHIVE = DRIVE_ROOT /" in source and "unpack(RESULTS_ARCHIVE, RUNS_ROOT)" in source
    base, ablation = load_experiment("pilot_spheridiff_l31_b4"), load_experiment("pilot_spheridiff_l31_b4_r128")
    assert (ablation.train, ablation.evaluation, ablation.seed) == (base.train, base.evaluation, base.seed)
    first = yaml.safe_load((CONFIG_ROOT / "model" / "spheridiff_l31_b4.yaml").read_text())
    second = yaml.safe_load((CONFIG_ROOT / "model" / "spheridiff_l31_b4_r128.yaml").read_text())
    assert second["architecture"].pop("rank") == 128 and first["architecture"].pop("rank") == 32
    assert first == second


def test_pooled_notebook_runs_every_variant_from_pretraining_to_fine_tuning():
    source = notebook_source(POOLED_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["pooled3_dense", "pooled4_dense"]' in source
    assert 'SECOND_GPU_VARIANTS = ["pooled3_rank32", "pooled4_rank32"]' in source
    for name in ("pooled3_dense", "pooled3_rank32", "pooled4_dense", "pooled4_rank32"):
        for prefix in ("pilot", "finetune"):
            assert (CONFIG_ROOT / "experiments" / f"{prefix}_{name}.yaml").exists()
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS)), (1, queue(SECOND_GPU_VARIANTS))]" in source
    assert "finetune_job(finetuning, RUNS_ROOT, REGIONAL_CACHE)" in source
    assert "era5-pilot-6degrees" in source and "era5-1-5-southasia" in source
    assert "pooled_results.zip" in source and "DEADLINE" not in source


def test_pooled_fixes_notebook_runs_the_three_variants():
    source = notebook_source(POOLED_FIXES_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["pooled3_filters", "pooled3_spacetime"]' in source
    assert 'SECOND_GPU_VARIANTS = ["pooled3_noise"]' in source
    for name in ("pooled3_filters", "pooled3_noise", "pooled3_spacetime"):
        for prefix in ("pilot", "finetune"):
            assert (CONFIG_ROOT / "experiments" / f"{prefix}_{name}.yaml").exists()
    assert "finetune_job(finetuning, RUNS_ROOT, REGIONAL_CACHE)" in source
    assert "pooled_fixes_results.zip" in source and "DEADLINE" not in source


def test_noise_coeff_notebook_runs_the_combined_variant_on_one_gpu():
    source = notebook_source(NOISE_COEFF_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["pooled3_noise_coeff"]' in source
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS))]" in source
    for prefix in ("pilot", "finetune"):
        assert (CONFIG_ROOT / "experiments" / f"{prefix}_pooled3_noise_coeff.yaml").exists()
    assert "finetune_job(finetuning, RUNS_ROOT, REGIONAL_CACHE)" in source
    assert "pooled_noise_coeff_results.zip" in source and "DEADLINE" not in source


def test_local_hybrid_notebook_runs_one_variant_per_gpu():
    source = notebook_source(LOCAL_HYBRID_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["pooled3_disco"]' in source and 'SECOND_GPU_VARIANTS = ["hybrid"]' in source
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS)), (1, queue(SECOND_GPU_VARIANTS))]" in source
    for variant in ("pooled3_disco", "hybrid"):
        for prefix in ("pilot", "finetune"):
            assert (CONFIG_ROOT / "experiments" / f"{prefix}_{variant}.yaml").exists()
    assert "local_hybrid_results.zip" in source and "DEADLINE" not in source


def test_channel_mixing_notebook_runs_its_one_variant_in_one_queue():
    source = notebook_source(CHANNEL_MIXING_NOTEBOOK)
    assert 'VARIANTS = ["pooled3_channel"]' in source
    assert "PLACEMENT = [(0, queue(VARIANTS))]" in source
    for prefix in ("pilot", "finetune"):
        assert (CONFIG_ROOT / "experiments" / f"{prefix}_pooled3_channel.yaml").exists()
    assert "channel_mixing_results.zip" in source and "DEADLINE" not in source


def test_gradient_space_time_notebook_runs_three_variants_on_two_gpus():
    source = notebook_source(GRADIENT_SPACE_TIME_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["pooled3_gradient", "pooled3_gradient_st"]' in source
    assert 'SECOND_GPU_VARIANTS = ["pooled3_channel_st"]' in source
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS)), (1, queue(SECOND_GPU_VARIANTS))]" in source
    assert "gradient_space_time_results.zip" in source and "DEADLINE" not in source
    for variant in ("pooled3_gradient", "pooled3_channel_st", "pooled3_gradient_st"):
        for prefix in ("pilot", "finetune"):
            new, reference = load_experiment(f"{prefix}_{variant}"), load_experiment(f"{prefix}_pooled3_channel")
            assert (new.data, new.train, new.evaluation, new.seed, new.adaptation) == (
                reference.data,
                reference.train,
                reference.evaluation,
                reference.seed,
                reference.adaptation,
            )


def test_gradient_mixing_notebook_uses_the_settings_of_the_channel_mixing_run():
    source = notebook_source(GRADIENT_MIXING_NOTEBOOK)
    assert 'VARIANTS = ["pooled3_gradient"]' in source and "PLACEMENT = [(0, queue(VARIANTS))]" in source
    assert "gradient_mixing_results.zip" in source and "DEADLINE" not in source
    for prefix in ("pilot", "finetune"):
        new, reference = load_experiment(f"{prefix}_pooled3_gradient"), load_experiment(f"{prefix}_pooled3_channel")
        assert (new.data, new.train, new.evaluation, new.seed, new.adaptation) == (
            reference.data,
            reference.train,
            reference.evaluation,
            reference.seed,
            reference.adaptation,
        )


def test_wind_25k_notebook_runs_one_size_per_gpu():
    source = notebook_source(WIND_25K_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["wind_s_25k"]' in source and 'SECOND_GPU_VARIANTS = ["wind_m_25k"]' in source
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS)), (1, queue(SECOND_GPU_VARIANTS))]" in source
    assert "wind_25k_results.zip" in source and "DEADLINE" not in source


@pytest.mark.parametrize("size", ["wind_s", "wind_m"])
def test_wind_25k_runs_under_the_spheridiff_settings(size):
    wind, spheridiff = load_experiment(f"pilot_{size}_25k"), load_experiment("pilot_pooled3_channel")
    assert (wind.model, wind.train) == (size, "pilot_25k")
    assert (wind.data, wind.train, wind.evaluation, wind.seed) == (spheridiff.data, spheridiff.train, spheridiff.evaluation, spheridiff.seed)
    tuned, reference = load_experiment(f"finetune_{size}_25k"), load_experiment("finetune_pooled3_channel")
    assert tuned.pretrained == f"pilot_{size}_25k/ema_weights.pt" and tuned.adaptation == "full"
    assert (tuned.data, tuned.train, tuned.evaluation, tuned.seed) == (reference.data, reference.train, reference.evaluation, reference.seed)


def test_time_matched_config_changes_only_the_length():
    pilot, long = load_train_settings("pilot"), load_train_settings("pilot_long")
    assert long.steps == 3 * pilot.steps
    assert long.evaluate_every == 3 * pilot.evaluate_every
    assert long.checkpoint_every == 3 * pilot.checkpoint_every
    for name in ("batch_size", "learning_rate", "min_learning_rate", "warmup_fraction", "weight_decay"):
        assert getattr(long, name) == getattr(pilot, name)
    for name in ("gradient_clip", "ema_decay", "precision", "milestones", "evaluation", "source_levels"):
        assert getattr(long, name) == getattr(pilot, name)
    spec = load_experiment("pilot_wind_l_long")
    assert (spec.model, spec.train, spec.evaluation, spec.seed) == ("wind_l", "pilot_long", "pilot", DEFAULT_SEED)


def test_pilot_notebook_runs_wind_and_spheridiff_on_separate_queues():
    source = notebook_source(PILOT_NOTEBOOK)
    for name in ("pilot_wind_s", "pilot_wind_m", "pilot_wind_l", "pilot_spheridiff_b4"):
        assert name in source
        assert (CONFIG_ROOT / "experiments" / f"{name}.yaml").exists()
    assert "[[train_job(name) for name in WIND_EXPERIMENTS], [train_job(name) for name in SPHERIDIFF_EXPERIMENTS]]" in source


@pytest.mark.parametrize("path", sorted(CONFIG_ROOT.rglob("*.yaml")), ids=lambda path: path.stem)
def test_configs_parse(path):
    assert isinstance(yaml.safe_load(path.read_text()), dict)


def test_experiments_resolve_to_existing_configs():
    for path in (CONFIG_ROOT / "experiments").glob("*.yaml"):
        spec = load_experiment(path.stem)
        for folder, name in (("data", spec.data), ("model", spec.model), ("train", spec.train)):
            assert (CONFIG_ROOT / folder / f"{name}.yaml").exists(), path
        assert (CONFIG_ROOT / "evaluation" / f"{spec.evaluation}.yaml").exists()
        assert (CONFIG_ROOT / "train" / f"{spec.pilot_train}.yaml").exists()


def test_evaluation_fields_exist_in_the_channel_set():
    names = channel_names(load_data_config("era5_5p6deg").channels)
    for stem in ("pilot", "smoke", "overfit"):
        assert set(load_train_settings(stem).evaluation.fields) <= set(names)
    for stem in ("pilot", "smoke"):
        assert set(load_full_settings(stem).fields) <= set(names)


def test_every_experiment_uses_the_standard_seed():
    assert DEFAULT_SEED == 42
    for path in (CONFIG_ROOT / "experiments").glob("*.yaml"):
        assert yaml.safe_load(path.read_text()).get("seed", DEFAULT_SEED) == DEFAULT_SEED, path
    for path in (CONFIG_ROOT / "train").glob("*.yaml"):
        evaluation = yaml.safe_load(path.read_text())["evaluation"]
        assert evaluation.get("seed", DEFAULT_SEED) == DEFAULT_SEED, path
    for path in (CONFIG_ROOT / "evaluation").glob("*.yaml"):
        assert yaml.safe_load(path.read_text()).get("seed", DEFAULT_SEED) == DEFAULT_SEED, path


def test_defaults_follow_the_standard_seed():
    assert load_experiment("pilot_wind_s").seed == DEFAULT_SEED
    assert load_train_settings("pilot").evaluation.seed == DEFAULT_SEED
    assert load_full_settings("pilot").seed == DEFAULT_SEED
    spec = ExperimentSpec(name="n", data="d", model="m", train="t", evaluation="e")
    assert spec.seed == DEFAULT_SEED


def test_loss_levels_cover_the_data_levels():
    data = load_data_config("era5_5p6deg")
    levels = set(data.channels.levels)
    for stem in ("pilot", "smoke", "overfit"):
        assert levels <= set(load_train_settings(stem).source_levels)


def test_command_line_scripts_start():
    environment = {
        "PYTHONPATH": str(PROJECT_ROOT / "src"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    for script in (
        "train",
        "finetune",
        "cooldown",
        "evaluate",
        "smoke",
        "plot_runs",
        "compare_runs",
        "package_runs",
        "final_evaluation",
        "final_summary",
        "prepare_data",
    ):
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / f"{script}.py"), "--help"],
            capture_output=True,
            text=True,
            env={**os.environ, **environment},
        )
        assert result.returncode == 0, (script, result.stderr)


def test_scale_matched_notebook_runs_the_model_and_its_control_through_all_jobs():
    source = notebook_source(SCALE_MATCHED_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["scaled"]' in source
    assert 'SECOND_GPU_VARIANTS = ["pooled3_channel_complete"]' in source
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS)), (1, queue(SECOND_GPU_VARIANTS))]" in source
    assert "scale_matched_results.zip" in source and "DEADLINE" not in source
    for variant in ("scaled", "pooled3_channel_complete"):
        pretraining, finetuning = load_experiment(f"pilot_{variant}"), load_experiment(f"finetune_{variant}")
        assert (pretraining.data, pretraining.train, pretraining.seed) == ("era5_5p6deg", "pilot_25k", 42)
        assert (finetuning.data, finetuning.train) == ("era5_1p5deg_south_asia", "finetune")
        assert finetuning.pretrained == f"pilot_{variant}/ema_weights.pt"
    assert load_experiment("finetune_scaled").adaptation == "slepian_and_pointwise"


def test_scale_matched_v3_notebook_runs_the_model_and_wind_s_through_all_jobs():
    source = notebook_source(SCALE_MATCHED_V3_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["scaled_v3"]' in source
    assert 'SECOND_GPU_VARIANTS = ["wind_s_25k"]' in source
    assert "PLACEMENT = [(0, queue(FIRST_GPU_VARIANTS)), (1, queue(SECOND_GPU_VARIANTS))]" in source
    assert "scale_matched_v3_results.zip" in source and "DEADLINE" not in source
    for variant in ("scaled_v3", "wind_s_25k"):
        pretraining, finetuning = load_experiment(f"pilot_{variant}"), load_experiment(f"finetune_{variant}")
        assert (pretraining.data, pretraining.train, pretraining.seed) == ("era5_5p6deg", "pilot_25k", 42)
        assert (finetuning.data, finetuning.train) == ("era5_1p5deg_south_asia", "finetune")
        assert finetuning.pretrained == f"pilot_{variant}/ema_weights.pt"
    assert load_experiment("finetune_scaled_v3").adaptation == "delta_and_pointwise"


def test_wiener_notebook_runs_both_sizes_at_both_budgets_and_wind_s_at_the_short_one():
    source = notebook_source(WIENER_NOTEBOOK)
    assert 'FIRST_GPU_VARIANTS = ["wiener_wide_25k", "wiener_small_25k"]' in source
    assert 'SECOND_GPU_VARIANTS = ["wind_s_12k5", "wiener_wide_12k5", "wiener_small_12k5"]' in source
    assert "gaussian_prior.py" in source and "wiener_budget_results.zip" in source
    assert "era5_5p6deg.npz" in source and "era5_1p5deg_south_asia.npz" in source
    variants = ["wiener_small_25k", "wiener_small_12k5", "wiener_wide_25k", "wiener_wide_12k5", "wind_s_12k5"]
    for variant in variants:
        pretraining, finetuning = load_experiment(f"pilot_{variant}"), load_experiment(f"finetune_{variant}")
        steps = load_train_settings(pretraining.train).steps
        assert (pretraining.data, pretraining.seed, steps) == ("era5_5p6deg", 42, 25000 if variant.endswith("25k") else 12500)
        assert (finetuning.data, finetuning.train) == ("era5_1p5deg_south_asia", "finetune")
        assert finetuning.pretrained == f"pilot_{variant}/ema_weights.pt"
        assert finetuning.adaptation == ("full" if variant.startswith("wind") else "delta_and_pointwise")


def test_wiener_colab_notebook_runs_all_five_runs_on_one_gpu_and_skips_finished_jobs():
    source = notebook_source(WIENER_COLAB_NOTEBOOK)
    assert 'VARIANTS = ["wiener_small_25k", "wiener_wide_25k", "wind_s_12k5", "wiener_wide_12k5", "wiener_small_12k5"]' in source
    assert "place_queues([(0, JOBS)], 1)" in source and "if not finished(job)" in source
    assert "google.colab" in source and "/kaggle" not in source and "kagglehub" in source
    assert "gaussian_prior.py" in source and "wiener_budget_results.zip" in source
    assert '"final.pt"' in source and '"final_evaluation.json"' in source
