"""Сценарии запуска PINN для гауссова импульса."""

import shutil
from functools import partial
from pathlib import Path

import numpy as np
import torch

from lle.pinn import solver
from lle.pinn.features import PeriodicFeatures
from lle.pinn.model import build_problem_network
from lle.pinn.parameters import NetworkParameters, RADParameters
from lle.runs.checkpoint import load_checkpoint
from lle.runs.runs import PROJECT_ROOT, Run, create_run, get_run, resume_run
from lle.workflows.pinn_gaussian.config import ExtensionConfig, PinnGaussianConfig

from .diagnostics import TrainingDiagnostics, restore_diagnostics
from .outputs import (
    checkpoint_path,
    save_results,
    save_stage,
    save_training_checkpoint,
    training_runtime,
)

# Сохраняем идентификатор сценария для совместимости с существующими Run.
DEFAULT_SCRIPT = PROJECT_ROOT / "scripts/pinn_gaussian.py"


def _source(source: Run | str) -> Run:
    return get_run(source) if isinstance(source, str) else source


def _record_runtime(run: Run) -> None:
    runtime = training_runtime(torch.get_default_device())
    metadata = run.load_metadata()
    metadata["runtime"] = runtime
    run.save_metadata(metadata)
    print(f"Запуск: {run.id}", flush=True)
    print(f"Устройство: {runtime['device']} ({runtime['device_name']})", flush=True)


def _inputs(config: PinnGaussianConfig):
    problem = config.to_problem()
    torch.manual_seed(config.training.seed)
    network = build_problem_network(
        problem,
        NetworkParameters(**config.network.model_dump()),
    )
    return network, problem.equation, problem.domain, problem.initial


def load_network(source: Run | str, *, step: int | None = None) -> torch.nn.Module:
    """Загружает обученную сеть на CPU для предсказания поля и оценки невязки."""
    run = _source(source)
    config = run.load_config(PinnGaussianConfig)
    if step is None:
        weights = torch.load(
            run.path / "model.pt", map_location="cpu", weights_only=True
        )["model_state_dict"]
    else:
        weights = load_checkpoint(checkpoint_path(run, step))["model"]
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        network = build_problem_network(
            config.to_problem(),
            NetworkParameters(**config.network.model_dump()),
        )
    network.load_state_dict(weights, assign=True)
    return network.eval()


def _keywords(run: Run, config: PinnGaussianConfig) -> solver.TrainingKeywords:
    _record_runtime(run)
    training = config.training
    checkpoint = config.checkpoint
    keywords: solver.TrainingKeywords = {
        "interior_points": config.domain.interior_points,
        "initial_points": config.domain.initial_points,
        "learning_rate": training.learning_rate,
        "initial_weight": training.initial_weight,
        "resample_every": training.resample_every,
        "log_every": training.log_every,
        "seed": training.seed,
        "loss": config.loss_parameters(),
        "rad": RADParameters(**config.sampling.rad.model_dump())
        if config.sampling.rad
        else None,
        "on_stage_end": partial(save_stage, run, config),
        "on_checkpoint": partial(save_training_checkpoint, run, config),
        "checkpoint_every": (
            checkpoint.update_latest_every_steps,
            checkpoint.keep_snapshot_every_steps,
        )
        if checkpoint.keep_snapshot_every_steps is not None
        else checkpoint.update_latest_every_steps,
    }
    options = config.diagnostics
    if options.model_dump(exclude_none=True):
        keywords["diagnostics"] = TrainingDiagnostics(run.path, config)
    return keywords


def clear_resumed_outputs(path: Path, completed_stages: int) -> None:
    """Удаляет результаты, которые предстоит пересчитать после возобновления."""
    for name in (
        "losses.csv",
        "loss_weights.csv",
        "causal_stages.csv",
        "model.pt",
        "field_evolution.npz",
        "sampling.csv",
        "sampling_histograms.npz",
    ):
        (path / name).unlink(missing_ok=True)
    for stage in path.glob("stage_*"):
        suffix = stage.name.removeprefix("stage_")
        if stage.is_dir() and suffix.isdigit() and int(suffix) > completed_stages:
            shutil.rmtree(stage)


def train_run(
    config: PinnGaussianConfig, *, script: str | Path = DEFAULT_SCRIPT
) -> Run:
    """Обучает новую модель и возвращает завершённый Run."""
    with create_run(config, script=script) as run:
        solution = solver.train(
            *_inputs(config), steps=config.training.iterations, **_keywords(run, config)
        )
        save_results(run, config, solution.model, solution.history)
    return run


def resume(source: Run | str) -> Run:
    """Продолжает незавершённый Run с последнего чекпоинта."""
    source = _source(source)
    with resume_run(source.path) as run:
        saved = load_checkpoint(run.path / "checkpoint.pt")
        config = PinnGaussianConfig.model_validate(saved["config"])
        if config != run.load_config(PinnGaussianConfig):
            raise ValueError(
                "Checkpoint configuration differs from the run configuration"
            )
        schedule = saved["schedule"]
        restore_diagnostics(
            config.diagnostics, run.path, run.path, saved["train_state"]["step"]
        )
        clear_resumed_outputs(run.path, len(schedule["history"]) if schedule else 0)
        solution = solver.resume(
            *_inputs(config),
            state=saved,
            steps=config.training.iterations,
            **_keywords(run, config),
        )
        save_results(run, config, solution.model, solution.history)
    return run


def _parent_checkpoint(source: Run, from_step: int | None) -> dict:
    parent = load_checkpoint(checkpoint_path(source, from_step))
    if from_step is not None and parent["train_state"]["step"] != from_step:
        raise ValueError("Archived checkpoint step differs from the requested step")
    return parent


def extend(
    source: Run | str,
    steps: int,
    *,
    from_step: int | None = None,
    options: ExtensionConfig | None = None,
    script: str | Path = DEFAULT_SCRIPT,
) -> Run:
    """Создаёт дочерний Run с дополнительными шагами и состоянием Adam."""
    source = _source(source)
    parent = _parent_checkpoint(source, from_step)
    options = options or ExtensionConfig()
    source_config = PinnGaussianConfig.model_validate(parent["config"])
    budget = solver.extension_budget(parent, steps, source_config.loss_parameters())
    parameters = source_config.model_dump(mode="json")
    parameters["training"]["iterations"] = budget
    if options.tanh_float64 is not None:
        parameters["network"]["tanh_float64"] = options.tanh_float64
    if options.log_every is not None:
        parameters["training"]["log_every"] = options.log_every
    if options.checkpoint is not None:
        parameters["checkpoint"] = options.checkpoint.model_dump()
    if options.diagnostics is not None:
        parameters["diagnostics"] = options.diagnostics.model_dump()
    config = PinnGaussianConfig.model_validate(parameters)
    # Меняем только загруженную копию, до записи стартового снимка дочернего Run.
    if options.reset_adam:
        parent["optimizer"]["state"].clear()
    if options.freeze_points or options.rad_seed is not None:
        sampling = parent.get("sampling")
        if not sampling or sampling["kind"] != "rad":
            raise ValueError("Sampling interventions require a RAD checkpoint")
        sampling["frozen"] = options.freeze_points
        if options.rad_seed is not None:
            sampling["rng"] = np.random.default_rng(
                options.rad_seed
            ).bit_generator.state
    metadata: dict[str, object] = {
        "parent_run_id": source.id,
        "parent_step": parent["train_state"]["step"],
        "parent_mode": "extend",
        "extension": options.model_dump(mode="json", exclude_defaults=True),
    }
    with create_run(config, script=script, extra_metadata=metadata) as run:
        if options.diagnostics is None:
            restore_diagnostics(
                config.diagnostics, source.path, run.path, parent["train_state"]["step"]
            )
        save_training_checkpoint(run, config, parent)
        solution = solver.extend(
            *_inputs(config), state=parent, steps=steps, **_keywords(run, config)
        )
        save_results(run, config, solution.model, solution.history)
    return run


def transfer(
    source: Run | str,
    config: PinnGaussianConfig | None = None,
    *,
    from_step: int | None = None,
    script: str | Path = DEFAULT_SCRIPT,
) -> Run:
    """Переносит веса в новый Run; оптимизатор и счётчики создаются заново."""
    source = _source(source)
    if config is None:
        config = source.load_config(PinnGaussianConfig)
    parent = _parent_checkpoint(source, from_step)
    source_config = PinnGaussianConfig.model_validate(parent["config"])
    architecture = source_config.network.model_copy(
        update={"tanh_float64": config.network.tanh_float64}
    )
    if architecture != config.network:
        raise ValueError("Weight transfer requires matching network architectures")
    if source_config.domain.length != config.domain.length:
        raise ValueError("Weight transfer requires matching domain.length")
    features = PeriodicFeatures.from_problem(
        source_config.to_problem(),
        source_config.network.spatial_harmonics,
    )
    metadata = {
        "parent_run_id": source.id,
        "parent_step": parent["train_state"]["step"],
        "parent_mode": "init",
    }
    with create_run(config, script=script, extra_metadata=metadata) as run:
        solution = solver.transfer(
            *_inputs(config),
            state=parent,
            steps=config.training.iterations,
            source_features=features,
            **_keywords(run, config),
        )
        save_results(run, config, solution.model, solution.history)
    return run


train = train_run
