"""Повторяет цепочку PINN для гауссова начального условия.

Запуск из корня репозитория на GPU-сервере:
  conda activate a.gemuzov
  PYTHONPATH="$PWD/src" python scripts/pinn_time_transfer.py --dry-run
  PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0 nohup python -u scripts/pinn_time_transfer.py > pinn_time_transfer_a15.log 2>&1 < /dev/null &
"""

import argparse
import os
from pathlib import Path

from lle.config import load_config
from lle.runs.runs import Run, get_run
from lle.workflows.pinn_gaussian.config import PinnGaussianConfig

BASE_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "experiments/06_pinn-rad-sampling/rad_config.yaml"
)
STAGES = (
    (5.0, 2_000_000, "0.001", None),
    (6.0, 2_000_000, "0.0001", 100_000),
    (7.0, 300_000, "0.0001", 100_000),
    (10.0, 2_000_000, "0.0001", 100_000),
    (15.0, 2_000_000, "0.0001", 100_000),
    (30.0, 4_000_000, "0.0001", 250_000),
)


def stage_configs(amplitude: float) -> tuple[PinnGaussianConfig, ...]:
    return tuple(
        load_config(
            PinnGaussianConfig,
            BASE_CONFIG,
            (
                f"initial.amplitude={amplitude}",
                f"domain.time_end={horizon}",
                f"training.iterations={iterations}",
                f"training.learning_rate={lr}",
                "training.resample_every=100",
                "sampling.rad.replace=false",
                "checkpoint.update_latest_every_steps=1000",
                f"checkpoint.keep_snapshot_every_steps={archive or 'null'}",
            ),
        )
        for horizon, iterations, lr, archive in STAGES
    )


def chain_stage(run: Run, configs: tuple[PinnGaussianConfig, ...]) -> int:
    config = run.load_config(PinnGaussianConfig)
    if config not in configs:
        raise ValueError(f"Run {run.id} does not match any stage in this chain")
    index = configs.index(config)
    for expected in reversed(configs[:index]):
        metadata = run.load_metadata()
        parent_id = metadata.get("parent_run_id")
        if (
            not parent_id
            or metadata.get("parent_mode") != "init"
            or metadata.get("parent_step") != expected.training.iterations
        ):
            raise ValueError(
                f"Run {run.id} does not follow the expected transfer chain"
            )
        try:
            run = get_run(parent_id)
        except FileNotFoundError:
            # Для переноса достаточно текущего чекпоинта даже без копий предков.
            return index
        if run.load_config(PinnGaussianConfig) != expected:
            raise ValueError(f"Run {run.id} does not match the expected stage")
    if run.load_metadata().get("parent_run_id") is not None:
        raise ValueError(f"The first stage, {run.id}, must be trained from scratch")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--amplitude", type=float, default=1.5)
    parser.add_argument(
        "--from-run", metavar="RUN_ID", help="Продолжить цепочку с указанного этапа"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Показать план без обучения"
    )
    args = parser.parse_args()
    configs = stage_configs(args.amplitude)
    parent = None
    resume_parent = False
    if args.from_run:
        try:
            parent = get_run(args.from_run)
            index = chain_stage(parent, configs)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        resume_parent = parent.load_metadata()["status"] != "complete"
        action = "Возобновить" if resume_parent else "Использовать"
        print(
            f"{action} Run {parent.id}, T = {configs[index].domain.time_end:g}",
            flush=True,
        )
        configs = configs[index + 1 :]
    print(f"Начальная амплитуда: {args.amplitude:g}", flush=True)
    for config in configs:
        print(
            f"T = {config.domain.time_end:g}, шагов: {config.training.iterations}, "
            f"lr = {config.training.learning_rate:g}, "
            f"архив: {config.checkpoint.keep_snapshot_every_steps or '-'}",
            flush=True,
        )
    if args.dry_run:
        return

    os.environ["DDE_BACKEND"] = "pytorch"
    from lle.workflows.pinn_gaussian.workflow import resume, train_run, transfer

    if resume_parent:
        assert parent is not None
        parent = resume(parent)
    for config in configs:
        if parent is None:
            parent = train_run(config, script=__file__)
        else:
            parent = transfer(parent, config, script=__file__)
        print(f"T = {config.domain.time_end:g}, завершен Run {parent.id}", flush=True)


if __name__ == "__main__":
    main()
