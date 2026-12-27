"""Сценарии обучения PINN для гауссова импульса.

Бэкенд обучения загружается только при вызове операции.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import PinnGaussianConfig

if TYPE_CHECKING:
    from lle.runs.runs import Run

    from .config import ExtensionConfig

__all__ = ["PinnGaussianConfig", "train", "train_run", "resume", "extend", "transfer"]


def train_run(config: PinnGaussianConfig) -> Run:
    """Обучает новую модель и возвращает Run."""
    from .workflow import train_run as execute

    return execute(config)


train = train_run


def resume(source: Run | str) -> Run:
    """Возобновляет незавершённый Run по объекту Run или его ID."""
    from .workflow import resume as execute

    return execute(source)


def extend(
    source: Run | str,
    steps: int,
    *,
    from_step: int | None = None,
    options: ExtensionConfig | None = None,
) -> Run:
    """Добавляет шаги обучения в новом дочернем Run."""
    from .workflow import extend as execute

    return execute(source, steps, from_step=from_step, options=options)


def transfer(
    source: Run | str,
    config: PinnGaussianConfig | None = None,
    *,
    from_step: int | None = None,
) -> Run:
    """Переносит веса в новый Run с новым состоянием оптимизатора."""
    from .workflow import transfer as execute

    return execute(source, config, from_step=from_step)
