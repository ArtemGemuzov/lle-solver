from typing import overload

import numpy as np
from numpy.typing import NDArray

from lle.physics.fields import (
    DEFAULT_TIME_TOLERANCE,
    Field,
    FieldEvolution,
    Intensity,
    IntensityEvolution,
)


def time_mask(
    times: NDArray[np.float64], start: float, end: float
) -> NDArray[np.bool_]:
    return (times >= start) & (times <= end)


def tail_mask(
    times: NDArray[np.float64],
    *,
    fraction: float,
) -> NDArray[np.bool_]:
    if not 0 < fraction <= 1:
        raise ValueError("Time interval fraction must be in (0, 1]")
    start = times[-1] - fraction * (times[-1] - times[0])
    return time_mask(times, start, times[-1])


def relative_l2_error(
    values: NDArray[np.complex128],
    reference: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """Относительное отличие по последней оси; 0/0 = 0, ненулевое/0 = inf."""
    difference = np.linalg.norm(values - reference, axis=-1)
    scale = np.linalg.norm(reference, axis=-1)
    error = np.full(np.shape(difference), np.inf, dtype=float)
    np.divide(difference, scale, out=error, where=scale != 0)
    return np.where((scale == 0) & (difference == 0), 0.0, error)


@overload
def relative_field_l2_error(field: Field, reference: Field) -> float: ...
@overload
def relative_field_l2_error(
    field: FieldEvolution, reference: Field | FieldEvolution
) -> NDArray[np.float64]: ...


def relative_field_l2_error(
    field: Field | FieldEvolution, reference: Field | FieldEvolution
) -> float | NDArray[np.float64]:
    """Вычисляет относительную L2-ошибку комплексного поля по пространству.

    Для эволюции возвращает ошибку каждого кадра относительно одного эталонного
    поля или соответствующего кадра эталонной эволюции. Пространственные сетки
    должны совпадать точно, времена кадров - с абсолютным допуском DEFAULT_TIME_TOLERANCE.
    """
    if not np.array_equal(field.theta, reference.theta):
        raise ValueError("Field grids must match")
    if isinstance(field, Field):
        if isinstance(reference, FieldEvolution):
            raise TypeError("A single field requires a single reference field")
        return float(relative_l2_error(field.values, reference.values))
    if isinstance(reference, FieldEvolution) and (
        field.times.shape != reference.times.shape
        or not np.allclose(
            field.times, reference.times, rtol=0, atol=DEFAULT_TIME_TOLERANCE
        )
    ):
        raise ValueError("Field evolution times must match")
    return relative_l2_error(field.values, reference.values)


@overload
def spatial_contrast(intensity: Intensity) -> float: ...
@overload
def spatial_contrast(intensity: IntensityEvolution) -> NDArray[np.float64]: ...


def spatial_contrast(
    intensity: Intensity | IntensityEvolution,
) -> float | NDArray[np.float64]:
    """Контраст по последней оси; нулевой профиль имеет нулевой контраст."""
    values = intensity.values
    mean = values.mean(axis=-1)
    result = np.zeros(np.shape(mean), dtype=float)
    np.divide(np.ptp(values, axis=-1), mean, out=result, where=mean != 0)
    return float(result) if isinstance(intensity, Intensity) else result
