"""Начальные поля, общие для численных методов и PINN."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray


def _gaussian_field(theta, amplitude, width) -> NDArray[np.complex128]:
    return (amplitude * np.exp(-0.5 * (theta / width) ** 2)).astype(np.complex128)


@dataclass(frozen=True)
class GaussianPulse:
    amplitude: float
    width: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.width) or self.width <= 0:
            raise ValueError("Pulse width must be finite and positive")

    def __call__(self, theta: NDArray[np.floating]) -> NDArray[np.complex128]:
        return _gaussian_field(theta, self.amplitude, self.width)


@dataclass(frozen=True)
class PulseRanges:
    """Диапазоны амплитуды и ширины гауссовых импульсов."""

    amplitude: tuple[float, float] | None = None
    width: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name, (low, high) in self.axes:
            if not (isfinite(low) and isfinite(high) and low < high):
                raise ValueError(f"{name} range must have finite increasing bounds")
        if self.width and self.width[0] <= 0:
            raise ValueError("Pulse width must be positive")

    @property
    def axes(self) -> tuple[tuple[str, tuple[float, float]], ...]:
        return tuple(
            (name, bounds)
            for name, bounds in (("amplitude", self.amplitude), ("width", self.width))
            if bounds is not None
        )

    def coordinates(
        self, *, amplitude: float | None = None, width: float | None = None
    ) -> list[float]:
        values = {"amplitude": amplitude, "width": width}
        result = []
        for name, (low, high) in self.axes:
            value = values.pop(name)
            if value is None or not low <= value <= high:
                raise ValueError(f"Expected {name} in [{low}, {high}]")
            result.append(value)
        if any(value is not None for value in values.values()):
            raise ValueError("Specify only the variable pulse parameters")
        return result


@dataclass(frozen=True)
class GaussianPulseFamily(GaussianPulse):
    """Семейство с опорным импульсом amplitude, width для записи поля."""

    ranges: PulseRanges

    def __post_init__(self) -> None:
        super().__post_init__()
        self.ranges.coordinates(**self.reference_parameters)

    @property
    def reference_parameters(self) -> dict[str, float]:
        return {name: getattr(self, name) for name, _ in self.ranges.axes}

    def at(
        self, *, amplitude: float | None = None, width: float | None = None
    ) -> GaussianPulse:
        """Выбирает один импульс по значениям переменных параметров."""
        self.ranges.coordinates(amplitude=amplitude, width=width)
        return GaussianPulse(
            self.amplitude if amplitude is None else amplitude,
            self.width if width is None else width,
        )

    def parameters_from_columns(self, columns):
        """Читает параметры строк в порядке осей семейства."""
        if columns.ndim != 2 or columns.shape[1] != len(self.ranges.axes):
            raise ValueError("Parameter columns do not match the pulse family")
        amplitude = columns[:, :1] if self.ranges.amplitude else self.amplitude
        width = columns[:, -1:] if self.ranges.width else self.width
        return amplitude, width

    def field(
        self, theta: NDArray[np.floating], parameter_columns: NDArray[np.floating]
    ) -> NDArray[np.complex128]:
        """Вычисляет поле в каждой координате для соответствующей строки параметров."""
        if theta.ndim != 1 or len(theta) != len(parameter_columns):
            raise ValueError("Expected one coordinate per pulse parameter row")
        amplitude, width = self.parameters_from_columns(parameter_columns)
        return _gaussian_field(theta[:, None], amplitude, width)[:, 0]
