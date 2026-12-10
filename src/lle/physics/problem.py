from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from lle.physics.equation import LLEParameters
from lle.physics.initial import GaussianPulseFamily, PulseRanges

InitialField = Callable[[NDArray[np.floating]], NDArray[np.complex128]]


@dataclass(frozen=True)
class RingDomain:
    """Кольцо длины length на интервале времени от нуля до time_end."""

    length: float
    time_end: float

    def __post_init__(self) -> None:
        if not isfinite(self.length) or self.length <= 0:
            raise ValueError("Ring length must be finite and positive")
        if not isfinite(self.time_end) or self.time_end <= 0:
            raise ValueError("End time must be finite and positive")


@dataclass(frozen=True)
class LLEProblem:
    """Постановка LLE на кольце для интервала времени от нуля до time_end.

    initial принимает вектор координат theta и возвращает комплексное поле той же формы.
    """

    equation: LLEParameters
    initial: InitialField
    length: float
    time_end: float

    @property
    def domain(self) -> RingDomain:
        return RingDomain(self.length, self.time_end)

    @property
    def pulse_ranges(self) -> PulseRanges:
        return (
            self.initial.ranges
            if isinstance(self.initial, GaussianPulseFamily)
            else PulseRanges()
        )

    def for_pulse(
        self, *, amplitude: float | None = None, width: float | None = None
    ) -> "LLEProblem":
        """Сохраняет уравнение и область при выборе одного импульса семейства."""
        if not isinstance(self.initial, GaussianPulseFamily):
            raise ValueError(
                "Selecting pulse parameters requires a GaussianPulseFamily"
            )
        return replace(self, initial=self.initial.at(amplitude=amplitude, width=width))

    def __post_init__(self) -> None:
        RingDomain(self.length, self.time_end)
