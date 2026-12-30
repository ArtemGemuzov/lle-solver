from typing import Self

import numpy as np
from numpy.typing import NDArray

from lle.physics.geometry import periodic_coordinates, uniform_spacing


class PeriodicGrid:
    def __init__(self, num_points: int, length: float = 2 * np.pi) -> None:
        self.num_points = num_points
        self.length = length
        self.spacing = length / num_points

        self.theta = periodic_coordinates(num_points, length)
        self.wavenumbers = (
            2 * np.pi / length * np.fft.fftfreq(num_points, d=1.0 / num_points)
        )

    @classmethod
    def from_theta(cls, theta: NDArray[np.float64]) -> Self:
        """Создаёт сетку из возрастающих равномерных координат без повторной границы.

        Период равен числу узлов, умноженному на шаг. Координаты копируются
        с сохранением исходного начала отсчёта.
        """
        theta = np.asarray(theta, dtype=np.float64)
        if theta.ndim != 1 or not np.isfinite(theta).all():
            raise ValueError(
                "Coordinates must be a one-dimensional array of finite numbers"
            )
        spacing = uniform_spacing(theta)
        if spacing <= 0:
            raise ValueError("Coordinates must be strictly increasing")
        # Разность крайних узлов уменьшает ошибку округления при восстановлении периода.
        length = theta.size * ((theta[-1] - theta[0]) / (theta.size - 1))
        if not np.isfinite(length):
            raise ValueError("Period length must be finite")
        grid = cls(theta.size, length)
        grid.theta = theta.copy()
        return grid

    def distance(self, first: float, second: float) -> float:
        """Вычисляет кратчайшее расстояние между двумя координатами по кольцу."""
        arc = abs(second - first) % self.length
        return min(arc, self.length - arc)
