"""Спектр вещественной линеаризации LLE и модальные амплитуды."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgWarning, eig, solve

from lle.numerics.grid import PeriodicGrid
from lle.numerics.lle import jacobian
from lle.numerics.types import State
from lle.physics.equation import LLEParameters
from lle.physics.fields import Field


@dataclass(frozen=True, eq=False)
class StabilitySpectrum:
    """Столбцы V и W в координатах [Re(psi), Im(psi)] удовлетворяют W^H V = I."""

    eigenvalues: np.ndarray
    right_eigenvectors: np.ndarray
    left_eigenvectors: np.ndarray
    tolerance: float

    @property
    def spectral_abscissa(self) -> float:
        return float(self.eigenvalues.real.max())

    @property
    def unstable_modes(self) -> np.ndarray:
        """Индексы возвращенных мод с Re(lambda) > tolerance."""
        return np.flatnonzero(self.eigenvalues.real > self.tolerance)

    @property
    def neutral_modes(self) -> np.ndarray:
        """Индексы мод в полосе |Re(lambda)| <= tolerance, включая моду сдвига."""
        return np.flatnonzero(np.abs(self.eigenvalues.real) <= self.tolerance)

    def project(self, perturbation: State) -> np.ndarray:
        """Амплитуды W^H h для комплексных полей формы (..., N), результат (..., K)."""
        if (
            not perturbation.ndim
            or 2 * perturbation.shape[-1] != self.left_eigenvectors.shape[0]
        ):
            raise ValueError("Perturbation size does not match the spectrum")
        packed = np.concatenate((perturbation.real, perturbation.imag), axis=-1)
        return packed @ self.left_eigenvectors.conj()


def stability_spectrum(
    equation: LLEParameters,
    grid: PeriodicGrid,
    state: State,
    *,
    num_modes: int | None = None,
    tolerance: float = 1e-7,
) -> StabilitySpectrum:
    """Плотный спектр в порядке убывания Re(lambda). num_modes ограничивает выдачу.

    Правые векторы имеют единичную евклидову норму. Двойственный базис
    учитывает кратные собственные значения до усечения набора мод.
    """
    size = 2 * grid.num_points
    count = size if num_modes is None else num_modes
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= size:
        raise ValueError("Number of modes must be between 1 and 2N")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Stability tolerance must be finite and nonnegative")
    values, right = eig(jacobian(equation, grid, state))
    indices = np.argsort(-values.real, kind="stable")[:count]
    # Для кратных корней попарной нормировки левых векторов недостаточно.
    targets = np.zeros((size, count))
    targets[indices, np.arange(count)] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        try:
            left = solve(right.conj().T, targets, assume_a="gen")
        except (LinAlgWarning, np.linalg.LinAlgError) as error:
            raise np.linalg.LinAlgError(
                "Eigenvectors do not form a reliable basis"
            ) from error
    return StabilitySpectrum(values[indices], right[:, indices], left, float(tolerance))


def field_spectrum(
    equation: LLEParameters,
    field: Field,
    *,
    num_modes: int | None = None,
    tolerance: float = 1e-7,
) -> StabilitySpectrum:
    """Строит периодическую сетку по координатам комплексного поля."""
    return stability_spectrum(
        equation,
        PeriodicGrid.from_theta(field.theta),
        field.values,
        num_modes=num_modes,
        tolerance=tolerance,
    )
