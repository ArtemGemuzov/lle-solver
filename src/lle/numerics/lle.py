import numpy as np

from lle.numerics.grid import PeriodicGrid
from lle.numerics.types import State, Symbol, Wavenumbers
from lle.physics.equation import LLEParameters


def linear_operator(equation: LLEParameters, wavenumbers: Wavenumbers) -> Symbol:
    return -1.0 - 1j * equation.detuning + 1j * equation.beta2 / 2.0 * wavenumbers**2


def nonlinear_term(equation: LLEParameters, state: State) -> State:
    return equation.pump_amplitude + 1j * np.abs(state) ** 2 * state


def _check_grid(grid: PeriodicGrid, state: State, *, single: bool = False) -> None:
    if (
        not state.ndim
        or state.shape[-1] != grid.num_points
        or (single and state.ndim != 1)
    ):
        raise ValueError("Field shape does not match the periodic grid")


def _linear(equation: LLEParameters, grid: PeriodicGrid, state: State) -> State:
    return np.fft.ifft(linear_operator(equation, grid.wavenumbers) * np.fft.fft(state))


def rhs(equation: LLEParameters, grid: PeriodicGrid, state: State) -> State:
    """Правая часть LLE для поля или набора полей с theta по последней оси."""
    _check_grid(grid, state)
    return _linear(equation, grid, state) + nonlinear_term(equation, state)


def jacobian_action(
    equation: LLEParameters, grid: PeriodicGrid, state: State, perturbation: State
) -> State:
    """Действие вещественной линеаризации на одно или несколько комплексных возмущений."""
    _check_grid(grid, state, single=True)
    _check_grid(grid, perturbation)
    return _linear(equation, grid, perturbation) + 1j * (
        2 * np.abs(state) ** 2 * perturbation + state**2 * perturbation.conj()
    )


def jacobian(equation: LLEParameters, grid: PeriodicGrid, state: State) -> np.ndarray:
    """Матрица 2N x 2N в координатах [Re(psi), Im(psi)]."""
    _check_grid(grid, state, single=True)
    # Производная кубического члена содержит h и conj(h).
    a = _linear(equation, grid, np.eye(grid.num_points)).T
    a[np.diag_indices(grid.num_points)] += 2j * np.abs(state) ** 2
    b = np.diag(1j * state**2)
    return np.block([[(a + b).real, -(a - b).imag], [(a + b).imag, (a - b).real]])
