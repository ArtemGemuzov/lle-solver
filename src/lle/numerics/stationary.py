"""Стационарные решения LLE на периодическом кольце."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import brentq

from lle.numerics.grid import PeriodicGrid
from lle.numerics.lle import jacobian, rhs
from lle.numerics.types import State
from lle.physics.equation import LLEParameters
from lle.physics.fields import Field
from lle.physics.problem import LLEProblem


def homogeneous_states(equation: LLEParameters) -> np.ndarray:
    """Различные комплексные амплитуды однородных решений в порядке роста интенсивности."""
    delta = equation.detuning
    pump = equation.pump_amplitude
    power = pump**2
    if not isfinite(power) or not isfinite(delta):
        raise ValueError("Pump power and detuning must be finite")
    if power == 0:
        return np.array([0j])

    def balance(intensity):
        return intensity * (1 + (delta - intensity) ** 2) - power

    # I <= F^2. Экстремумы кубического полинома разделяют монотонные ветви.
    bounds = [0.0, power]
    if delta >= sqrt(3):
        spread = sqrt(max(delta**2 - 3, 0.0))
        for t in ((2 * delta - spread) / 3, (2 * delta + spread) / 3):
            if bounds[-2] < t < power:
                bounds.insert(-1, t)
    roots = []
    previous = 0.0
    f_prev = -power
    for t in bounds[1:]:
        f = balance(t)
        if abs(f) <= 8 * np.finfo(float).eps * power:
            # В точке поворота знак не меняется.
            roots.append(t)
            f = 0.0
        elif f_prev != 0 and np.signbit(f_prev) != np.signbit(f):
            roots.append(brentq(balance, previous, t, xtol=np.finfo(float).tiny))
        previous, f_prev = t, f
    return pump / (1 + 1j * (delta - np.asarray(roots)))


@dataclass(frozen=True, eq=False)
class StationaryResult:
    """Состояние после последнего принятого шага и абсолютная норма L2 невязки на узлах."""

    field: Field
    residual_norm: float
    converged: bool
    iterations: int

    @property
    def state(self) -> State:
        return self.field.values


def find_stationary_state(
    equation: LLEParameters,
    grid: PeriodicGrid,
    initial_guess: State,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
) -> StationaryResult:
    """Уточняет комплексное поле методом Ньютона с уменьшением шага по норме rhs."""
    if not isfinite(tolerance) or tolerance <= 0 or max_iterations < 0:
        raise ValueError(
            "Expected a positive tolerance and a nonnegative iteration limit"
        )
    state = np.array(initial_guess, dtype=np.complex128, copy=True)
    if state.shape != (grid.num_points,) or not np.isfinite(state).all():
        raise ValueError("Expected one finite initial field on the grid")
    residual = rhs(equation, grid, state)
    norm = float(np.linalg.norm(residual))
    iterations = 0
    while norm > tolerance and iterations < max_iterations:
        # Свобода сдвига профиля по кольцу может дать нулевую моду.
        step = lstsq(
            jacobian(equation, grid, state),
            -np.r_[residual.real, residual.imag],
            cond=np.finfo(float).eps * 2 * grid.num_points,
            lapack_driver="gelsy",
        )[0]
        u, v = np.split(step, 2)
        direction = u + 1j * v
        for backtrack in range(24):
            trial = state + 0.5**backtrack * direction
            value = rhs(equation, grid, trial)
            trial_norm = float(np.linalg.norm(value))
            if trial_norm < norm:
                state, residual, norm = trial, value, trial_norm
                iterations += 1
                break
        else:
            break
    return StationaryResult(
        Field(grid.theta.copy(), state), norm, norm <= tolerance, iterations
    )


def find_stationary_field(
    problem: LLEProblem,
    *,
    num_points: int,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
) -> StationaryResult:
    """Использует начальное поле задачи как приближение стационарного решения."""
    grid = PeriodicGrid(num_points, problem.length)
    return find_stationary_state(
        problem.equation,
        grid,
        problem.initial(grid.theta),
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
