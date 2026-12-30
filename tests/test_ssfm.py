import unittest

import numpy as np

from lle.numerics.grid import PeriodicGrid
from lle.numerics.split_schemes import LieTrotterSplitStep
from lle.numerics.ssfm import evolve_strang_rk4, solve, solve_strang_rk4
from lle.physics.equation import LLEParameters
from lle.physics.fields import Field
from lle.physics.initial import GaussianPulse
from lle.physics.problem import LLEProblem


class EvolveStrangTest(unittest.TestCase):
    def test_from_intermediate_frame(self):
        equation = LLEParameters(detuning=3, pump_amplitude=2, beta2=-0.1)
        problem = LLEProblem(equation, GaussianPulse(1.6, 0.33), 2 * np.pi, 0.2)
        options = {"time_step": 0.001, "recording_interval": 0.02}
        full = solve_strang_rk4(problem, num_points=128, **options)
        original = full.values.copy()
        segment = evolve_strang_rk4(equation, full[3], duration=0.14, **options)
        np.testing.assert_array_equal(full.values, original)
        np.testing.assert_array_equal(segment.theta, full.theta)
        np.testing.assert_allclose(segment.times, full.times[3:] - full.times[3])
        np.testing.assert_allclose(segment.values, original[3:], atol=1e-13, rtol=1e-13)
        self.assertFalse(np.shares_memory(segment.values, full.values))
        self.assertFalse(np.shares_memory(segment.theta, full.theta))

    def test_unpumped_plane_wave_on_shifted_grid(self):
        theta = 1.25 + 0.125 * np.arange(32)
        k = 2 * np.pi * 3 / 4
        initial = Field(theta, (0.6 + 0.8j) * np.exp(1j * k * theta))
        equation = LLEParameters(detuning=1.5, pump_amplitude=0, beta2=-0.2)

        def error(dt):
            out = evolve_strang_rk4(
                equation, initial, duration=0.1, time_step=dt, recording_interval=0.01
            )
            t = out.times[:, None]
            # При единичной начальной интенсивности нелинейная фаза равна интегралу exp(-2t).
            phase = (-1.5 - 0.1 * k**2) * t + (1 - np.exp(-2 * t)) / 2
            np.testing.assert_array_equal(out.theta, theta)
            np.testing.assert_array_equal(out.values[0], initial.values)
            return np.max(abs(out.values - initial.values * np.exp(-t + 1j * phase)))

        coarse, fine = error(0.001), error(0.0005)
        self.assertLess(fine, 4e-9)
        self.assertAlmostEqual(coarse / fine, 4, delta=0.01)

    def test_grid_and_time_validation(self):
        equation = LLEParameters(3, 2, -0.1)
        for theta, duration in [
            ([0.0], 0.1),
            ([0.0, 0.2, 0.5], 0.1),
            ([1.0, 0.5, 0.0], 0.1),
            ([0.0, 0.5, 1.0], 0.09),
        ]:
            with (
                self.subTest(theta=theta, duration=duration),
                self.assertRaises(ValueError),
            ):
                evolve_strang_rk4(
                    equation,
                    Field(np.array(theta), np.ones(len(theta), dtype=complex)),
                    duration=duration,
                    time_step=0.01,
                    recording_interval=0.02,
                )


class SolveOnGridTest(unittest.TestCase):
    def test_complex_field_and_continuation(self):
        grid = PeriodicGrid.from_theta(np.arange(8, dtype=float) * 0.25)
        initial = np.exp(2j * np.pi * grid.theta / grid.length)

        def rotate(field, dt):
            field *= np.exp(2j * dt)
            return field

        scheme = LieTrotterSplitStep(rotate, lambda field, dt: field * np.exp(-dt))

        def run_steps(state, steps):
            return solve(
                scheme, grid, state, num_steps=steps, step_size=0.125, record_every=2
            )

        full = run_steps(initial.copy(), 5)
        np.testing.assert_array_equal(full.theta, grid.theta)
        np.testing.assert_array_equal(full.times, [0, 0.25, 0.5, 0.625])
        expected = initial * np.exp((-1 + 2j) * full.times[:, None])
        np.testing.assert_allclose(full.values, expected, rtol=1e-14, atol=1e-14)

        first = run_steps(initial, 2)
        second = run_steps(first[-1].values, 3)
        np.testing.assert_array_equal(first.values, full.values[:2])
        np.testing.assert_array_equal(second.values, full.values[1:])
        np.testing.assert_array_equal(second.times + first.times[-1], full.times[1:])
        np.testing.assert_array_equal(run_steps(initial, 0).values, full.values[:1])
