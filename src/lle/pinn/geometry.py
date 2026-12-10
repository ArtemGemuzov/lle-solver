"""Выборка координат кольца, времени и параметров начального импульса."""

import deepxde as dde
import numpy as np

from lle.physics.initial import PulseRanges


class PulseGeometry(dde.geometry.GeometryXTime):
    def __init__(self, interval, time_domain, pulse_ranges: PulseRanges):
        super().__init__(interval, time_domain)
        self.pulse_ranges = pulse_ranges
        self.dim += len(pulse_ranges.axes)

    def with_parameters(self, points, rng):
        low, high = np.array([bounds for _, bounds in self.pulse_ranges.axes]).T
        values = rng.uniform(low, high, size=(len(points), len(low)))
        return np.column_stack((points, values.astype(points.dtype)))

    def random_points(self, n, random="pseudo"):
        return self.with_parameters(super().random_points(n, random), np.random)

    def random_initial_points(self, n, random="pseudo"):
        return self.with_parameters(super().random_initial_points(n, random), np.random)

    def uniform_points(self, n, boundary=True):
        return self.with_parameters(super().uniform_points(n, boundary), np.random)

    def on_initial(self, points):
        return self.timedomain.on_initial(points[:, 1:2])
