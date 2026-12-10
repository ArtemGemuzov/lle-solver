"""Представление координат и перенос весов для периодических признаков."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, pi

import torch

from lle.physics.initial import PulseRanges
from lle.physics.problem import LLEProblem


@dataclass(frozen=True)
class PeriodicFeatures:
    length: float
    time_scale: float
    harmonics: int
    pulse_ranges: PulseRanges = PulseRanges()

    @classmethod
    def from_problem(cls, problem: LLEProblem, harmonics: int) -> "PeriodicFeatures":
        return cls(problem.length, problem.time_end, harmonics, problem.pulse_ranges)

    def __post_init__(self) -> None:
        if (
            not isfinite(self.length)
            or self.length <= 0
            or not isfinite(self.time_scale)
            or self.time_scale <= 0
            or self.harmonics < 1
        ):
            raise ValueError("Feature scales and harmonic count must be positive")

    @property
    def output_size(self) -> int:
        return 1 + 2 * self.harmonics + len(self.pulse_ranges.axes)

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        if points.shape[1] != 2 + len(self.pulse_ranges.axes):
            raise ValueError("Point coordinates do not match the PINN input layout")
        theta, time = points[:, :1], points[:, 1:2]
        angle = (2 * pi / self.length) * theta
        features = [2 * time / self.time_scale - 1]
        for harmonic in range(1, self.harmonics + 1):
            features.extend((torch.sin(harmonic * angle), torch.cos(harmonic * angle)))
        for i, (_, (low, high)) in enumerate(self.pulse_ranges.axes, start=2):
            features.append(2 * (points[:, i : i + 1] - low) / (high - low) - 1)
        return torch.cat(features, dim=1)

    def transfer_weights(
        self, weights: Mapping[str, torch.Tensor], target: "PeriodicFeatures"
    ) -> dict[str, torch.Tensor]:
        """Переносит первый слой FNN при смене нормировки временного признака."""
        if self.length != target.length or self.harmonics != target.harmonics:
            raise ValueError("Weight transfer requires matching spatial features")
        if weights["linears.0.weight"].shape[1] != self.output_size:
            raise ValueError("First layer does not match the feature layout")
        result = _initial_weights(
            weights, time_ratio=target.time_scale / self.time_scale
        )
        if self.pulse_ranges == target.pulse_ranges:
            return result
        target_axes = target.pulse_ranges.axes
        if any(axis not in target_axes for axis in self.pulse_ranges.axes):
            raise ValueError("Transfer must preserve existing pulse parameter ranges")
        weight = result["linears.0.weight"]
        expanded = weight.new_zeros((weight.shape[0], target.output_size))
        base = 1 + 2 * self.harmonics
        expanded[:, :base] = weight[:, :base]
        for i, axis in enumerate(self.pulse_ranges.axes):
            expanded[:, base + target_axes.index(axis)] = weight[:, base + i]
        result["linears.0.weight"] = expanded
        return result


def network_features(network: torch.nn.Module) -> PeriodicFeatures | None:
    if hasattr(network, "periodic_features"):
        return network.periodic_features
    # Поддерживаем готовые FNN, собранные напрямую через DeepXDE.
    transform = getattr(network, "_input_transform", None)
    return transform if isinstance(transform, PeriodicFeatures) else None


def _initial_weights(
    weights: Mapping[str, torch.Tensor], *, time_ratio: float
) -> dict[str, torch.Tensor]:
    """Пересчитывает первый слой при замене T на time_ratio * T.

    Исходные тензоры не изменяются; остальные слои сохраняют прежние веса.
    """
    if not isfinite(time_ratio) or time_ratio <= 0:
        raise ValueError("Time ratio must be finite and positive")
    result = dict(weights)
    if time_ratio != 1:
        # tau_old = time_ratio * tau_new + time_ratio - 1.
        weight = weights["linears.0.weight"]
        time_column = weight[:, 0]
        adjusted = weight.clone()
        adjusted[:, 0] = time_ratio * time_column
        result["linears.0.weight"] = adjusted
        result["linears.0.bias"] = (
            weights["linears.0.bias"] + (time_ratio - 1) * time_column
        )
    return result
