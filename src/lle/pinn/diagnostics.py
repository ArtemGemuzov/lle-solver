"""Сравнение градиентов на фиксированной сетке с фактическим шагом Adam."""

from itertools import combinations, pairwise

import deepxde as dde
import numpy as np
import torch

from lle.physics.geometry import periodic_coordinates
from lle.physics.initial import GaussianPulseFamily
from lle.physics.problem import LLEProblem
from lle.pinn.model import lle_residual


def _vector(tensors) -> torch.Tensor:
    return torch.cat([x.detach().reshape(-1) for x in tensors])


def _cosine(left, right) -> float | None:
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / scale) if scale else None


class GradientProbe:
    """Измеряет вклады начального условия и интервалов времени для опорного импульса."""

    def __init__(
        self,
        problem: LLEProblem,
        *,
        initial_weight: float,
        time_splits: list[float],
        num_points: int,
        times_per_band: int,
    ):
        self.residual = lle_residual(problem.equation)
        theta = periodic_coordinates(num_points, problem.length)
        initial = problem.initial
        parameters = (
            list(initial.reference_parameters.values())
            if isinstance(initial, GaussianPulseFamily)
            else []
        )

        def grid(times):
            x, t = np.meshgrid(theta, times)
            return np.column_stack(
                (x.ravel(), t.ravel(), *[np.full(x.size, p) for p in parameters])
            )

        self.initial_points = grid([0.0])
        field = initial(theta)
        self.target = np.column_stack((field.real, field.imag))
        self.initial_weight = initial_weight
        self.bands = []
        for left, right in pairwise([0.0, *time_splits, problem.time_end]):
            # Квадратура по серединам ячеек исключает двойной учет границ.
            times = (
                left
                + (np.arange(times_per_band) + 0.5) * (right - left) / times_per_band
            )
            self.bands.append((grid(times), (right - left) / problem.time_end))

    def before_step(self, net: torch.nn.Module) -> None:
        params = tuple(net.parameters())
        self.before = _vector(params)
        options = {"device": params[0].device, "dtype": params[0].dtype}
        self.gradients = {}
        self.losses = {}

        def measure(name, errors, weight):
            mse = errors.square().mean(dim=0)
            gradient = torch.autograd.grad(weight * mse.sum(), params)
            self.gradients[name] = _vector(gradient)
            self.losses[name] = mse.detach()

        inputs = torch.as_tensor(self.initial_points, **options)
        target = torch.as_tensor(self.target, **options)
        measure("ic", net(inputs) - target, self.initial_weight)
        for i, (points, fraction) in enumerate(self.bands):
            inputs = torch.as_tensor(points, **options).requires_grad_()
            try:
                errors = torch.cat(self.residual(inputs, net(inputs)), dim=1)
                measure(f"pde_{i}", errors, fraction)
            finally:
                dde.grad.clear()

    def after_step(
        self, net: torch.nn.Module, optimizer: torch.optim.Optimizer
    ) -> dict:
        params = tuple(net.parameters())
        update = _vector(params) - self.before
        vectors = torch.stack([update, *self.gradients.values()]).cpu().double().numpy()
        delta = vectors[0]
        gradients = dict(zip(self.gradients, vectors[1:], strict=True))
        total = vectors[1:].sum(axis=0)
        norm_sum = np.linalg.norm(vectors[1:], axis=1).sum()
        # p.grad хранит градиент обучающей выборки, использованный в этом шаге.
        row = {
            "weight_norm": self.before.norm().item(),
            "train_grad_norm": _vector(p.grad for p in params).norm().item(),
            "update_norm": np.linalg.norm(delta),
            "adam_m_norm": _vector(optimizer.state[p]["exp_avg"] for p in params)
            .norm()
            .item(),
            "adam_v_norm": _vector(optimizer.state[p]["exp_avg_sq"] for p in params)
            .norm()
            .item(),
            "probe_grad_norm": np.linalg.norm(total),
            "cancellation_ratio": np.linalg.norm(total) / norm_sum
            if norm_sum
            else None,
        }
        losses = torch.stack(list(self.losses.values())).cpu().numpy()
        for (name, grad), (u, v) in zip(gradients.items(), losses, strict=True):
            row[f"mse_{name}_u"] = float(u)
            row[f"mse_{name}_v"] = float(v)
            row[f"norm_{name}"] = np.linalg.norm(grad)
            row[f"dot_{name}_update"] = grad @ delta
        for a, b in combinations(gradients, 2):
            row[f"cos_{a}_{b}"] = _cosine(gradients[a], gradients[b])
        return row
