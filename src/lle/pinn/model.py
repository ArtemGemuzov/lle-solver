"""Периодическая сеть, начальное условие и невязка LLE."""

from collections.abc import Callable
from functools import partial

import deepxde as dde
import numpy as np
import torch
from deepxde.nn.pytorch import FNN
from numpy.typing import NDArray

from lle.physics.equation import LLEParameters
from lle.physics.initial import GaussianPulse, GaussianPulseFamily
from lle.physics.problem import LLEProblem
from lle.pinn.features import PeriodicFeatures
from lle.pinn.geometry import PulseGeometry
from lle.pinn.loss.causal import CausalTimePDE
from lle.pinn.loss.relobralo import ReLoBRaLoTimePDE
from lle.pinn.parameters import LossParameters, NetworkParameters


class FieldNetwork(FNN):
    periodic_features: PeriodicFeatures | None = None

    def apply_feature_transform(self, transform):
        super().apply_feature_transform(transform)
        self.periodic_features = (
            transform if isinstance(transform, PeriodicFeatures) else None
        )


def _tanh_float64(x: torch.Tensor) -> torch.Tensor:
    """Вычисляет tanh в float64 и возвращает результат в точности входа."""
    return x.double().tanh().to(dtype=x.dtype)


def build_network(
    *,
    input_size: int,
    hidden_layers: int,
    hidden_width: int,
    output_size: int = 2,
    tanh_float64: bool = False,
) -> FNN:
    """Создаёт FNN; преобразование входа выбирает вызывающий код."""
    return FieldNetwork(
        [input_size] + [hidden_width] * hidden_layers + [output_size],
        _tanh_float64 if tanh_float64 else "tanh",
        "Glorot normal",
    )


def lle_residual(
    equation: LLEParameters,
) -> Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]]:
    """Возвращает функцию двух компонент невязки LLE."""

    def residual(points, field):
        # Координаты в points — физические theta, t. Компоненты поля — u, v.
        u, v = field[:, :1], field[:, 1:2]
        u_t = dde.grad.jacobian(field, points, i=0, j=1)
        v_t = dde.grad.jacobian(field, points, i=1, j=1)
        u_theta2 = dde.grad.hessian(field, points, component=0, i=0, j=0)
        v_theta2 = dde.grad.hessian(field, points, component=1, i=0, j=0)
        phase = u**2 + v**2 - equation.detuning
        dispersion = equation.beta2 / 2
        return [
            u_t + u + phase * v - dispersion * v_theta2 - equation.pump_amplitude,
            v_t + v - phase * u + dispersion * u_theta2,
        ]

    return residual


def evaluate_residual(
    net: torch.nn.Module,
    points: NDArray[np.floating],
    residual: Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]],
) -> list[NDArray[np.floating]]:
    """Вычисляет невязку в заданных точках без обучающей задачи и Adam."""
    net.eval()
    parameter = next(net.parameters())
    try:
        with torch.enable_grad():
            inputs = torch.as_tensor(
                points, dtype=parameter.dtype, device=parameter.device
            ).requires_grad_()
            return [
                value.detach().cpu().numpy() for value in residual(inputs, net(inputs))
            ]
    finally:
        dde.grad.clear()


def predict_field(
    net: torch.nn.Module, points: NDArray[np.floating]
) -> NDArray[np.complex128]:
    """Предсказывает комплексное поле в точках (theta, t) без оптимизатора."""
    net.eval()
    parameter = next(net.parameters())
    with torch.no_grad():
        inputs = torch.as_tensor(points, dtype=parameter.dtype, device=parameter.device)
        values = net(inputs).detach().cpu().numpy().astype(np.float64)
    return values[:, 0] + 1j * values[:, 1]


def build_model(
    problem: LLEProblem,
    *,
    network: torch.nn.Module | NetworkParameters,
    loss: LossParameters,
    interior_points: int,
    initial_points: int,
    seed: int,
) -> dde.Model:
    """Собирает обучающую задачу и выбирает взвешивание потерь."""
    if interior_points < 1 or initial_points < 1:
        raise ValueError("Training point counts must be positive")
    if isinstance(network, FieldNetwork):
        features = network.periodic_features
        if features is not None and features.pulse_ranges != problem.pulse_ranges:
            raise ValueError("Network pulse ranges do not match the problem")
    dde.config.set_random_seed(seed)
    half_length = problem.length / 2
    interval = dde.geometry.Interval(-half_length, half_length)
    time_domain = dde.geometry.TimeDomain(0, problem.time_end)
    initial = problem.initial
    if isinstance(initial, GaussianPulseFamily) and initial.ranges.axes:
        geometry = PulseGeometry(interval, time_domain, initial.ranges)

        def initial_field(points):
            return initial.field(points[:, 0], points[:, 2:])[:, None]
    else:
        geometry = dde.geometry.GeometryXTime(interval, time_domain)

        def initial_field(points):
            return initial(points[:, 0])[:, None]

    residual = lle_residual(problem.equation)
    conditions = [
        dde.icbc.IC(
            geometry,
            lambda points: initial_field(points).real,
            lambda _, on: on,
            component=0,
        ),
        dde.icbc.IC(
            geometry,
            lambda points: initial_field(points).imag,
            lambda _, on: on,
            component=1,
        ),
    ]
    options = {
        "num_domain": interior_points,
        "num_initial": initial_points,
        "num_test": interior_points,
        "train_distribution": "pseudo",
    }
    balancing = loss.relobralo
    causal = loss.causal
    if balancing is not None:
        data = ReLoBRaLoTimePDE(
            geometry,
            residual,
            conditions,
            **options,
            alpha=balancing.alpha,
            temperature=balancing.temperature,
            lookback_probability=balancing.lookback_probability,
            seed=seed,
        )
    elif causal is not None:
        data = CausalTimePDE(
            geometry,
            residual,
            conditions,
            **options,
            bands=causal.bands,
            epsilon=causal.schedule.epsilons[0] if causal.schedule else causal.epsilon,
            time_end=problem.time_end,
        )
    else:
        data = dde.data.TimePDE(geometry, residual, conditions, **options)
    # Сохраняем порядок генерации точек и инициализации весов для воспроизводимости.
    if isinstance(network, NetworkParameters):
        network = build_problem_network(problem, network)
    if not hasattr(network, "regularizer"):
        # DeepXDE читает атрибут regularizer и у обычных модулей PyTorch.
        network.regularizer = None
    return dde.Model(data, network)


def build_periodic_network(
    features: PeriodicFeatures,
    *,
    hidden_layers: int,
    hidden_width: int,
    tanh_float64: bool = False,
) -> FNN:
    net = build_network(
        input_size=features.output_size,
        hidden_layers=hidden_layers,
        hidden_width=hidden_width,
        tanh_float64=tanh_float64,
    )
    net.apply_feature_transform(features)
    return net


def _hard_gaussian_output(
    pulse: GaussianPulse,
    length: float,
    points: torch.Tensor,
    correction: torch.Tensor,
) -> torch.Tensor:
    """Задает psi = psi0 + (1 - exp(-t)) * N в физических координатах кольца."""
    theta, time = points[:, :1], points[:, 1:2]
    theta = theta - length * torch.floor(theta / length + 0.5)
    if isinstance(pulse, GaussianPulseFamily):
        amplitude, width = pulse.parameters_from_columns(points[:, 2:])
    else:
        amplitude, width = pulse.amplitude, pulse.width
    gaussian = amplitude * torch.exp(-0.5 * (theta / width).square())
    initial = torch.cat((gaussian, torch.zeros_like(gaussian)), dim=1)
    return initial - torch.expm1(-time) * correction


def build_problem_network(
    problem: LLEProblem,
    parameters: NetworkParameters,
) -> FNN:
    """Строит сеть с признаками области и выбранным способом задания начального поля."""
    features = PeriodicFeatures.from_problem(problem, parameters.spatial_harmonics)
    net = build_periodic_network(
        features,
        hidden_layers=parameters.hidden_layers,
        hidden_width=parameters.hidden_width,
        tanh_float64=parameters.tanh_float64,
    )
    if parameters.initial_condition == "hard":
        if not isinstance(problem.initial, GaussianPulse):
            raise ValueError("Hard initial condition requires a GaussianPulse")
        net.apply_output_transform(
            partial(_hard_gaussian_output, problem.initial, problem.length)
        )
    return net
