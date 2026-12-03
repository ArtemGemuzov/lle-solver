"""Парное продолжение с невязкой на (5, 5.5] и без нее.

Запуск из корня проекта: python experiments/09_pinn-error-dynamics/horizon_ab.py
"""

import csv
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
import numpy as np
import torch

from lle.analysis.fields import relative_field_l2_error
from lle.numerics.ssfm import solve_strang_rk4
from lle.pinn.features import PeriodicFeatures
from lle.pinn.model import build_problem_network, evaluate_residual, lle_residual
from lle.pinn.parameters import NetworkParameters
from lle.pinn.training import predict_evolution
from lle.runs.runs import get_run
from lle.workflows.pinn_gaussian.config import PinnGaussianConfig
from lle.workflows.pinn_gaussian.workflow import load_network

SOURCE = "2026-11-26_09-45-37_341487"
RESULT = Path(__file__).with_name("horizon_ab_metrics.csv")


def measure(net, residual, reference, old_end):
    field = predict_evolution(net, theta=reference.theta, times=reference.times)
    error = relative_field_l2_error(field, reference)
    old = reference.times <= old_end
    theta, times = reference.theta[::2], reference.times[::2]
    xx, tt = np.meshgrid(theta, times)
    points = np.column_stack((xx.ravel(), tt.ravel()))
    powers = []
    for start in range(0, len(points), 2048):
        u, v = evaluate_residual(net, points[start : start + 2048], residual)
        powers.append(u.ravel() ** 2 + v.ravel() ** 2)
    power = np.concatenate(powers).reshape(tt.shape).mean(axis=1, dtype=np.float64)
    row = {}
    for name, mask in (("old", times <= old_end), ("tail", times >= old_end)):
        t = times[mask]
        row[f"pde_mse_{name}"] = np.trapezoid(power[mask], t) / (t[-1] - t[0])
    row["max_error_old_pct"] = 100 * error[old].max()
    row["max_error_tail_pct"] = 100 * error[~old].max()
    row["max_error_full_pct"] = 100 * error.max()
    for frame in (1.48, 3.50):
        index = np.argmin(abs(reference.times - frame))
        row[f"peak_{frame:.2f}"] = np.max(abs(field.values[index]) ** 2)
    return row


def main():
    torch.set_num_threads(4)
    cfg = get_run(SOURCE).load_config(PinnGaussianConfig)
    torch.manual_seed(cfg.training.seed)
    rng = np.random.default_rng(cfg.training.seed)
    problem = replace(cfg.to_problem(), time_end=5.5)
    old_end = cfg.domain.time_end
    old_features = PeriodicFeatures(
        problem.length, old_end, cfg.network.spatial_harmonics
    )
    donor = load_network(SOURCE)
    net = build_problem_network(problem, NetworkParameters(**cfg.network.model_dump()))
    net.load_state_dict(
        old_features.transfer_weights(
            donor.state_dict(), replace(old_features, time_scale=5.5)
        )
    )
    reference = solve_strang_rk4(
        problem, num_points=512, time_step=0.0005, recording_interval=0.01
    )
    for times in (
        reference.times[reference.times <= old_end],
        reference.times[reference.times > old_end],
    ):
        initial = predict_evolution(donor, theta=reference.theta, times=times)
        moved = predict_evolution(net, theta=reference.theta, times=times)
        np.testing.assert_allclose(moved.values, initial.values, rtol=3e-5, atol=3e-5)
    residual = lle_residual(problem.equation)
    n_ic = cfg.domain.initial_points
    points = rng.uniform(
        [-problem.length / 2, 0],
        [problem.length / 2, problem.time_end],
        size=(cfg.domain.interior_points + n_ic, 2),
    ).astype(np.float32)
    points[-n_ic:, 1] = 0
    x = torch.from_numpy(points)
    ic = problem.initial(points[-n_ic:, 0])
    target = torch.tensor(np.column_stack((ic.real, ic.imag)), dtype=x.dtype)
    # Обе ветви делят сумму по PDE на одно и то же полное число точек.
    masks = {"A": x[:, 1:2] <= old_end, "B": torch.ones_like(x[:, 1:2])}
    nets = {branch: deepcopy(net) for branch in masks}
    opts = {
        branch: torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
        for branch, model in nets.items()
    }

    temporary = RESULT.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for step in range(1001):
            for branch, model in nets.items():
                if step:
                    model.train()
                    coords = x.detach().requires_grad_()
                    uv = model(coords)
                    u, v = residual(coords, uv)
                    pde = ((u.square() + v.square()) * masks[branch]).mean()
                    initial_loss = (uv[-n_ic:] - target).square().sum(dim=1).mean()
                    opts[branch].zero_grad(set_to_none=True)
                    (pde + cfg.training.initial_weight * initial_loss).backward()
                    opts[branch].step()
                    dde.grad.clear()
                    del u, v, pde, initial_loss, uv, coords
                if step == 1 or step % 100 == 0:
                    row = {
                        "step": step,
                        "branch": branch,
                        **measure(model, residual, reference, old_end),
                    }
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    print(
                        step,
                        branch,
                        row["max_error_old_pct"],
                        row["pde_mse_tail"],
                        flush=True,
                    )
    temporary.replace(RESULT)


if __name__ == "__main__":
    main()
