"""Короткие парные проверки из 16.63-16.66.

Пример из корня проекта после подготовки входных данных в блокноте:
python experiments/16_pinn-ssfm-restarts/short_probe.py input63.npz output63.npz
python experiments/16_pinn-ssfm-restarts/short_probe.py input64.npz output64.npz --steps 12000
python experiments/16_pinn-ssfm-restarts/short_probe.py input66.npz output66.npz --steps 15000
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch


def network(x, t, w, T):
    # t нормирован на горизонт. Производная по времени остается физической.
    freq = torch.arange(1, 5, device=x.device, dtype=x.dtype)
    u = x[:, None] * freq
    s, c = u.sin(), u.cos()

    def features(f, a, b):
        return torch.cat([f[:, None], torch.stack([a, b], -1).flatten(1)], 1)

    h = features(2 * t - 1, s, c)
    ht = features(torch.ones_like(t) * 2 / T, 0 * s, 0 * c)
    hx = features(0 * t, freq * c, -freq * s)
    hxx = features(0 * t, -freq.square() * s, -freq.square() * c)
    off = 0
    for i, (n, m) in enumerate(itertools.pairwise([9, 64, 64, 64, 64, 2])):
        mat = w[off : off + n * m].view(m, n)
        off += n * m
        z = h @ mat.T + w[off : off + m]
        off += m
        dt, dx, dxx = ht @ mat.T, hx @ mat.T, hxx @ mat.T
        if i == 4:
            return z, dt, dxx
        h = z.double().tanh().to(z.dtype)
        slope = 1 - h * h
        ht, hx, hxx = slope * dt, slope * dx, slope * (dxx - 2 * h * dx.square())
    raise RuntimeError("Missing output layer")


def objective(w, T, penalty, points, theta):
    # Последняя точка нужна только для одностороннего штрафа.
    n = len(points)
    x = torch.cat([points[:, 0], theta, theta[:1] * 0])
    t = torch.cat([points[:, 1], theta * 0, theta[:1] * 0 + 1.5 / T])
    z, dt, dxx = network(x, t, w, T)
    y = z[n:-1]
    target = 1.6 * torch.exp(-0.5 * (theta / 0.32933120784708886).square())
    ic = (y[:, 0] - target).square() + y[:, 1].square()
    u, v = z[:n].T
    phase = u.square() + v.square() - 3
    r = dt[:n, 0] + u + phase * v + 0.05 * dxx[:n, 1] - 2
    j = dt[:n, 1] + v - phase * u - 0.05 * dxx[:n, 0]
    return (
        (r.square() + j.square()).mean()
        + 10 * ic.mean()
        + penalty * (8 - z[-1].square().sum()).clamp_min(0).square()
    )


def run(source, destination, steps, seed):
    data = np.load(source)

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    w = gpu(data["w"]).requires_grad_()
    T = gpu(data["T"])
    enabled = gpu(data["enabled"])
    begin = gpu(data["begin"]) if "begin" in data else torch.zeros_like(T)
    duration = int(data["duration"]) if "duration" in data else steps // 3
    theta = torch.arange(128, device="cuda") * (2 * np.pi / 128) - np.pi
    opt = torch.optim.Adam([w], lr=0.001)
    sampler = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed)
    batch = torch.vmap(objective, in_dims=(0, 0, 0, None, None))
    print(torch.cuda.get_device_name(), w.shape, flush=True)
    records = [w.detach().cpu().numpy()]
    started = time.perf_counter()
    for i in range(steps):
        if i % 50 == 0:
            pts = sampler.draw(1024).cuda()
            pts[:, 0] = (2 * pts[:, 0] - 1) * np.pi
        penalty = 0.01 * enabled * (i >= begin) * (i < begin + duration)
        opt.zero_grad()
        loss = batch(w, T, penalty, pts, theta)
        loss.sum().backward()
        opt.step()
        if (i + 1) % 100 == 0 and ("begin" not in data or (i + 1) % 1000 == 0):
            records.append(w.detach().cpu().numpy())
            if not np.isfinite(records[-1]).all():
                raise RuntimeError("Nonfinite weights")
        if (i + 1) % 500 == 0 or i + 1 == steps:
            elapsed = time.perf_counter() - started
            np.savez(destination, w=np.stack(records), elapsed=elapsed, seed=seed)
            print(
                i + 1,
                round(elapsed, 2),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 100 or args.steps % 100:
        parser.error("Steps must be a positive multiple of 100.")
    run(args.source, args.destination, args.steps, args.seed)
