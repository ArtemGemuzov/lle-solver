"""Из корня проекта в окружении a.gemuzov на lpml.
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python experiments/15_pinn-reproducibility/replay.py

Выполняет три прохода в отдельных процессах с общим исходным снимком.
"""

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/2026-12-26_06-27-30_411873/checkpoints/step_000800000.pt"
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["base", "full", "repeat", "compare"])
    args = parser.parse_args()
    if not args.phase:
        import os
        from tempfile import mkdtemp

        source = SOURCE
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != "41e50525de9b36bf8f71d4c76771d87d2f8f08783ce18ed1816cb4958c336621"
        ):
            raise ValueError("Unexpected checkpoint")
        output = ROOT / "experiments/output"
        output.mkdir(exist_ok=True)
        folder = Path(mkdtemp(prefix="tanh-", dir=output))
        print(folder, flush=True)
        env = dict(os.environ, DDE_BACKEND="pytorch")
        for mode in ("base", "full", "repeat", "compare"):
            with (
                folder / ("comparison.txt" if mode == "compare" else "bench.log")
            ).open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--phase",
                        mode,
                    ],
                    check=True,
                    cwd=folder,
                    env=env,
                    stdout=log,
                )
        print((folder / "comparison.txt").read_text())
    elif args.phase == "compare":
        compare()
    else:
        train(args.phase)


def train(phase):
    import torch

    from lle.pinn import solver
    from lle.pinn.parameters import RADParameters
    from lle.runs.checkpoint import load_checkpoint
    from lle.runs.runs import Run
    from lle.workflows.pinn_gaussian.config import PinnGaussianConfig
    from lle.workflows.pinn_gaussian.diagnostics import TrainingDiagnostics
    from lle.workflows.pinn_gaussian.outputs import save_training_checkpoint
    from lle.workflows.pinn_gaussian.workflow import _inputs

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    print(torch.cuda.get_device_properties(0).uuid, torch.__version__, solver.__file__)

    def test(name, source, fp, n):
        st = load_checkpoint(Path(source))
        start = st["train_state"]["step"]
        cfg = st["config"]
        cfg["network"]["tanh_float64"] = fp
        cfg["training"]["iterations"] = start + n
        cfg["diagnostics"]["gradients"]["every_steps"] = 100
        cfg["diagnostics"]["ssfm"]["every_steps"] = 1000
        cfg = PinnGaussianConfig.model_validate(cfg)
        d = Path(name)
        d.mkdir()
        run = Run(d)
        run.save_config(cfg)
        diag = TrainingDiagnostics(d, cfg)
        inputs = _inputs(cfg)
        print("BEGIN", name, start, n, inputs[0].activation)
        last = time.monotonic()

        def save(state):
            nonlocal last
            step = state["train_state"]["step"]
            save_training_checkpoint(run, cfg, state)
            torch.cuda.synchronize()
            now = time.monotonic()
            print("TIME", name, step, round(now - last, 4))
            last = now
            if name == "full" and step == 801000:
                (d / "checkpoint.pt").rename(d / "restart.pt")

        solver.resume(
            *inputs,
            state=st,
            steps=start + n,
            interior_points=32768,
            initial_points=256,
            rad=RADParameters(**cfg.sampling.rad.model_dump()),
            diagnostics=diag,
            on_checkpoint=save,
            checkpoint_every=1000,
        )
        print("END", name)

    if phase == "base":
        test("base", SOURCE, False, 5000)
    if phase == "full":
        test("full", SOURCE, True, 11000)
    if phase == "repeat":
        test("repeat", "full/restart.pt", True, 10000)


def compare():

    import numpy as np
    import torch

    from lle.runs.checkpoint import load_checkpoint

    def equal(a, b):
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and equal(a.cpu().numpy(), b.cpu().numpy())
        if isinstance(a, np.ndarray):
            return (
                a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
            )
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b

    a, b = [load_checkpoint(Path(d) / "checkpoint.pt") for d in ("full", "repeat")]
    assert a["train_state"]["step"] == b["train_state"]["step"] == 811000
    assert (
        a["config"]["network"]["tanh_float64"]
        and b["config"]["network"]["tanh_float64"]
    )
    print("steps", a["train_state"]["step"], b["train_state"]["step"])
    for st in (a, b):
        print(
            "model sha256",
            hashlib.sha256(
                b"".join(p.cpu().numpy().tobytes() for p in st["model"].values())
            ).hexdigest(),
        )
        hist = st["sampling"]["history"]
        assert [r["step"] for r in hist if r["step"] > 801000] == list(
            range(801100, 811001, 100)
        )
        for row in hist:
            row.pop("seconds", None)
    assert a.keys() == b.keys()
    checks = {k: equal(v, b[k]) for k, v in a.items()}
    print("state", checks)
    matched = all(checks.values())
    print(
        "max_abs_weights",
        max((p - b["model"][k]).abs().max().item() for k, p in a["model"].items()),
    )
    print(
        "different_points",
        np.count_nonzero(
            np.any(a["data"]["train_x_all"] != b["data"]["train_x_all"], axis=1)
        ),
    )

    def records(d, name):
        rows = (Path(d) / (name + ".csv")).read_bytes().splitlines()[1:]
        return [r for r in rows if int(r.split(b",")[0]) > 801000]

    for name, count in (("gradients", 100), ("probes", 600), ("ssfm_errors", 5010)):
        left, right = records("full", name), records("repeat", name)
        matched &= left == right and len(left) == count
        print(name, len(left), len(right), sum(x != y for x, y in zip(left, right)))
    times = {}
    for line in Path("bench.log").read_text().splitlines():
        if line.startswith("TIME "):
            _, mode, _, seconds = line.split()
            times.setdefault(mode, []).append(float(seconds))
    print("times", times)
    for key, t in times.items():
        print(key, "steps/s after warmup", 1000 / np.mean(t[1:]))
    print("ratio", np.mean(times["full"][1:5]) / np.mean(times["base"][1:5]))

    if not matched:
        raise RuntimeError("Checkpoint or diagnostic mismatch")


if __name__ == "__main__":
    main()
