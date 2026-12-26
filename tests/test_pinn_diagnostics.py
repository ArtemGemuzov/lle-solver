import contextlib
import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["DDE_BACKEND"] = "pytorch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

from lle.numerics.ssfm import solve_strang_rk4
from lle.pinn.training import TrainingCheckpoint
from lle.runs import runs
from lle.runs.checkpoint import load_checkpoint
from lle.storage import load_evolution
from lle.workflows.pinn_gaussian.config import PinnGaussianConfig
from lle.workflows.pinn_gaussian.workflow import (
    extend,
    load_network,
    resume,
    train_run,
    transfer,
)


def rows(run, name):
    with (run.path / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        torch.set_default_device("cpu")
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(runs, "RUNS_ROOT", Path(root)))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.options = {
            "domain": {"time_end": 0.02, "interior_points": 12, "initial_points": 8},
            "network": {"hidden_layers": 1, "hidden_width": 8},
            "sampling": {
                "rad": {"candidate_points": 24, "warmup_steps": 2, "replace": False}
            },
            "training": {"iterations": 6, "resample_every": 2, "log_every": 2},
            "recording": {"interval": 0.01, "num_points": 16},
            "checkpoint": {
                "update_latest_every_steps": 3,
                "keep_snapshot_every_steps": 2,
            },
        }
        self.diagnostics = {
            "probes": {"times": [0, 0.01], "every_steps": 2},
            "gradients": {
                "every_steps": 2,
                "num_points": 8,
                "times_per_band": 4,
                "time_splits": [0.01],
            },
            "ssfm": {"every_steps": 3, "num_points": 16},
        }

    def config(self):
        return PinnGaussianConfig.model_validate(
            dict(self.options, diagnostics=self.diagnostics)
        )

    def test_measurements_and_training_invariance(self):
        plain = train_run(PinnGaussianConfig.model_validate(self.options))
        config = self.config()
        run = train_run(config)
        for name in ("probes.csv", "gradients.csv", "ssfm_errors.csv"):
            self.assertFalse((plain.path / name).exists())
        self.assertEqual(
            (plain.path / "losses.csv").read_bytes(),
            (run.path / "losses.csv").read_bytes(),
        )
        baseline = load_checkpoint(plain.path / "checkpoint.pt")
        final = load_checkpoint(run.path / "checkpoint.pt")
        for key in ("model", "optimizer"):
            torch.testing.assert_close(final[key], baseline[key], rtol=0, atol=0)
        np.testing.assert_array_equal(
            final["data"]["train_x_all"], baseline["data"]["train_x_all"]
        )
        field = load_evolution(run.path)
        probes = rows(run, "probes.csv")
        self.assertEqual([int(row["step"]) for row in probes], [0, 0, 2, 2, 4, 4, 6, 6])
        z = field.values[1, 8]
        for k, expected in zip(
            ("u", "v", "intensity", "phase"), (z.real, z.imag, abs(z) ** 2, np.angle(z))
        ):
            self.assertAlmostEqual(float(probes[-1][k]), expected, places=5)
        reference = solve_strang_rk4(
            config.to_problem(),
            num_points=16,
            time_step=0.0005,
            recording_interval=0.01,
        )
        errors = rows(run, "ssfm_errors.csv")
        self.assertEqual(
            [int(row["step"]) for row in errors], [0] * 3 + [3] * 3 + [6] * 3
        )
        diff = np.linalg.norm(field.values - reference.values, axis=1)
        expected = 100 * diff / np.linalg.norm(reference.values, axis=1)
        np.testing.assert_allclose(
            [float(r["error_pct"]) for r in errors[-3:]], expected
        )
        phase = (
            1
            - (np.linalg.norm(abs(field.values) - abs(reference.values), axis=1) / diff)
            ** 2
        )
        np.testing.assert_allclose(
            [float(r["phase_fraction"]) for r in errors[-3:]], phase
        )
        grads = rows(run, "gradients.csv")
        self.assertEqual([int(row["step"]) for row in grads], [2, 4, 6])
        self.assertLessEqual(abs(float(grads[0]["cos_ic_pde_0"])), 1.000001)
        self.assertGreater(float(grads[0]["train_grad_norm"]), 0)
        self.assertGreater(float(grads[0]["adam_v_norm"]), 0)
        self.assertLessEqual(float(grads[0]["cancellation_ratio"]), 1.000001)

    def test_projection_uses_one_actual_update(self):
        self.options["checkpoint"]["keep_snapshot_every_steps"] = 1
        config = self.config()
        run = train_run(config)
        row = rows(run, "gradients.csv")[0]
        before = load_network(run, step=1)
        after = load_network(run, step=2)
        theta = np.linspace(-np.pi, np.pi, 8, endpoint=False)
        points = torch.tensor(
            np.column_stack([theta, np.zeros(8)]), dtype=torch.float32
        )
        target = torch.tensor(
            config.to_problem().initial(theta).real, dtype=torch.float32
        )
        u, v = before(points).unbind(dim=1)
        loss = (
            config.training.initial_weight * ((u - target).square() + v.square()).mean()
        )
        loss.backward()
        delta = torch.nn.utils.parameters_to_vector(
            after.parameters()
        ) - torch.nn.utils.parameters_to_vector(before.parameters())
        grad = torch.cat([p.grad.flatten() for p in before.parameters()])
        self.assertAlmostEqual(float(row["update_norm"]), delta.norm().item(), places=7)
        self.assertAlmostEqual(
            float(row["dot_ic_update"]), (grad @ delta).item(), places=6
        )

    def test_resume_and_archived_branch(self):
        config = self.config()
        full = train_run(config)
        save = TrainingCheckpoint.save

        def stop(cb):
            save(cb)
            if cb.model.train_state.step == 3:
                raise RuntimeError("Test interruption")

        with (
            patch.object(TrainingCheckpoint, "save", stop),
            self.assertRaisesRegex(RuntimeError, "Test interruption"),
        ):
            train_run(config)
        partial = runs.list_runs()[-1]
        with (partial.path / "gradients.csv").open("a") as out:
            out.write("4,stale\n5,incomplete")
        resumed = resume(partial)
        branch = extend(full, 4, from_step=2)
        for name in ("probes.csv", "gradients.csv", "ssfm_errors.csv"):
            self.assertEqual(rows(full, name), rows(resumed, name))
            self.assertEqual(rows(full, name), rows(branch, name))
        child = transfer(full)
        self.assertEqual(
            rows(full, "probes.csv")[-1]["u"], rows(child, "probes.csv")[1]["u"]
        )
        self.assertEqual(len(rows(child, "gradients.csv")), 3)

    def test_hard_family_and_independent_switches(self):
        self.options["network"]["initial_condition"] = "hard"
        self.options["pulse_ranges"] = {"amplitude": [1.4, 2.0], "width": [0.2, 0.4]}
        self.diagnostics.pop("probes")
        run = train_run(self.config())
        self.assertFalse((run.path / "probes.csv").exists())
        self.assertEqual(rows(run, "gradients.csv")[0]["cos_ic_pde_1"], "")
        self.assertLess(float(rows(run, "ssfm_errors.csv")[0]["error_pct"]), 0.001)

    def test_reject_invalid_settings(self):
        for bad in (
            {"probes": {"times": [0.03]}},
            {"gradients": {"time_splits": [0.01, 0.01]}},
            {"gradients": {"time_splits": [0.02]}},
            {"ssfm": {"interval": 0.003}},
            {"gradients": {"every_steps": 0}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PinnGaussianConfig.model_validate(dict(self.options, diagnostics=bad))
