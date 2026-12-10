import os
import unittest
from unittest.mock import patch

os.environ["DDE_BACKEND"] = "pytorch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

import test_workflows
from lle.cli.main import main
from lle.config import load_config
from lle.numerics.ssfm import solve_strang_rk4
from lle.physics.initial import GaussianPulse
from lle.pinn.model import build_model, build_problem_network, predict_field
from lle.pinn.parameters import NetworkParameters
from lle.pinn.solver import train
from lle.pinn.training import TrainingCheckpoint, predict_evolution
from lle.runs import runs
from lle.runs.checkpoint import load_checkpoint
from lle.storage import load_evolution
from lle.workflows.pinn_gaussian.config import PinnGaussianConfig
from lle.workflows.pinn_gaussian.workflow import load_network, resume, train_run


class PulseParameterTest(unittest.TestCase):
    setUp = test_workflows.WorkflowsTest.setUp
    config = test_workflows.WorkflowsTest.config
    assert_same = test_workflows.WorkflowsTest.assert_same

    def test_family_with_custom_network_and_ssfm(self):
        config = self.config(
            pulse_ranges={"amplitude": [1.5, 2.0], "width": [0.2, 0.4]}
        )
        problem = config.to_problem()
        net = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2)
        )
        solution = train(
            net,
            problem.equation,
            problem.domain,
            problem.initial,
            steps=1,
            interior_points=8,
            initial_points=8,
        )
        pulse = {"amplitude": 1.53, "width": 0.26}
        selected = problem.for_pulse(**pulse)
        options = dict(num_points=32, time_step=0.001, recording_interval=0.01)
        reference = solve_strang_rk4(selected, **options)
        fixed = solve_strang_rk4(self.config(initial=pulse).to_problem(), **options)
        np.testing.assert_array_equal(reference.values, fixed.values)
        field = solution.predict(theta=reference.theta, times=reference.times, **pulse)
        points = np.column_stack(
            (
                field.theta,
                np.zeros_like(field.theta),
                np.full_like(field.theta, pulse["amplitude"]),
                np.full_like(field.theta, pulse["width"]),
            )
        )
        np.testing.assert_allclose(
            field.values[0], predict_field(net, points), atol=1e-6
        )
        with self.assertRaisesRegex(ValueError, "amplitude"):
            problem.for_pulse(amplitude=2.1, width=0.26)

    def test_initial_targets_and_transfer(self):
        fixed = self.config()
        problem = fixed.to_problem()
        settings = NetworkParameters(**fixed.network.model_dump())
        donor = build_problem_network(problem, settings)
        for ranges in (
            {"amplitude": [1.5, 2.0]},
            {"width": [0.2, 0.4]},
            {"amplitude": [1.5, 2.0], "width": [0.2, 0.4]},
        ):
            config = self.config(pulse_ranges=ranges)
            problem = config.to_problem()
            model = build_model(
                problem,
                network=settings,
                loss=config.loss_parameters(),
                interior_points=16,
                initial_points=16,
                seed=42,
            )
            points = model.data.train_x_bc[:16]
            np.testing.assert_array_equal(points[:, 1], 0)
            pulse = dict(
                amplitude=problem.initial.amplitude, width=problem.initial.width
            )
            for i, (name, bounds) in enumerate(problem.pulse_ranges.axes, start=2):
                pulse[name] = points[:, i]
                self.assertGreater(np.ptp(pulse[name]), 0)
                self.assertTrue(
                    np.all((pulse[name] >= bounds[0]) & (pulse[name] <= bounds[1]))
                )
            expected = pulse["amplitude"] * np.exp(
                -0.5 * (points[:, 0] / pulse["width"]) ** 2
            )
            actual = model.data.bcs[0].func(points, 0, len(points), None)
            np.testing.assert_allclose(actual.numpy().ravel(), expected, rtol=2e-6)
            net = model.net
            net.load_state_dict(
                donor.periodic_features.transfer_weights(
                    donor.state_dict(), net.periodic_features
                )
            )
            points = model.data.test_x
            np.testing.assert_allclose(
                predict_field(net, points),
                predict_field(donor, points[:, :2]),
                atol=2e-6,
            )

    def test_cli_rad_resume_and_loaded_prediction(self):
        main(
            [
                "pinn",
                "train",
                "--config",
                "experiments/11_pinn-pulse-parameters/amplitude.yaml",
                "domain.interior_points=16",
                "domain.initial_points=16",
                "training.iterations=4",
                "training.resample_every=1",
                "training.log_every=1",
                "recording.interval=1.0",
                "recording.num_points=16",
                "network.hidden_layers=1",
                "network.hidden_width=8",
                "network.initial_condition=hard",
                "pulse_ranges.width=[0.3, 0.36]",
                "sampling.rad.candidate_points=32",
                "sampling.rad.warmup_steps=0",
                "checkpoint.update_latest_every_steps=1",
            ]
        )
        full = runs.list_runs()[-1]
        config = load_config(PinnGaussianConfig, full.path / "parameters.yaml")
        net = load_network(full)
        recorded = load_evolution(full.path)
        for amplitude, width in (
            (1.52, 0.31),
            (1.58, 0.35),
            (config.initial.amplitude, config.initial.width),
        ):
            field = predict_evolution(
                net,
                theta=recorded.theta,
                times=recorded.times,
                amplitude=amplitude,
                width=width,
            )
            np.testing.assert_allclose(
                field.values[0], GaussianPulse(amplitude, width)(field.theta), atol=2e-6
            )
        np.testing.assert_array_equal(field.values, recorded.values)
        with self.assertRaisesRegex(ValueError, "width"):
            predict_evolution(net, theta=recorded.theta, times=[0], amplitude=1.55)
        save = TrainingCheckpoint.save

        def interrupt(callback):
            save(callback)
            if callback.model.train_state.step == 2:
                raise RuntimeError("Test interruption")

        with (
            patch.object(TrainingCheckpoint, "save", interrupt),
            self.assertRaisesRegex(RuntimeError, "Test interruption"),
        ):
            train_run(config)
        continued = resume(runs.list_runs()[-1])
        self.assert_same(full, continued)
        a = load_checkpoint(full.path / "checkpoint.pt")
        b = load_checkpoint(continued.path / "checkpoint.pt")
        for key in ("train_x_all", "train_x_bc", "test_x"):
            self.assertEqual(a["data"][key].shape[1], 4)
            np.testing.assert_array_equal(a["data"][key], b["data"][key])

    def test_transfer_cli_from_fixed_pulse_then_add_width(self):
        source = train_run(self.config(2))
        main(["pinn", "transfer", source.id, "pulse_ranges.amplitude=[1.5, 2.0]"])
        amplitude_run = runs.list_runs()[-1]
        main(
            [
                "pinn",
                "transfer",
                amplitude_run.id,
                "pulse_ranges.width=[0.2, 0.4]",
                "domain.time_end=0.04",
            ]
        )
        target = runs.list_runs()[-1]
        self.assertEqual(target.load_metadata()["parent_run_id"], amplitude_run.id)
        net = load_network(target)
        result = predict_evolution(
            net, theta=[0.0], times=[0.0, 0.04], amplitude=1.75, width=0.32
        )
        self.assertTrue(np.all(np.isfinite(result.values)))
