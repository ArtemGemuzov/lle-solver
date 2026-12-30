from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lle.runs.runs import Run
from lle.workflows.pinn_gaussian import history


class HistoryTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def write(self, name, data):
        (self.path / f"{name}.csv").write_text(data, encoding="utf-8")

    def test_loss_components_by_name(self):
        self.write(
            "losses",
            "step,test_ic_v,train_pde_v,train_ic_u,train_ic_v,"
            "test_pde_u,test_pde_v,test_ic_u,train_pde_u\n"
            "850000,8,2,3,4,5,6,7,1\n",
        )
        run = Run(self.path)
        with patch.object(history, "get_run", return_value=run):
            for source in (run, self.path, run.id):
                losses = history.load_loss_history(source)
                np.testing.assert_array_equal(losses.steps, [850000])
                self.assertEqual(losses.train.pde.item(), 3)
                self.assertEqual(losses.train.initial.item(), 7)
                self.assertEqual(losses.test.total.item(), 26)
                self.assertEqual(losses.rows["test_ic_v"].item(), 8)

    def test_error_units_and_irregular_grid(self):
        self.write(
            "ssfm_errors",
            "step,t,error_pct,phase_fraction,peak,ssfm_peak\n"
            "11,0,20,0.2,1,2\n11,0.7,30,0.3,4,3\n"
            "27,0,50,0.1,2,2\n27,0.7,10,0.4,5,3\n",
        )
        errors = history.load_ssfm_errors(self.path)
        np.testing.assert_array_equal(errors.steps, [11, 27])
        np.testing.assert_array_equal(errors.times, [0, 0.7])
        np.testing.assert_allclose(errors.relative_error, [[0.2, 0.3], [0.5, 0.1]])
        self.assertEqual(errors.phase_fraction[1, 0], 0.1)
        self.assertEqual(errors.peak_intensity[1, 1], 5)
        self.assertEqual(errors.reference_peak_intensity[1, 1], 3)

    def test_invalid_profiles(self):
        for tail in (
            "",
            "2,0,3,4,5\n",
            "2,0,3,4,5\n2,2,3,4,5\n",
            "0,0,3,4,5\n0,1,3,4,5\n",
            "1,0,3,4,5\n",
            "2,0,3\n",
        ):
            with self.subTest(tail=tail):
                header = "step,t,peak,center_u,center_v\n"
                self.write(
                    "profiles",
                    header + ("1,0,3,4,5\n1,1,3,4,5\n" + tail if tail else ""),
                )
                with self.assertRaises(ValueError):
                    history.load_profiles(self.path)

    def test_probe_order_and_undefined_phase(self):
        self.write(
            "probes", "step,t,theta,u,v,intensity,phase\n0,2,0,0,0,0,\n0,1,0,1,0,1,0\n"
        )
        probes = history.load_probes(self.path)
        np.testing.assert_array_equal(probes.times, [2, 1])
        self.assertTrue(np.isnan(probes.rows["phase"][0, 0]))

    def test_dynamic_gradient_columns(self):
        header = "step,weight_norm,train_grad_norm,update_norm,cos_ic_pde_3\n"
        self.write("gradients", header + "10,1,0,0,\n")
        self.assertTrue(np.isnan(history.load_gradients(self.path)["cos_ic_pde_3"][0]))
        self.write("gradients", header + "10,1,0,0,\n10,1,0,0,\n")
        with self.assertRaises(ValueError):
            history.load_gradients(self.path)

    def test_weights_and_stages(self):
        for key in ("ic", "band_1"):
            self.write("loss_weights", f"step,raw_{key},weight_{key}\n1,0.2,3\n")
            self.assertEqual(
                history.load_loss_weights(self.path)[f"weight_{key}"][0], 3
            )
        self.write(
            "causal_stages",
            "number,epsilon,first_step,last_step,min_weight,reason\n1,1,1,4,0.5,step_limit\n",
        )
        self.assertEqual(
            history.load_causal_stages(self.path)["reason"][0], "step_limit"
        )

    def test_empty_sampling_and_histogram_axes(self):
        with self.assertRaises(FileNotFoundError):
            history.load_sampling(self.path)
        self.write(
            "sampling",
            "step,residual_mean,residual_max,residual_p90,unique_points,seconds\n",
        )
        self.assertEqual(history.load_sampling(self.path).shape, (0,))
        path = self.path / "sampling_histograms.npz"
        for shape in [(0, 2, 3), (0, 3, 2)]:
            np.savez(
                path,
                steps=np.array([], dtype=int),
                counts=np.zeros(shape, dtype=int),
                theta_edges=[-1, 0, 1],
                time_edges=[0, 1, 2, 3],
            )
            if shape == (0, 2, 3):
                self.assertEqual(
                    history.load_sampling_histograms(self.path).counts.shape, shape
                )
            else:
                with self.assertRaises(ValueError):
                    history.load_sampling_histograms(self.path)
