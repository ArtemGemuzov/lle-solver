"""Запись независимых измерений во время обучения PINN."""

import csv
from pathlib import Path

import deepxde as dde
import numpy as np

from lle.numerics.ssfm import solve_strang_rk4
from lle.physics.initial import GaussianPulseFamily
from lle.pinn.diagnostics import GradientProbe
from lle.pinn.training import predict_evolution
from lle.storage import save_evolution

from .config import DiagnosticsConfig, PinnGaussianConfig
from .outputs import predict


def restore_diagnostics(
    options: DiagnosticsConfig, source: Path, target: Path, step: int
) -> None:
    """Оставляет в журнале только измерения до выбранного чекпоинта включительно."""
    if source == target and options.field_every_steps:
        for folder in (target / "fields").glob("step_*"):
            number = folder.name.removeprefix("step_")
            if number.isdigit() and int(number) > step:
                (folder / "field_evolution.npz").unlink(missing_ok=True)
    for name, settings in (
        ("profiles.csv", options.profile_every_steps),
        ("probes.csv", options.probes),
        ("gradients.csv", options.gradients),
        ("ssfm_errors.csv", options.ssfm),
    ):
        path = source / name
        if settings is None or not path.exists():
            continue
        temporary = (target / name).with_suffix(".tmp")
        try:
            with path.open("rb") as src, temporary.open("wb") as dst:
                dst.write(src.readline())
                for line in src:
                    if not line.endswith(b"\n") or int(line.split(b",", 1)[0]) > step:
                        break
                    dst.write(line)
            temporary.replace(target / name)
        finally:
            temporary.unlink(missing_ok=True)


class TrainingDiagnostics(dde.callbacks.Callback):
    model: dde.Model

    def __init__(self, path: Path, config: PinnGaussianConfig):
        super().__init__()
        self.path = path
        self.config = config
        self.options = config.diagnostics
        problem = config.to_problem()
        initial = problem.initial
        pulse = (
            initial.reference_parameters
            if isinstance(initial, GaussianPulseFamily)
            else {}
        )
        self.amplitude = pulse.get("amplitude")
        self.width = pulse.get("width")
        if grad := self.options.gradients:
            self.gradient = GradientProbe(
                problem,
                initial_weight=config.training.initial_weight,
                time_splits=grad.time_splits,
                num_points=grad.num_points,
                times_per_band=grad.times_per_band,
            )
        if ref := self.options.ssfm:
            self.reference = solve_strang_rk4(
                problem.for_pulse(**pulse) if pulse else problem,
                num_points=ref.num_points,
                time_step=ref.time_step,
                recording_interval=ref.interval,
            )

    def _append(self, name, columns, rows):
        with (self.path / name).open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(columns)
            writer.writerows(rows)

    def on_train_begin(self):
        self._fields(self.model.train_state.step, initial=True)

    def on_epoch_begin(self):
        grad = self.options.gradients
        if grad and (self.model.train_state.step + 1) % grad.every_steps == 0:
            self.gradient.before_step(self.model.net)

    def on_epoch_end(self):
        step = self.model.train_state.step
        grad = self.options.gradients
        if grad and step % grad.every_steps == 0:
            if self.model.opt is None:
                raise RuntimeError("Gradient diagnostics require an optimizer")
            row = self.gradient.after_step(self.model.net, self.model.opt)
            self._append("gradients.csv", ["step", *row], [[step, *row.values()]])
        self._fields(step)

    def _fields(self, step: int, *, initial: bool = False):
        def due(period: int | None, name: str) -> bool:
            if period is None:
                return False
            if initial:
                return not (self.path / name).exists()
            return step % period == 0

        probes = self.options.probes
        ref = self.options.ssfm
        if probes and not due(probes.every_steps, "probes.csv"):
            probes = None
        reference_due = ref is not None and due(ref.every_steps, "ssfm_errors.csv")
        profile_due = due(self.options.profile_every_steps, "profiles.csv")
        field_due = due(self.options.field_every_steps, "fields")
        if not (probes or reference_due or profile_due or field_due):
            return
        net = self.model.net
        training = net.training
        try:
            evolution = None
            if profile_due or field_due:
                evolution = predict(self.model, self.config)
                if profile_due:
                    self._profile(step, evolution)
                if field_due:
                    folder = self.path / "fields" / f"step_{step:09d}"
                    folder.mkdir(parents=True, exist_ok=True)
                    save_evolution(folder, evolution)
            if probes:
                field = predict_evolution(
                    net,
                    theta=[probes.theta],
                    times=probes.times,
                    amplitude=self.amplitude,
                    width=self.width,
                )
                self._append(
                    "probes.csv",
                    ["step", "t", "theta", "u", "v", "intensity", "phase"],
                    (
                        (
                            step,
                            t,
                            probes.theta,
                            z.real,
                            z.imag,
                            abs(z) ** 2,
                            np.angle(z) if z else None,
                        )
                        for t, z in zip(field.times, field.values[:, 0], strict=True)
                    ),
                )
            if reference_due:
                self._errors(step, evolution)
        finally:
            if net.training != training:
                net.train(training)

    def _profile(self, step, field):
        # На нечетной сетке центр кольца лежит между узлами.
        n = len(field.theta)
        if n % 2:
            center = predict_evolution(
                self.model.net,
                theta=[0.0],
                times=field.times,
                amplitude=self.amplitude,
                width=self.width,
            ).values[:, 0]
        else:
            center = field.values[:, n // 2]
        peak = field.intensity.values.max(axis=1)
        self._append(
            "profiles.csv",
            ["step", "t", "peak", "center_u", "center_v"],
            (
                (step, t, value, z.real, z.imag)
                for t, value, z in zip(field.times, peak, center, strict=True)
            ),
        )

    def _errors(self, step: int, field):
        reference = self.reference
        if field is None or not (
            np.array_equal(field.theta, reference.theta)
            and np.array_equal(field.times, reference.times)
        ):
            field = predict_evolution(
                self.model.net,
                theta=reference.theta,
                times=reference.times,
                amplitude=self.amplitude,
                width=self.width,
            )
        expected = reference.values
        actual = field.values
        error = np.linalg.norm(actual - expected, axis=1)
        modulus = np.linalg.norm(abs(actual) - abs(expected), axis=1)
        scale = np.linalg.norm(expected, axis=1)
        relative = np.full_like(scale, np.inf)
        np.divide(100 * error, scale, out=relative, where=scale > 0)
        relative[error == 0] = 0
        # Разность квадратов ошибок поля и модуля дает вклад разности фаз.
        phase = np.zeros_like(error)
        np.divide(modulus, error, out=phase, where=error > 0)
        phase = np.where(error > 0, np.maximum(0, 1 - phase**2), 0)
        self._append(
            "ssfm_errors.csv",
            ["step", "t", "error_pct", "phase_fraction", "peak", "ssfm_peak"],
            zip(
                [step] * len(field.times),
                field.times,
                relative,
                phase,
                field.intensity.values.max(axis=1),
                reference.intensity.values.max(axis=1),
                strict=True,
            ),
        )
