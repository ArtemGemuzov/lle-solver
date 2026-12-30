"""Чтение журналов PINN по Run, идентификатору или пути к каталогу запуска."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lle.runs.runs import Run, get_run

Source = Run | str | Path


def _directory(run: Source) -> Path:
    if isinstance(run, Path):
        return run
    return get_run(run).path if isinstance(run, str) else run.path


def _optional(value: str) -> float:
    return float(value) if value else np.nan


def _check_steps(steps: np.ndarray, name: str) -> None:
    if np.any(steps < 0) or np.any(steps[1:] <= steps[:-1]):
        raise ValueError(f"{name}: expected strictly increasing nonnegative steps")


def _read(
    run: Source, name: str, required: str, *, grouped: bool = False
) -> np.ndarray:
    path = _directory(run) / f"{name}.csv"
    with path.open(encoding="utf-8-sig") as file:
        names = file.readline().strip().split(",")
        if (
            len(set(names)) != len(names)
            or "" in names
            or not set(required.split()).issubset(names)
        ):
            raise ValueError(f"{path}: invalid header, expected columns {required}")
        integers = {"step", "number", "first_step", "last_step", "unique_points"}
        types = dict.fromkeys(integers, "i8")
        types["reason"] = "U64"
        dtype = np.dtype([(key, types.get(key, "f8")) for key in names])
        # Нулевая норма делает фазу или косинус неопределенными.
        converters = {
            i: _optional
            for i, key in enumerate(names)
            if key in {"phase", "cancellation_ratio"} or key.startswith("cos_")
        }
        position = file.tell()
        if not file.readline():
            return np.empty(0, dtype=dtype)
        file.seek(position)
        try:
            rows = np.loadtxt(
                file,
                delimiter=",",
                comments=None,
                dtype=dtype,
                converters=converters,
                ndmin=1,
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not grouped:
        _check_steps(rows["step" if "step" in names else "number"], name)
    return rows


@dataclass(frozen=True)
class LossComponents:
    pde: np.ndarray
    initial: np.ndarray

    @property
    def total(self) -> np.ndarray:
        return self.pde + self.initial


@dataclass(frozen=True)
class LossHistory:
    """Суммы по u и v. Исходные столбцы доступны через rows."""

    rows: np.ndarray

    @property
    def steps(self) -> np.ndarray:
        return self.rows["step"]

    def _components(self, split: str) -> LossComponents:
        def combined(term: str) -> np.ndarray:
            return self.rows[f"{split}_{term}_u"] + self.rows[f"{split}_{term}_v"]

        return LossComponents(combined("pde"), combined("ic"))

    @property
    def train(self) -> LossComponents:
        return self._components("train")

    @property
    def test(self) -> LossComponents:
        return self._components("test")


def load_loss_history(run: Source) -> LossHistory:
    columns = "step train_pde_u train_pde_v train_ic_u train_ic_v test_pde_u test_pde_v test_ic_u test_ic_v"
    return LossHistory(_read(run, "losses", columns))


@dataclass(frozen=True)
class GridHistory:
    """Структурированный массив rows с осями (шаг обучения, физическое время)."""

    rows: np.ndarray

    @property
    def steps(self) -> np.ndarray:
        return self.rows["step"][:, 0]

    @property
    def times(self) -> np.ndarray:
        return self.rows["t"][0]


@dataclass(frozen=True)
class SsfmErrors(GridHistory):
    @property
    def error_pct(self) -> np.ndarray:
        return self.rows["error_pct"]

    @property
    def relative_error(self) -> np.ndarray:
        """Относительная ошибка поля в долях единицы."""
        return self.error_pct / 100

    @property
    def phase_fraction(self) -> np.ndarray:
        return self.rows["phase_fraction"]

    @property
    def peak_intensity(self) -> np.ndarray:
        return self.rows["peak"]

    @property
    def reference_peak_intensity(self) -> np.ndarray:
        return self.rows["ssfm_peak"]


def _grid(run: Source, name: str, columns: str) -> np.ndarray:
    rows = _read(run, name, "step t " + columns, grouped=True)
    if not rows.size:
        raise ValueError(f"{name}: missing time grid")
    steps = rows["step"]
    starts = np.r_[0, np.flatnonzero(steps[1:] != steps[:-1]) + 1]
    _check_steps(steps[starts], name)
    sizes = np.diff(np.r_[starts, rows.size])
    if np.any(sizes != sizes[0]):
        raise ValueError(f"{name}: incomplete or inconsistent time grid")
    grid = rows.reshape(len(starts), -1)
    times = grid["t"][0]
    if (
        not np.isfinite(times).all()
        or np.unique(times).size != times.size
        or not np.all(grid["t"] == times)
    ):
        raise ValueError(f"{name}: invalid or inconsistent time grid")
    return grid


def load_ssfm_errors(run: Source) -> SsfmErrors:
    return SsfmErrors(
        _grid(run, "ssfm_errors", "error_pct phase_fraction peak ssfm_peak")
    )


def load_probes(run: Source) -> GridHistory:
    """Сохраняет порядок времен из конфигурации проб."""
    rows = _grid(run, "probes", "theta u v intensity phase")
    if not np.all(rows["theta"] == rows["theta"][0]):
        raise ValueError("probes: inconsistent probe coordinates")
    return GridHistory(rows)


def load_profiles(run: Source) -> GridHistory:
    return GridHistory(_grid(run, "profiles", "peak center_u center_v"))


def load_gradients(run: Source) -> np.ndarray:
    """Возвращает именованные столбцы для всех записанных полос времени."""
    return _read(run, "gradients", "step weight_norm train_grad_norm update_norm")


def load_loss_weights(run: Source) -> np.ndarray:
    """Читает веса ReLoBRaLo или полос causal weighting."""
    rows = _read(run, "loss_weights", "step")
    names = rows.dtype.names or ()
    raw = {key[4:] for key in names if key.startswith("raw_")}
    if not raw or raw != {key[7:] for key in names if key.startswith("weight_")}:
        raise ValueError("loss_weights: expected paired raw and weight columns")
    return rows


def load_causal_stages(run: Source) -> np.ndarray:
    return _read(
        run, "causal_stages", "number epsilon first_step last_step min_weight reason"
    )


def load_sampling(run: Source) -> np.ndarray:
    return _read(
        run,
        "sampling",
        "step residual_mean residual_max residual_p90 unique_points seconds",
    )


@dataclass(frozen=True)
class SamplingHistograms:
    steps: np.ndarray
    counts: np.ndarray
    theta_edges: np.ndarray
    time_edges: np.ndarray


def load_sampling_histograms(run: Source) -> SamplingHistograms:
    with np.load(
        _directory(run) / "sampling_histograms.npz", allow_pickle=False
    ) as data:
        hist = SamplingHistograms(
            data["steps"], data["counts"], data["theta_edges"], data["time_edges"]
        )
    if hist.steps.ndim != 1 or hist.steps.dtype.kind not in "iu":
        raise ValueError("sampling_histograms: invalid steps")
    _check_steps(hist.steps, "sampling_histograms")
    for edges in (hist.theta_edges, hist.time_edges):
        if (
            edges.ndim != 1
            or edges.size < 2
            or not np.isfinite(edges).all()
            or not np.all(np.diff(edges) > 0)
        ):
            raise ValueError("sampling_histograms: invalid bin edges")
    expected = (hist.steps.size, hist.theta_edges.size - 1, hist.time_edges.size - 1)
    if hist.counts.shape != expected:
        raise ValueError("sampling_histograms: counts do not match steps and bin edges")
    return hist
