from math import isclose, pi
from typing import Annotated, Self

from pydantic import Field, model_validator

from lle.config import Config
from lle.numerics.ssfm import recording_steps
from lle.physics.initial import PulseRanges
from lle.physics.problem import LLEProblem
from lle.pinn.parameters import (
    CausalParameters,
    CausalScheduleParameters,
    InitialConditionMode,
    LossParameters,
    ReLoBRaLoParameters,
)
from lle.workflows.parameters import (
    GaussianPulseConfig,
    LLEParametersConfig,
    RecordingConfig,
    gaussian_problem,
)


class PinnNetworkConfig(Config):
    hidden_layers: int = Field(default=4, ge=1)
    hidden_width: int = Field(default=64, ge=1)
    spatial_harmonics: int = Field(default=4, ge=1)
    initial_condition: InitialConditionMode = "soft"
    tanh_float64: bool = False


class PinnTrainingConfig(Config):
    iterations: int = Field(default=20_000, ge=1)
    learning_rate: float = Field(default=0.001, gt=0)
    initial_weight: float = Field(default=10.0, gt=0)
    resample_every: int = Field(default=100, ge=1)
    log_every: int = Field(default=100, ge=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class ReLoBRaLoConfig(Config):
    alpha: float = Field(default=0.999, ge=0, lt=1)
    temperature: float = Field(default=0.1, gt=0)
    lookback_probability: float = Field(default=0.001, ge=0, le=1)


class CausalScheduleConfig(Config):
    epsilons: list[Annotated[float, Field(gt=0)]] = Field(
        default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0],
        min_length=2,
    )
    threshold: float = Field(default=0.99, gt=0, lt=1)


class CausalConfig(Config):
    bands: int = Field(default=4, ge=2)
    epsilon: float = Field(default=1.0, gt=0)
    schedule: CausalScheduleConfig | None = None


class PinnLossConfig(Config):
    relobralo: ReLoBRaLoConfig | None = None
    causal: CausalConfig | None = None

    @model_validator(mode="after")
    def validate_weighting(self) -> Self:
        if self.relobralo is not None and self.causal is not None:
            raise ValueError("Choose either ReLoBRaLo or causal weighting")
        return self


class RADConfig(Config):
    candidate_points: int = Field(default=131072, ge=1)
    replace: bool = True
    batch_size: int = Field(default=8192, ge=1)
    power: float = Field(default=1.0, gt=0)
    uniform_fraction: float = Field(default=0.5, ge=0, le=1)
    warmup_steps: int = Field(default=5000, ge=0)


class PinnDomainConfig(Config):
    length: float = Field(default=2.0 * pi, gt=0)
    time_end: float = Field(default=30.0, gt=0)
    interior_points: int = Field(default=1024, ge=1)
    initial_points: int = Field(default=256, ge=1)


class PinnRecordingConfig(RecordingConfig):
    num_points: int = Field(default=512, ge=2)


class PinnCheckpointConfig(Config):
    update_latest_every_steps: int = Field(
        default=1000,
        ge=1,
        description="Обновлять checkpoint.pt для команды resume каждые N шагов.",
    )
    keep_snapshot_every_steps: int | None = Field(
        default=None,
        ge=1,
        description="Оставлять отдельный полный чекпоинт в checkpoints/ каждые N шагов.",
    )

    @model_validator(mode="before")
    @classmethod
    def read_legacy_intervals(cls, values: object) -> object:
        if not isinstance(values, dict):
            return values
        renamed = {
            "every_steps": "update_latest_every_steps",
            "archive_every_steps": "keep_snapshot_every_steps",
        }
        return {renamed.get(key, key): value for key, value in values.items()}


class PinnSamplingConfig(Config):
    rad: RADConfig | None = None


class ProbeConfig(Config):
    every_steps: int = Field(default=100, ge=1)
    times: list[Annotated[float, Field(ge=0)]] = Field(min_length=1)
    theta: float = 0.0


class GradientConfig(Config):
    every_steps: int = Field(default=1000, ge=1)
    time_splits: list[Annotated[float, Field(gt=0)]] = Field(default_factory=list)
    num_points: int = Field(default=64, ge=2)
    times_per_band: int = Field(default=16, ge=1)


class ReferenceConfig(Config):
    every_steps: int = Field(default=5000, ge=1)
    num_points: int = Field(default=512, ge=2)
    time_step: float = Field(default=0.0005, gt=0)
    interval: float = Field(default=0.01, gt=0)


class DiagnosticsConfig(Config):
    profile_every_steps: int | None = Field(default=None, ge=1)
    field_every_steps: int | None = Field(default=None, ge=1)
    probes: ProbeConfig | None = None
    gradients: GradientConfig | None = None
    ssfm: ReferenceConfig | None = None


class ExtensionConfig(Config):
    """Изменения при ответвлении от сохраненного состояния обучения."""

    diagnostics: DiagnosticsConfig | None = None
    checkpoint: PinnCheckpointConfig | None = None
    log_every: int | None = Field(default=None, ge=1)
    tanh_float64: bool | None = None
    reset_adam: bool = False
    rad_seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    freeze_points: bool = False

    @model_validator(mode="after")
    def validate_sampling(self) -> Self:
        if self.freeze_points and self.rad_seed is not None:
            raise ValueError("Cannot reseed RAD with frozen points")
        return self


Bounds = Annotated[tuple[float, float], Field(strict=False)]


class PulseRangesConfig(Config):
    amplitude: Bounds | None = None
    width: Bounds | None = None

    def to_ranges(self) -> PulseRanges:
        return PulseRanges(self.amplitude, self.width)


class PinnGaussianConfig(Config):
    equation: LLEParametersConfig = Field(default_factory=LLEParametersConfig)
    initial: GaussianPulseConfig = Field(default_factory=GaussianPulseConfig)
    pulse_ranges: PulseRangesConfig = Field(default_factory=PulseRangesConfig)
    domain: PinnDomainConfig = Field(default_factory=PinnDomainConfig)
    network: PinnNetworkConfig = Field(default_factory=PinnNetworkConfig)
    training: PinnTrainingConfig = Field(default_factory=PinnTrainingConfig)
    recording: PinnRecordingConfig = Field(default_factory=PinnRecordingConfig)
    loss: PinnLossConfig = Field(default_factory=PinnLossConfig)
    checkpoint: PinnCheckpointConfig = Field(default_factory=PinnCheckpointConfig)
    sampling: PinnSamplingConfig = Field(default_factory=PinnSamplingConfig)
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)

    @model_validator(mode="after")
    def validate_diagnostics(self) -> Self:
        end = self.domain.time_end
        if probes := self.diagnostics.probes:
            if max(probes.times) > end or len(set(probes.times)) != len(probes.times):
                raise ValueError(
                    "Probe times must be distinct and within [0, time_end]"
                )
            if not -self.domain.length / 2 <= probes.theta < self.domain.length / 2:
                raise ValueError("Probe theta must lie in [-length/2, length/2)")
        if gradients := self.diagnostics.gradients:
            splits = gradients.time_splits
            if splits != sorted(set(splits)) or (splits and splits[-1] >= end):
                raise ValueError(
                    "Gradient splits must increase strictly inside (0, time_end)"
                )
        if ref := self.diagnostics.ssfm:
            recording_steps(end, ref.interval, ref.time_step)
        return self

    def to_problem(self) -> LLEProblem:
        return gaussian_problem(
            self.equation,
            self.initial,
            length=self.domain.length,
            time_end=self.domain.time_end,
            pulse_ranges=self.pulse_ranges.to_ranges(),
        )

    def loss_parameters(self) -> LossParameters:
        causal = self.loss.causal
        balancing = self.loss.relobralo
        schedule = causal.schedule if causal else None
        weighting = (
            CausalParameters(
                bands=causal.bands,
                epsilon=causal.epsilon,
                schedule=CausalScheduleParameters(
                    tuple(schedule.epsilons), schedule.threshold
                )
                if schedule
                else None,
            )
            if causal
            else None
        )
        return LossParameters(
            causal=weighting,
            relobralo=ReLoBRaLoParameters(**balancing.model_dump())
            if balancing
            else None,
        )

    @model_validator(mode="after")
    def validate_recording(self) -> Self:
        time_end = self.domain.time_end
        interval = self.recording.interval
        count = round(time_end / interval)
        if count < 1 or not isclose(
            time_end, count * interval, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("End time must be a multiple of the recording interval")
        return self

    @model_validator(mode="after")
    def validate_method(self) -> Self:
        self.to_problem()
        rad = self.sampling.rad
        if rad and rad.candidate_points < self.domain.interior_points:
            raise ValueError("RAD candidate_points must be at least interior_points")
        if rad and (self.loss.causal or self.loss.relobralo):
            raise ValueError("RAD currently requires fixed loss weights")
        causal = self.loss.causal
        if (
            causal
            and causal.schedule
            and self.training.iterations < len(causal.schedule.epsilons)
        ):
            raise ValueError(
                "Each causal weighting stage requires at least one Adam step"
            )
        return self
