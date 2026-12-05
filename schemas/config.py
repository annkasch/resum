"""Static configuration schema for RESuM.

Loads a legacy YAML configuration into a typed pydantic tree so hyperparameters,
kernel choices, and per-scenario MAE thresholds are validated up-front
rather than raising deep inside training. Each subsection corresponds to
one phase of the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictConfigModel(BaseModel):
    """Reject misspelled or retired settings instead of ignoring them."""

    model_config = ConfigDict(extra="forbid")


class EncoderConfig(StrictConfigModel):
    type: Literal["mlp", "transformer"] = "mlp"
    latent_dim: int = Field(gt=0)
    hidden_dims: list[int]
    dropout: float = Field(ge=0.0, lt=1.0, default=0.0)

    @field_validator("hidden_dims")
    @classmethod
    def _check_hidden(cls, v: list[int]) -> list[int]:
        if not v or any(h <= 0 for h in v):
            raise ValueError("hidden_dims must be a non-empty list of positive ints")
        return v


class CNPConfig(StrictConfigModel):
    focal_gamma: float = Field(ge=0, allow_inf_nan=False, default=0.0)
    n_context_min: int = Field(gt=0)
    n_context_max: int = Field(gt=0)
    objective: Literal["theory-truth", "practice-truth"] = "theory-truth"

    @field_validator("n_context_max")
    @classmethod
    def _check_range(cls, v: int, info) -> int:
        n_min = info.data.get("n_context_min")
        if n_min is not None and v < n_min:
            raise ValueError("n_context_max must be >= n_context_min")
        return v


class MFGPConfig(StrictConfigModel):
    kernel: Literal["rbf", "matern52"] = "rbf"


class IVRConfig(StrictConfigModel):
    n_mc_samples: int = Field(gt=0, default=1000)


class TrainingConfig(StrictConfigModel):
    """CNP training-loop hyperparameters.

    Lives in its own subsection so the model architecture (``CNPConfig``)
    stays separate from optimization choices.
    """

    mixup_context: bool = True  # False keeps real contexts with class-aware target mixup.
    mixup_alpha: float = Field(ge=0, allow_inf_nan=False, default=0.0)
    n_steps: int = Field(gt=0, default=1500)
    learning_rate: float = Field(gt=0.0, default=1.0e-3)
    batch_size: int = Field(gt=0, default=16)
    n_events_per_trial: int = Field(gt=0, default=128)
    grad_clip: float | None = Field(default=1.0)
    eval_every: int = Field(ge=0, default=100)
    eval_batch_size: int = Field(gt=0, default=32)
    eval_n_events: int = Field(gt=0, default=256)
    seed: int = 0


class ScenarioThresholds(StrictConfigModel):
    """Per-scenario MAE thresholds for the Phase 3 acceptance gate."""

    s1: float = Field(gt=0)
    s2: float = Field(gt=0)
    s3: float = Field(gt=0)
    s4: float = Field(gt=0)
    s5: float = Field(gt=0)
    s6: float = Field(gt=0)
    s7: float = Field(gt=0)
    s8: float = Field(gt=0)


class Config(StrictConfigModel):
    seed: int = 42
    encoder: EncoderConfig
    cnp: CNPConfig
    mfgp: MFGPConfig
    ivr: IVRConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    mae_thresholds: ScenarioThresholds


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file into a :class:`Config`."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
