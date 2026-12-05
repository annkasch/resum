"""Interchangeable event models for RESuM.

build_surrogate -> fit -> predict -> save/load, independent of model family.
"""

from core.surrogates.base import Episode, EventPrediction, EventSurrogate
from core.surrogates.checkpoints import load_surrogate, save_surrogate
from core.surrogates.evaluation import evaluate_surrogate
from core.surrogates.models import build_surrogate
from core.surrogates.training import FitResult, fit_surrogate

__all__ = [
    "Episode",
    "EventPrediction",
    "EventSurrogate",
    "FitResult",
    "build_surrogate",
    "evaluate_surrogate",
    "fit_surrogate",
    "load_surrogate",
    "save_surrogate",
]
