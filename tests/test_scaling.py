"""Tests for ``core/scaling.py`` and the once-per-dataset
scale-imbalance check (``schemas.data_models.scale_imbalance``).

These guard against regressions of the "silent killer" reported when
applying the framework to real physical inputs (Energy ∈ [500, 3000]
keV alongside Threshold ∈ [0, 1]): the CNP encoder went scale-blind
to the small-magnitude dimension. The framework now (a) provides a
:class:`MinMaxScaler` to fix it explicitly, and (b) warns where a
dataset is created when the imbalance is detectable (not per batch:
batches are rebuilt at every training step).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from core import MinMaxScaler
from schemas.data_models import (
    InputMode,
    ScaleImbalanceWarning,
    StandardBatch,
    check_scale_imbalance,
    scale_imbalance,
)

# ---------------------------------------------------------------------------
# MinMaxScaler.
# ---------------------------------------------------------------------------


def test_from_bounds_forward_and_inverse_roundtrip() -> None:
    sc = MinMaxScaler.from_bounds(low=[500.0, 0.0], high=[3000.0, 1.0])
    raw = np.array([[500.0, 0.0], [1750.0, 0.5], [3000.0, 1.0]])
    scaled = sc.transform(raw)
    np.testing.assert_allclose(scaled, [[-1, -1], [0, 0], [1, 1]])
    np.testing.assert_allclose(sc.inverse_transform(scaled), raw)


def test_fit_2d_recovers_targets() -> None:
    rng = np.random.default_rng(0)
    raw = rng.uniform([10.0, -3.0], [20.0, 7.0], size=(50, 2))
    sc = MinMaxScaler.fit(raw)
    scaled = sc.transform(raw)
    # All feature mins map to target_low, maxes to target_high.
    np.testing.assert_allclose(scaled.max(axis=0), [1.0, 1.0])
    np.testing.assert_allclose(scaled.min(axis=0), [-1.0, -1.0])


def test_fit_3d_phi_reduces_over_leading_axes() -> None:
    rng = np.random.default_rng(0)
    raw = rng.uniform([100.0, 0.0], [200.0, 0.5], size=(4, 8, 2))
    sc = MinMaxScaler.fit(raw)
    scaled = sc.transform(raw)
    np.testing.assert_allclose(scaled.max(axis=(0, 1)), [1.0, 1.0])
    np.testing.assert_allclose(scaled.min(axis=(0, 1)), [-1.0, -1.0])


def test_constant_feature_maps_to_midpoint_and_inverts() -> None:
    sc = MinMaxScaler.from_bounds(low=[1.0, 5.0], high=[3.0, 5.0])
    # The constant feature (index 1) goes to the target midpoint regardless
    # of input value.
    forward = sc.transform(np.array([[2.0, 5.0], [3.0, 5.0]]))
    np.testing.assert_allclose(forward[:, 1], 0.0)
    np.testing.assert_allclose(forward[:, 0], [0.0, 1.0])
    # Inverse for the constant feature returns fmin (== fmax) regardless
    # of the scaled value — there's nothing to disambiguate.
    inverse = sc.inverse_transform(np.array([[0.0, -0.7], [1.0, 0.4]]))
    np.testing.assert_allclose(inverse[:, 1], 5.0)
    np.testing.assert_allclose(inverse[:, 0], [2.0, 3.0])


def test_custom_target_interval() -> None:
    sc = MinMaxScaler.from_bounds(
        low=[0.0], high=[10.0], target_low=0.0, target_high=1.0,
    )
    np.testing.assert_allclose(
        sc.transform(np.array([[0.0], [5.0], [10.0]])).flatten(),
        [0.0, 0.5, 1.0],
    )


def test_invalid_bounds_raise() -> None:
    with pytest.raises(ValueError, match="1-D"):
        MinMaxScaler.from_bounds(low=[[1.0]], high=[[2.0]])
    with pytest.raises(ValueError, match="<= feature_max"):
        MinMaxScaler.from_bounds(low=[2.0], high=[1.0])
    with pytest.raises(ValueError, match="target_low"):
        MinMaxScaler.from_bounds(low=[0.0], high=[1.0],
                                  target_low=1.0, target_high=0.0)


def test_dim_mismatch_raises() -> None:
    sc = MinMaxScaler.from_bounds(low=[0.0, 0.0], high=[1.0, 1.0])
    with pytest.raises(ValueError, match="incompatible"):
        sc.transform(np.zeros((3, 3)))


# ---------------------------------------------------------------------------
# Scale-imbalance check, once per dataset.
# ---------------------------------------------------------------------------


def _imbalance_warnings(check, *args):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        record = check(*args)
    return record, [item for item in w if issubclass(item.category, ScaleImbalanceWarning)]


def test_warns_on_imbalanced_theta() -> None:
    rng = np.random.default_rng(0)
    theta = np.column_stack([
        rng.uniform(500.0, 3000.0, size=12),  # spread ~700
        rng.uniform(0.0, 1.0, size=12),       # spread ~0.3 → ratio ~2500×
    ])
    record, matches = _imbalance_warnings(check_scale_imbalance, theta, "theta")
    assert len(matches) == 1 and "theta" in str(matches[0].message)
    assert record["imbalanced"] and record["ratio"] > 1000 and len(record["spread"]) == 2


def test_warns_on_imbalanced_phi() -> None:
    rng = np.random.default_rng(0)
    phi = np.stack([
        rng.uniform(100.0, 200.0, size=(8, 6)),
        rng.uniform(0.0, 0.5, size=(8, 6)),  # ratio ~200×, columns over [B, N]
    ], axis=-1)
    record, matches = _imbalance_warnings(check_scale_imbalance, phi, "phi")
    assert len(matches) == 1 and "phi" in str(matches[0].message)


def test_no_warning_on_normalized_inputs() -> None:
    sc = MinMaxScaler.from_bounds(low=[500.0, 0.0], high=[3000.0, 1.0])
    rng = np.random.default_rng(0)
    raw = np.column_stack([rng.uniform(500.0, 3000.0, size=12), rng.uniform(0.0, 1.0, size=12)])
    record, matches = _imbalance_warnings(check_scale_imbalance, sc.transform(raw), "theta")
    assert not matches and not record["imbalanced"]


def test_outliers_and_bounded_columns_do_not_warn() -> None:
    """Standardized columns: a rare outlier or a binary flag widens the range, not the spread."""
    rng = np.random.default_rng(0)
    tail = rng.standard_normal(100_000)
    tail[0] = 60.0  # range ~65 standard deviations
    flag = rng.integers(0, 2, 100_000).astype(float)
    values = np.column_stack([tail, (flag - flag.mean()) / flag.std()])
    record, matches = _imbalance_warnings(check_scale_imbalance, values, "phi")
    assert not matches and record["ratio"] < 1.1


def test_single_constant_and_close_columns() -> None:
    assert not _imbalance_warnings(scale_imbalance, [1e6], "theta")[1]  # one column
    assert not _imbalance_warnings(scale_imbalance, [0.0, 1e-3, 5e-3], "theta")[1]  # 5×
    record, matches = _imbalance_warnings(scale_imbalance, [0.0, 2.0], "theta")
    assert not matches and record["ratio"] == 1.0  # a constant column is ignored


def test_standard_batch_does_not_check_scales() -> None:
    """Batches are rebuilt at every training step; the check runs once per dataset."""
    theta = np.column_stack([np.linspace(500, 3000, 12), np.linspace(0, 1, 12)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        StandardBatch(
            mode=InputMode.DESIGN_ONLY, theta=theta, phi=None, labels=np.zeros((12, 4))
        )
    assert not [item for item in w if issubclass(item.category, ScaleImbalanceWarning)]
