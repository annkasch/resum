import json

import numpy as np
import pytest

from core.gp_metrics import gp_metrics, mfgp_metrics


def test_bias_trend_and_json_null():
    result = gp_metrics([1, 2, 3], [2, 3, 4])
    assert result["mean_bias"] == 1
    assert result["mae"] == 1
    assert result["rmse"] == 1
    assert result["pearson_r"] == pytest.approx(1)
    assert result["spearman_r"] == pytest.approx(1)
    assert result["calibration_intercept"] == pytest.approx(-1)
    assert result["calibration_slope"] == pytest.approx(1)
    constant = gp_metrics([0, 0], [0, 0])
    assert constant["pearson_r"] is None
    assert constant["calibration_slope"] is None
    json.dumps(constant, allow_nan=False)


def test_crps_and_interval_scores_against_definition():
    y = np.array([0.0, 4.0])
    samples = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    result = gp_metrics(
        y,
        samples.mean(0),
        samples=samples,
        intervals={1: (np.array([0.0, 1.0]), np.array([2.0, 3.0]))},
    )
    expected = np.abs(samples - y).mean() - 0.5 * np.abs(samples[:, None] - samples[None, :]).mean()
    assert result["crps"] == pytest.approx(expected)
    d = result["interval_metrics"]["1"]
    assert d["inside"] == 1
    assert d["coverage"] == 0.5
    assert d["mean_width"] == 2
    alpha = 1 - d["nominal_probability"]
    assert d["interval_score"] == pytest.approx(2 + 1 / alpha)
    expected_wis = (
        0.5 * np.mean(np.abs(y - np.median(samples, axis=0))) + alpha / 2 * d["interval_score"]
    ) / 1.5
    assert result["weighted_interval_score"] == pytest.approx(expected_wis)


def test_invalid_metrics_fail():
    with pytest.raises(ValueError):
        gp_metrics([0, np.nan], [0, 1])
    with pytest.raises(ValueError):
        gp_metrics([0], [0], intervals={1: ([1], [0])})


class LogGP:
    output_transform = "log"

    def predict_transformed(self, theta, fidelity=None, include_noise=True):
        return np.zeros(len(theta)), np.ones(len(theta))

    def predict(self, theta, fidelity=None):
        return np.full(len(theta), np.exp(0.5)), np.full(len(theta), (np.e - 1) * np.e)

    def predict_interval(self, theta, fidelity=None, n_sigma=1):
        return np.full(len(theta), np.exp(-n_sigma)), np.full(len(theta), np.exp(n_sigma))


def test_log_density_support_and_original_units():
    finite = mfgp_metrics(LogGP(), np.zeros((2, 1)), np.ones(2))
    assert finite["density_nll"] == pytest.approx(0.5 * np.log(2 * np.pi))
    assert "predictive_nll" not in finite  # the count NLL lives in count_predictive
    result = mfgp_metrics(LogGP(), np.zeros((2, 1)), np.array([0.0, 1.0]))
    assert result["density_nll"] is None
    assert "outside support" in result["density_nll_status"]
    assert result["interval_metrics"]["3"]["inside"] == 1
    json.dumps(result, allow_nan=False)


def test_coverage_by_brightness_splits_at_median_prediction():
    from core.gp_metrics import coverage_by_brightness

    observed = np.array([0.1, 0.2, 0.9, 1.1])
    rate = np.array([0.1, 0.2, 1.0, 1.0])
    intervals = {1: (np.array([0.0, 0.3, 0.8, 0.8]), np.array([0.2, 0.4, 1.0, 1.2]))}
    result = coverage_by_brightness(observed, intervals, rate)
    assert result["threshold"] == pytest.approx(0.6)
    assert result["dim_design_points"] == 2 and result["bright_design_points"] == 2
    assert result["dim"] == {"1": 0.5} and result["bright"] == {"1": 1.0}
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        coverage_by_brightness(observed, intervals, rate[:2])


class LatentGP:
    """Fake MFGP: latent N(mu, latent) per point; observation noise adds ``noise`` variance."""

    def __init__(self, mu, latent, noise, output_transform):
        self.mu, self.latent, self.noise = map(np.asarray, (mu, latent, noise))
        self.output_transform = output_transform

    def predict_transformed(self, theta, fidelity=None, include_noise=True):
        return self.mu.copy(), self.latent + (self.noise if include_noise else 0)

    def predict(self, theta, fidelity=None):
        if self.output_transform == "log":
            return np.exp(self.mu + self.latent / 2), None
        return self.mu.copy(), None


def test_mfgp_count_scores_mix_the_binomial_over_latent_draws_without_noise():
    from scipy.special import logsumexp
    from scipy.stats import binom, lognorm

    from core.gp_metrics import LATENT_DRAW_KEY, mfgp_count_scores

    # Rare rates with zero-hit points: the lognormal density NLL is not finite there.
    mu, latent = np.log([0.002, 0.01, 0.005, 0.02]), np.array([0.1, 0.05, 0.2, 0.01])
    gp = LatentGP(mu, latent, noise=4.0, output_transform="log")
    hits, trials = np.array([0, 12, 0, 18]), np.array([1000, 1000, 500, 1000])
    theta = np.zeros((4, 1))
    assert not np.isfinite(lognorm.logpdf(hits / trials, s=1.0, scale=np.exp(mu))).all()
    scores, arrays = mfgp_count_scores(gp, theta, hits, trials, seed=[7, 1], n_draws=2000)
    rng = np.random.default_rng(np.random.SeedSequence([7, 1, LATENT_DRAW_KEY]))
    p = np.exp(rng.normal(mu, np.sqrt(latent), size=(2000, 4)))  # latent only, no noise
    expected = -(logsumexp(binom.logpmf(hits, trials, p), axis=0) - np.log(2000)).mean()
    assert scores["count_status"] == "finite" and scores["invalid_draws"] == 0
    assert scores["predictive_nll"] == pytest.approx(expected)
    plugin = np.exp(mu + latent / 2)
    assert scores["plugin_count_nll"] == pytest.approx(-binom.logpmf(hits, trials, plugin).mean())
    np.testing.assert_allclose(arrays["latent_variance"], latent)
    assert set(scores["coverage"]) == {"1", "2", "3"} and np.isfinite(scores["crps"])
    # With the learned noise (variance 4 in log units) the mixture would be far wider.
    noisy = LatentGP(mu, latent + 4.0, noise=0.0, output_transform="log")
    wide, _ = mfgp_count_scores(noisy, theta, hits, trials, seed=[7, 1], n_draws=2000)
    assert wide["invalid_draws"] > 0 or wide["predictive_nll"] > scores["predictive_nll"]
    json.dumps(scores, allow_nan=False)


def test_mfgp_count_scores_count_draws_outside_the_unit_interval():
    from core.gp_metrics import mfgp_count_scores

    # Identity mode at a dim point: the Gaussian latent puts mass below 0; never clipped.
    gp = LatentGP([0.001, 0.3], [1e-4, 1e-4], noise=0.0, output_transform="identity")
    scores, arrays = mfgp_count_scores(
        gp, np.zeros((2, 1)), np.array([1, 30]), np.array([1000, 100]), n_draws=500
    )
    assert arrays is None and scores["predictive_nll"] is None
    assert scores["plugin_count_nll"] is None and "outside (0, 1)" in scores["count_status"]
    assert scores["design_points_with_invalid_draws"] == 1
    assert 0 < scores["invalid_draws"] < 500 and scores["invalid_draw_fraction"] > 0
    json.dumps(scores, allow_nan=False)
