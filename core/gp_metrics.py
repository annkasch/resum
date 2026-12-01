"""Shared held-out GP metrics in original response units, equally weighted by design point."""

from math import erf, sqrt

import numpy as np
from scipy.stats import lognorm, norm, rankdata


def gp_metrics(observed, predicted, *, intervals=None, samples=None, median=None):
    """Evaluate supplied predictions; never infer a likelihood from error bars.

    Intervals are equal-tail bands keyed by Gaussian-equivalent sigma level.
    Samples have shape (draws, design points). Undefined correlations are JSON null.
    Calibration fits observed = intercept + slope * predicted (descriptive OLS).
    """
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Observed and predicted must be matching nonempty vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metrics require finite observations and predictions")
    residual = p - y

    def correlation(a, b):
        if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    slope = (
        None
        if np.ptp(p) == 0
        else float(np.dot(p - p.mean(), y - y.mean()) / np.sum((p - p.mean()) ** 2))
    )
    result = dict(
        design_points=len(y),
        weighting="equal per validation design point",
        response_units="original response",
        mean_observed=float(y.mean()),
        mean_predicted=float(p.mean()),
        mean_bias=float(residual.mean()),
        mae=float(np.abs(residual).mean()),
        rmse=float(np.sqrt(np.mean(residual**2))),
        pearson_r=correlation(p, y),
        spearman_r=correlation(rankdata(p), rankdata(y)),
        calibration_slope=slope,
        calibration_intercept=None if slope is None else float(y.mean() - slope * p.mean()),
        calibration_note=(
            "Descriptive OLS: observed = intercept + slope * predicted; noisy observations"
        ),
    )
    if samples is not None:
        samples = np.asarray(samples, float)
        if (
            samples.ndim != 2
            or samples.shape[1] != len(y)
            or not len(samples)
            or not np.isfinite(samples).all()
        ):
            raise ValueError("Predictive samples must be finite with shape (draws, design points)")
        ordered = np.sort(samples, axis=0)
        n = len(ordered)
        # Empirical CRPS = E|X-y| - E|X-X'|/2, without a quadratic pair matrix.
        correction = ((2 * np.arange(1, n + 1) - n - 1)[:, None] * ordered).sum(0) / n**2
        result["crps"] = float((np.abs(samples - y).mean(0) - correction).mean())
        if median is None:
            median = np.median(samples, axis=0)
    details, weighted_scores = {}, []
    for k, bounds in (intervals or {}).items():
        lo, hi = map(lambda a: np.asarray(a, float), bounds)
        if (
            lo.shape != y.shape
            or hi.shape != y.shape
            or not np.isfinite([lo, hi]).all()
            or np.any(lo > hi)
        ):
            raise ValueError("Invalid interval bounds")
        mass = erf(float(k) / sqrt(2))
        alpha = 1 - mass
        width = hi - lo
        score = width + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        inside = int(((y >= lo) & (y <= hi)).sum())
        details[str(k)] = dict(
            nominal_probability=mass,
            inside=inside,
            total=len(y),
            coverage=inside / len(y),
            mean_width=float(width.mean()),
            interval_score=float(score.mean()),
        )
        weighted_scores.append(alpha / 2 * score)
    result["interval_metrics"] = details
    if weighted_scores and median is not None:
        median = np.asarray(median, float)
        if median.shape != y.shape or not np.isfinite(median).all():
            raise ValueError("Predictive median must match observations")
        wis = (0.5 * np.abs(y - median) + np.sum(weighted_scores, axis=0)) / (
            len(weighted_scores) + 0.5
        )
        result["weighted_interval_score"] = float(wis.mean())
    return result


def mfgp_metrics(gp, theta, observed, *, fidelity=None, seed=42, n_draws=4096, noise=None):
    """Score the actual Gaussian/lognormal observation distribution of an MFGP.

    noise [n]: fixed observation variance per scored point in fitted units (e.g. count
    noise), added to the GP's learned noise; None: learned noise only.
    """
    extra = {} if noise is None else dict(noise=noise)
    mean, _ = gp.predict(theta, fidelity=fidelity, **extra)
    mu, variance = gp.predict_transformed(theta, fidelity=fidelity, **extra)
    sigma = np.sqrt(variance)
    intervals = {
        k: gp.predict_interval(theta, fidelity=fidelity, n_sigma=k, **extra) for k in (1, 2, 3)
    }
    draws = np.random.default_rng(seed).normal(mu, sigma, size=(n_draws, len(mu)))
    log_space = getattr(gp, "output_transform", "identity") == "log"
    samples = np.exp(draws) if log_space else draws
    median = np.exp(mu) if log_space else mu
    result = gp_metrics(observed, mean, intervals=intervals, samples=samples, median=median)
    logpdf = (
        lognorm.logpdf(observed, s=sigma, scale=np.exp(mu))
        if log_space
        else norm.logpdf(observed, loc=mu, scale=sigma)
    )
    # Density of the observed fraction: depends on the response units and is -inf for zero
    # hits in log mode. The count-mass NLL comparable with the event models and the binomial
    # GP is mfgp_count_scores.
    result["density_nll"] = float(-logpdf.mean()) if np.isfinite(logpdf).all() else None
    result["density_nll_status"] = (
        "finite"
        if np.isfinite(logpdf).all()
        else "nonfinite: observation outside support or degenerate variance"
    )
    result["density_distribution"] = (
        "lognormal response density" if log_space else "Gaussian response density"
    )
    result["density_nll_measure"] = (
        "density in original response units, observation noise included; not comparable to "
        "count probability mass (count_predictive.predictive_nll)"
    )
    result["crps_method"] = f"empirical marginal predictive draws; n={n_draws}, seed={seed}"
    return result


def coverage_by_brightness(observed, intervals, rate):
    """Interval coverage of dim and bright points, split at the median predicted rate.

    observed, rate: [n]; intervals: {sigma level: (lower [n], upper [n])}. A single
    constant noise can't cover both groups when their count noise differs (log mode: dim
    points too narrow; identity: bright points too narrow), which overall coverage hides.
    The split uses the prediction, not the observation, so it does not select on noise.
    """
    y, rate = np.asarray(observed, float), np.asarray(rate, float)
    if y.ndim != 1 or rate.shape != y.shape or not len(y):
        raise ValueError("observed and rate must be matching nonempty vectors")
    threshold = float(np.median(rate))
    dim = rate < threshold
    groups = dict(dim=dim, bright=~dim)
    result = dict(split="median predicted rate", threshold=threshold)
    for name, mask in groups.items():
        result[f"{name}_design_points"] = int(mask.sum())
        result[name] = {
            str(k): None if not mask.any() else float(((y >= lo) & (y <= hi))[mask].mean())
            for k, (lo, hi) in intervals.items()
        }
    return result


# Central predictive intervals keyed by Gaussian-equivalent sigma level.
SIGMA_LEVELS = {1: erf(1 / sqrt(2)), 2: erf(2 / sqrt(2)), 3: erf(3 / sqrt(2))}


# SeedSequence keys under the caller's seed for the MFGP count scores.
LATENT_DRAW_KEY, COUNT_SAMPLE_KEY = 2, 3
COUNT_DRAWS = 4096


def mfgp_count_scores(gp, theta, hits, trials, *, fidelity=None, seed=0, n_draws=COUNT_DRAWS):
    """Count-mass predictive scores of an MFGP, comparable with the event models' and the
    binomial GP's (``count_predictive_scores``).

    theta [B, D]; hits, trials [B]; seed: int or sequence of ints (SeedSequence entropy).
    Rate draws come from the latent GP at ``fidelity`` without observation noise (neither the
    learned level noise nor binomial point noise: the binomial adds the counting noise once):
    p = draw (identity mode) or exp(draw) (log mode). Draws outside (0, 1) are counted, never
    clipped; if there are any, the scores are None (``count_status`` says why) and arrays None.
    Returns (scores, arrays).
    """
    from scipy.stats import binom

    counts = []
    for name, value in (("hits", hits), ("trials", trials)):
        value = np.asarray(value)
        integral = np.rint(value)
        if not np.array_equal(integral, value):
            raise ValueError(f"{name} must be whole counts")
        counts.append(integral.astype(np.int64))
    hits, trials = counts
    key = [int(s) for s in np.atleast_1d(seed)]
    mu, latent = gp.predict_transformed(theta, fidelity=fidelity, include_noise=False)  # [B]
    rng = np.random.default_rng(np.random.SeedSequence([*key, LATENT_DRAW_KEY]))
    draws = rng.normal(mu, np.sqrt(latent), size=(n_draws, len(mu)))  # [S, B]
    log_space = getattr(gp, "output_transform", "identity") == "log"
    with np.errstate(over="ignore"):
        p = np.exp(draws) if log_space else draws
    invalid = ~(np.isfinite(p) & (p > 0) & (p < 1))  # [S, B]
    record = dict(
        latent=(
            "MFGP latent at the scored level, observation noise excluded; "
            + ("p = exp(draw)" if log_space else "p = draw")
        ),
        draws=n_draws,
        invalid_draws=int(invalid.sum()),
        invalid_draw_fraction=float(invalid.mean()),
        design_points_with_invalid_draws=int(invalid.any(axis=0).sum()),
    )
    if invalid.any():
        return dict(
            record,
            count_status="not scored: rate draws outside (0, 1) (counted, not clipped)",
            predictive_nll=None,
            plugin_count_nll=None,
        ), None
    sample_seed = int(np.random.SeedSequence([*key, COUNT_SAMPLE_KEY]).generate_state(1)[0])
    scores, arrays = count_predictive_scores(hits, trials, p, seed=sample_seed)
    rate, _ = gp.predict(theta, fidelity=fidelity)  # [B] posterior mean rate
    plugin_valid = bool(np.all((rate > 0) & (rate < 1)))
    scores.update(
        record,
        count_status="finite",
        plugin_count_nll=(
            float(-binom.logpmf(hits, trials, rate).mean()) if plugin_valid else None
        ),
    )
    arrays.update(latent_mean=mu, latent_variance=latent, rate_mean=rate)
    return scores, arrays


def count_predictive_scores(hits, trials, probability_draws, *, seed=0):
    """Score a count prediction given draws of each design point's hit probability.

    hits, trials: [B] observed counts; probability_draws: [S, B] equal-weight draws of p.
    The observation predictive is k ~ Binomial(N, p) mixed over the draws: its fractions
    give intervals, coverage and CRPS (gp_metrics), and the count NLL is the binomial mass
    mixed over the same draws. Returns (scores, arrays) like the binomial GP evaluation.
    """
    from scipy.special import logsumexp
    from scipy.stats import binom

    k, n = np.asarray(hits), np.asarray(trials)
    p = np.asarray(probability_draws, float)
    if k.ndim != 1 or n.shape != k.shape or p.ndim != 2 or p.shape[1] != len(k):
        raise ValueError("Expected hits, trials [B] and probability_draws [S, B]")
    if np.any(n < 1) or np.any(k < 0) or np.any(k > n):
        raise ValueError("Counts need 0 <= hits <= trials and trials >= 1")
    if not np.isfinite(p).all() or np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("Probability draws must lie strictly inside (0, 1)")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    observed = k / n
    samples = rng.binomial(n, p) / n  # [S, B] predicted fractions
    intervals = {
        level: tuple(np.quantile(samples, [(1 - q) / 2, (1 + q) / 2], axis=0))
        for level, q in SIGMA_LEVELS.items()
    }
    mean = samples.mean(axis=0)
    scores = gp_metrics(
        observed, mean, intervals=intervals, samples=samples, median=np.median(samples, axis=0)
    )
    log_mass = logsumexp(binom.logpmf(k, n, p), axis=0) - np.log(len(p))
    scores.update(
        predictive_nll=float(-log_mass.mean()),
        predictive_distribution="binomial counts mixed over draws of p",
        nll_measure="count probability mass; not comparable to a density NLL",
        coverage={
            str(level): float(((observed >= lo) & (observed <= hi)).mean())
            for level, (lo, hi) in intervals.items()
        },
        draws=len(p),
    )
    arrays = dict(
        observed=observed,
        hits=k,
        target_events=n,
        mean=mean,
        sigma=samples.std(axis=0),
        probability_mean=p.mean(axis=0),
        probability_sd=p.std(axis=0),
        **{
            f"{bound}_{level}": intervals[level][i]
            for level in SIGMA_LEVELS
            for i, bound in enumerate(("lower", "upper"))
        },
    )
    return scores, arrays
