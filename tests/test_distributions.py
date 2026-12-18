"""Distributions: fixed form, fitting from a range or a mean, bounds, inverse-CDF sampling."""

import numpy as np
import pytest

from engine.distributions import Dist, binom_ppf, poisson_ppf

U = np.linspace(0.0005, 0.9995, 2001)


def test_fixed_is_zero_width_for_any_uniform():
    d = Dist.fixed(42.5)
    assert np.all(d.ppf(U) == 42.5)
    assert d.mean() == 42.5 and d.sd() == 0.0
    assert d.support() == (42.5, 42.5)


@pytest.mark.parametrize("kind,args", [
    ("lognormal", (500.0, 3000.0)), ("beta", (0.002, 0.03)), ("beta", (0.2, 0.7)),
    ("pert", (1.0, 3.0)),
])
def test_ppf_is_monotone_and_deterministic(kind, args):
    d = Dist.from_range(kind, *args, sureness=0.8)
    x = d.ppf(U)
    assert np.all(np.diff(x) >= 0)
    assert np.array_equal(x, d.ppf(U.copy()))


@pytest.mark.parametrize("sureness", [0.6, 0.8, 0.9, 0.95])
def test_lognormal_range_hits_quantiles(sureness):
    d = Dist.from_range("lognormal", 1200, 1800, sureness)
    lo, hi = d.interval(sureness)
    assert lo == pytest.approx(1200, rel=1e-9) and hi == pytest.approx(1800, rel=1e-9)


@pytest.mark.parametrize("low,high,sureness", [(0.001, 0.01, 0.8), (0.1, 0.5, 0.9), (0.3, 0.8, 0.7),
                                               (0.01, 0.2, 0.9)])
def test_beta_range_hits_quantiles(low, high, sureness):
    d = Dist.from_range("beta", low, high, sureness)
    lo, hi = d.interval(sureness)
    assert lo == pytest.approx(low, rel=1e-6) and hi == pytest.approx(high, rel=1e-6)


def test_more_sureness_means_tighter_for_same_bounds():
    # same low/high but higher sureness => the range is the central 95% instead of 70%,
    # so the distribution must be narrower
    wide = Dist.from_range("lognormal", 100, 400, 0.7)
    tight = Dist.from_range("lognormal", 100, 400, 0.95)
    assert tight.sd() < wide.sd()
    pw = Dist.from_range("pert", 1, 3, 0.5)
    pt = Dist.from_range("pert", 1, 3, 0.95)
    assert pt.sd() < pw.sd()


def test_pert_range_keeps_hard_limits_and_mode():
    d = Dist.from_range("pert", 2, 10, 0.9, mode=4)
    x = d.ppf(U)
    assert x.min() >= 2 and x.max() <= 10
    assert d.params["mode"] == 4


@pytest.mark.parametrize("kind,mean,cv", [("lognormal", 1500, 0.2), ("beta", 0.02, 0.3),
                                          ("beta", 0.5, 0.2), ("pert", 8.0, 0.2), ("fixed", 3.0, 0)])
def test_from_mean_has_that_mean_analytically_and_by_sampling(kind, mean, cv):
    d = Dist.from_mean(kind, mean, cv)
    assert d.mean() == pytest.approx(mean, rel=1e-9)
    if kind != "fixed":
        assert d.sd() / d.mean() == pytest.approx(cv, rel=0.02 if kind == "pert" else 1e-6)
    rng = np.random.default_rng(1)
    x = d.ppf(rng.random(200_000))
    assert x.mean() == pytest.approx(mean, rel=0.01)


def test_sampled_moments_match_analytic_for_every_kind():
    rng = np.random.default_rng(5)
    u = rng.random(300_000)
    for d in (Dist.beta(2, 30), Dist.lognormal(6.0, 0.4), Dist.pert(1, 2, 6, 4)):
        x = d.ppf(u)
        assert x.mean() == pytest.approx(d.mean(), rel=0.01)
        assert x.std() == pytest.approx(d.sd(), rel=0.02)


def test_bounds_hold_even_for_extreme_uniforms():
    extreme = np.array([0.0, 1e-300, 1e-9, 0.5, 1 - 1e-9, 1.0 - 1e-16, 1.0])
    beta = Dist.from_range("beta", 0.001, 0.2, 0.8).ppf(extreme)
    assert np.all((beta >= 0) & (beta <= 1)) and np.all(np.isfinite(beta))
    money = Dist.from_range("lognormal", 50, 5000, 0.8).ppf(extreme)
    assert np.all(money > 0) and np.all(np.isfinite(money))
    pert = Dist.from_range("pert", 3, 9, 0.9).ppf(extreme)
    assert np.all((pert >= 3) & (pert <= 9))


def test_no_point_mass_at_zero_unlike_a_clipped_normal():
    d = Dist.from_range("lognormal", 10, 1000, 0.9)   # wide: a clipped normal would pile up at 0
    x = d.ppf(np.random.default_rng(3).random(100_000))
    assert (x <= 0).sum() == 0 and (x == x.min()).sum() == 1


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        Dist.from_range("beta", 0.0, 0.2, 0.9)       # a beta cannot have its 5% point at 0
    with pytest.raises(ValueError):
        Dist.from_range("lognormal", -1, 5, 0.9)
    with pytest.raises(ValueError):
        Dist.from_range("lognormal", 5, 1, 0.9)
    with pytest.raises(ValueError):
        Dist.from_range("beta", 0.1, 0.2, 1.2)
    with pytest.raises(ValueError):
        Dist.from_mean("beta", 0.02, 20.0)
    with pytest.raises(ValueError):
        Dist.from_mean("pert", 1.0, 0.9)


def test_dict_round_trip():
    for d in (Dist.fixed(2), Dist.beta(1.5, 20), Dist.lognormal(1, 0.3), Dist.pert(1, 2, 3, 6)):
        assert Dist.from_dict(d.to_dict()) == d


def test_binom_ppf_matches_binomial_mean_and_edges():
    rng = np.random.default_rng(2)
    u = rng.random(200_000)
    x = binom_ppf(u, 500, 0.04)
    assert x.mean() == pytest.approx(20.0, rel=0.01)
    assert np.all(binom_ppf(u[:10], 0, 0.5) == 0)
    assert np.all(binom_ppf(u[:10], 50, 0.0) == 0)
    assert np.all(binom_ppf(u[:10], 50, 1.0) == 50)
    # inverse CDF is stable: a small change in n moves the count by at most a little
    assert np.abs(binom_ppf(u, 501, 0.04) - x).max() <= 2


def test_poisson_ppf_mean():
    u = np.random.default_rng(4).random(200_000)
    assert poisson_ppf(u, 7.5).mean() == pytest.approx(7.5, rel=0.01)
    assert np.all(poisson_ppf(u[:5], 0.0) == 0)
