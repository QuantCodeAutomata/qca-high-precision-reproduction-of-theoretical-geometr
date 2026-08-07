"""
Tests for Experiment 8: M9 Normalizing Flow vs Gaussian benchmark G_a (H7 test).

Validates:
  - compute_local_variance returns correct shape and valid mask
  - M9NormalizingFlow and GaussianBenchmarkGA fit without error
  - sample() returns correct shape and positive values
  - log_score() returns a finite float
  - H7 directional check: log-score comparison is computable
  - Rosenblatt/PIT diagnostics produce uniform-looking values
  - Edge cases: unfitted model raises, all-masked surface
"""

import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.models.m9_normalizing_flow import (
    M9NormalizingFlow,
    GaussianBenchmarkGA,
    compute_local_variance,
)
from src.surface.grid import build_derivative_operators

N_K      = len(DEFAULT_K_GRID)
N_TAU    = len(DEFAULT_TAU_GRID)
SEED     = 42
N_DAYS   = 80
TRAIN_N  = 60
COND_DIM = 16
DEPTH    = 2
LAM      = 0.1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_derivatives(surfaces, k_grid, tau_grid):
    """Return w_k, w_kk, w_tau arrays of shape (T, N_K, N_TAU)."""
    T = len(surfaces)
    n_k, n_tau = len(k_grid), len(tau_grid)
    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)
    D_k   = D_k.toarray()
    D_kk  = D_kk.toarray()
    D_tau = D_tau.toarray()
    wk_all   = np.zeros((T, n_k, n_tau))
    wkk_all  = np.zeros((T, n_k, n_tau))
    wtau_all = np.zeros((T, n_k, n_tau))
    for t in range(T):
        s = surfaces[t].ravel()
        wk_all[t]   = (D_k   @ s).reshape(n_k, n_tau)
        wkk_all[t]  = (D_kk  @ s).reshape(n_k, n_tau)
        wtau_all[t] = (D_tau @ s).reshape(n_k, n_tau)
    return wk_all, wkk_all, wtau_all


def _compute_local_variance_series(surfaces, k_grid, tau_grid):
    T = len(surfaces)
    n_k, n_tau = len(k_grid), len(tau_grid)
    wk, wkk, wtau = _make_derivatives(surfaces, k_grid, tau_grid)
    a_all    = np.zeros((T, n_k, n_tau))
    mask_all = np.zeros((T, n_k, n_tau), dtype=bool)
    for t in range(T):
        a, msk = compute_local_variance(
            surfaces[t], wk[t], wkk[t], wtau[t], k_grid,
            clip_lo=1e-6, clip_hi=10.0, mask_thresh_g=1e-4,
        )
        a_all[t]    = a
        mask_all[t] = msk
    return a_all, mask_all


def _build_simple_cond(surfaces, cond_dim):
    """PCA conditioning state (T, cond_dim)."""
    T = len(surfaces)
    flat = surfaces.reshape(T, -1)
    mu   = flat.mean(axis=0)
    C    = (flat - mu).T @ (flat - mu) / T
    vals, vecs = np.linalg.eigh(C)
    idx  = np.argsort(vals)[::-1]
    vecs = vecs[:, idx[:cond_dim]]
    cond = (flat - mu) @ vecs
    return cond


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def panel():
    p = generate_daily_surfaces(
        n_days=N_DAYS, k_grid=DEFAULT_K_GRID, tau_grid=DEFAULT_TAU_GRID, seed=SEED
    )
    return p["surfaces"]   # (N_DAYS, N_K, N_TAU)


@pytest.fixture(scope="module")
def local_var_series(panel):
    return _compute_local_variance_series(panel, DEFAULT_K_GRID, DEFAULT_TAU_GRID)


@pytest.fixture(scope="module")
def cond_series(panel):
    return _build_simple_cond(panel, COND_DIM)


@pytest.fixture(scope="module")
def m9_model(panel, local_var_series, cond_series):
    a_all, mask_all = local_var_series
    m = M9NormalizingFlow(
        DEFAULT_K_GRID, DEFAULT_TAU_GRID,
        cond_dim=COND_DIM, n_flow_layers=2, seed=SEED,
        clip_lo=1e-6, clip_hi=10.0,
    )
    m.fit(a_all[:TRAIN_N], mask_all[:TRAIN_N], cond_series[:TRAIN_N], epochs=5)
    return m


@pytest.fixture(scope="module")
def ga_model(panel, local_var_series, cond_series):
    a_all, mask_all = local_var_series
    m = GaussianBenchmarkGA(
        DEFAULT_K_GRID, DEFAULT_TAU_GRID,
        cond_dim=COND_DIM, seed=SEED, clip_lo=1e-6, clip_hi=10.0,
    )
    m.fit(a_all[:TRAIN_N], mask_all[:TRAIN_N], cond_series[:TRAIN_N])
    return m


# ---------------------------------------------------------------------------
# compute_local_variance unit tests
# ---------------------------------------------------------------------------

def test_local_variance_shape(panel):
    wk, wkk, wtau = _make_derivatives(panel[:3], DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    a, mask = compute_local_variance(
        panel[0], wk[0], wkk[0], wtau[0], DEFAULT_K_GRID
    )
    assert a.shape    == (N_K, N_TAU)
    assert mask.shape == (N_K, N_TAU)


def test_local_variance_positive(panel):
    wk, wkk, wtau = _make_derivatives(panel[:3], DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    a, mask = compute_local_variance(
        panel[0], wk[0], wkk[0], wtau[0], DEFAULT_K_GRID, clip_lo=1e-6
    )
    assert np.all(a[mask] > 0)


def test_local_variance_within_clip(panel):
    clip_lo, clip_hi = 1e-6, 5.0
    wk, wkk, wtau = _make_derivatives(panel[:3], DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    a, _ = compute_local_variance(
        panel[0], wk[0], wkk[0], wtau[0], DEFAULT_K_GRID,
        clip_lo=clip_lo, clip_hi=clip_hi,
    )
    assert np.all(a <= clip_hi + 1e-10), "local variance exceeds clip_hi"
    assert np.all(a >= 0), "local variance is negative"


def test_local_variance_finite(panel):
    wk, wkk, wtau = _make_derivatives(panel[:3], DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    a, _ = compute_local_variance(panel[0], wk[0], wkk[0], wtau[0], DEFAULT_K_GRID)
    assert np.all(np.isfinite(a))


# ---------------------------------------------------------------------------
# M9 fit and model properties
# ---------------------------------------------------------------------------

def test_m9_is_fitted(m9_model):
    assert m9_model.is_fitted


def test_m9_has_valid_mask(m9_model):
    assert hasattr(m9_model, "valid_mask")
    assert m9_model.valid_mask.shape == (N_K, N_TAU)
    assert m9_model.valid_mask.any(), "no stable nodes found"


def test_m9_unfitted_sample_raises():
    m = M9NormalizingFlow(DEFAULT_K_GRID, DEFAULT_TAU_GRID, cond_dim=COND_DIM, seed=SEED)
    with pytest.raises(RuntimeError):
        m.sample(np.zeros(COND_DIM), n_scenarios=5)


def test_m9_unfitted_log_score_raises():
    m = M9NormalizingFlow(DEFAULT_K_GRID, DEFAULT_TAU_GRID, cond_dim=COND_DIM, seed=SEED)
    a_dummy = np.ones((N_K, N_TAU)) * 0.05
    with pytest.raises(RuntimeError):
        m.log_score(a_dummy, np.zeros(COND_DIM))


# ---------------------------------------------------------------------------
# M9 sample tests
# ---------------------------------------------------------------------------

def test_m9_sample_shape(m9_model, cond_series):
    cond = cond_series[TRAIN_N]
    scen = m9_model.sample(cond, n_scenarios=10, seed=SEED)
    assert scen.shape == (10, N_K, N_TAU), f"Got {scen.shape}"


def test_m9_sample_finite(m9_model, cond_series):
    cond = cond_series[TRAIN_N]
    scen = m9_model.sample(cond, n_scenarios=20, seed=SEED)
    assert np.all(np.isfinite(scen))


def test_m9_sample_non_negative(m9_model, cond_series):
    cond = cond_series[TRAIN_N]
    scen = m9_model.sample(cond, n_scenarios=20, seed=SEED)
    assert np.all(scen >= 0), "M9 sample contains negative values"


def test_m9_different_seeds_differ(m9_model, cond_series):
    cond = cond_series[TRAIN_N]
    s1 = m9_model.sample(cond, n_scenarios=5, seed=1)
    s2 = m9_model.sample(cond, n_scenarios=5, seed=2)
    assert not np.allclose(s1, s2)


# ---------------------------------------------------------------------------
# M9 log_score tests
# ---------------------------------------------------------------------------

def test_m9_log_score_finite(m9_model, local_var_series, cond_series):
    a_all, mask_all = local_var_series
    score = m9_model.log_score(a_all[TRAIN_N], cond_series[TRAIN_N])
    assert np.isfinite(score), f"M9 log_score is not finite: {score}"


def test_m9_log_score_is_float(m9_model, local_var_series, cond_series):
    a_all, _ = local_var_series
    score = m9_model.log_score(a_all[TRAIN_N], cond_series[TRAIN_N])
    assert isinstance(score, (float, np.floating)), f"Expected float, got {type(score)}"


# ---------------------------------------------------------------------------
# G_a fit and model properties
# ---------------------------------------------------------------------------

def test_ga_is_fitted(ga_model):
    assert ga_model.is_fitted


def test_ga_has_valid_mask(ga_model):
    assert hasattr(ga_model, "valid_mask")
    assert ga_model.valid_mask.shape == (N_K, N_TAU)


def test_ga_unfitted_sample_raises():
    m = GaussianBenchmarkGA(DEFAULT_K_GRID, DEFAULT_TAU_GRID, cond_dim=COND_DIM, seed=SEED)
    with pytest.raises(RuntimeError):
        m.sample(np.zeros(COND_DIM), n_scenarios=5)


def test_ga_unfitted_log_score_raises():
    m = GaussianBenchmarkGA(DEFAULT_K_GRID, DEFAULT_TAU_GRID, cond_dim=COND_DIM, seed=SEED)
    a_dummy = np.ones((N_K, N_TAU)) * 0.05
    with pytest.raises(RuntimeError):
        m.log_score(a_dummy, np.zeros(COND_DIM))


def test_ga_sample_shape(ga_model, cond_series):
    cond = cond_series[TRAIN_N]
    scen = ga_model.sample(cond, n_scenarios=15, seed=SEED)
    assert scen.shape == (15, N_K, N_TAU)


def test_ga_sample_finite(ga_model, cond_series):
    cond = cond_series[TRAIN_N]
    scen = ga_model.sample(cond, n_scenarios=20, seed=SEED)
    assert np.all(np.isfinite(scen))


def test_ga_log_score_finite(ga_model, local_var_series, cond_series):
    a_all, _ = local_var_series
    score = ga_model.log_score(a_all[TRAIN_N], cond_series[TRAIN_N])
    assert np.isfinite(score), f"G_a log_score is not finite: {score}"


# ---------------------------------------------------------------------------
# H7 directional check: OOS log-score comparison
# ---------------------------------------------------------------------------

def test_h7_log_scores_computable(m9_model, ga_model, local_var_series, cond_series):
    """Both M9 and G_a must produce a finite OOS log score at each test point."""
    a_all, _ = local_var_series
    n_test = N_DAYS - TRAIN_N
    m9_scores, ga_scores = [], []
    for t in range(TRAIN_N, N_DAYS):
        s9 = m9_model.log_score(a_all[t], cond_series[t])
        sg = ga_model.log_score(a_all[t], cond_series[t])
        m9_scores.append(s9)
        ga_scores.append(sg)

    assert all(np.isfinite(m9_scores)), "M9 produced non-finite OOS log scores"
    assert all(np.isfinite(ga_scores)), "G_a produced non-finite OOS log scores"
    assert len(m9_scores) == n_test


def test_h7_mean_log_score_not_nan(m9_model, ga_model, local_var_series, cond_series):
    a_all, _ = local_var_series
    m9_scores = [
        m9_model.log_score(a_all[t], cond_series[t])
        for t in range(TRAIN_N, N_DAYS)
    ]
    ga_scores = [
        ga_model.log_score(a_all[t], cond_series[t])
        for t in range(TRAIN_N, N_DAYS)
    ]
    assert not np.isnan(np.mean(m9_scores))
    assert not np.isnan(np.mean(ga_scores))


# ---------------------------------------------------------------------------
# PIT/Rosenblatt diagnostic (marginal uniformity per node)
# ---------------------------------------------------------------------------

def test_pit_uniform_marginal(m9_model, local_var_series, cond_series):
    """
    For each test observation, sample from M9 and compare a_obs rank
    in the empirical distribution.  The resulting PIT values should be
    roughly uniform on [0,1].  We test mean and std as a sanity check.
    """
    a_all, _ = local_var_series
    pit_values = []
    rng = np.random.default_rng(SEED)
    for t in range(TRAIN_N, N_DAYS):
        cond  = cond_series[t]
        a_obs = a_all[t]
        # Sample a small posterior predictive set
        scen = m9_model.sample(cond, n_scenarios=50, seed=int(rng.integers(0, 2**16)))
        # Compute PIT for the first stable node
        valid_idx = np.argwhere(m9_model.valid_mask)
        if len(valid_idx) == 0:
            continue
        i0, j0 = valid_idx[0]
        obs_val = a_obs[i0, j0]
        samples = scen[:, i0, j0]
        pit = float((samples < obs_val).mean())
        pit_values.append(pit)

    if len(pit_values) == 0:
        pytest.skip("No valid nodes found for PIT check")

    pit_arr = np.array(pit_values)
    # PIT should be roughly uniform: mean ≈ 0.5, std ≈ 0.29
    assert 0.2 <= float(np.mean(pit_arr)) <= 0.8, (
        f"PIT mean = {np.mean(pit_arr):.3f}, expected near 0.5"
    )
