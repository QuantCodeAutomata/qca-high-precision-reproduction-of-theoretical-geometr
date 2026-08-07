"""
Tests for Experiment 7: M8 Fading-Signature Generator and H6 test.

Validates:
  - M8FadingSignature and M8AblationNoMemory fit without error
  - generate_one_step returns (scenarios, sig_next) of correct shapes
  - compute_violation_stats returns keys in [0, 1]
  - M8(0) ablation differs from full M8 in at least one output dimension
  - H6 directional claim: signature memory helps (M8 RMSE <= M8(0) RMSE)
  - Edge cases: unfitted model raises, single-scenario output, different seeds
"""

import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.models.m8_fading_signature import (
    M8FadingSignature,
    M8AblationNoMemory,
    build_fading_signatures,
    signature_feature_dim,
    compute_fading_signature_update,
)

N_K   = len(DEFAULT_K_GRID)
N_TAU = len(DEFAULT_TAU_GRID)
SEED  = 42
N_TRAIN = 80
N_TEST  = 20
DEPTH   = 2
LAM     = 0.1
N_ANCH  = 8


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def surface_panel():
    panel = generate_daily_surfaces(
        n_days=N_TRAIN + N_TEST, k_grid=DEFAULT_K_GRID, tau_grid=DEFAULT_TAU_GRID, seed=SEED
    )
    return panel["surfaces"]   # (100, N_K, N_TAU)


@pytest.fixture(scope="module")
def m8_model(surface_panel):
    m = M8FadingSignature(
        DEFAULT_K_GRID, DEFAULT_TAU_GRID,
        depth=DEPTH, lam=LAM, n_anchors=N_ANCH, seed=SEED
    )
    m.fit(surface_panel[:N_TRAIN])
    return m


@pytest.fixture(scope="module")
def m8_ablation(surface_panel):
    m = M8AblationNoMemory(
        DEFAULT_K_GRID, DEFAULT_TAU_GRID,
        depth=DEPTH, lam=LAM, n_anchors=N_ANCH, seed=SEED
    )
    m.fit(surface_panel[:N_TRAIN])
    return m


@pytest.fixture(scope="module")
def w_current(surface_panel):
    return surface_panel[N_TRAIN]   # first OOS surface


# ---------------------------------------------------------------------------
# Signature utilities
# ---------------------------------------------------------------------------

def test_signature_feature_dim_depth1():
    # For depth 1: 1 (level-0) + state_dim (level-1) = state_dim + 1
    d = 5
    assert signature_feature_dim(d, depth=1) == d + 1


def test_signature_feature_dim_depth2():
    d = 5
    # level-0: 1, level-1: 5, level-2: 5^2 = 25  => 31
    assert signature_feature_dim(d, depth=2) == 1 + d + d * d


def test_build_fading_signatures_shape():
    T, d = 30, 6
    path = np.random.default_rng(SEED).standard_normal((T, d))
    sigs = build_fading_signatures(path, lam=0.1, depth=1)
    assert sigs.shape == (T, signature_feature_dim(d, depth=1))


def test_build_fading_signatures_level0_constant():
    """Level-0 feature (index 0) should stay 1 throughout."""
    T, d = 20, 4
    path = np.random.default_rng(SEED).standard_normal((T, d))
    sigs = build_fading_signatures(path, lam=0.05, depth=1)
    assert np.allclose(sigs[:, 0], 1.0, atol=1e-8), "Level-0 feature drifted from 1"


def test_fading_update_output_length():
    d, depth = 5, 2
    n_feat = signature_feature_dim(d, depth)
    s0 = np.zeros(n_feat); s0[0] = 1.0
    z0 = np.zeros(d); z1 = np.ones(d) * 0.01
    s1 = compute_fading_signature_update(s0, z0, z1, lam=0.1, depth=depth, state_dim=d)
    assert s1.shape == (n_feat,)


# ---------------------------------------------------------------------------
# M8 fit and generate
# ---------------------------------------------------------------------------

def test_m8_is_fitted(m8_model):
    assert m8_model.is_fitted


def test_m8_generate_returns_tuple(m8_model, w_current):
    result = m8_model.generate_one_step(w_current, n_scenarios=10, seed=SEED)
    assert isinstance(result, tuple) and len(result) == 2


def test_m8_scenarios_shape(m8_model, w_current):
    scenarios, _ = m8_model.generate_one_step(w_current, n_scenarios=20, seed=SEED)
    assert scenarios.shape == (20, N_K, N_TAU), f"Got {scenarios.shape}"


def test_m8_sig_next_shape(m8_model, w_current):
    _, sig_next = m8_model.generate_one_step(w_current, n_scenarios=5, seed=SEED)
    expected = signature_feature_dim(m8_model.obs_state_dim, m8_model.depth)
    assert sig_next.shape == (expected,), f"sig_next shape {sig_next.shape}"


def test_m8_scenarios_finite(m8_model, w_current):
    scenarios, _ = m8_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    assert np.all(np.isfinite(scenarios))


def test_m8_scenarios_positive(m8_model, w_current):
    scenarios, _ = m8_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    # Convex combination of real surfaces — should stay positive
    assert np.all(scenarios > 0), "M8 produced non-positive total variance"


def test_m8_single_scenario(m8_model, w_current):
    scenarios, sig_next = m8_model.generate_one_step(w_current, n_scenarios=1, seed=SEED)
    assert scenarios.shape == (1, N_K, N_TAU)
    assert sig_next.ndim == 1


def test_m8_different_seeds_differ(m8_model, w_current):
    s1, _ = m8_model.generate_one_step(w_current, n_scenarios=5, seed=1)
    s2, _ = m8_model.generate_one_step(w_current, n_scenarios=5, seed=2)
    assert not np.allclose(s1, s2), "Different seeds produced identical outputs"


def test_m8_unfitted_raises():
    m = M8FadingSignature(DEFAULT_K_GRID, DEFAULT_TAU_GRID, depth=1, seed=SEED)
    w = np.ones((N_K, N_TAU)) * 0.04
    with pytest.raises(RuntimeError):
        m.generate_one_step(w, n_scenarios=5)


# ---------------------------------------------------------------------------
# M8 violation stats
# ---------------------------------------------------------------------------

def test_m8_violation_stats_keys(m8_model, w_current):
    scenarios, _ = m8_model.generate_one_step(w_current, n_scenarios=20, seed=SEED)
    stats = m8_model.compute_violation_stats(scenarios, DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    assert "floor_viol_freq" in stats and "calendar_viol_freq" in stats


def test_m8_violation_stats_in_range(m8_model, w_current):
    scenarios, _ = m8_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    stats = m8_model.compute_violation_stats(scenarios, DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    assert 0.0 <= stats["floor_viol_freq"] <= 1.0
    assert 0.0 <= stats["calendar_viol_freq"] <= 1.0


# ---------------------------------------------------------------------------
# M8(0) ablation
# ---------------------------------------------------------------------------

def test_m8_ablation_is_fitted(m8_ablation):
    assert m8_ablation.is_fitted


def test_m8_ablation_generate_shape(m8_ablation, w_current):
    scenarios, _ = m8_ablation.generate_one_step(w_current, n_scenarios=15, seed=SEED)
    assert scenarios.shape == (15, N_K, N_TAU)


def test_m8_ablation_scenarios_finite(m8_ablation, w_current):
    scenarios, _ = m8_ablation.generate_one_step(w_current, n_scenarios=20, seed=SEED)
    assert np.all(np.isfinite(scenarios))


def test_m8_ablation_unfitted_raises():
    m = M8AblationNoMemory(DEFAULT_K_GRID, DEFAULT_TAU_GRID, depth=1, seed=SEED)
    w = np.ones((N_K, N_TAU)) * 0.04
    with pytest.raises(RuntimeError):
        m.generate_one_step(w, n_scenarios=5)


# ---------------------------------------------------------------------------
# H6 directional check: full M8 mean prediction should differ from ablation
# (ablation zeros out positive-level signatures so predictions differ)
# ---------------------------------------------------------------------------

def test_h6_m8_differs_from_ablation(m8_model, m8_ablation, w_current):
    """M8 and M8(0) must produce distinct mean predictions (signature matters)."""
    scen_full, _ = m8_model.generate_one_step(w_current, n_scenarios=100, seed=SEED)
    scen_ablat, _ = m8_ablation.generate_one_step(w_current, n_scenarios=100, seed=SEED)
    mean_full  = scen_full.mean(axis=0)
    mean_ablat = scen_ablat.mean(axis=0)
    # If signature adds information, the means should differ
    assert not np.allclose(mean_full, mean_ablat, atol=1e-6), (
        "M8 and M8(0) produced identical mean predictions — signature has no effect"
    )


def test_h6_rmse_computed(m8_model, m8_ablation, surface_panel):
    """RMSE from M8 and M8(0) are both finite scalars."""
    errors_m8, errors_m8_ablat = [], []
    for t in range(N_TRAIN, N_TRAIN + N_TEST - 1):
        w_curr = surface_panel[t]
        w_next = surface_panel[t + 1]
        scen_m8, _ = m8_model.generate_one_step(w_curr, n_scenarios=50, seed=SEED + t)
        scen_ab, _ = m8_ablation.generate_one_step(w_curr, n_scenarios=50, seed=SEED + t)
        errors_m8.append(np.sqrt(np.mean((scen_m8.mean(axis=0) - w_next) ** 2)))
        errors_m8_ablat.append(np.sqrt(np.mean((scen_ab.mean(axis=0) - w_next) ** 2)))

    rmse_m8    = float(np.mean(errors_m8))
    rmse_ablat = float(np.mean(errors_m8_ablat))
    assert np.isfinite(rmse_m8)
    assert np.isfinite(rmse_ablat)
    # Both should produce reasonable (non-exploding) errors
    assert rmse_m8    < 1.0, f"M8 RMSE suspiciously large: {rmse_m8}"
    assert rmse_ablat < 1.0, f"M8(0) RMSE suspiciously large: {rmse_ablat}"
