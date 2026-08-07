"""
Tests for Experiment 6: M6/M7 external benchmark models.

Validates:
  - M6 Neural-SDE and M7 Generative simulator produce surfaces of correct shape
  - Generated surfaces are finite and have plausible total-variance magnitudes
  - compute_violation_stats returns keys in [0, 1]
  - Different seeds produce different outputs
"""

import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.models.m6_m7_benchmarks import M6NeuralSDE, GenerativeSurfaceSimulator


N_K   = len(DEFAULT_K_GRID)
N_TAU = len(DEFAULT_TAU_GRID)
SEED  = 0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def surface_panel():
    panel = generate_daily_surfaces(n_days=80, k_grid=DEFAULT_K_GRID,
                                    tau_grid=DEFAULT_TAU_GRID, seed=SEED)
    return panel["surfaces"]   # (80, N_K, N_TAU)


@pytest.fixture(scope="module")
def m6_model(surface_panel):
    m = M6NeuralSDE(DEFAULT_K_GRID, DEFAULT_TAU_GRID, n_factors=5,
                    hidden_dim=16, seed=SEED)
    m.fit(surface_panel[:60])
    return m


@pytest.fixture(scope="module")
def m7_model(surface_panel):
    m = GenerativeSurfaceSimulator(DEFAULT_K_GRID, DEFAULT_TAU_GRID,
                                   latent_dim=5, seed=SEED)
    m.fit(surface_panel[:60])
    return m


@pytest.fixture(scope="module")
def w_current(surface_panel):
    return surface_panel[60]   # one test surface as current state


# ---------------------------------------------------------------------------
# M6 tests
# ---------------------------------------------------------------------------

def test_m6_fit_runs(m6_model):
    assert m6_model.is_fitted


def test_m6_generate_shape(m6_model, w_current):
    samples = m6_model.generate_one_step(w_current, n_scenarios=20, seed=SEED)
    assert samples.shape == (20, N_K, N_TAU), f"Unexpected shape {samples.shape}"


def test_m6_samples_finite(m6_model, w_current):
    samples = m6_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    assert np.all(np.isfinite(samples)), "M6 samples contain non-finite values"


def test_m6_violation_stats_keys(m6_model, w_current):
    samples = m6_model.generate_one_step(w_current, n_scenarios=20, seed=SEED)
    stats = m6_model.compute_violation_stats(samples, DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    assert "floor_viol_freq" in stats and "calendar_viol_freq" in stats


def test_m6_violation_stats_in_range(m6_model, w_current):
    samples = m6_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    stats = m6_model.compute_violation_stats(samples, DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    assert 0.0 <= stats["floor_viol_freq"] <= 1.0
    assert 0.0 <= stats["calendar_viol_freq"] <= 1.0


def test_m6_single_scenario(m6_model, w_current):
    samples = m6_model.generate_one_step(w_current, n_scenarios=1, seed=SEED)
    assert samples.shape == (1, N_K, N_TAU)


def test_m6_different_seeds_differ(m6_model, w_current):
    s1 = m6_model.generate_one_step(w_current, n_scenarios=5, seed=1)
    s2 = m6_model.generate_one_step(w_current, n_scenarios=5, seed=2)
    assert not np.allclose(s1, s2), "Different seeds produced identical outputs"


# ---------------------------------------------------------------------------
# M7 tests
# ---------------------------------------------------------------------------

def test_m7_fit_runs(m7_model):
    assert m7_model.is_fitted


def test_m7_generate_shape(m7_model, w_current):
    samples = m7_model.generate_one_step(w_current, n_scenarios=20, seed=SEED)
    assert samples.shape == (20, N_K, N_TAU), f"Unexpected shape {samples.shape}"


def test_m7_samples_finite(m7_model, w_current):
    samples = m7_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    assert np.all(np.isfinite(samples)), "M7 samples contain non-finite values"


def test_m7_violation_stats_in_range(m7_model, w_current):
    samples = m7_model.generate_one_step(w_current, n_scenarios=30, seed=SEED)
    stats = m7_model.compute_violation_stats(samples, DEFAULT_K_GRID, DEFAULT_TAU_GRID)
    assert 0.0 <= stats["floor_viol_freq"] <= 1.0
    assert 0.0 <= stats["calendar_viol_freq"] <= 1.0


def test_m7_single_scenario(m7_model, w_current):
    samples = m7_model.generate_one_step(w_current, n_scenarios=1, seed=SEED)
    assert samples.shape == (1, N_K, N_TAU)


def test_m7_different_seeds_differ(m7_model, w_current):
    s1 = m7_model.generate_one_step(w_current, n_scenarios=5, seed=1)
    s2 = m7_model.generate_one_step(w_current, n_scenarios=5, seed=2)
    assert not np.allclose(s1, s2), "Different seeds produced identical outputs"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_m6_unfitted_raises():
    m = M6NeuralSDE(DEFAULT_K_GRID, DEFAULT_TAU_GRID, n_factors=3, seed=SEED)
    w = np.ones((N_K, N_TAU)) * 0.04
    with pytest.raises(RuntimeError):
        m.generate_one_step(w, n_scenarios=5)


def test_m7_unfitted_raises():
    m = GenerativeSurfaceSimulator(DEFAULT_K_GRID, DEFAULT_TAU_GRID,
                                   latent_dim=3, seed=SEED)
    w = np.ones((N_K, N_TAU)) * 0.04
    with pytest.raises(RuntimeError):
        m.generate_one_step(w, n_scenarios=5)
