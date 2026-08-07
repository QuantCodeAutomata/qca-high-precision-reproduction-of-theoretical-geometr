"""Boundary-layer half-law diagnostics for total variance surfaces.

Implements Monte-Carlo simulations and analytical bounds for the probability
that a Gaussian shock drives the surface out of the butterfly-feasible region.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats


# ---------------------------------------------------------------------------
# Boundary state generation
# ---------------------------------------------------------------------------

def generate_boundary_state(
    k_grid: NDArray[np.float64],
    tau_val: float,
    theta: float = 0.2,
    rho: float = -0.7,
    phi: float = 1.5,
    margin_target: float = 0.01,
) -> NDArray[np.float64]:
    """Generate a total variance profile near the butterfly boundary.

    Constructs an SVI surface profile at time τ and applies a small negative
    correction so that the butterfly margin g is approximately ``margin_target``
    on average.

    Parameters
    ----------
    k_grid:
        Array of log-moneyness values.
    tau_val:
        Time-to-maturity τ > 0.
    theta:
        SVI ATM variance parameter.
    rho:
        SVI correlation parameter.
    phi:
        SVI curvature parameter.
    margin_target:
        Target butterfly margin (reduces g toward zero).

    Returns
    -------
    ndarray
        Total variance w(k) array on k_grid.
    """
    from src.geometry.total_variance import svi_total_variance

    w = svi_total_variance(k_grid, theta * tau_val, rho, phi)
    # Apply a small uniform perturbation to approach the boundary
    w_adjusted = w - margin_target * np.mean(w)
    return np.maximum(w_adjusted, 1e-8)


# ---------------------------------------------------------------------------
# One-step Gaussian shock
# ---------------------------------------------------------------------------

def one_step_gaussian_shock(
    w_grid: NDArray[np.float64],
    k_grid: NDArray[np.float64],
    drift_coeff: float,
    noise_sigma: float,
    delta: float,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Apply a single Gaussian Euler step to the variance surface.

    Simulates one discrete time-step:
        w_{n+1}(k) = w_n(k) + drift_coeff · w_n(k) · δ
                     + noise_sigma · w_n(k) · √δ · ε(k)

    where ε(k) are i.i.d. standard normals.

    Parameters
    ----------
    w_grid:
        Current total variance values on k_grid.
    k_grid:
        Log-moneyness grid.
    drift_coeff:
        Drift coefficient μ.
    noise_sigma:
        Noise coefficient σ.
    delta:
        Time step δt.
    seed:
        Optional random seed for reproducibility.

    Returns
    -------
    ndarray
        Updated w-values after one Gaussian shock.
    """
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(len(k_grid))
    return w_grid + drift_coeff * w_grid * delta + noise_sigma * w_grid * np.sqrt(delta) * eps


# ---------------------------------------------------------------------------
# Violation probability estimation
# ---------------------------------------------------------------------------

def estimate_violation_probability(
    w_grid: NDArray[np.float64],
    k_grid: NDArray[np.float64],
    psi_vals: NDArray[np.float64],
    dk: float,
    m_floor: float,
    delta_vals: NDArray[np.float64],
    n_sim: int = 10000,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Estimate the probability of a butterfly violation via Monte-Carlo.

    For each δ in ``delta_vals``, draws ``n_sim`` Gaussian shocks and
    estimates P(window_functional_fl < 0), i.e., P(w drops below floor m).

    Parameters
    ----------
    w_grid:
        Initial total variance profile on k_grid.
    k_grid:
        Log-moneyness grid.
    psi_vals:
        Test-function (window) values on k_grid.
    dk:
        Uniform grid spacing.
    m_floor:
        Variance floor level.
    delta_vals:
        Array of time-step sizes to test.
    n_sim:
        Number of Monte-Carlo samples per δ.
    seed:
        Base random seed.

    Returns
    -------
    ndarray
        Estimated violation probabilities, shape (len(delta_vals),).
    """
    from src.geometry.total_variance import window_functional_fl

    rng = np.random.default_rng(seed)
    probs = np.empty(len(delta_vals))

    for j, delta in enumerate(delta_vals):
        violations = 0
        for _ in range(n_sim):
            eps = rng.standard_normal(len(k_grid))
            w_new = w_grid + 0.0 * w_grid * delta + 0.1 * w_grid * np.sqrt(delta) * eps
            fl = window_functional_fl(w_new, m_floor, psi_vals, dk)
            if fl < 0.0:
                violations += 1
        probs[j] = violations / n_sim

    return probs


# ---------------------------------------------------------------------------
# Boundary layer normalised margin
# ---------------------------------------------------------------------------

def boundary_layer_normalized_margin(
    w_grid: NDArray[np.float64],
    k_grid: NDArray[np.float64],
    psi_vals: NDArray[np.float64],
    dk: float,
    m_floor: float,
    sigma_phi: float,
    delta_vals: NDArray[np.float64],
    n_sim: int = 10000,
    seed: int = 42,
) -> dict[str, NDArray[np.float64]]:
    """Compute the boundary-layer normalised margin r = F / (σ_φ √δ).

    For each δ, estimates the empirical violation frequency via Monte-Carlo
    and the Gaussian CDF approximation Φ(−r) where r is the ratio of the
    functional margin to its standard deviation.

    Parameters
    ----------
    w_grid:
        Initial total variance profile.
    k_grid:
        Log-moneyness grid.
    psi_vals:
        Test-function values.
    dk:
        Grid spacing.
    m_floor:
        Variance floor.
    sigma_phi:
        Noise scale parameter σ_φ governing diffusion.
    delta_vals:
        Array of time-step sizes.
    n_sim:
        Monte-Carlo sample count per δ.
    seed:
        Base random seed.

    Returns
    -------
    dict with keys:
        r_vals      : normalised margin r(δ)
        emp_freq    : empirical violation frequency
        gaussian_cdf: Gaussian CDF prediction Φ(−r)
    """
    from src.geometry.total_variance import window_functional_fl

    rng = np.random.default_rng(seed)
    F0 = window_functional_fl(w_grid, m_floor, psi_vals, dk)

    r_vals = np.empty(len(delta_vals))
    emp_freq = np.empty(len(delta_vals))
    gaussian_cdf = np.empty(len(delta_vals))

    for j, delta in enumerate(delta_vals):
        std_est = sigma_phi * np.sqrt(delta) * np.sqrt(
            np.sum((w_grid * psi_vals) ** 2) * dk
        )
        r = F0 / max(std_est, 1e-15)
        r_vals[j] = r
        gaussian_cdf[j] = stats.norm.cdf(-r)

        violations = 0
        for _ in range(n_sim):
            eps = rng.standard_normal(len(k_grid))
            w_new = w_grid + sigma_phi * w_grid * np.sqrt(delta) * eps
            fl = window_functional_fl(w_new, m_floor, psi_vals, dk)
            if fl < 0.0:
                violations += 1
        emp_freq[j] = violations / n_sim

    return {
        "r_vals": r_vals,
        "emp_freq": emp_freq,
        "gaussian_cdf": gaussian_cdf,
    }


# ---------------------------------------------------------------------------
# Interior survival bound
# ---------------------------------------------------------------------------

def interior_survival_bound(
    w_grid: NDArray[np.float64],
    k_grid: NDArray[np.float64],
    psi_vals: NDArray[np.float64],
    dk: float,
    m_floor: float,
    delta_margin: float,
    M_bound: float,
    sigma_bar: float,
    delta_vals: NDArray[np.float64],
    n_sim: int = 5000,
    seed: int = 42,
) -> dict[str, NDArray[np.float64]]:
    """Compute empirical and theoretical interior survival probabilities.

    Theoretical bound uses the Gaussian tail estimate:
        P(violation) ≤ exp(−δ_margin² / (2 σ̄² M² δ))

    Parameters
    ----------
    w_grid:
        Initial total variance profile.
    k_grid:
        Log-moneyness grid.
    psi_vals:
        Test-function values.
    dk:
        Grid spacing.
    m_floor:
        Variance floor.
    delta_margin:
        Distance of w from the boundary (margin).
    M_bound:
        Bound on the functional operator norm.
    sigma_bar:
        Upper bound on diffusion coefficient σ.
    delta_vals:
        Array of time-step sizes.
    n_sim:
        Monte-Carlo sample count per δ.
    seed:
        Random seed.

    Returns
    -------
    dict with keys:
        empirical   : empirical violation probabilities
        theoretical : theoretical upper bounds on violation probability
    """
    from src.geometry.total_variance import window_functional_fl

    rng = np.random.default_rng(seed)
    empirical = np.empty(len(delta_vals))
    theoretical = np.empty(len(delta_vals))

    for j, delta in enumerate(delta_vals):
        denom = 2.0 * sigma_bar ** 2 * M_bound ** 2 * delta
        theoretical[j] = np.exp(-delta_margin ** 2 / max(denom, 1e-30))

        violations = 0
        for _ in range(n_sim):
            eps = rng.standard_normal(len(k_grid))
            w_new = w_grid + sigma_bar * w_grid * np.sqrt(delta) * eps
            fl = window_functional_fl(w_new, m_floor, psi_vals, dk)
            if fl < 0.0:
                violations += 1
        empirical[j] = violations / n_sim

    return {
        "empirical": empirical,
        "theoretical": theoretical,
    }
