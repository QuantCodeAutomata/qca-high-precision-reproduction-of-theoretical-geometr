"""Total variance geometry utilities for butterfly arbitrage analysis.

Implements the Lee–butterfly g-function, its Gateaux derivative, window
functionals, and the SVI/SSVI parameterisations used throughout Experiment 1.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Butterfly g-function
# ---------------------------------------------------------------------------

def butterfly_g(
    w: float,
    w_k: float,
    w_kk: float,
    k: float,
) -> float:
    """Compute the Lee butterfly-arbitrage g-function.

    A surface is free of butterfly arbitrage at strike k iff g(k) >= 0.

    Parameters
    ----------
    w:
        Total implied variance w(k).
    w_k:
        First derivative w'(k).
    w_kk:
        Second derivative w''(k).
    k:
        Log-moneyness.

    Returns
    -------
    float
        g = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2
    """
    A = 1.0 - k * w_k / (2.0 * w)
    return A ** 2 - (w_k ** 2 / 4.0) * (1.0 / w + 0.25) + w_kk / 2.0


def butterfly_g_derivative(
    w: float,
    w_k: float,
    w_kk: float,
    k: float,
    h: float,
    h_k: float,
    h_kk: float,
) -> float:
    """Gateaux derivative of the butterfly g-function in direction h.

    Computes Dg[w]·h, the linearisation of g at w in perturbation direction h.

    Parameters
    ----------
    w:
        Total implied variance w(k).
    w_k:
        First derivative w'(k).
    w_kk:
        Second derivative w''(k).
    k:
        Log-moneyness.
    h:
        Perturbation value h(k).
    h_k:
        Perturbation first derivative h'(k).
    h_kk:
        Perturbation second derivative h''(k).

    Returns
    -------
    float
        Dg[w]·h = -(k A / w^2)(w h' - w' h) - (w' h'/2)(1/w + 1/4)
                  + (w'^2/(4 w^2)) h + h''/2
        where A = 1 - k w'/(2w).
    """
    A = 1.0 - k * w_k / (2.0 * w)
    term1 = -(k * A / w ** 2) * (w * h_k - w_k * h)
    term2 = -(w_k * h_k / 2.0) * (1.0 / w + 0.25)
    term3 = (w_k ** 2 / (4.0 * w ** 2)) * h
    term4 = h_kk / 2.0
    return term1 + term2 + term3 + term4


# ---------------------------------------------------------------------------
# Window functionals
# ---------------------------------------------------------------------------

def window_functional_bf(
    g_vals: NDArray[np.float64],
    psi_vals: NDArray[np.float64],
    dk: float,
) -> float:
    """Compute the butterfly window functional ∫ g(k) ψ(k) dk.

    Parameters
    ----------
    g_vals:
        Array of butterfly g values evaluated on a k-grid.
    psi_vals:
        Array of test-function (window) values on the same k-grid.
    dk:
        Grid spacing (assumed uniform).

    Returns
    -------
    float
        Numerical integral ∑ g_i ψ_i dk.
    """
    return float(np.sum(g_vals * psi_vals) * dk)


def window_functional_cal(
    w_tau_vals: NDArray[np.float64],
    psi_vals: NDArray[np.float64],
    dk: float,
) -> float:
    """Compute the calendar window functional ∫ ∂_τ w(k,τ) ψ(k) dk.

    Parameters
    ----------
    w_tau_vals:
        Array of ∂_τ w values on a k-grid.
    psi_vals:
        Test-function values on the same k-grid.
    dk:
        Uniform grid spacing.

    Returns
    -------
    float
        Numerical integral ∑ (∂_τ w)_i ψ_i dk.
    """
    return float(np.sum(w_tau_vals * psi_vals) * dk)


def window_functional_fl(
    w_vals: NDArray[np.float64],
    m: float,
    psi_vals: NDArray[np.float64],
    dk: float,
) -> float:
    """Compute the floor window functional ∫ (w(k) - m) ψ(k) dk.

    Parameters
    ----------
    w_vals:
        Array of total implied variance values on a k-grid.
    m:
        Floor level m.
    psi_vals:
        Test-function values on the same k-grid.
    dk:
        Uniform grid spacing.

    Returns
    -------
    float
        Numerical integral ∑ (w_i - m) ψ_i dk.
    """
    return float(np.sum((w_vals - m) * psi_vals) * dk)


# ---------------------------------------------------------------------------
# SVI total variance
# ---------------------------------------------------------------------------

def svi_total_variance(
    k: float | NDArray[np.float64],
    theta: float,
    rho: float,
    phi: float,
) -> float | NDArray[np.float64]:
    """SVI parameterisation of total implied variance.

    Uses the natural SVI parameterisation:
        w(k) = θ/2 · (1 + ρ φ k + √((φk + ρ)² + 1 − ρ²))

    Parameters
    ----------
    k:
        Log-moneyness (scalar or array).
    theta:
        ATM total variance parameter θ > 0.
    rho:
        Correlation parameter ρ ∈ (−1, 1).
    phi:
        Curvature parameter φ > 0.

    Returns
    -------
    float or ndarray
        Total implied variance w(k).
    """
    inner = np.sqrt((phi * k + rho) ** 2 + 1.0 - rho ** 2)
    return theta / 2.0 * (1.0 + rho * phi * k + inner)


# ---------------------------------------------------------------------------
# SSVI first and second derivatives
# ---------------------------------------------------------------------------

def ssvi_w_k(
    k: float | NDArray[np.float64],
    theta_tau: float,
    rho: float,
    phi: float,
) -> float | NDArray[np.float64]:
    """First derivative of the SSVI total variance w.r.t. log-moneyness k.

    Parameters
    ----------
    k:
        Log-moneyness.
    theta_tau:
        ATM total variance θ(τ).
    rho:
        Correlation ρ.
    phi:
        Curvature φ.

    Returns
    -------
    float or ndarray
        ∂w/∂k evaluated at k.
    """
    R = np.sqrt((phi * k + rho) ** 2 + 1.0 - rho ** 2)
    return theta_tau / 2.0 * (rho * phi + phi * (phi * k + rho) / R)


def ssvi_w_kk(
    k: float | NDArray[np.float64],
    theta_tau: float,
    rho: float,
    phi: float,
) -> float | NDArray[np.float64]:
    """Second derivative of the SSVI total variance w.r.t. log-moneyness k.

    Parameters
    ----------
    k:
        Log-moneyness.
    theta_tau:
        ATM total variance θ(τ).
    rho:
        Correlation ρ.
    phi:
        Curvature φ.

    Returns
    -------
    float or ndarray
        ∂²w/∂k² = θ φ²(1 − ρ²) / (2 R³)
        where R = √((φk + ρ)² + 1 − ρ²).
    """
    R = np.sqrt((phi * k + rho) ** 2 + 1.0 - rho ** 2)
    return theta_tau * phi ** 2 * (1.0 - rho ** 2) / (2.0 * R ** 3)
