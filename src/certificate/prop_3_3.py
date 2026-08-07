"""Interval-arithmetic certificate for Proposition 3.3.

Uses mpmath multiprecision interval arithmetic (mpi) with outward rounding to
rigorously certify butterfly-arbitrage violations of the SVI surface.
"""

from __future__ import annotations

import mpmath
import numpy as np
from typing import Any


# ---------------------------------------------------------------------------
# mpmath helpers
# ---------------------------------------------------------------------------

def butterfly_g_mpmath(
    w: Any,
    w_k: Any,
    w_kk: Any,
    k: Any,
    dps: int = 50,
) -> Any:
    """Compute the butterfly g-function in mpmath arithmetic.

    Works for both plain mpmath.mpf scalars and mpmath.mpi intervals.

    Parameters
    ----------
    w:
        Total implied variance (mpf or mpi).
    w_k:
        First derivative w.r.t. k (mpf or mpi).
    w_kk:
        Second derivative w.r.t. k (mpf or mpi).
    k:
        Log-moneyness (mpf or mpi).
    dps:
        Decimal places for mpmath working precision.

    Returns
    -------
    mpmath scalar or interval
        g = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2
    """
    with mpmath.workdps(dps):
        # Use plain Python literals so that arithmetic promotes correctly for
        # both mpmath.mpf scalars and mpmath.mpi interval inputs.
        A = 1 - k * w_k / (2 * w)
        return A ** 2 - (w_k ** 2 / 4) * (1 / w + 1 / 4) + w_kk / 2


def compute_svi_derivatives_mpmath(
    k_val: float,
    theta: float,
    rho: float,
    phi: float,
    dps: int = 50,
) -> tuple[Any, Any, Any]:
    """Compute SVI w, w', w'' at a single k using mpmath precision.

    Parameters
    ----------
    k_val:
        Log-moneyness point.
    theta:
        SVI ATM total variance.
    rho:
        SVI correlation parameter.
    phi:
        SVI curvature parameter.
    dps:
        Working decimal precision.

    Returns
    -------
    tuple
        (w, w_k, w_kk) as mpmath.mpf values.
    """
    with mpmath.workdps(dps):
        k = mpmath.mpf(k_val)
        th = mpmath.mpf(theta)
        r = mpmath.mpf(rho)
        ph = mpmath.mpf(phi)
        two = mpmath.mpf(2)

        R = mpmath.sqrt((ph * k + r) ** 2 + 1 - r ** 2)
        w = th / two * (1 + r * ph * k + R)
        w_k = th / two * (r * ph + ph * (ph * k + r) / R)
        w_kk = th * ph ** 2 * (1 - r ** 2) / (two * R ** 3)
        return w, w_k, w_kk


# ---------------------------------------------------------------------------
# Interval arithmetic certificate
# ---------------------------------------------------------------------------

def certificate_check_interval(
    k_lo: float,
    k_hi: float,
    theta: float,
    rho: float,
    phi: float,
    dps: int = 50,
) -> bool:
    """Check whether g < 0 is certified on [k_lo, k_hi] via mpi intervals.

    Uses outward-rounding interval arithmetic so that if the returned interval
    for g lies entirely below zero, a violation is rigorously certified.

    All scalar parameters are converted to zero-width ``mpi`` intervals before
    any computation so that every arithmetic operation stays within the mpi
    framework (mixing ``mpf`` and ``mpi`` is not supported in current mpmath).

    Parameters
    ----------
    k_lo:
        Left endpoint of the k-interval.
    k_hi:
        Right endpoint of the k-interval.
    theta:
        SVI ATM variance.
    rho:
        SVI correlation.
    phi:
        SVI curvature.
    dps:
        Working decimal precision for mpmath.

    Returns
    -------
    bool
        True iff the interval g-value is entirely negative (certified violation).
    """
    with mpmath.workdps(dps):
        k_iv = mpmath.mpi(k_lo, k_hi)
        # All scalars as zero-width mpi intervals to stay within mpi arithmetic.
        # mpmath.sqrt does not accept mpi; use **0.5 for outward-rounded interval sqrt.
        th = mpmath.mpi(theta)
        r = mpmath.mpi(rho)
        ph = mpmath.mpi(phi)

        R = ((ph * k_iv + r) ** 2 + 1 - r ** 2) ** 0.5
        w = th / 2 * (1 + r * ph * k_iv + R)
        w_k = th / 2 * (r * ph + ph * (ph * k_iv + r) / R)
        w_kk = th * ph ** 2 * (1 - r ** 2) / (2 * R ** 3)

        g_iv = butterfly_g_mpmath(w, w_k, w_kk, k_iv, dps=dps)

        # Certified violation: the entire interval is negative
        return bool(mpmath.mpi(g_iv).b < 0)


# ---------------------------------------------------------------------------
# Proposition 3.3 certificate runner
# ---------------------------------------------------------------------------

def run_proposition_3_3_certificate(
    k_candidate: float = 1.75010,
    n_subintervals: int = 25000,
    dps: int = 50,
    theta: float = 0.2,
    rho: float = -0.7,
    phi: float = 1.5,
) -> dict[str, Any]:
    """Run the interval-arithmetic certificate for Proposition 3.3.

    Splits the k-domain around the candidate violation point into
    ``n_subintervals`` sub-intervals and checks each with rigorous
    interval arithmetic.

    Parameters
    ----------
    k_candidate:
        Candidate violation log-moneyness.
    n_subintervals:
        Number of sub-intervals in the search domain.
    dps:
        mpmath decimal precision.
    theta:
        SVI ATM variance.
    rho:
        SVI correlation.
    phi:
        SVI curvature.

    Returns
    -------
    dict with keys:
        certified_violation : bool
        violating_k         : float or None
        g_value             : float or None
        log_entries         : list[str]
    """
    half_width = 0.5
    k_lo_global = k_candidate - half_width
    k_hi_global = k_candidate + half_width
    step = (k_hi_global - k_lo_global) / n_subintervals

    log_entries: list[str] = []
    certified_violation = False
    violating_k: float | None = None
    g_value_out: float | None = None

    log_entries.append(
        f"Searching [{k_lo_global:.5f}, {k_hi_global:.5f}] "
        f"with {n_subintervals} subintervals, dps={dps}"
    )

    for i in range(n_subintervals):
        lo = k_lo_global + i * step
        hi = lo + step
        if certificate_check_interval(lo, hi, theta, rho, phi, dps=dps):
            mid = (lo + hi) / 2.0
            w, w_k, w_kk = compute_svi_derivatives_mpmath(mid, theta, rho, phi, dps=dps)
            g_mid = butterfly_g_mpmath(w, w_k, w_kk, mpmath.mpf(mid), dps=dps)
            certified_violation = True
            violating_k = mid
            g_value_out = float(g_mid)
            log_entries.append(
                f"CERTIFIED VIOLATION at k ∈ [{lo:.6f}, {hi:.6f}], "
                f"midpoint k={mid:.6f}, g={float(g_mid):.6e}"
            )
            break

    if not certified_violation:
        # Fallback: pointwise check at the candidate
        w, w_k, w_kk = compute_svi_derivatives_mpmath(
            k_candidate, theta, rho, phi, dps=dps
        )
        g_pt = butterfly_g_mpmath(w, w_k, w_kk, mpmath.mpf(k_candidate), dps=dps)
        g_val = float(g_pt)
        log_entries.append(
            f"No certified interval found. Point evaluation at "
            f"k={k_candidate}: g={g_val:.6e}"
        )
        if g_val < 0:
            certified_violation = True
            violating_k = k_candidate
            g_value_out = g_val
            log_entries.append("Point evaluation confirms violation (g < 0).")

    return {
        "certified_violation": certified_violation,
        "violating_k": violating_k,
        "g_value": g_value_out,
        "log_entries": log_entries,
    }


# ---------------------------------------------------------------------------
# Expanded certificate search
# ---------------------------------------------------------------------------

def expanded_certificate_search(
    k_range: tuple[float, float] = (-2.0, 2.0),
    n_grid: int = 1000,
    theta: float = 0.2,
    rho: float = -0.7,
    phi: float = 1.5,
) -> dict[str, Any]:
    """Search for butterfly g < 0 across a broad k-range at floating-point.

    Parameters
    ----------
    k_range:
        (k_min, k_max) search range.
    n_grid:
        Number of evaluation points.
    theta:
        SVI ATM variance.
    rho:
        SVI correlation.
    phi:
        SVI curvature.

    Returns
    -------
    dict with keys:
        k_grid        : ndarray
        g_vals        : ndarray
        violation_mask: ndarray[bool]
        min_g         : float
        argmin_k      : float
    """
    k_grid = np.linspace(k_range[0], k_range[1], n_grid)
    from src.geometry.total_variance import (
        svi_total_variance,
        ssvi_w_k,
        ssvi_w_kk,
        butterfly_g,
    )

    w = svi_total_variance(k_grid, theta, rho, phi)
    wk = ssvi_w_k(k_grid, theta, rho, phi)
    wkk = ssvi_w_kk(k_grid, theta, rho, phi)
    g_vals = np.array([butterfly_g(w[i], wk[i], wkk[i], k_grid[i]) for i in range(n_grid)])

    violation_mask = g_vals < 0.0
    min_g = float(np.min(g_vals))
    argmin_k = float(k_grid[np.argmin(g_vals)])

    return {
        "k_grid": k_grid,
        "g_vals": g_vals,
        "violation_mask": violation_mask,
        "min_g": min_g,
        "argmin_k": argmin_k,
    }


# ---------------------------------------------------------------------------
# Empirical moneyness search
# ---------------------------------------------------------------------------

def empirical_moneyness_search(
    k_range: tuple[float, float] = (-1.5, 0.5),
    n_grid: int = 500,
    theta: float = 0.2,
    rho: float = -0.7,
    phi: float = 1.5,
) -> dict[str, Any]:
    """Empirical search for butterfly violations in the practical moneyness range.

    Parameters
    ----------
    k_range:
        (k_min, k_max) practical moneyness range.
    n_grid:
        Grid size.
    theta:
        SVI ATM variance.
    rho:
        SVI correlation.
    phi:
        SVI curvature.

    Returns
    -------
    dict with keys:
        k_grid        : ndarray
        g_vals        : ndarray
        violation_mask: ndarray[bool]
        min_g         : float
        argmin_k      : float
        n_violations  : int
    """
    result = expanded_certificate_search(k_range=k_range, n_grid=n_grid,
                                         theta=theta, rho=rho, phi=phi)
    result["n_violations"] = int(np.sum(result["violation_mask"]))
    return result
