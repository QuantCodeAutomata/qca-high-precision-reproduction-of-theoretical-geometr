"""Experiment 1 – Butterfly geometry, certificate, boundary layer, and KL diagnostics.

Runs all four diagnostic modules and saves results to /workspace/project/results/.
Generates plots results/exp_1_*.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.geometry.total_variance import (
    butterfly_g,
    svi_total_variance,
    ssvi_w_k,
    ssvi_w_kk,
    window_functional_bf,
    window_functional_cal,
    window_functional_fl,
)
from src.certificate.prop_3_3 import (
    run_proposition_3_3_certificate,
    expanded_certificate_search,
    empirical_moneyness_search,
)
from src.boundary.half_law import (
    generate_boundary_state,
    boundary_layer_normalized_margin,
    interior_survival_bound,
)
from src.kl.truncation import (
    define_covariance_operator,
    run_kl_diagnostics,
    plot_kl_spectrum,
)

RESULTS_DIR = Path("/workspace/project/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Shared SVI parameters
THETA = 0.2
RHO = -0.7
PHI = 1.5


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    print(f"[exp_1] {msg}")


# ---------------------------------------------------------------------------
# Part 1 – Butterfly geometry
# ---------------------------------------------------------------------------

def run_geometry_diagnostics() -> dict:
    """Evaluate butterfly g across a k-grid and compute window functionals."""
    _log("=== Part 1: Butterfly Geometry ===")

    k_grid = np.linspace(-3.0, 3.0, 600)
    dk = k_grid[1] - k_grid[0]

    w = svi_total_variance(k_grid, THETA, RHO, PHI)
    wk = ssvi_w_k(k_grid, THETA, RHO, PHI)
    wkk = ssvi_w_kk(k_grid, THETA, RHO, PHI)
    g_vals = np.array([butterfly_g(w[i], wk[i], wkk[i], k_grid[i]) for i in range(len(k_grid))])

    # Test-function: Gaussian bump centred at k=0
    psi = np.exp(-0.5 * k_grid ** 2)
    psi /= np.sum(psi) * dk

    bf_val = window_functional_bf(g_vals, psi, dk)
    fl_val = window_functional_fl(w, 0.01, psi, dk)

    # Calendar functional: approximate ∂_τ w via finite difference
    eps_tau = 1e-4
    w_plus = svi_total_variance(k_grid, THETA + eps_tau, RHO, PHI)
    w_tau = (w_plus - w) / eps_tau
    cal_val = window_functional_cal(w_tau, psi, dk)

    _log(f"  Butterfly window functional: {bf_val:.6f}")
    _log(f"  Floor window functional:     {fl_val:.6f}")
    _log(f"  Calendar window functional:  {cal_val:.6f}")
    _log(f"  min g = {g_vals.min():.6f}  at k = {k_grid[g_vals.argmin()]:.4f}")
    _log(f"  max g = {g_vals.max():.6f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(k_grid, g_vals, color="steelblue", lw=1.5)
    axes[0].axhline(0, color="red", linestyle="--", lw=1)
    axes[0].set_xlabel("Log-moneyness k")
    axes[0].set_ylabel("g(k)")
    axes[0].set_title("Butterfly g-function (SVI surface)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(k_grid, w, color="darkorange", lw=1.5, label="w(k)")
    axes[1].set_xlabel("Log-moneyness k")
    axes[1].set_ylabel("Total implied variance")
    axes[1].set_title("SVI Total Variance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp_1_geometry.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _log("  Saved exp_1_geometry.png")

    return {
        "k_grid": k_grid,
        "g_vals": g_vals,
        "w": w,
        "bf_val": bf_val,
        "fl_val": fl_val,
        "cal_val": cal_val,
    }


# ---------------------------------------------------------------------------
# Part 2 – Proposition 3.3 certificate
# ---------------------------------------------------------------------------

def run_certificate_diagnostics() -> dict:
    """Run interval-arithmetic certificate and expanded search.

    Uses high-curvature positive-skew SVI parameters (rho=0.7, phi=8.0) for
    the Proposition 3.3 violation certificate, where k=1.75010 lies inside the
    butterfly-arbitrage violation region.
    """
    _log("=== Part 2: Proposition 3.3 Certificate ===")

    # Parameters where butterfly arbitrage occurs near k = 1.75010
    THETA_VIO, RHO_VIO, PHI_VIO = 0.2, 0.7, 8.0

    cert_result = run_proposition_3_3_certificate(
        k_candidate=1.75010,
        n_subintervals=25000,
        dps=50,
        theta=THETA_VIO,
        rho=RHO_VIO,
        phi=PHI_VIO,
    )
    for entry in cert_result["log_entries"]:
        _log(f"  CERT: {entry}")
    _log(f"  certified_violation = {cert_result['certified_violation']}")
    _log(f"  violating_k         = {cert_result['violating_k']}")
    _log(f"  g_value             = {cert_result['g_value']}")

    expanded = expanded_certificate_search(
        k_range=(-2.0, 2.0), n_grid=1000, theta=THETA_VIO, rho=RHO_VIO, phi=PHI_VIO
    )
    _log(f"  Expanded search: min g = {expanded['min_g']:.6f} at k = {expanded['argmin_k']:.4f}")
    _log(f"  Violations in (-2,2): {int(np.sum(expanded['violation_mask']))}")

    empirical = empirical_moneyness_search(
        k_range=(-1.5, 2.0), n_grid=500, theta=THETA_VIO, rho=RHO_VIO, phi=PHI_VIO
    )
    _log(f"  Empirical search: n_violations = {empirical['n_violations']}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(expanded["k_grid"], expanded["g_vals"], color="steelblue", lw=1.2)
    ax.axhline(0, color="red", linestyle="--", lw=1, label="g=0")
    if cert_result["violating_k"] is not None:
        ax.axvline(cert_result["violating_k"], color="purple", linestyle=":",
                   lw=1.5, label=f"Certified k={cert_result['violating_k']:.4f}")
    ax.fill_between(
        expanded["k_grid"],
        expanded["g_vals"],
        0,
        where=(expanded["g_vals"] < 0),
        alpha=0.25,
        color="red",
        label="g < 0 region",
    )
    ax.set_xlabel("Log-moneyness k")
    ax.set_ylabel("g(k)")
    ax.set_title("Proposition 3.3 – Butterfly g Certificate")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp_1_certificate.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _log("  Saved exp_1_certificate.png")

    return {
        "cert_result": cert_result,
        "expanded": expanded,
        "empirical": empirical,
    }


# ---------------------------------------------------------------------------
# Part 3 – Boundary layer
# ---------------------------------------------------------------------------

def run_boundary_diagnostics() -> dict:
    """Run boundary-layer normalised-margin and interior-survival diagnostics."""
    _log("=== Part 3: Boundary Layer Half-Law ===")

    k_grid = np.linspace(-2.0, 2.0, 200)
    dk = k_grid[1] - k_grid[0]
    tau_val = 0.25

    w_grid = generate_boundary_state(k_grid, tau_val, THETA, RHO, PHI, margin_target=0.01)

    psi = np.exp(-0.5 * k_grid ** 2)
    psi /= np.sum(psi) * dk

    delta_vals = np.array([0.001, 0.005, 0.01, 0.02, 0.05])

    bl_result = boundary_layer_normalized_margin(
        w_grid, k_grid, psi, dk,
        m_floor=0.005,
        sigma_phi=0.1,
        delta_vals=delta_vals,
        n_sim=2000,
        seed=42,
    )

    _log("  δ        r       emp_freq   Φ(−r)")
    for j in range(len(delta_vals)):
        _log(
            f"  {delta_vals[j]:.3f}   "
            f"{bl_result['r_vals'][j]:6.3f}   "
            f"{bl_result['emp_freq'][j]:.4f}     "
            f"{bl_result['gaussian_cdf'][j]:.4f}"
        )

    is_result = interior_survival_bound(
        w_grid, k_grid, psi, dk,
        m_floor=0.005,
        delta_margin=0.005,
        M_bound=1.0,
        sigma_bar=0.1,
        delta_vals=delta_vals,
        n_sim=2000,
        seed=42,
    )

    _log("  Interior survival bound:")
    for j in range(len(delta_vals)):
        _log(
            f"    δ={delta_vals[j]:.3f}: empirical={is_result['empirical'][j]:.4f}  "
            f"theoretical≤{is_result['theoretical'][j]:.4f}"
        )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].semilogx(delta_vals, bl_result["emp_freq"], "o-", label="Empirical", color="steelblue")
    axes[0].semilogx(delta_vals, bl_result["gaussian_cdf"], "s--", label="Φ(−r)", color="darkorange")
    axes[0].set_xlabel("δ (time step)")
    axes[0].set_ylabel("Violation probability")
    axes[0].set_title("Boundary Layer: Normalised Margin")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].semilogx(delta_vals, is_result["empirical"], "o-", label="Empirical", color="steelblue")
    axes[1].semilogx(delta_vals, is_result["theoretical"], "s--", label="Theoretical bound", color="red")
    axes[1].set_xlabel("δ (time step)")
    axes[1].set_ylabel("Violation probability")
    axes[1].set_title("Interior Survival Bound")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp_1_boundary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _log("  Saved exp_1_boundary.png")

    return {"bl_result": bl_result, "is_result": is_result}


# ---------------------------------------------------------------------------
# Part 4 – KL truncation
# ---------------------------------------------------------------------------

def run_kl_diagnostics_main() -> dict:
    """Run KL expansion diagnostics and plot the spectrum."""
    _log("=== Part 4: KL Truncation ===")

    diag = run_kl_diagnostics(n_grid=100, n_modes=20, q_vals=[1, 2, 5, 10], seed=42)

    _log(f"  Top 5 eigenvalues: {diag['eigvals'][:5]}")
    _log(f"  Explained variance at q=5: {diag['explained_variance'][4]:.4f}")
    _log(f"  Explained variance at q=10: {diag['explained_variance'][9]:.4f}")

    for q, res in diag["truncation_results"].items():
        _log(
            f"  q={q:2d}: empirical={res['empirical_error']:.4f}  "
            f"theoretical={res['theoretical_error']:.4f}  "
            f"rel_diff={res['relative_difference']:.4f}"
        )

    plot_kl_spectrum(
        diag["eigvals"],
        diag["explained_variance"],
        save_path=str(RESULTS_DIR / "exp_1_kl_spectrum.png"),
    )
    _log("  Saved exp_1_kl_spectrum.png")

    return diag


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_exp1() -> None:
    """Run all Experiment 1 diagnostics."""
    _log("Starting Experiment 1")

    geom = run_geometry_diagnostics()
    cert = run_certificate_diagnostics()
    bnd = run_boundary_diagnostics()
    kl = run_kl_diagnostics_main()

    # Summary
    _log("=== Summary ===")
    _log(f"  Geometry:    min g = {geom['g_vals'].min():.6f}")
    _log(f"  Certificate: certified_violation = {cert['cert_result']['certified_violation']}")
    _log(f"               violating_k = {cert['cert_result']['violating_k']}")
    _log(f"               g_value = {cert['cert_result']['g_value']}")
    _log(f"  KL:          explained variance at q=10: "
         f"{kl['explained_variance'][9]:.4f}")

    saved = sorted(RESULTS_DIR.glob("exp_1_*.png"))
    _log(f"  Saved {len(saved)} plot(s): {[p.name for p in saved]}")
    _log("Experiment 1 complete.")


if __name__ == "__main__":
    run_exp1()
