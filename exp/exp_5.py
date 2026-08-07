"""Experiment 5: SSVI/ESSVI parametric model (M4/M5) and residual KL.

Tests hypothesis H5: after fitting AR(1) to SSVI parameter dynamics,
the surface residuals are temporally uncorrelated (white noise).

Run:
    python exp/exp_5.py
"""

import os
import sys
import json
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.surface.kl_pca import (
    compute_increments, estimate_covariance_operator,
    compute_kl_eigenpairs, test_h3_hypothesis,
)
from src.models.m4_m5_ssvi import (
    M4SSVI, M5ESSVI, ssvi_surface, check_ssvi_no_butterfly,
    fit_ssvi_crosssection, test_h5_residual_autocorrelation,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_DAYS      = 100
Q_KL        = 5
SEED        = 42
LAGS        = 5
ALPHA       = 0.05

# Use a smaller tau grid for speed (fewer cross-section fits)
TAU_GRID_SMALL = DEFAULT_TAU_GRID[::3]   # every 3rd maturity (~7 slices)


def run_exp5():
    t0 = time.time()
    k_grid   = DEFAULT_K_GRID
    tau_grid = TAU_GRID_SMALL
    n_k, n_tau = len(k_grid), len(tau_grid)
    print(f"[Exp 5] Grid: n_k={n_k}, n_tau={n_tau}")

    # ------------------------------------------------------------------
    # 1. Generate synthetic surfaces
    # ------------------------------------------------------------------
    print(f"[Exp 5] Generating {N_DAYS} synthetic surface days …")
    data = generate_daily_surfaces(n_days=N_DAYS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED)
    surfaces = data['surfaces']   # (N_DAYS, n_k, n_tau)
    print(f"  surfaces shape: {surfaces.shape}")

    # ------------------------------------------------------------------
    # 2. Fit M4 (global rho per slice) and M5 (tau-dependent rho)
    # ------------------------------------------------------------------
    print("[Exp 5] Fitting M4 SSVI …")
    m4 = M4SSVI(k_grid, tau_grid)
    m4.fit_daily_params(surfaces)
    m4.fit_parameter_dynamics()

    print("[Exp 5] Fitting M5 ESSVI …")
    m5 = M5ESSVI(k_grid, tau_grid)
    m5.fit_daily_params(surfaces)
    m5.fit_parameter_dynamics()

    # ------------------------------------------------------------------
    # 3. Compute residuals
    # ------------------------------------------------------------------
    print("[Exp 5] Computing residuals …")
    resid_m4 = m4.compute_residuals(surfaces)   # (N_DAYS, n_k, n_tau)
    resid_m5 = m5.compute_residuals(surfaces)

    rmse_m4 = float(np.sqrt(np.mean(resid_m4 ** 2)))
    rmse_m5 = float(np.sqrt(np.mean(resid_m5 ** 2)))
    print(f"  M4 RMSE: {rmse_m4:.6f}")
    print(f"  M5 RMSE: {rmse_m5:.6f}")

    # ------------------------------------------------------------------
    # 4. KL-PCA on M4 residuals
    # ------------------------------------------------------------------
    print("[Exp 5] KL-PCA on M4 residuals …")
    incr_resid = compute_increments(resid_m4)   # (N_DAYS-1, N)
    cov_resid  = estimate_covariance_operator(incr_resid)
    n_comp = min(Q_KL, incr_resid.shape[0] - 1)
    eigvals_r, eigvecs_r, expvar_r = compute_kl_eigenpairs(
        cov_resid, n_components=n_comp)
    h3_resid = test_h3_hypothesis(eigvals_r, threshold=0.90, q_star=Q_KL)
    print(f"  Residual KL q={Q_KL} explains {h3_resid['explained_at_q']:.1%}")

    # ------------------------------------------------------------------
    # 5. H5 test: Ljung-Box on AR(1) residuals of each parameter
    # ------------------------------------------------------------------
    print("[Exp 5] Testing H5 (Ljung-Box on AR(1) parameter residuals) …")
    # ar_resid shape: (N_DAYS-1, n_tau, 3)
    # Flatten over tau and parameter dimensions for overall test
    ar_resid_flat_m4 = m4.ar_resid.ravel()
    ar_resid_flat_m5 = m5.ar_resid.ravel()

    h5_reject_m4, lb_stats_m4, lb_pvals_m4 = test_h5_residual_autocorrelation(
        ar_resid_flat_m4, lags=LAGS, alpha=ALPHA)
    h5_reject_m5, lb_stats_m5, lb_pvals_m5 = test_h5_residual_autocorrelation(
        ar_resid_flat_m5, lags=LAGS, alpha=ALPHA)

    print(f"  M4 H5 rejected (autocorrelation present): {h5_reject_m4}")
    print(f"     p-values: {np.round(lb_pvals_m4, 4)}")
    print(f"  M5 H5 rejected (autocorrelation present): {h5_reject_m5}")
    print(f"     p-values: {np.round(lb_pvals_m5, 4)}")

    # Per-parameter test for theta
    h5_theta_rej, _, _ = test_h5_residual_autocorrelation(
        m4.ar_resid[:, :, 0].ravel(), lags=LAGS, alpha=ALPHA)

    # ------------------------------------------------------------------
    # 6. No-butterfly check on M4 forecasts
    # ------------------------------------------------------------------
    forecast_params = m4.forecast_one_step()
    no_bf_count = sum(
        check_ssvi_no_butterfly(forecast_params[j, 0],
                                forecast_params[j, 2],
                                forecast_params[j, 1])
        for j in range(n_tau)
    )
    print(f"  M4 forecast: {no_bf_count}/{n_tau} slices satisfy no-butterfly condition")

    # ------------------------------------------------------------------
    # 7. Plots
    # ------------------------------------------------------------------
    print("[Exp 5] Plotting …")

    # SSVI fit example (day 0, ATM slice)
    atm_tau_idx = n_tau // 2
    tau_ex = tau_grid[atm_tau_idx]
    theta_ex = m4.param_series[0, atm_tau_idx, 0]
    rho_ex   = m4.param_series[0, atm_tau_idx, 1]
    phi_ex   = m4.param_series[0, atm_tau_idx, 2]
    w_fit_ex = ssvi_surface(k_grid, tau_ex, theta_ex, rho_ex, phi_ex)

    fig1, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_grid, surfaces[0, :, atm_tau_idx], 'o', ms=4, label='Observed', color='steelblue')
    ax.plot(k_grid, w_fit_ex, '-', lw=2, label='M4 SSVI fit', color='tomato')
    ax.set_xlabel('Log-moneyness k')
    ax.set_ylabel('Total variance w')
    ax.set_title(f'SSVI fit – day 0, tau={tau_ex:.2f}yr')
    ax.legend()
    fig1.tight_layout()
    fig1.savefig(os.path.join(RESULTS_DIR, 'exp_5_ssvi_fit.png'),
                 dpi=100, bbox_inches='tight')
    plt.close(fig1)

    # Residual ACF plot (ATM slice theta residuals)
    from statsmodels.tsa.stattools import acf
    theta_series = m4.param_series[:, atm_tau_idx, 0]
    theta_ar_resid = m4.ar_resid[:, atm_tau_idx, 0]
    acf_vals = acf(theta_ar_resid, nlags=LAGS + 2, fft=True)

    fig2, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(theta_series, color='steelblue', lw=1)
    axes[0].set_xlabel('Day')
    axes[0].set_ylabel('theta')
    axes[0].set_title(f'M4 theta(tau={tau_ex:.2f}yr) series')

    lags_ax = np.arange(len(acf_vals))
    conf = 1.96 / np.sqrt(len(theta_ar_resid))
    axes[1].bar(lags_ax, acf_vals, color='steelblue', alpha=0.8, width=0.6)
    axes[1].axhline(conf, color='red', linestyle='--', lw=1, label='95% CI')
    axes[1].axhline(-conf, color='red', linestyle='--', lw=1)
    axes[1].axhline(0, color='black', lw=0.5)
    axes[1].set_xlabel('Lag')
    axes[1].set_ylabel('ACF')
    axes[1].set_title('ACF of AR(1) residuals (theta)')
    axes[1].legend()

    fig2.tight_layout()
    fig2.savefig(os.path.join(RESULTS_DIR, 'exp_5_residual_acf.png'),
                 dpi=100, bbox_inches='tight')
    plt.close('all')

    # ------------------------------------------------------------------
    # 8. Save results
    # ------------------------------------------------------------------
    results = {
        'n_days': N_DAYS,
        'n_k': n_k,
        'n_tau': n_tau,
        'q_kl': Q_KL,
        'rmse': {'m4': rmse_m4, 'm5': rmse_m5},
        'kl_residuals': {
            'explained_at_q': h3_resid['explained_at_q'],
            'h3_accepted':    h3_resid['h3_accepted'],
        },
        'h5_test': {
            'm4_rejected':    h5_reject_m4,
            'm4_pvals':       lb_pvals_m4.tolist(),
            'm5_rejected':    h5_reject_m5,
            'm5_pvals':       lb_pvals_m5.tolist(),
            'theta_rejected': h5_theta_rej,
        },
        'no_butterfly_forecast': {
            'm4_slices_ok': no_bf_count,
            'n_tau':        n_tau,
        },
        'elapsed_seconds': round(time.time() - t0, 2),
    }

    with open(os.path.join(RESULTS_DIR, 'exp_5_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[Exp 5] Done in {results['elapsed_seconds']:.1f}s")
    print(f"  H5 (M4 residuals have autocorrelation): {h5_reject_m4}")
    print(f"  H5 (M5 residuals have autocorrelation): {h5_reject_m5}")
    print(f"  Results saved to {RESULTS_DIR}/exp_5_results.json")
    return results


if __name__ == '__main__':
    run_exp5()
