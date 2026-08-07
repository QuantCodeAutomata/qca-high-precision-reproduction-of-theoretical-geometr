"""Experiment 2: Surface construction, arbitrage audit, and KL-PCA.

Run:
    python exp/exp_2.py
"""

import sys
import os
import json
import time
import numpy as np

# Make project root importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetch_spx import load_or_synthetic
from data.synthetic_surfaces import DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.surface.grid import build_derivative_operators, sobolev_h2_matrix
from src.surface.bs_inversion import surface_var_to_price, roundtrip_check
from src.surface.arbitrage_audit import (
    arbitrage_audit, classify_boundary_state, classify_interior_state,
)
from src.surface.pipeline import build_surface_panel, pipeline_a_fengler, pipeline_b_cohen
from src.surface.kl_pca import (
    compute_increments, estimate_covariance_operator,
    compute_kl_eigenpairs, test_h3_hypothesis, plot_kl_spectrum,
)
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_DAYS = 60
N_DAYS_PANEL_A = 20     # days used for pipeline-A panel (KL needs enough samples)
N_DAYS_PANEL_B = 3      # days demonstrated with pipeline-B (CVXPY is slower)
N_KL_COMPONENTS = 20
SEED = 42


def run_exp2():
    t0 = time.time()
    k_grid = DEFAULT_K_GRID
    tau_grid = DEFAULT_TAU_GRID
    n_k, n_tau = len(k_grid), len(tau_grid)
    N = n_k * n_tau

    print(f"[Exp 2] Grid: n_k={n_k}, n_tau={n_tau}, N={N}")

    # ------------------------------------------------------------------
    # 1. Load synthetic data
    # ------------------------------------------------------------------
    print(f"[Exp 2] Generating {N_DAYS} synthetic surface days …")
    data = load_or_synthetic(use_synthetic=True, n_days=N_DAYS, seed=SEED)
    surfaces_wvar = data['surfaces']          # (N_DAYS, n_k, n_tau)
    dates = data['dates']
    print(f"  surfaces shape: {surfaces_wvar.shape}")

    # BS inversion roundtrip sanity check on day 0
    ok = roundtrip_check(surfaces_wvar[0], k_grid, tol=1e-5)
    print(f"  Roundtrip check (day 0): {'PASS' if ok else 'FAIL'}")

    # ------------------------------------------------------------------
    # 2. Build derivative operators and Sobolev matrix
    # ------------------------------------------------------------------
    print("[Exp 2] Building derivative operators and Sobolev H2 matrix …")
    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)
    M_sob = sobolev_h2_matrix(k_grid, tau_grid)
    print(f"  M_sob shape: {M_sob.shape}, min eigenvalue: {np.linalg.eigvalsh(M_sob).min():.4f}")

    # ------------------------------------------------------------------
    # 3. Pipeline A: Fengler RBF (n_days_panel_a days)
    # ------------------------------------------------------------------
    print(f"[Exp 2] Running Pipeline A (Fengler RBF) on {N_DAYS_PANEL_A} days …")
    panel_a = build_surface_panel(
        dates[:N_DAYS_PANEL_A],
        {'surfaces': surfaces_wvar[:N_DAYS_PANEL_A], 'metadata': data['metadata']},
        k_grid, tau_grid, pipeline='A',
    )
    print(f"  Panel A shape: {panel_a.shape}")

    # ------------------------------------------------------------------
    # 4. Pipeline B: Cohen convex projection (N_DAYS_PANEL_B days)
    # ------------------------------------------------------------------
    print(f"[Exp 2] Running Pipeline B (Cohen convex) on {N_DAYS_PANEL_B} days …")
    panel_b = build_surface_panel(
        dates[:N_DAYS_PANEL_B],
        {'surfaces': surfaces_wvar[:N_DAYS_PANEL_B], 'metadata': data['metadata']},
        k_grid, tau_grid, pipeline='B',
    )
    print(f"  Panel B shape: {panel_b.shape}")

    # ------------------------------------------------------------------
    # 5. Arbitrage audit on pipeline-A panel
    # ------------------------------------------------------------------
    print("[Exp 2] Running arbitrage audit on Pipeline A panel …")
    # Convert call-price panel back to total-variance for audit
    wvar_panel_a = np.empty_like(panel_a)
    for t in range(N_DAYS_PANEL_A):
        from src.surface.bs_inversion import surface_price_to_var
        try:
            wvar_panel_a[t] = surface_price_to_var(panel_a[t], k_grid)
        except Exception:
            wvar_panel_a[t] = surfaces_wvar[t]

    ess_inf_g_series = np.empty(N_DAYS_PANEL_A)
    min_cal_series = np.empty(N_DAYS_PANEL_A)
    violation_counts_list = []

    for t in range(N_DAYS_PANEL_A):
        audit = arbitrage_audit(wvar_panel_a[t], k_grid, tau_grid, D_k, D_kk, D_tau)
        ess_inf_g_series[t] = audit['ess_inf_g']
        min_cal_series[t] = audit['calendar_margins'].min()
        violation_counts_list.append(audit['violation_counts'])

    near_boundary = classify_boundary_state(ess_inf_g_series, threshold_pct=10)
    deep_interior = classify_interior_state(min_cal_series, threshold_pct=50)

    print(f"  Near-boundary days: {near_boundary.sum()} / {N_DAYS_PANEL_A}")
    print(f"  Deep-interior days: {deep_interior.sum()} / {N_DAYS_PANEL_A}")
    total_butterfly_viols = sum(v['butterfly'] for v in violation_counts_list)
    total_calendar_viols = sum(v['calendar'] for v in violation_counts_list)
    print(f"  Total butterfly violations: {total_butterfly_viols}")
    print(f"  Total calendar violations : {total_calendar_viols}")

    # ------------------------------------------------------------------
    # 6. KL-PCA on pipeline-A total-variance panel
    # ------------------------------------------------------------------
    print("[Exp 2] Running KL-PCA …")
    increments = compute_increments(wvar_panel_a)    # (N_DAYS_PANEL_A-1, N)
    cov = estimate_covariance_operator(increments, sobolev_matrix=None)
    n_comp = min(N_KL_COMPONENTS, increments.shape[0] - 1)
    eigvals, eigvecs, explained_var = compute_kl_eigenpairs(cov, sobolev_matrix=None,
                                                            n_components=n_comp)
    print(f"  Top-5 eigenvalues: {eigvals[:5]}")
    print(f"  Explained variance at 5 components: {explained_var[4]:.4f}")

    # H3 hypothesis test
    h3_result = test_h3_hypothesis(eigvals, threshold=0.90, q_star=5)
    print(f"  H3 test: {h3_result}")

    # ------------------------------------------------------------------
    # 7. Plots
    # ------------------------------------------------------------------
    print("[Exp 2] Generating plots …")

    # KL spectrum plot
    fig_kl = plot_kl_spectrum(
        eigvals, explained_var,
        title='Experiment 2: KL Spectrum of Surface Increments (Pipeline A)',
        save_path=os.path.join(RESULTS_DIR, 'exp_2_kl_spectrum.png'),
    )

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Arbitrage margin time-series
    fig_arb, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].plot(ess_inf_g_series, color='steelblue', linewidth=0.8)
    axes[0].axhline(0, color='red', linestyle='--', linewidth=0.8, label='Boundary')
    axes[0].scatter(np.where(near_boundary)[0], ess_inf_g_series[near_boundary],
                    color='red', s=10, zorder=5, label='Near-boundary')
    axes[0].set_ylabel('Ess. inf. butterfly margin')
    axes[0].set_title('Butterfly margin series (Pipeline A)')
    axes[0].legend(fontsize=8)

    axes[1].plot(min_cal_series, color='seagreen', linewidth=0.8)
    axes[1].axhline(0, color='red', linestyle='--', linewidth=0.8)
    axes[1].scatter(np.where(~deep_interior)[0], min_cal_series[~deep_interior],
                    color='orange', s=10, zorder=5, label='Not deep-interior')
    axes[1].set_ylabel('Min calendar margin')
    axes[1].set_xlabel('Day')
    axes[1].set_title('Calendar margin series (Pipeline A)')
    axes[1].legend(fontsize=8)

    fig_arb.tight_layout()
    fig_arb.savefig(os.path.join(RESULTS_DIR, 'exp_2_arbitrage_margins.png'),
                    dpi=100, bbox_inches='tight')
    plt.close('all')

    # ------------------------------------------------------------------
    # 8. Save JSON results
    # ------------------------------------------------------------------
    print("[Exp 2] Saving results …")

    results = {
        'n_days_total': N_DAYS,
        'n_days_panel_a': N_DAYS_PANEL_A,
        'n_days_panel_b': N_DAYS_PANEL_B,
        'grid': {'n_k': n_k, 'n_tau': n_tau},
        'roundtrip_check': bool(ok),
        'audit': {
            'near_boundary_count': int(near_boundary.sum()),
            'deep_interior_count': int(deep_interior.sum()),
            'total_butterfly_violations': int(total_butterfly_viols),
            'total_calendar_violations': int(total_calendar_viols),
            'ess_inf_g_mean': float(ess_inf_g_series.mean()),
            'ess_inf_g_min': float(ess_inf_g_series.min()),
        },
        'kl_pca': {
            'n_components': n_comp,
            'top_5_eigenvalues': eigvals[:5].tolist(),
            'explained_var_at_5': float(explained_var[min(4, len(explained_var) - 1)]),
            'explained_var_curve': explained_var.tolist(),
        },
        'h3_test': h3_result,
        'elapsed_seconds': round(time.time() - t0, 2),
    }

    with open(os.path.join(RESULTS_DIR, 'exp_2_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[Exp 2] Done in {results['elapsed_seconds']:.1f}s")
    print(f"  Results saved to {RESULTS_DIR}/")
    print(f"  H3 accepted: {h3_result['h3_accepted']}  "
          f"(explained at q=5: {h3_result['explained_at_q']:.1%})")
    return results


if __name__ == '__main__':
    run_exp2()
