"""Experiment 3: Unconstrained (M1) vs Tangent-Projected (M2) KL simulation.

Hypothesis H1: M1 generates more arbitrage violations near the boundary.
Hypothesis H2: M2 projection reduces violations while preserving interior accuracy.

Run:
    python exp/exp_3.py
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
from src.surface.grid import build_derivative_operators
from src.surface.arbitrage_audit import arbitrage_audit, classify_boundary_state, classify_interior_state
from src.models.m1_unconstrained import M1UnconstrainedKL
from src.models.m2_projected import M2TangentProjected

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_DAYS      = 300
N_SCENARIOS_M1 = 500
N_SCENARIOS_M2 = 100   # M2 QP projection is ~5x slower than M1 sampling
Q           = 5
SEED        = 42
M_FLOOR     = 1e-3


def run_exp3():
    t0 = time.time()
    k_grid   = DEFAULT_K_GRID
    tau_grid = DEFAULT_TAU_GRID
    n_k, n_tau = len(k_grid), len(tau_grid)
    N = n_k * n_tau
    print(f"[Exp 3] Grid: n_k={n_k}, n_tau={n_tau}, N={N}")

    # ------------------------------------------------------------------
    # 1. Load synthetic data (n_days=300, 80/20 split)
    # ------------------------------------------------------------------
    print(f"[Exp 3] Generating {N_DAYS} synthetic surface days …")
    data = generate_daily_surfaces(n_days=N_DAYS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED)
    surfaces = data['surfaces']   # (300, n_k, n_tau)

    split = int(0.8 * N_DAYS)
    surfaces_train = surfaces[:split]   # 240 days
    surfaces_test  = surfaces[split:]   # 60 days
    print(f"  Train: {len(surfaces_train)} days,  Test: {len(surfaces_test)} days")

    # ------------------------------------------------------------------
    # 2. Build derivative operators
    # ------------------------------------------------------------------
    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)

    # ------------------------------------------------------------------
    # 3. Arbitrage audit on test surfaces → classify boundary / interior
    # ------------------------------------------------------------------
    print("[Exp 3] Auditing test surfaces …")
    ess_inf_g = np.empty(len(surfaces_test))
    for t, w in enumerate(surfaces_test):
        audit = arbitrage_audit(w, k_grid, tau_grid, D_k, D_kk, D_tau, M_FLOOR)
        ess_inf_g[t] = audit['ess_inf_g']

    near_boundary = classify_boundary_state(ess_inf_g, threshold_pct=10)
    deep_interior = classify_interior_state(ess_inf_g, threshold_pct=50)

    boundary_days  = np.where(near_boundary)[0]
    interior_days  = np.where(deep_interior)[0]
    print(f"  Near-boundary test days: {len(boundary_days)}")
    print(f"  Deep-interior test days: {len(interior_days)}")

    # ------------------------------------------------------------------
    # 4. Fit M1 and M2
    # ------------------------------------------------------------------
    print(f"[Exp 3] Fitting M1 (q={Q}) …")
    m1 = M1UnconstrainedKL(k_grid, tau_grid, q=Q)
    m1.fit(surfaces_train)

    print(f"[Exp 3] Fitting M2 (q={Q}) …")
    m2 = M2TangentProjected(k_grid, tau_grid, q=Q)
    m2.fit(surfaces_train)

    # ------------------------------------------------------------------
    # 5. Violation stats – boundary days vs interior days
    # ------------------------------------------------------------------
    def run_violation_stats(model, test_indices, n_scen, model_name, region):
        viols = []
        for i, idx in enumerate(test_indices):
            w_cur = surfaces_test[idx]
            scenarios = model.generate_one_step(
                w_cur, delta=1.0, n_scenarios=n_scen, seed=SEED + idx)
            stats = model.compute_violation_stats(
                scenarios, k_grid, tau_grid, D_k, D_kk, D_tau, M_FLOOR)
            viols.append(stats)
            if (i + 1) % max(1, len(test_indices) // 5) == 0:
                print(f"    {model_name} {region}: {i+1}/{len(test_indices)} done")
        return viols

    print("[Exp 3] M1 – boundary days …")
    m1_boundary = run_violation_stats(m1, boundary_days[:6], N_SCENARIOS_M1, 'M1', 'boundary')

    print("[Exp 3] M1 – interior days …")
    m1_interior = run_violation_stats(m1, interior_days[:6], N_SCENARIOS_M1, 'M1', 'interior')

    print("[Exp 3] M2 – boundary days …")
    m2_boundary = run_violation_stats(m2, boundary_days[:6], N_SCENARIOS_M2, 'M2', 'boundary')

    print("[Exp 3] M2 – interior days …")
    m2_interior = run_violation_stats(m2, interior_days[:6], N_SCENARIOS_M2, 'M2', 'interior')

    def avg_stat(viols_list, key):
        if not viols_list:
            return 0.0
        return float(np.mean([v[key] for v in viols_list]))

    m1_bf_boundary = avg_stat(m1_boundary, 'butterfly_violation_rate')
    m1_bf_interior = avg_stat(m1_interior, 'butterfly_violation_rate')
    m2_bf_boundary = avg_stat(m2_boundary, 'butterfly_violation_rate')
    m2_bf_interior = avg_stat(m2_interior, 'butterfly_violation_rate')

    m1_cal_boundary = avg_stat(m1_boundary, 'calendar_violation_rate')
    m2_cal_boundary = avg_stat(m2_boundary, 'calendar_violation_rate')

    print(f"\n[Exp 3] Results:")
    print(f"  M1 butterfly viol – boundary: {m1_bf_boundary:.4f}")
    print(f"  M1 butterfly viol – interior: {m1_bf_interior:.4f}")
    print(f"  M2 butterfly viol – boundary: {m2_bf_boundary:.4f}")
    print(f"  M2 butterfly viol – interior: {m2_bf_interior:.4f}")

    h1_accepted = m1_bf_boundary > m1_bf_interior
    h2_accepted = m2_bf_boundary < m1_bf_boundary

    print(f"\n  H1 (M1 higher violation near boundary): {'ACCEPTED' if h1_accepted else 'REJECTED'}")
    print(f"  H2 (M2 fewer violations than M1):       {'ACCEPTED' if h2_accepted else 'REJECTED'}")

    # ------------------------------------------------------------------
    # 6. Plot
    # ------------------------------------------------------------------
    print("[Exp 3] Plotting …")
    labels   = ['M1\nBoundary', 'M1\nInterior', 'M2\nBoundary', 'M2\nInterior']
    bf_rates = [m1_bf_boundary, m1_bf_interior, m2_bf_boundary, m2_bf_interior]
    cal_rates = [
        avg_stat(m1_boundary, 'calendar_violation_rate'),
        avg_stat(m1_interior, 'calendar_violation_rate'),
        avg_stat(m2_boundary, 'calendar_violation_rate'),
        avg_stat(m2_interior, 'calendar_violation_rate'),
    ]
    colors = ['#d62728', '#ff7f0e', '#1f77b4', '#2ca02c']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(labels))

    axes[0].bar(x, bf_rates, color=colors, alpha=0.85, edgecolor='k', linewidth=0.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel('Butterfly violation rate')
    axes[0].set_title('Butterfly violations: M1 vs M2')

    axes[1].bar(x, cal_rates, color=colors, alpha=0.85, edgecolor='k', linewidth=0.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel('Calendar violation rate')
    axes[1].set_title('Calendar violations: M1 vs M2')

    fig.suptitle('Experiment 3: Constraint Violation Rates')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'exp_3_violation_rates.png'),
                dpi=100, bbox_inches='tight')
    plt.close('all')

    # ------------------------------------------------------------------
    # 7. Save results
    # ------------------------------------------------------------------
    results = {
        'n_days': N_DAYS,
        'train_days': split,
        'test_days': N_DAYS - split,
        'q': Q,
        'n_scenarios_m1': N_SCENARIOS_M1,
        'n_scenarios_m2': N_SCENARIOS_M2,
        'n_boundary_days': int(near_boundary.sum()),
        'n_interior_days': int(deep_interior.sum()),
        'ess_inf_g_mean': float(ess_inf_g.mean()),
        'violation_rates': {
            'm1_butterfly_boundary': m1_bf_boundary,
            'm1_butterfly_interior': m1_bf_interior,
            'm2_butterfly_boundary': m2_bf_boundary,
            'm2_butterfly_interior': m2_bf_interior,
            'm1_calendar_boundary':  m1_cal_boundary,
            'm2_calendar_boundary':  m2_cal_boundary,
        },
        'h1_accepted': h1_accepted,
        'h2_accepted': h2_accepted,
        'elapsed_seconds': round(time.time() - t0, 2),
    }

    with open(os.path.join(RESULTS_DIR, 'exp_3_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[Exp 3] Done in {results['elapsed_seconds']:.1f}s")
    print(f"  Results saved to {RESULTS_DIR}/exp_3_results.json")
    return results


if __name__ == '__main__':
    run_exp3()
