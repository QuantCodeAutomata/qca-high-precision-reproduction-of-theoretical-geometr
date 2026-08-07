"""Experiment 4: Price-space projected KL simulation (M3).

Generates scenarios in call-price space, projects onto the admissible set,
and measures exact feasibility (zero violations) vs M1.

Key comparison:
  * M1 – TV-space KL; checked against TV-space arbitrage constraints.
  * M3 – KL increments projected in price space; checked against
          price-space constraints (floor, ceiling, calendar, butterfly in c).

A reduced tau grid (7 expiries) is used so that the CVXPY QP with 41×7 = 287
variables stays well within time limits.

Run:
    python exp/exp_4.py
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
from src.surface.arbitrage_audit import (
    compute_butterfly_margins, compute_calendar_margins, compute_floor_margins)
from src.surface.bs_inversion import surface_var_to_price
from src.models.m1_unconstrained import M1UnconstrainedKL
from src.models.m3_price_projected import M3PriceProjected

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---- experiment parameters -----------------------------------------------
N_DAYS      = 200
N_SCENARIOS = 20        # per test day; fewer keeps QP round-trips fast
N_TEST_DAYS = 8
Q           = 5
SEED        = 42
M_FLOOR     = 1e-3

# Reduced tau grid: 7 points spanning the full range (faster QP: 41×7 = 287 vars)
TAU_GRID_EXP4 = DEFAULT_TAU_GRID[::3][:7]   # every 3rd point, first 7


# ---------------------------------------------------------------------------
def tv_infeasible_count(scenarios, k_grid, tau_grid, D_k, D_kk, D_tau, m_floor):
    """Count scenarios violating any TV-space constraint."""
    n_scen, n_k, n_tau = scenarios.shape
    infeas = 0
    for s in range(n_scen):
        w = scenarios[s]; wf = w.ravel()
        wk   = (D_k  @ wf).reshape(n_k, n_tau)
        wkk  = (D_kk @ wf).reshape(n_k, n_tau)
        wtau = (D_tau @ wf).reshape(n_k, n_tau)
        g   = compute_butterfly_margins(w, wk, wkk, k_grid)
        cal = compute_calendar_margins(w, wtau)
        flr = compute_floor_margins(w, m_floor)
        if np.any(g < 0) or np.any(cal < 0) or np.any(flr < 0):
            infeas += 1
    return infeas


def price_infeasible_count(c_scenarios, price_lo, price_hi, D_tau_mat, L_k_mat, tol=1e-4):
    """Count scenario call-price vectors violating any price-space constraint."""
    n_scen, _ = c_scenarios.shape
    infeas = 0
    for s in range(n_scen):
        c = c_scenarios[s]
        if (np.any(c < price_lo - tol) or np.any(c > price_hi + tol) or
                np.any(D_tau_mat @ c < -tol) or np.any(L_k_mat @ c < -tol)):
            infeas += 1
    return infeas


# ---------------------------------------------------------------------------
def run_exp4():
    t0 = time.time()
    k_grid   = DEFAULT_K_GRID
    tau_grid = TAU_GRID_EXP4
    n_k, n_tau = len(k_grid), len(tau_grid)
    N = n_k * n_tau
    print(f"[Exp 4] Grid: n_k={n_k}, n_tau={n_tau}, N={N}")

    # ------------------------------------------------------------------
    # 1. Synthetic data (full-resolution train, subset-tau test)
    # ------------------------------------------------------------------
    print(f"[Exp 4] Generating {N_DAYS} synthetic surface days …")
    data = generate_daily_surfaces(n_days=N_DAYS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED)
    surfaces = data['surfaces']

    split = int(0.8 * N_DAYS)
    surfaces_train = surfaces[:split]
    surfaces_test  = surfaces[split:]
    print(f"  Train: {len(surfaces_train)} days,  Test: {len(surfaces_test)} days")

    # ------------------------------------------------------------------
    # 2. Derivative operators (TV-space, used for M1 feasibility)
    # ------------------------------------------------------------------
    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)

    # ------------------------------------------------------------------
    # 3. Fit models
    # ------------------------------------------------------------------
    print(f"[Exp 4] Fitting M1 (q={Q}) …")
    m1 = M1UnconstrainedKL(k_grid, tau_grid, q=Q)
    m1.fit(surfaces_train)

    print(f"[Exp 4] Fitting M3 (q={Q}) …  (compiling CVXPY QP …)")
    m3 = M3PriceProjected(k_grid, tau_grid, q=Q, m_floor=M_FLOOR)
    m3.fit(surfaces_train)
    print(f"  CVXPY precompile done.")

    # Grab price constraint matrices for feasibility check
    price_lo, price_hi, D_tau_mat, L_k_mat = m3._price_lo, m3._price_hi, \
                                               m3._D_tau_mat, m3._L_k_mat

    # ------------------------------------------------------------------
    # 4. Generate scenarios and measure feasibility
    # ------------------------------------------------------------------
    n_test = min(N_TEST_DAYS, len(surfaces_test))
    m1_tv_infeas   = []   # M1 infeasible count (TV space)
    m3_price_infeas = []  # M3 infeasible count (price space)
    m1_bf_rates    = []
    m3_price_cal_rates = []

    print(f"[Exp 4] Generating {N_SCENARIOS} scenarios for {n_test} test days …")
    for i in range(n_test):
        w_cur = surfaces_test[i]

        sc_m1 = m1.generate_one_step(w_cur, delta=1.0, n_scenarios=N_SCENARIOS,
                                      seed=SEED + i)
        sc_m3 = m3.generate_one_step(w_cur, delta=1.0, n_scenarios=N_SCENARIOS,
                                      seed=SEED + i)

        # M1: check TV-space constraints
        m1_inf = tv_infeasible_count(sc_m1, k_grid, tau_grid, D_k, D_kk, D_tau, M_FLOOR)
        m1_tv_infeas.append(m1_inf)

        # M1: butterfly violation rate via existing stats
        m1_stats = m1.compute_violation_stats(sc_m1, k_grid, tau_grid, D_k, D_kk, D_tau)
        m1_bf_rates.append(m1_stats['butterfly_violation_rate'])

        # M3: check PRICE-space constraints (project guarantees these ≈ 0)
        c_scen = m3._last_price_scenarios        # shape (n_scenarios, N)
        m3_inf = price_infeasible_count(c_scen, price_lo, price_hi, D_tau_mat, L_k_mat)
        m3_price_infeas.append(m3_inf)

        pf = m3.check_price_feasibility(c_scen)
        m3_price_cal_rates.append(pf['calendar_violation_rate'])

        print(f"  Day {i}: M1 TV-infeas={m1_inf}/{N_SCENARIOS}, "
              f"M3 price-infeas={m3_inf}/{N_SCENARIOS}")

    m1_infeas_rate  = np.mean(m1_tv_infeas) / N_SCENARIOS
    m3_infeas_rate  = np.mean(m3_price_infeas) / N_SCENARIOS
    m1_bf_mean      = float(np.mean(m1_bf_rates))
    m3_cal_mean     = float(np.mean(m3_price_cal_rates))

    print(f"\n[Exp 4] M1 TV-infeasible scenario rate:    {m1_infeas_rate:.3f}")
    print(f"[Exp 4] M3 price-infeasible scenario rate: {m3_infeas_rate:.3f}")
    print(f"[Exp 4] M1 butterfly violation rate (TV):  {m1_bf_mean:.4f}")
    print(f"[Exp 4] M3 calendar violation rate (price):{m3_cal_mean:.6f}")

    # ------------------------------------------------------------------
    # 5. Plot
    # ------------------------------------------------------------------
    print("[Exp 4] Plotting …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    days_ax = np.arange(n_test)

    axes[0].bar(days_ax - 0.2, [v / N_SCENARIOS for v in m1_tv_infeas],
                0.35, color='#d62728', label='M1 (TV-space)')
    axes[0].bar(days_ax + 0.2, [v / N_SCENARIOS for v in m3_price_infeas],
                0.35, color='#1f77b4', label='M3 (price-space)')
    axes[0].set_xlabel('Test day index')
    axes[0].set_ylabel('Infeasible scenario rate')
    axes[0].set_title('Infeasible scenario rate per day')
    axes[0].legend()
    axes[0].set_ylim(0, 1.05)

    axes[1].plot(days_ax, m1_bf_rates, 'o-', color='#d62728', label='M1 butterfly (TV)', lw=1.5)
    axes[1].plot(days_ax, m3_price_cal_rates, 's-', color='#1f77b4',
                 label='M3 calendar (price)', lw=1.5)
    axes[1].set_xlabel('Test day index')
    axes[1].set_ylabel('Violation rate')
    axes[1].set_title('Per-constraint violation rates')
    axes[1].legend()

    fig.suptitle('Experiment 4: M3 Price-Projected Feasibility vs M1')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'exp_4_feasibility.png'),
                dpi=100, bbox_inches='tight')
    plt.close('all')

    # ------------------------------------------------------------------
    # 6. Save results
    # ------------------------------------------------------------------
    results = {
        'n_days': N_DAYS,
        'n_scenarios': N_SCENARIOS,
        'n_test_days': n_test,
        'q': Q,
        'tau_grid_n': int(n_tau),
        'm1_tv_infeasible_rate':    float(m1_infeas_rate),
        'm3_price_infeasible_rate': float(m3_infeas_rate),
        'm1_butterfly_rate_tv':     m1_bf_mean,
        'm3_calendar_rate_price':   m3_cal_mean,
        'm3_exact_feasibility': bool(m3_infeas_rate == 0.0),
        'elapsed_seconds': round(time.time() - t0, 2),
    }

    with open(os.path.join(RESULTS_DIR, 'exp_4_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[Exp 4] Done in {results['elapsed_seconds']:.1f}s")
    print(f"  M3 exact price-feasibility: {results['m3_exact_feasibility']}")
    print(f"  Results saved to {RESULTS_DIR}/exp_4_results.json")
    return results


if __name__ == '__main__':
    run_exp4()
