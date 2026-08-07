"""
Experiment 6: Imported External Benchmarks — Neural-SDE (M6) and
Generative Surface Simulator (M7).

Evaluates M6 and M7 under the same SPX rolling protocol as native models,
using synthetic data when real data are unavailable.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_surfaces import generate_daily_surfaces, DEFAULT_K_GRID, DEFAULT_TAU_GRID
from src.models.m6_m7_benchmarks import M6NeuralSDE, GenerativeSurfaceSimulator
from src.surface.grid import build_derivative_operators
from src.surface.arbitrage_audit import arbitrage_audit


RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_DAYS = 300
TRAIN_FRAC = 0.80
N_SCENARIOS = 200
Q = 5
M_FLOOR = 1e-3


def run_exp6() -> dict:
    """Run Experiment 6: M6 and M7 benchmark evaluation."""
    print("=" * 60)
    print("Experiment 6: Neural-SDE (M6) and Generative (M7) Benchmarks")
    print("=" * 60)

    k_grid = DEFAULT_K_GRID
    tau_grid = DEFAULT_TAU_GRID
    n_k, n_tau = len(k_grid), len(tau_grid)

    # Load synthetic surface panel
    print(f"Generating {N_DAYS} synthetic surface days (seed={SEED})...")
    panel = generate_daily_surfaces(n_days=N_DAYS, k_grid=k_grid, tau_grid=tau_grid, seed=SEED)
    surfaces = panel["surfaces"]  # (N_DAYS, n_k, n_tau) — total variance

    train_end = int(N_DAYS * TRAIN_FRAC)
    surfaces_train = surfaces[:train_end]
    surfaces_test = surfaces[train_end:]
    n_test = len(surfaces_test)
    print(f"Train: {train_end} days | Test: {n_test} days")

    D_k, D_kk, D_tau = build_derivative_operators(k_grid, tau_grid)

    # -----------------------------------------------------------------------
    # M6: Neural-SDE
    # -----------------------------------------------------------------------
    print("\n--- M6: Neural-SDE Market Model ---")
    m6 = M6NeuralSDE(k_grid, tau_grid, n_factors=Q, hidden_dim=32, seed=SEED)
    m6.fit(surfaces_train)
    print("M6 fitted.")

    m6_viol_floor, m6_viol_cal, m6_sobolev_rmse = [], [], []
    for t in range(n_test):
        scen = m6.generate_one_step(
            surfaces_test[t], delta=1.0, n_scenarios=N_SCENARIOS, seed=SEED + t
        )
        vstat = m6.compute_violation_stats(scen, k_grid, tau_grid, M_FLOOR)
        m6_viol_floor.append(vstat["floor_viol_freq"])
        m6_viol_cal.append(vstat["calendar_viol_freq"])
        if t > 0:
            rmse = float(np.sqrt(np.mean((scen.mean(axis=0) - surfaces_test[t]) ** 2)))
            m6_sobolev_rmse.append(rmse)

    m6_results = {
        "model": "M6_NeuralSDE",
        "mean_floor_viol_freq": float(np.mean(m6_viol_floor)),
        "mean_calendar_viol_freq": float(np.mean(m6_viol_cal)),
        "mean_sobolev_rmse": float(np.mean(m6_sobolev_rmse)) if m6_sobolev_rmse else None,
        "n_test_days": n_test,
        "n_scenarios": N_SCENARIOS,
    }
    print(f"M6 floor viol freq: {m6_results['mean_floor_viol_freq']:.4f}")
    print(f"M6 calendar viol freq: {m6_results['mean_calendar_viol_freq']:.4f}")

    # -----------------------------------------------------------------------
    # M7: Generative Surface Simulator (Cont & Vuletic)
    # -----------------------------------------------------------------------
    print("\n--- M7: Generative Surface Simulator ---")
    m7 = GenerativeSurfaceSimulator(k_grid, tau_grid, latent_dim=8, seed=SEED)
    m7.fit(surfaces_train)
    print("M7 fitted.")

    m7_viol_floor, m7_viol_cal, m7_sobolev_rmse = [], [], []
    for t in range(n_test):
        scen = m7.generate_one_step(
            surfaces_test[t], delta=1.0, n_scenarios=N_SCENARIOS, seed=SEED + t
        )
        vstat = m7.compute_violation_stats(scen, k_grid, tau_grid, M_FLOOR)
        m7_viol_floor.append(vstat["floor_viol_freq"])
        m7_viol_cal.append(vstat["calendar_viol_freq"])
        if t > 0:
            rmse = float(np.sqrt(np.mean((scen.mean(axis=0) - surfaces_test[t]) ** 2)))
            m7_sobolev_rmse.append(rmse)

    m7_results = {
        "model": "M7_GenerativeSimulator",
        "mean_floor_viol_freq": float(np.mean(m7_viol_floor)),
        "mean_calendar_viol_freq": float(np.mean(m7_viol_cal)),
        "mean_sobolev_rmse": float(np.mean(m7_sobolev_rmse)) if m7_sobolev_rmse else None,
        "n_test_days": n_test,
        "n_scenarios": N_SCENARIOS,
    }
    print(f"M7 floor viol freq: {m7_results['mean_floor_viol_freq']:.4f}")
    print(f"M7 calendar viol freq: {m7_results['mean_calendar_viol_freq']:.4f}")

    # -----------------------------------------------------------------------
    # Comparison plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    days_idx = range(n_test)
    axes[0].plot(days_idx, m6_viol_floor, label="M6 Floor", alpha=0.7)
    axes[0].plot(days_idx, m7_viol_floor, label="M7 Floor", alpha=0.7)
    axes[0].set_title("Floor Violation Frequency (M6 vs M7)")
    axes[0].set_xlabel("Test Day")
    axes[0].set_ylabel("Violation Frequency")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(days_idx, m6_viol_cal, label="M6 Calendar", alpha=0.7)
    axes[1].plot(days_idx, m7_viol_cal, label="M7 Calendar", alpha=0.7)
    axes[1].set_title("Calendar Violation Frequency (M6 vs M7)")
    axes[1].set_xlabel("Test Day")
    axes[1].set_ylabel("Violation Frequency")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = RESULTS_DIR / "exp_6_benchmark_violations.png"
    plt.savefig(plot_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {plot_path}")

    results = {
        "experiment": "exp_6",
        "M6": m6_results,
        "M7": m7_results,
        "comparison": {
            "M6_better_floor": bool(m6_results["mean_floor_viol_freq"] < m7_results["mean_floor_viol_freq"]),
            "M6_better_calendar": bool(m6_results["mean_calendar_viol_freq"] < m7_results["mean_calendar_viol_freq"]),
        },
    }

    out_path = RESULTS_DIR / "exp_6_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")
    return results


if __name__ == "__main__":
    run_exp6()
