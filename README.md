# QCA — High-Precision Reproduction of Theoretical Geometry Certificates

Reproducible numerical experiments validating the geometric theory of arbitrage-free
implied-volatility surfaces, including:

- **Exp 1** Proposition 3.3(ii) nonconvexity certificate with 50-digit arithmetic
- **Exp 2** SPX surface construction, arbitrage audit, and KL/operator PCA
- **Exp 3** Boundary behaviour: unconstrained (M1) vs tangent-projected (M2) KL dynamics
- **Exp 4** Exactly feasible price-coordinate projected dynamics (M3)
- **Exp 5** Low-dimensional parametric manifold dynamics: SSVI (M4) and eSSVI (M5)
- **Exp 6** External benchmark models: Neural-SDE (M6) and generative simulator (M7)
- **Exp 7** Path-memory fading-signature generator (M8) vs ablation M8(0)
- **Exp 8** Conditional normalizing flow M9 vs Gaussian benchmark G_a (H7)
- **Exp 9** Functional vega hedging vs bucket regression (H4)

## Repository layout

```
data/        – data loading (Massive API) + synthetic surface generators
src/         – core modules (geometry, certificate, KL, models, hedging)
exp/         – runnable experiment scripts (exp_1.py … exp_9.py)
tests/       – pytest unit + integration tests (159 tests)
results/     – saved plots, JSON metrics, and RESULTS.md
```

## Quick start

```bash
pip install -r requirements.txt   # or: all dependencies pre-installed
pytest                             # 159 tests in ~7 s
python exp/exp_1.py                # run any individual experiment
```

## Results summary

See [`results/RESULTS.md`](results/RESULTS.md) for full metrics tables and hypothesis outcomes.

Key results at a glance:

| Hypothesis | Result |
|---|---|
| H3 — 5 KL modes explain ≥ 90 % | ✗ Need q = 10 (66 % at q = 5) |
| H4 — Field hedge ≥ 10 % var reduction | ✓ ~15× reduction across all books |
| H5 — SSVI/eSSVI leave autocorrelated residuals | ✓ Ljung-Box p < 10⁻⁴⁴ |
| H6 — M8 ≥ 5 % RMSE gain over M8(0) | ✗ Negligible on synthetic data |
| H7 — M9 log-score beats Gaussian G_a | ✓ Mean diff +6.2 M nats |

## Requirements

Python 3.12+, numpy, scipy, pandas, matplotlib, mpmath, sympy, cvxpy, statsmodels.
