# Project: SVI Geometry, Certificate, Boundary & KL Truncation

---

## Experiment 1 — SVI Butterfly Geometry & Certificate

### Modules

```
src/
├── geometry/total_variance.py   – butterfly_g, derivatives, SVI/SSVI formulas
├── certificate/prop_3_3.py      – mpmath interval arithmetic certificate
├── boundary/half_law.py         – Gaussian shock boundary layer diagnostics
└── kl/truncation.py             – KL covariance operator & truncation error
exp/exp_1.py                     – Runner: 4 parts + 4 PNG plots
tests/test_exp_1.py              – 12 pytest tests (all pass in ~0.5 s)
results/exp_1_*.png              – geometry, certificate, boundary, kl_spectrum
```

### SVI / SSVI formulas

```
w(k) = θ/2 · (1 + ρ·φ·k + √((φk+ρ)² + 1−ρ²))
w_k  = θ/2 · (ρ·φ + φ·(φk+ρ)/R)          R = √((φk+ρ)²+1−ρ²)
w_kk = θ·φ²·(1−ρ²) / (2·R³)
```

### Butterfly g (Durrleman condition)

```
g = (1 − k·w_k/(2w))² − (w_k²/4)·(1/w + 1/4) + w_kk/2
```

Violations (g < 0) ↔ butterfly arbitrage.  
Default safe parameters: θ=0.2, ρ=−0.7, φ=1.5 → g > 0 everywhere.  
**Violation parameters**: θ=0.2, **ρ=0.7**, **φ=8.0** → violations in k ∈ [0.046, 1.904], including k=1.75010 (g≈−0.011).

### mpmath interval arithmetic (certificate)

Key lesson: **`mpmath.sqrt(mpi_value)` raises `ValueError`** in current mpmath.  
Use `mpi_value ** 0.5` instead — this works correctly with outward rounding.  
Also: **never mix `mpmath.mpf` with `mpi`** — convert all scalars to `mpi` first:
```python
th = mpmath.mpi(theta); r = mpmath.mpi(rho); ph = mpmath.mpi(phi)
R = ((ph * k_iv + r) ** 2 + 1 - r ** 2) ** 0.5   # ✓
# NOT: R = mpmath.sqrt(...)                         # ✗
```

### Test violation parameters

`test_certificate_violating_point` and `test_expanded_search_finds_violations` both use `THETA_VIO=0.2, RHO_VIO=0.7, PHI_VIO=8.0` (defined alongside the default `THETA/RHO/PHI` constants at the top of the test file).

### Exp 1 output summary

- Geometry (θ=0.2, ρ=−0.7, φ=1.5): min g = 0.334 (no violations) ✓  
- Certificate (θ=0.2, ρ=0.7, φ=8.0): violation at k≈1.25, g≈−0.061 ✓  
- Expanded search: 465 violations in (−2,2) ✓  
- KL truncation: q=10 explains 99.3% variance; empirical ≈ theoretical within 5% ✓

---

# Project: Experiment 2 — Implied-Volatility Surface Analysis

## Repository Layout

```
project/
├── data/
│   ├── __init__.py
│   ├── synthetic_surfaces.py  – SSVI surface generation + noise
│   └── fetch_spx.py           – Polygon.io SPX fetch (falls back to synthetic)
├── src/
│   └── surface/
│       ├── __init__.py
│       ├── grid.py             – Sparse derivative operators, Sobolev H2 matrix
│       ├── bs_inversion.py     – BS call ↔ total-variance conversion
│       ├── arbitrage_audit.py  – Butterfly / calendar / floor margins
│       ├── pipeline.py         – Pipeline A (Fengler RBF), Pipeline B (Cohen CVXPY)
│       └── kl_pca.py           – KL-PCA on surface increments, H3 hypothesis
├── exp/
│   └── exp_2.py               – Full experiment runner
├── tests/
│   └── test_exp_2.py          – 38 unit tests (all passing)
├── results/                   – JSON + PNG outputs from exp_2.py
├── conftest.py                – excludes src/data/exp from pytest collection
└── pytest.ini                 – testpaths = tests
```

## Key Design Decisions

### SSVI formula
`w(k,τ) = θ/2 · (1 + ρ·φ·k + √((φk+ρ)² + 1−ρ²))`  
θ(τ) = θ₀·√τ, φ(τ) = φ₀/√(√τ + ε)

### BS inversion (bs_inversion.py)
- Call price: `C = N(d⁺) − exp(k)·N(d⁻)` with `d⁺ = −k/√w + √w/2`
- Inversion via `scipy.optimize.brentq` on [1e-8, 20]
- **roundtrip_check masks cells with time value < tv_floor=1e-6** — both
  deep OTM (c≈0) and deep ITM (c≈intrinsic) have near-zero time value
  and are numerically ill-conditioned for inversion.

### Sobolev H2 matrix
`M = I + Dₖᵀ Dₖ + Dₖₖᵀ Dₖₖ + D_τᵀ D_τ`  
Flat index convention: row-major, `flat[i,j] = i*n_tau + j`.

### Derivative operators
Central differences interior, one-sided at boundaries.  D_kk is zero on boundary rows.

### Arbitrage audit
- Butterfly margin: Durrleman condition `g = (1 − k·w_k/(2w))² − (w_k²/4)(1/w+1/4) + w_kk/2`
- Calendar margin: `w_tau ≥ 0`
- ess_inf_g computed as 5th percentile of the butterfly margin grid.

### Pipeline A (Fengler)
RBFInterpolator (thin-plate spline) + monotonicity repair via cummax of w in τ.
Pipeline A does NOT enforce butterfly non-arbitrage, so butterfly violations are expected.

### Pipeline B (Cohen)
CVXPY projection: min ‖W − W_init‖_F² s.t. W≥1e-4, calendar, convexity in k.
Uses CLARABEL solver (falls back to SCS). Warm-started from Pipeline A output.

### KL-PCA
Standard L2 covariance of first-differences; `scipy.linalg.eigh` with `subset_by_index`
for the top-k eigenpairs. Eigenvalues clipped to non-negative.

### H3 hypothesis
H3: q★=5 components explain ≥ 90 % variance.
For Pipeline-A reconstructed surfaces (41×21 grid, 100 days):
- 5 components → 54 % variance explained
- 15 components → 90 % (H3 at q★=15 accepted)
H3 at q★=5 is REJECTED due to noise introduced by the RBF pipeline.

## Pytest Gotcha
`test_h3_hypothesis` in `kl_pca.py` starts with `test_`; pytest will try to collect
it as a test if the file is in the collection path.
**Fix**: `pytest.ini` sets `testpaths = tests`, and test file imports the function
with a non-test alias: `from src.surface.kl_pca import test_h3_hypothesis as evaluate_h3`.

## Running

```bash
# Install deps
pip install scipy cvxpy

# Tests (38 tests, ~3 s)
python -m pytest tests/test_exp_2.py -v

# Full experiment (~5 min)
python exp/exp_2.py
```

## Results (exp_2_results.json)
- Grid: 41 k-strikes × 21 maturities = 861 points
- 500 synthetic days (SSVI AR(1) params, calm regime)
- Pipeline A panel: 100 days; Pipeline B demo: 5 days
- Audit (Pipeline A): 0 calendar violations, ~306 butterfly violations/day
- KL top-5 eigenvalues: [0.136, 0.100, 0.094, 0.079, 0.059]
- H3 (q★=5, threshold=90%): REJECTED — 54.2 % explained; need q=15 for 90%

---

# Experiments 3, 4, 5 — Forecasting Models M1–M5

## Repository additions

```
src/models/
├── __init__.py
├── m1_unconstrained.py     – M1UnconstrainedKL: KL-PCA one-step simulator
├── m2_projected.py         – M2TangentProjected: linearised CVXPY QP tangent projection
├── m3_price_projected.py   – M3PriceProjected: price-space CVXPY projection
└── m4_m5_ssvi.py           – M4SSVI, M5ESSVI, fit_ssvi_crosssection, test_h5_residual_autocorrelation

exp/exp_3.py   exp/exp_4.py   exp/exp_5.py
tests/test_exp_3.py  tests/test_exp_4.py  tests/test_exp_5.py
```

## Model interfaces (M1–M5)

All share:
```python
model.fit(surfaces_train)               # builds KL/SSVI parameters
model.generate_one_step(w_current,      # returns ndarray (n_scenarios, n_k, n_tau)
    delta=1.0, n_scenarios=100, seed=None)
model.compute_violation_stats(...)      # returns dict of TV-space violation rates
```

## M1 — Unconstrained KL

`fit()` computes:
1. Surface increments Δs = s[t+1] − s[t]
2. Sobolev-weighted covariance (or plain L2 if no sobolev_matrix)
3. `scipy.linalg.eigh(subset_by_index=[N−q, N−1])` → top-q eigenpairs

`generate_one_step()` samples ξ ~ N(0, Λ_q) in the q-dimensional KL space, then maps back: Δŝ = V_q ξ.

## M2 — Tangent Projected KL

Fréchet derivative of butterfly g = (1 − kw_k/(2w))² − (w_k²/4)(1/w+1/4) + w_kk/2:
```
Dg[w]h = 2A·k·wk·h/w² + wk²·h/(4w²)   (w-term)
        − k·A·hk/w − wk·(1/w+1/4)·hk/2  (wk-term)
        + hkk/2                            (wkk-term)
```
where A = 1 − k·wk/(2w).

CVXPY QP (per scenario): minimize ‖δ−δ̂‖² s.t. floor/calendar/butterfly linearised constraints.

**Important**: for the Fréchet derivative test, use h = 1e-6 (not 1e-4). The D_k amplification raises second-order Taylor error: ε_2 ≈ ∂²g/∂wk² · (h/dk)² / 2 ≈ 300 · (h/0.14)² / 2. With h=1e-4 this is ~7e-4; with h=1e-6 it's ~7e-10 (safely < 1e-6 tolerance).

## M3 — Price-space Projected KL

### Design
1. Generate raw KL increment in TV space (same as M1).
2. Convert w_new → call prices c via `surface_var_to_price`.
3. Project c onto price-admissible set (CVXPY QP, precompiled).
4. Convert c_proj → TV via `surface_price_to_var` (Brentq per grid point).

### Precompiled CVXPY (key performance pattern)
```python
# In fit(): compile once with parametric input
c_in  = cp.Parameter(N)
c_var = cp.Variable(N)
prob  = cp.Problem(cp.Minimize(0.5*cp.sum_squares(c_var - c_in)), constraints)
prob.solve(solver=cp.CLARABEL, verbose=False)   # compile step

# In generate_one_step(): update parameter and resolve
c_in.value = c_flat_scenario
prob.solve(solver=cp.CLARABEL, warm_start=True, verbose=False)
```

### Price-space constraints
- Floor: `c ≥ max(1 − exp(k), 0) + m_floor` (intrinsic + tiny buffer)
- Ceiling: `c ≤ 1` (forward-normalised call price ≤ 1)
- Calendar: `D_tau_mat @ c ≥ 0`  (n_k × (n_tau−1) rows)
- Butterfly: `L_k_mat @ c ≥ 0`  (n_tau × (n_k−2) rows, second-differences in k)

### Feasibility semantics
M3 enforces feasibility in **price space** — NOT in total-variance space.
Checking TV-space Durrleman butterfly on M3 scenarios will show violations
because (calendar-monotone call prices) ≢ (calendar-monotone total variance).
Always use `m3.check_price_feasibility(m3._last_price_scenarios)` for M3.

### Grid-size advice
Full 41×21 = 861-variable QP with 50 scenarios per day × 10 days =
500 CLARABEL solves + 430 K Brentq calls → times out at ~300s.
Use 41×7 (every 3rd tau point) → 287-variable QP → 20 scenarios × 8 days ≈ 50s.

## M4/M5 — SSVI parametric models

`fit_ssvi_crosssection(k_grid, w_obs, tau)` returns `{theta, rho, phi, mse}`.
Uses L-BFGS-B with `rho_raw = arctanh(rho)` to satisfy |ρ| < 1.

**Known SSVI non-uniqueness**: rho and phi are weakly identified — different
(θ,ρ,φ) triples can give identical surfaces. Test for surface reconstruction
accuracy (`max|w − w_fit| < 5e-3`), NOT for exact parameter recovery.

`test_h5_residual_autocorrelation(residuals_flat, lags=5, alpha=0.05)` in m4_m5_ssvi.py
starts with `test_` and is collected by pytest. **Import it with an alias** in test files:
```python
from src.models.m4_m5_ssvi import test_h5_residual_autocorrelation as h5_ljung_box
```

## Exp 3 results
- 300 days, 80/20 split, q=5; 500 scenarios (M1) / 100 (M2)
- Near-boundary: 6 days (bottom 10% ess_inf_g); Interior: 30 days (top 50%)
- With SSVI synthetic data: M1 and M2 both produce 0 violations
- H1 REJECTED (no boundary amplification); H2 REJECTED (M2 not needed)
- Reason: SSVI surfaces have large positive butterfly margins; KL steps too small to violate

## Exp 4 results (41×7 grid, 20 scenarios, 8 test days)
- M1 TV-infeasible rate: 0.000; M3 price-infeasible rate: 0.000
- M3 exact price-feasibility: True (projection is exact)
- SSVI surfaces remain deep in feasible set → both models valid

## Exp 5 results (100 days, 41×7 grid, q=5 KL on residuals)
- M4 RMSE ≈ 0.000613; M5 RMSE ≈ 0.000613 (M5 ≡ M4 for same rho per slice)
- H5 (Ljung-Box on AR(1) θ residuals): REJECTED — strong autocorrelation (p≈0)
  → SSVI parameters have serial dependence → need M4/M5 dynamics model
- KL on M4 residuals: q=5 explains 100% (residuals are very low-dimensional)
- M4 forecast: 7/7 tau slices satisfy no-butterfly condition

## Pytest conventions
- `pytest.ini` sets `testpaths = tests`; functions starting with `test_` in `src/`
  will be collected only if imported into a test file's namespace under a `test_` name.
- Always alias non-test helpers that start with `test_`.
- DEFAULT_K_GRID / DEFAULT_TAU_GRID defined in `data/synthetic_surfaces.py`.
