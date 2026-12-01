# Risk model: how to use it in the optimiser

`risk_model.py` gives you, at any rebalance date, the covariance matrix of the benchmark members' returns,
estimated from past data only. It is a PCA statistical factor model (the HW5 approach, extended to ~500 names
with changing membership), with an optional **alpha factor** (see section 3). Building it takes about 0.03 s
per month, so 60 months add under 2 s to the sealed-test run.

## 1. Quick start, inside `build_portfolio`

```python
import risk_model

def build_portfolio(data, date, current_weights):
    bench = data["benchmark"]
    w_b = bench.loc[bench["date"] == date].set_index("company_id")["weight"]

    score = ...                                   # the alpha model's score at `date` (Series by company_id)
    rm = risk_model.build(data, date, alpha_score=score)

    Sigma = rm.cov()                              # DataFrame, members x members, MONTHLY covariance
    # ... optimise w (index = w_b.index) ...
    te = rm.tracking_error(w - w_b)               # predicted TE, ANNUALISED (0.05 = 5% a year)
    return w
```

`data` is exactly what `build_portfolio` receives (already cut off at `date`), so nothing from the future can get in.

## 2. What you get, and the units

| Call | Returns | Units |
|---|---|---|
| `rm.cov()` | DataFrame, index = columns = `rm.names` (the benchmark members at `date`) | **monthly** return covariance |
| `rm.B` | DataFrame, company x factor (`PC1..PCk`, plus `ALPHA` if you passed a score) | exposures |
| `rm.F` | ndarray, factor x factor | monthly factor covariance |
| `rm.D` | Series, company | monthly specific variance |
| `rm.tracking_error(a)` | float | **annualised** TE of active weights `a` |
| `rm.decompose(a)` | dict: `factor_var`, `specific_var` (monthly), `factor_share`, `risk_ann`, plus `alpha_factor_var` with a score | |

- `rm.names` equals the benchmark members at `date`, in the same order as `rm.B`, `rm.D` and `rm.cov()`.
  Line your weight vector up with `w.reindex(rm.names, fill_value=0)`.
- Passing weights on a company outside the members raises `ValueError` (the engine would reject them anyway).
- Σ = B F Bᵀ + diag(D) is positive definite (checked at sample dates), with no NaNs.

### Using it in the optimisation

For a **5% annual TE target**, the constraint in monthly units is `aᵀ Σ a ≤ 0.05² / 12`, where `a = w - w_b`.

Using the factor form is faster and numerically nicer than the full 500x500 matrix:

```
aᵀ Σ a = (Bᵀa)ᵀ F (Bᵀa) + Σᵢ Dᵢ aᵢ²
```

For example, with cvxpy (just an illustration, use any solver you like):

```python
import cvxpy as cp, numpy as np
names = rm.names
wb = w_b.reindex(names).values
B, F, D = rm.B.values, rm.F, rm.D.values
L = np.linalg.cholesky(F + 1e-12 * np.eye(len(F)))
w = cp.Variable(len(names))
a = w - wb
risk = cp.sum_squares(L.T @ (B.T @ a)) + cp.sum(cp.multiply(D, cp.square(a)))
prob = cp.Problem(cp.Maximize(alpha_vec @ a), [cp.sum(w) == 1, w >= 0, risk <= 0.05**2 / 12, ...])
```

## 3. Pass the alpha score, and pass the same one you optimise on

**Please always pass `alpha_score`, and use exactly the score your objective maximises.**

Why: the PCA factors do not see the direction our alpha bets on. An optimiser then thinks that bet is
diversifiable specific risk and leans on it hard. In research-period tests (2001–2014), an optimised portfolio
built to 5% predicted TE:

| model | realised TE | bias (1 = right) |
|---|---|---|
| PCA only | 12–16% | 2.5–3.2 |
| PCA + alpha factor | 5.7–7.6% | 1.15–1.5 |

The alpha factor takes the score, standardises it across members (missing → 0, capped at ±3), and estimates
its risk from past residual returns. Scale doesn't matter (z-score or α in % both work); **the direction does**.
If you optimise on α = IC × vol × score, pass α or the score itself, but never a different signal mix.

Even with the alpha factor, a very aggressive (unconstrained) optimiser still realises a bit above target.
Your long-only and position limits should close most of that gap; the backtest's realised TE is the final check.

## 4. One note

**Don't hard-code `k` or `window`.** Call `risk_model.build(data, date, alpha_score=...)` with the defaults.
`K` and `WINDOW` at the top of `risk_model.py` are still placeholders (5 and 60). I will set them once the
real alpha score exists and the grid is re-run, and your code will pick them up automatically.

Once `strategy.py` runs, I'll do the predicted-vs-realised TE check on its actual holdings myself
(by wrapping `build_portfolio`), so you don't need to log anything extra.

## 5. Reproducing the checks

```bash
python risk_research.py --check                              # look-ahead, HW5 match, positive definite
python risk_research.py                                      # full K x window grid, research period
python risk_research.py --alpha --ks 5 10 --windows 60 120   # with the alpha factor
```

Results: `risk_summary*.csv`, `risk_monthly*.csv`, `risk_scree*.csv`; every configuration tried is logged in `risk_log.csv`.
The validation period (2015–2020) has **not** been looked at yet. It is run once, at the end, with `--validation`.
