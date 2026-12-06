# Risk model: how to use it in the optimiser

`risk_model.py` gives you, at any rebalance date, the covariance matrix of the benchmark members' returns,
estimated from past data only. It is a PCA statistical factor model (the HW5 approach, extended to ~500 names
with changing membership), with an optional **alpha factor** (see section 3). Building it takes about 0.03 s
per month, so 60 months add under 2 s to the sealed-test run.

## 1. Quick start, inside `build_portfolio`

```python
import alpha
import risk_model

def build_portfolio(data, date, current_weights):
    bench = data["benchmark"]
    w_b = bench.loc[bench["date"] == date].set_index("company_id")["weight"]

    a_vec = alpha.alpha(data, date)               # Justin's alpha: IC x vol x score, monthly units
    rm = risk_model.build(data, date, alpha_score=a_vec)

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
| PCA + alpha factor (`alpha.alpha`), final K = 5, window = 120 | 5.65% | 1.13 |

The alpha factor takes what you pass, standardises it across members (missing → 0, capped at ±3), and
estimates its risk from past residual returns. Scale doesn't matter; **the direction does**.
So pass `alpha.alpha(data, date)`, **not** `alpha.score(...)`: α = IC × vol × score multiplies each stock by
its own volatility, so it points in a different direction from the score (correlation about 0.9).

Even with the alpha factor, a very aggressive (unconstrained) optimiser still realises a bit above target.
Your long-only and position limits should close most of that gap; the backtest's realised TE is the final check.

## 4. One note

**Don't hard-code `k` or `window`.** Call `risk_model.build(data, date, alpha_score=...)` with the defaults.
They are now final: `K = 5` factors, `WINDOW = 120` months, chosen on the research period with Justin's
alpha (`python risk_research.py --alpha --ks 3 5 10 20 --windows 36 60 120`, results in `risk_summary_alpha.csv`).

## 4b. Does it work on the strategy's own holdings?

Yes. `predicted_te` (logged by `strategy.py` every month) against the realised active return of the final
$1bn backtest (`python risk_research.py --strategy`):

| period | months | predicted TE | realised TE | bias (1 = right) | rough 95% band |
|---|---|---|---|---|---|
| research 2001–2014 | 168 | 4.70% | 4.93% | 1.05 | 0.89–1.11 |
| validation 2015–2020 | 72 | 4.92% | 4.91% | 1.01 | 0.83–1.17 |
| 2001–2020 | 240 | 4.77% | 4.95% | 1.04 | 0.91–1.09 |

Realised TE is before costs (after costs it is 0.01–0.02 points higher). In both periods the bias is inside
its band, including 2015–2020, which the model never saw; 4.2% of months had a surprise beyond 2 predicted
standard deviations (about 4.6% expected).

**But the average hides two errors that offset each other** (`risk_strategy_te.png`, year by year from
`risk_strategy_te_monthly.csv`). Predicted TE stays near 5% every month, while realised TE swings:
- most calm years are **over-predicted** (bias 0.4–0.9, e.g. 2005: 4.9% predicted, 1.9% realised);
- the 2009 momentum crash is badly **under-predicted** (4.8% predicted, 12.4% realised; March 2009 was a
  −6 standard deviation month), and so is 2015 (4.6% vs 6.2%).

Leaving out January 2009 to June 2010, the bias is 0.89: the model is mildly conservative most of the time
and too slow in a crisis. The 120-month window makes it react slowly to changes in volatility.

Realised TE after costs over any 5 years (rolling 60 months) ran from 3.1% to 7.0%, and only 15% of those
windows fell within 4.5–5.5%. That is why the sealed-test TE forecast is about 5% with a range of 3.5–6.5%.

## 5. Reproducing the checks

```bash
python risk_research.py --check                              # look-ahead, HW5 match, positive definite
python risk_research.py                                      # full K x window grid, research period
python risk_research.py --alpha --ks 3 5 10 20 --windows 36 60 120   # choice of K and window
python risk_research.py --strategy                           # the strategy's own predicted vs realised TE (seconds)
```

Results: `risk_summary*.csv`, `risk_monthly*.csv`, `risk_scree*.csv`; every configuration tried is logged in `risk_log.csv`.
`--strategy` writes `risk_strategy_te.csv`, `risk_strategy_te_monthly.csv` and, if matplotlib is installed,
`risk_strategy_te.png`.
K and window were chosen on 2001–2014 only. The 2015–2020 figures in section 4b come from the team's one-time
final backtest; nothing was re-tuned after seeing them.
