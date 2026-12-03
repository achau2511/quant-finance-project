"""
portfolio.py - step 4 of the project: turn expected returns + a risk model into portfolio weights.

    import portfolio
    w, info = portfolio.optimize(alpha, risk, bench_w, current_w, sectors, liquidity)

The problem solved each month (all in ACTIVE weights a = w - w_bench, over benchmark members):

    maximise    alpha'a  -  lam * a' Sigma a  -  cost_aversion * sum_i kappa_i * |a_i - a0_i|
    subject to  sum(a) = 0                                   fully invested
                w_bench + a >= 0                             long-only
                |a_i| <= max_active                          no single big bet
                |sum of a over each sector| <= sector_limit  no big sector bets
                w_i * AUM <= liq_days_adv * ADV_i            can exit a position in a few days
                (unless that is below the benchmark weight: we are never forced under benchmark)

  - alpha is the annual expected ACTIVE return per stock (from the alpha model).
  - Sigma is the annual covariance (from the risk model).
  - kappa_i is the one-way trading cost per unit traded, from the supplied cost model
    (half-spread + square-root impact), re-linearised at the trade sizes of the previous pass.
  - lam (risk aversion) is NOT a fixed setting: it is searched each month so that the
    predicted tracking error sqrt(a' Sigma a) is about TE_TARGET (5%).

Why no QP library: the engine only needs numpy/pandas and the sealed test must install
everything with pip. The problem is small (~500 names), so a hand-written solver is enough:
accelerated projected gradient (FISTA), where the projection onto the constraints
(+ the |trade| cost term) is solved exactly by bisection. See _prox().

The risk model can be given as either
  - a pandas DataFrame covariance matrix (members x members, annual), or
  - a FactorRisk(B, F, D): Sigma = B F B' + diag(D), annual (faster, and what a statistical
    or fundamental factor model produces).
"""
import os
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------------------------------
# Settings. Every one of these is a decision we must defend on the slides. Every configuration
# tried is in portfolio_tuning_log.csv (research period 2001-2014 only; validation untouched).
# ------------------------------------------------------------------------------------------
SETTINGS = {
    "te_target": 0.05,        # annual predicted tracking error the mandate asks for
    "max_active": 0.03,       # |w - w_bench| <= 3% per stock (2% often cannot reach 5% TE long-only)
    "sector_limit": 0.05,     # |active sector weight| <= 5%: our signals are not sector-timing calls
    "liq_days_adv": 1.0,      # hold at most 1 day of ADV: ~5 days to exit at 20% participation
    # Cost aversion: 1 = charge trades at the cost model's estimate; >1 = trade less. Chosen = 8 on
    # 2001-2014 only (portfolio_tuning_log.csv). Why above 1: the penalty weighs ONE month of
    # forecast alpha against a cost paid once, but the forecasts are about 2x too big (expected vs
    # realised alpha) and a position is held for many months, so cost 1 over-trades (161% turnover,
    # 1.7%/yr cost). At 8: 48% turnover, 0.5%/yr cost, realised TE 5.0%, the most names (~180).
    "cost_aversion": 8.0,
    # Optional hard cap on one-way turnover per month. Not used: blending part-way to the target
    # breaks the risk control (predicted 3.9% vs realised 5.1% TE at a 5% cap); the cost penalty
    # controls turnover inside the optimisation instead.
    "max_turnover": None,
    "aum": 1e9,               # fund size in dollars (costs and liquidity limits depend on it)
}


# ------------------------------------------------------------------------------------------
# Risk model wrappers
# ------------------------------------------------------------------------------------------

class FactorRisk:
    """Sigma = B F B' + diag(D). B: DataFrame (names x K), F: (K x K), D: Series (names),
    all in annual units."""

    def __init__(self, B, F, D):
        self.names = pd.Index(B.index)
        self.B = np.asarray(B, dtype=float)
        self.F = np.asarray(F, dtype=float)
        self.D = np.asarray(pd.Series(D).reindex(self.names), dtype=float)

    def subset(self, names):
        """Restrict to `names`. Names the model does not know get no factor exposure and the
        median specific variance (a conservative default for e.g. new benchmark members)."""
        B = pd.DataFrame(self.B, index=self.names).reindex(names).fillna(0.0)
        D = pd.Series(self.D, index=self.names).reindex(names)
        D = D.fillna(np.nanmedian(self.D))
        return FactorRisk(B, self.F, D)

    def matvec(self, x):
        return self.B @ (self.F @ (self.B.T @ x)) + self.D * x

    def solve(self, x):
        """Sigma^-1 x by the Woodbury identity (cheap for few factors)."""
        Dinv = 1.0 / self.D
        BtDinv = self.B.T * Dinv
        inner = np.linalg.inv(self.F) + BtDinv @ self.B
        return Dinv * x - Dinv * (self.B @ np.linalg.solve(inner, BtDinv @ x))

    def matrix(self):
        return self.B @ self.F @ self.B.T + np.diag(self.D)


class MatrixRisk:
    """Wraps a full covariance DataFrame (annual units)."""

    def __init__(self, cov):
        self.cov = cov

    def subset(self, names):
        c = self.cov.reindex(index=names, columns=names)
        diag = pd.Series(np.diag(self.cov.values), index=self.cov.index)
        missing = c.index[c.isna().all(axis=1)]
        c = c.fillna(0.0)
        for n in missing:
            c.loc[n, n] = diag.median()
        out = MatrixRisk(c)
        out.S = c.values
        return out

    def matvec(self, x):
        return self.S @ x

    def solve(self, x):
        return np.linalg.solve(self.S, x)

    def matrix(self):
        return self.S


def as_risk(risk):
    if isinstance(risk, (FactorRisk, MatrixRisk)):
        return risk
    if isinstance(risk, pd.DataFrame):
        return MatrixRisk(risk)
    raise TypeError("risk must be a FactorRisk or a covariance DataFrame")


# ------------------------------------------------------------------------------------------
# Trading costs (same model and inputs as the engine)
# ------------------------------------------------------------------------------------------

_COST_MODEL = None


def cost_model():
    global _COST_MODEL
    if _COST_MODEL is None:
        spec = importlib.util.spec_from_file_location("cost_model", os.path.join(HERE, "data", "cost_model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _COST_MODEL = mod
    return _COST_MODEL


def cost_inputs(data, date, names):
    """ADV ($m), market cap ($m) and daily vol for `names` at `date`, filled exactly as the
    engine fills them (missing -> cross-sectional median)."""
    liq = data["liquidity"]
    adv = liq.loc[liq["date"] == date].set_index("company_id")["adv_usd_m"].reindex(names)
    mc = data["market_cap"]
    cap = mc.loc[mc["date"] == date].set_index("company_id")["market_cap"].reindex(names)
    r = data["returns"]
    r = r.loc[r["date"] > date - pd.DateOffset(months=13)]
    R = r.pivot(index="date", columns="company_id", values="ret").sort_index().iloc[-12:]
    vol = (R.std() / np.sqrt(21)).where(R.count() >= 6)
    vol_all_median = vol.median()
    vol = vol.reindex(names)
    return pd.DataFrame({
        "adv": adv.fillna(adv.median()),
        "mcap": cap.fillna(cap.median()),
        "daily_vol": vol.fillna(vol_all_median),
    })


def cost_per_unit(trade_frac, ci, year, aum):
    """One-way cost as a fraction of the amount traded, for trades of size trade_frac * aum."""
    bp = cost_model().one_way_cost_bp(np.abs(trade_frac) * aum, ci["adv"].values,
                                      ci["daily_vol"].values, ci["mcap"].values, year)
    return bp / 1e4


def trade_cost(trade_frac, ci, year, aum):
    """Total cost (fraction of AUM) of trading `trade_frac` (array aligned with ci)."""
    return float(np.sum(np.abs(trade_frac) * cost_per_unit(trade_frac, ci, year, aum)))


# ------------------------------------------------------------------------------------------
# The solver
# ------------------------------------------------------------------------------------------

def _bisect(fun, lo, hi, n_iter=60):
    """Vectorised bisection: fun is non-increasing; finds x with fun(x) = 0 in [lo, hi]."""
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f = fun(mid)
        lo = np.where(f > 0, mid, lo)
        hi = np.where(f > 0, hi, mid)
    return 0.5 * (lo + hi)


def _prox(y, a0, pen, lo, hi, sec, n_sec, sec_lim):
    """argmin_a  0.5*||a - y||^2 + sum_i pen_i*|a_i - a0_i|
       s.t.      lo <= a <= hi,  sum(a) = 0,  |sector sums| <= sec_lim.

    With multipliers tau_i = nu + mu_sector(i), each coordinate has the closed form
        a_i(tau) = clip(a0_i + soft_threshold(y_i - tau_i - a0_i, pen_i), lo_i, hi_i),
    which is non-increasing in tau. A sector whose sum at the common shift nu is within
    its limit has mu = 0; one outside is held exactly at the limit. So the total is
    sum_s clip(g_s(nu), -lim, lim), which we bisect on nu; then each capped sector gets its own
    shift by a second (vectorised) bisection."""

    def coords(tau):
        z = y - tau - a0
        z = np.sign(z) * np.maximum(np.abs(z) - pen, 0.0)
        return np.clip(a0 + z, lo, hi)

    def sector_sums(tau):
        return np.bincount(sec, weights=coords(tau), minlength=n_sec)

    span = np.abs(y).max() + np.abs(a0).max() + pen.max() + np.abs(lo).max() + np.abs(hi).max() + 1.0
    if sec_lim is None:
        nu = _bisect(lambda v: coords(v).sum(), -span, span)
        return coords(nu)

    nu = _bisect(lambda v: np.clip(sector_sums(v), -sec_lim, sec_lim).sum(), -span, span)
    g = sector_sums(nu)
    target = np.clip(g, -sec_lim, sec_lim)
    capped = np.abs(g - target) > 1e-15
    tau_s = np.full(n_sec, float(nu))
    if capped.any():
        def f(t_s):
            return sector_sums(t_s[sec]) - target
        lo_s = np.full(n_sec, -span)
        hi_s = np.full(n_sec, span)
        solved = _bisect(f, lo_s, hi_s)
        tau_s = np.where(capped, solved, tau_s)
    return coords(tau_s[sec])


def _fista(grad, L, a_start, a0, kappa_pen, lo, hi, sec, n_sec, sec_lim, n_iter=500, tol=1e-9):
    """Accelerated proximal gradient (FISTA with adaptive restart) on the smooth part, using
    the constrained prox above."""
    step = 1.0 / L
    a = a_start.copy()
    v = a.copy()
    t = 1.0
    for _ in range(n_iter):
        a_new = _prox(v - step * grad(v), a0, step * kappa_pen, lo, hi, sec, n_sec, sec_lim)
        if np.max(np.abs(a_new - a)) < tol:
            a = a_new
            break
        if (v - a_new) @ (a_new - a) > 0:        # momentum is pointing uphill: restart it
            t = 1.0
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        v = a_new + ((t - 1) / t_new) * (a_new - a)
        a, t = a_new, t_new
    return a


def _largest_eig(risk, n, n_iter=100):
    """Largest eigenvalue of Sigma on the subspace sum(x) = 0. Every active-weight vector the
    solver visits lies there, so this is the curvature that matters; it is much smaller than
    Sigma's own largest eigenvalue because the market factor mostly cancels out."""
    x = np.random.default_rng(0).standard_normal(n)
    for _ in range(n_iter):
        x -= x.mean()
        x = risk.matvec(x)
        x -= x.mean()
        x /= np.linalg.norm(x)
    return float(x @ risk.matvec(x)) * 1.01


def optimize(alpha, risk, bench_w, current_w, sectors, cost_info, year, settings=None):
    """Build the portfolio for one month.

    alpha     : Series, annual expected active return per company (members not in it get 0)
    risk      : FactorRisk or covariance DataFrame (annual)
    bench_w   : Series, benchmark weights at this month-end (defines the universe)
    current_w : Series, weights held going into this month-end (after drift)
    sectors   : Series, sector of each company
    cost_info : DataFrame from cost_inputs(), indexed by company
    year      : calendar year (spreads depend on it)

    Returns (weights Series summing to 1 over benchmark members, info dict of diagnostics)."""
    s = dict(SETTINGS)
    s.update(settings or {})
    aum = s["aum"]

    names = bench_w.index
    n = len(names)
    wb = bench_w.values.astype(float)
    alpha_v = pd.Series(alpha).reindex(names).fillna(0.0).values
    R = as_risk(risk).subset(names)
    ci = cost_info.reindex(names)

    w0 = current_w.reindex(names).fillna(0.0).values
    a0 = w0 - wb

    # ---- bounds on active weights
    hi = np.full(n, s["max_active"])
    lo = np.maximum(-wb, -s["max_active"])
    if s["liq_days_adv"] is not None:
        liq_cap = s["liq_days_adv"] * ci["adv"].values * 1e6 / aum      # max total weight
        hi = np.minimum(hi, np.maximum(liq_cap - wb, 0.0))             # never forced under benchmark
    # ---- sectors
    sec_names = pd.Series(sectors).reindex(names).fillna("Unknown")
    sec_codes, sec_labels = pd.factorize(sec_names)
    n_sec = len(sec_labels)
    sec_lim = s["sector_limit"]

    # ---- monthly units for the objective: alpha/12, Sigma/12, costs paid once
    alpha_m = alpha_v / 12.0
    lam_max_eig = _largest_eig(R, n) / 12.0

    # starting risk aversion from the unconstrained solution a* = Sigma^-1 alpha / (2 lam)
    ia = R.solve(alpha_v)
    ir_unc = np.sqrt(max(alpha_v @ ia, 1e-12))   # annual unconstrained IR
    lam = ir_unc / (2 * s["te_target"])          # same in the monthly units used below
    lam = max(lam, 1e-6)

    state = {"a": np.clip(a0, lo, hi)}             # warm start from the current portfolio

    def solve(lam, pen):
        def grad(x):
            return -alpha_m + 2 * lam * R.matvec(x) / 12.0
        a = _fista(grad, 2 * lam * lam_max_eig, state["a"], a0, pen, lo, hi, sec_codes, n_sec, sec_lim)
        state["a"] = a
        return a, float(np.sqrt(max(a @ R.matvec(a), 0.0)))

    # costs: linearise at 0.25% trades, solve once, then re-linearise at the trades it wants
    # and keep that fixed for the search (so predicted TE is a clean function of lam)
    pen = s["cost_aversion"] * cost_per_unit(np.full(n, 0.0025), ci, year, aum)
    a, te = solve(lam, pen)
    pen = s["cost_aversion"] * cost_per_unit(np.maximum(np.abs(a - a0), 1e-4), ci, year, aum)

    # search lam so predicted TE ~ target. TE falls as lam rises. Step geometrically until the
    # target is bracketed, then bisect on log(lam). If lowering lam stops raising TE, the
    # constraints are binding and the target cannot be reached: keep the most aggressive one.
    target, tol = s["te_target"], 0.02
    lam_lo, lam_hi = None, None                    # lam_lo gives TE above target, lam_hi below
    history = []
    best = None
    for _ in range(16):
        a, te = solve(lam, pen)
        history.append((lam, te))
        if best is None or abs(te - target) < abs(best[1] - target):
            best = (a.copy(), te, lam)
        if abs(te - target) / target < tol:
            break
        if te > target:
            lam_lo = lam
        else:
            if lam_hi is not None and lam_lo is None and te < history[-2][1] * 1.01:
                break                              # halving lam barely moved TE: constraints cap it
            lam_hi = lam
        if lam_lo is not None and lam_hi is not None:
            lam = np.sqrt(lam_lo * lam_hi)
        elif te > target:
            lam *= float(min((te / target) ** 2, 20.0))
        else:
            lam *= float(np.clip((te / target) ** 2, 0.05, 0.5)) if te > 0 else 0.05
    a, te, lam = best

    w = np.maximum(wb + a, 0.0)
    w = pd.Series(w / w.sum(), index=names)

    # ---- optional hard turnover cap: move only part of the way from current to target
    turnover_scale = 1.0
    if s["max_turnover"] is not None:
        w_cur = current_w.reindex(names).fillna(0.0)
        w_cur = w_cur / w_cur.sum() if w_cur.sum() > 0 else pd.Series(wb, index=names)
        sold_outside = current_w.drop(names, errors="ignore").clip(lower=0).sum()
        to = 0.5 * ((w - w_cur).abs().sum()) + sold_outside
        if to > s["max_turnover"]:
            turnover_scale = max(s["max_turnover"] - sold_outside, 0.0) / max(to - sold_outside, 1e-12)
            turnover_scale = min(turnover_scale, 1.0)
            w = w_cur + turnover_scale * (w - w_cur)
            w = w.clip(lower=0)
            w = w / w.sum()

    info = diagnostics(w, bench_w, current_w, alpha_v, R, ci, year, aum)
    info.update({"lambda": lam, "solver_passes": len(history), "unconstrained_ir": ir_unc,
                 "te_target_reached": abs(te - target) / target < tol or te > target,
                 "turnover_scale": turnover_scale})
    return w, info


# ------------------------------------------------------------------------------------------
# Diagnostics: what the slides need from stage 4
# ------------------------------------------------------------------------------------------

def diagnostics(w, bench_w, current_w, alpha_v, R, ci, year, aum):
    names = bench_w.index
    a = w.reindex(names).fillna(0.0).values - bench_w.values
    wanted = R.solve(alpha_v)                      # active weights the forecasts ask for (direction)
    tc = float(np.corrcoef(a, wanted)[0, 1]) if np.std(a) > 0 and np.std(wanted) > 0 else np.nan
    trade_members = w.reindex(names).fillna(0.0).values - current_w.reindex(names).fillna(0.0).values
    sold_outside = current_w.drop(names, errors="ignore").clip(lower=0)
    return {
        "predicted_te": float(np.sqrt(max(a @ R.matvec(a), 0.0))),
        "expected_alpha": float(alpha_v @ a),                    # annual, before costs
        "transfer_coefficient": tc,
        "active_share": 0.5 * float(np.abs(a).sum()),
        "n_holdings": int((w > 1e-6).sum()),
        "turnover": 0.5 * float(np.abs(trade_members).sum() + sold_outside.sum()),
        "est_cost": trade_cost(trade_members, ci, year, aum),   # members only, fraction of AUM
        "max_active_weight": float(np.abs(a).max()),
    }
