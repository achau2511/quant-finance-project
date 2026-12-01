"""
risk_research.py - choose the risk model's number of factors (K) and window, and check its
predicted tracking error against the tracking error that actually turned up.

    python risk_research.py --check                 # sanity + look-ahead checks only (fast)
    python risk_research.py                         # full grid on the RESEARCH period
    python risk_research.py --ks 5 --windows 60     # a smaller grid
    python risk_research.py --alpha --ks 10 --windows 120   # with the alpha factor
    python risk_research.py --validation --ks 5 --windows 60   # ONCE, at the end, final choice only
    python risk_research.py --practice practice_results.csv    # predicted vs realised TE of the real strategy

Every month t of the period, for every (window, K):
  - build the model from data up to t only (risk_model.fit),
  - form test active portfolios against the benchmark at t,
  - predict each one's monthly tracking error, and compare with its active return over month t+1.

Test portfolios (active weights = portfolio - benchmark):
  tilt_<signal>  benchmark tilted towards each of the team's five signals, w_b (1 + 0.5 z)
  tilt_combo     the same with the equal-weight average of the five z-scores (closest to the strategy)
  random         five random +/-0.4% bets on 50 random members each month (tests specific risk)
  optimised      a = Sigma^-1 (alpha - c), scaled to 5% predicted TE: an unconstrained optimiser using
                 the combined z-score as alpha. It leans on whatever risk the model under-estimates,
                 so it is the hardest test (HW5 Q3's lesson).

Bias statistic = std( realised active return / predicted monthly TE ). Close to 1 = well calibrated;
above 1 = risk under-predicted. With T months, about 95% of honest models fall in 1 +/- 2 sqrt(1/(2T)).

Outputs: risk_summary.csv (one row per window, K, portfolio), risk_monthly.csv (month by month),
risk_scree.csv (average share of variance by component), and every configuration appended to risk_log.csv.
"""
import argparse
import datetime
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp_engine as fe
import risk_model as rmod
import signals as sg

# numpy 2.0 with macOS Accelerate raises spurious "encountered in matmul" warnings on finite results
warnings.filterwarnings("ignore", message=".*encountered in matmul")

TEAM_SIGNALS = ["momentum_3_1", "cash_flow_yield", "earnings_yield", "investment", "cash_flow_to_equity"]
TARGET_TE = 0.05
LOG_FILE = os.path.join(HERE, "risk_log.csv")


def team_signal_panels(data):
    fp = sg.fundamentals_panels(data)
    extra = sg.additional_signals(data, fp)
    return {
        "momentum_3_1": extra["momentum_3_1"],
        "cash_flow_yield": sg.cash_flow_yield(data, fp),
        "earnings_yield": sg.earnings_yield(data, fp),
        "investment": sg.investment(data, fp),
        "cash_flow_to_equity": extra["cash_flow_to_equity"],
    }


def score(panel, t, members):
    """Winsorised z-score across members at t; missing -> 0 (neutral); capped at +/-3."""
    s = panel.loc[t].reindex(members) if t in panel.index else pd.Series(np.nan, index=members)
    s = s.replace([np.inf, -np.inf], np.nan)
    if s.notna().sum() < 50:
        return pd.Series(0.0, index=members)
    z = sg.zscore(sg.winsorize(s.dropna())).reindex(members)
    return z.fillna(0.0).clip(-3, 3)


def tilt(w_b, z):
    w = (w_b * (1 + 0.5 * z)).clip(lower=0)
    return w / w.sum() - w_b


def optimised_active(model, alpha, target=TARGET_TE):
    """Unconstrained active portfolio maximising alpha'a - risk, with sum(a) = 0, scaled to target TE."""
    S = model.cov().values
    al = alpha.reindex(model.names).fillna(0).values
    x = np.linalg.solve(S, np.column_stack([al, np.ones(len(al))]))
    a = x[:, 0] - (x[:, 0].sum() / x[:, 1].sum()) * x[:, 1]
    a = pd.Series(a, index=model.names)
    return a * target / model.tracking_error(a)


def summarise(monthly, start_full=None):
    rows = []
    for (win, k, port), g in monthly.groupby(["window", "k", "portfolio"]):
        zz = g["active_ret"] / g["pred_te_m"]
        row = {"window": win, "k": k, "portfolio": port, "months": g["month"].nunique(), "obs": len(g),
               "pred_te_ann": np.sqrt(12 * (g["pred_te_m"] ** 2).mean()),
               "real_te_ann": np.sqrt(12) * g["active_ret"].std(ddof=0) if port != "random"
               else np.sqrt(12 * (g["active_ret"] ** 2).mean()),
               "bias": zz.std(ddof=1)}
        row["abs_err_ann"] = abs(row["pred_te_ann"] - row["real_te_ann"])
        if start_full is not None:
            h = g[g["rebalance_date"] >= start_full]
            row["bias_full_windows"] = (h["active_ret"] / h["pred_te_m"]).std(ddof=1) if len(h) > 2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_grid(data, dates, windows, ks, seed=4973, use_alpha=False):
    R = rmod.returns_panel(data["returns"])
    sector = data["sectors"].set_index("company_id")["sector"]
    bw = {d: g.set_index("company_id")["weight"] for d, g in data["benchmark"].groupby("date")}
    months = list(R.index)
    nxt = {months[i]: months[i + 1] for i in range(len(months) - 1)}
    sigs = team_signal_panels(data)
    rng = np.random.default_rng(seed)

    rows, scree = [], []
    t0 = time.time()
    for i, t in enumerate(dates):
        if t not in nxt or t not in bw:
            continue
        t1 = nxt[t]
        w_b = bw[t]
        members = w_b.index
        r1 = R.loc[t1].reindex(members).fillna(0.0)

        zs = {s: score(sigs[s], t, members) for s in TEAM_SIGNALS}
        combo = sg.zscore(pd.concat(zs, axis=1).mean(axis=1)).fillna(0).clip(-3, 3)
        fixed = {f"tilt_{s}": tilt(w_b, z) for s, z in zs.items()}
        fixed["tilt_combo"] = tilt(w_b, combo)
        randoms = []
        for _ in range(5):
            pick = rng.choice(len(members), 50, replace=False)
            a = pd.Series(0.0, index=members)
            a.iloc[pick] = 0.004 * np.where(np.arange(50) % 2 == 0, 1.0, -1.0)
            randoms.append(a)

        for win in windows:
            Rw = R.loc[R.index <= t].iloc[-win:]
            models = rmod.fit(Rw, members, sector, ks, date=t, alpha_score=combo if use_alpha else None)
            lam = models[ks[0]].lam
            scree.append({"rebalance_date": t, "window": win, "n_months": len(Rw),
                          **{f"PC{j + 1}": lam[j] / lam.sum() for j in range(min(20, len(lam)))}})
            for k, m in models.items():
                ports = dict(fixed)
                ports["optimised"] = optimised_active(m, combo)
                for name, a in ports.items():
                    rows.append({"rebalance_date": t, "month": t1, "window": win, "k": k, "portfolio": name,
                                 "n_months": m.n_months, "pred_te_m": np.sqrt(m.decompose(a)["risk_ann"] ** 2 / 12),
                                 "active_ret": float((a * r1).sum())})
                for a in randoms:
                    rows.append({"rebalance_date": t, "month": t1, "window": win, "k": k, "portfolio": "random",
                                 "n_months": m.n_months, "pred_te_m": np.sqrt(m.decompose(a)["risk_ann"] ** 2 / 12),
                                 "active_ret": float((a * r1).sum())})
        if i % 24 == 0:
            print(f"  {t.date()}  {time.time() - t0:5.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(scree)


# ---------- checks ----------

def hw5_stat_model(Y, k):
    """HW5's stat_model, copied as written there, for the sanity check."""
    Y = np.asarray(Y, dtype=float)
    Yc = Y - Y.mean(axis=0)
    lam, V = rmod.pca(Y)
    B = V[:, :k]
    f = Yc @ B
    F = rmod.cov_T(f)
    E = Yc - f @ B.T
    D = np.diag(E.var(axis=0))
    return B @ F @ B.T + D, B, F, D


def run_checks(data):
    R = rmod.returns_panel(data["returns"])
    ok_all = True
    for t in pd.to_datetime(["2003-06-30", "2009-03-31", "2014-11-30"]):
        t_start = time.time()
        full = rmod.build(data, t, k=5, window=60, R=R)
        cut = rmod.build(fe.cut_data(data, t), t, k=5, window=60)
        same = (full.B.equals(cut.B) and np.allclose(full.F, cut.F) and full.D.equals(cut.D))

        Rw = R.loc[R.index <= t].iloc[-60:].reindex(columns=full.names)
        complete = Rw.columns[Rw.notna().all()]
        S_hw5 = hw5_stat_model(Rw[complete], 5)[0]
        S_mine = full.cov().loc[complete, complete].values
        match = np.allclose(S_hw5, S_mine, rtol=1e-8, atol=1e-12)

        S = full.cov().values
        mineig = np.linalg.eigvalsh(S).min()
        nan = np.isnan(S).any()
        members = data["benchmark"].loc[data["benchmark"]["date"] == t, "company_id"]
        covered = set(members) == set(full.names)
        ok = same and match and mineig > 0 and not nan and covered
        ok_all &= ok
        print(f"{t.date()}: look-ahead same={same}  HW5 match={match}  min eig={mineig:.2e}  NaN={nan}  "
              f"covers all {len(members)} members={covered}  (PCA on {full.n_pca}, fallback {full.n_fallback}, "
              f"{full.n_months} months)  {time.time() - t_start:.2f}s")
    print("Checks: " + ("passed." if ok_all else "FAILED, see above."))


def practice_check(path, data, k=rmod.K, window=rmod.WINDOW):
    """Not needed until strategy.py exists: predicted TE of the strategy's own weights against realised.
    Needs the strategy's monthly weights; practice_results.csv alone has only realised returns."""
    m = pd.read_csv(path, parse_dates=["rebalance_date", "month"])
    print(f"Realised TE of {os.path.basename(path)}: {100 * np.sqrt(12) * m['active_net'].std():.2f}% a year "
          f"over {len(m)} months. For the predicted side, log rm.tracking_error(w - w_bench) inside build_portfolio.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--validation", action="store_true")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    p.add_argument("--windows", type=int, nargs="+", default=[36, 60, 120])
    p.add_argument("--dates", type=int, default=None, help="only the first N rebalance dates (smoke test)")
    p.add_argument("--practice", default=None)
    p.add_argument("--alpha", action="store_true", help="add the alpha factor (equal-weight combo of the five signals)")
    a = p.parse_args()

    data = fe.load_data(os.path.join(HERE, "data"))
    if a.practice:
        practice_check(a.practice, data)
        sys.exit()
    if a.check:
        run_checks(fe.cut_data(data, pd.Timestamp("2014-12-31")))
        sys.exit()

    period = "validation" if a.validation else "research"
    if a.validation:
        print("*** VALIDATION PERIOD: run this once, at the end, for the final choice only ***")
    else:
        data = fe.cut_data(data, pd.Timestamp("2014-12-31"))     # research never sees 2015+
    start, end = sg.PERIODS[period]
    dates = [d for d in sorted(data["benchmark"]["date"].unique()) if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    if a.dates:
        dates = dates[:a.dates]

    t0 = time.time()
    monthly, scree = run_grid(data, dates, sorted(a.windows), sorted(a.ks), use_alpha=a.alpha)
    # first rebalance date at which the longest window is full (fair comparison of windows)
    first_month = pd.Timestamp(data["returns"]["date"].min())
    start_full = first_month + pd.offsets.MonthEnd(max(a.windows) - 1)
    summ = summarise(monthly, start_full)
    summ["period"] = period
    summ["alpha_factor"] = a.alpha
    suffix = "" if not a.dates else "_smoke"
    if a.alpha:
        suffix += "_alpha"
    if a.validation:
        suffix += "_validation"
    summ.to_csv(os.path.join(HERE, f"risk_summary{suffix}.csv"), index=False)
    monthly.to_csv(os.path.join(HERE, f"risk_monthly{suffix}.csv"), index=False)
    scree.groupby("window").mean(numeric_only=True).to_csv(os.path.join(HERE, f"risk_scree{suffix}.csv"))

    log = summ.assign(run_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), smoke=bool(a.dates))
    log.to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(f"\nDone in {time.time() - t0:.0f}s, {len(dates)} rebalance dates, period = {period}")
    print(f"bias_full_windows uses rebalance dates from {start_full.date()} (all windows full)\n")
    wide = summ.pivot_table(index=["window", "k"], columns="portfolio", values="bias").round(2)
    print("Bias statistic (1 = calibrated; >1 risk under-predicted):")
    print(wide)
    print("\nPredicted vs realised TE (% a year), tilt_combo and optimised:")
    sub = summ[summ["portfolio"].isin(["tilt_combo", "optimised"])]
    print((sub.set_index(["window", "k", "portfolio"])[["pred_te_ann", "real_te_ann"]] * 100).round(2).unstack())
