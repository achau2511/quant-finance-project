"""
final_output.py - every number on the slides, printed from the files the pipeline already saved.

    python final_output.py            # seconds: reads the saved CSVs, re-runs nothing, writes nothing
    python final_output.py --slow     # also rebuilds the signals on 2001-2014 (a few minutes) for the
                                      # signal correlations and the size of the alpha forecasts

It needs the outputs of the commands in README.md (at least the final $1bn backtest,
practice_results_aum1e9.csv and portfolio_diagnostics_aum1e9.csv, which are kept in the repo).
Sections are numbered by the slide they feed. Nothing here is fitted or tuned: it only reads and
summarises, so it can be run any number of times without touching the logs.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp_engine as fe
import alpha as am
import portfolio
import risk_model

RESEARCH = ("2001-01-01", "2014-12-31")     # months whose returns are in the research period
VALIDATION = ("2015-01-01", "2020-12-31")
PERIODS = {"2001-2014 research": RESEARCH, "2015-2020 validation": VALIDATION, "2001-2020": ("2001-01-01", "2020-12-31")}
T_BAR = 3.0


def path(name):
    return os.path.join(HERE, name)


def read(name, **kw):
    p = path(name)
    if not os.path.exists(p):
        print(f"  (missing {name}: run the command in README.md that writes it)")
        return None
    return pd.read_csv(p, **kw)


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def header(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def ints(xs):
    return [int(x) for x in sorted(set(xs))]


def show(df, d=3):
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 200):
        print(df.round(d).to_string())


# ------------------------------------------------------------------------------------------
def settings():
    header("SETTINGS OF THE FINAL STRATEGY (from the code)")
    print(f"  signals ({len(am.SIGNALS)}):   {', '.join(am.SIGNALS)}   equal weights")
    print(f"  IC used in alpha = IC x vol x score: {am.IC_MODEL}   vol window {am.VOL_MONTHS} months   z cap +/-{am.CAP}")
    print(f"  risk model: PCA, K = {risk_model.K}, window = {risk_model.WINDOW} months, plus the alpha factor")
    print(f"  optimiser: {portfolio.SETTINGS}")


def trials():
    header("TRIAL COUNTS (slides 2, 4, 5): what the current code tests")
    t = read("research_summary.csv")                     # one row per signal, from python signals.py
    if t is not None:
        combos = ["equal weights", "IC weights"]         # the two combinations alpha_model_prep.py tests
        print(f"  signals tested: {len(t)}   combinations tested: {len(combos)} ({', '.join(combos)})   "
              f"total research tests: {len(t) + len(combos)}")
    v = read("validation_summary.csv")
    if v is not None:
        print(f"  validation: one look, {len(v)} tests ({', '.join(v['signal'])})")

    for name, label in [("risk_summary.csv", "PCA only"), ("risk_summary_alpha.csv", "PCA + alpha factor")]:
        g = read(name)
        if g is not None:
            g = g.drop_duplicates(["window", "k"])
            print(f"  risk model, {label}: {len(g)} configurations (K {ints(g['k'])} x windows {ints(g['window'])})")
    fsum = read(os.path.join("fundamental_results", "summary.csv"))
    if fsum is not None:
        print(f"  fundamental risk model: {len(fsum.drop_duplicates(['k', 'window']))} configurations "
              f"(K {ints(fsum['k'])} x windows {ints(fsum['window'])})")
    tune = read("portfolio_tuning_log.csv")
    if tune is not None:
        print(f"  portfolio settings tried: {len(tune)} ({', '.join(tune['config'])})")


def signals_table():
    header("SLIDES 5 and 21: every signal, research period 2001-2014 (research_summary.csv)")
    t = read("research_summary.csv")
    if t is None:
        return
    t = t.set_index("signal").sort_values("ic_t", ascending=False)
    t["chosen"] = t.index.isin(am.SIGNALS)
    t["ic_t>3"] = t["ic_t"] > T_BAR
    t["spread_t>3"] = t["spread_t"] > T_BAR
    t["spread_%"] = 100 * t["spread_ann"]
    show(t[["chosen", "mean_ic", "ic_t", "spread_%", "spread_t", "ic_t>3", "spread_t>3", "avg_names", "months"]])
    passed = t.index[t["ic_t>3"]]
    print(f"\n  signals tested: {len(t)}   pass IC t > 3: {len(passed)} {list(passed)}")
    print(f"  pass BOTH IC t and spread t > 3: {list(t.index[t['ic_t>3'] & t['spread_t>3']])}")
    print(f"  passed but not chosen: {[s for s in passed if s not in am.SIGNALS]}")
    print(f"  chosen but spread t <= 3: {[s for s in am.SIGNALS if t.loc[s, 'spread_t'] <= T_BAR]}")
    short = t.index[t["months"] < t["months"].max()]
    for s in short:
        print(f"  note: {s} has only {t.loc[s, 'months']} months (data starts later)")


def alpha_slide():
    header("SLIDE 6: alpha model (latest research rows of the composites in signal_log.csv)")
    log = read("signal_log.csv")
    if log is None:
        return
    rows = log[(log["period"] == "research") & log["signal"].str.startswith("alpha_")]
    last = rows.groupby("signal").tail(1).set_index("signal")
    last["spread_%"] = 100 * last["spread_ann"]
    show(last[["mean_ic", "ic_t", "spread_%", "spread_t", "run_at"]], 4)
    print(f"  IC_MODEL in alpha.py: {am.IC_MODEL}  (equal-weight composite IC, research period)")
    print("  rules: winsorise 1st/99th percentile -> z-score across members -> cap +/-3 -> missing = 0;"
          f" a signal with fewer than {am.MIN_NAMES} names that month is set to 0; composite re-standardised")


def risk_slides():
    header("SLIDES 7 and 22: choice of K and window, optimised test portfolio at 5% predicted TE, 2001-2014")
    pca = read("risk_summary.csv")
    alp = read("risk_summary_alpha.csv")
    if pca is not None:
        print("  PCA only, realised / predicted (bias):")
        show(pca[pca["portfolio"] == "optimised"].pivot(index="k", columns="window", values="bias"), 2)
    if alp is not None:
        print("  PCA + alpha factor, realised / predicted (bias):")
        show(alp[alp["portfolio"] == "optimised"].pivot(index="k", columns="window", values="bias"), 2)
        n = alp["months"].max()
        lo, hi = 1 - 2 * np.sqrt(1 / (2 * n)), 1 + 2 * np.sqrt(1 / (2 * n))
        print(f"  rough 95% band for a calibrated model over {n} months: {lo:.2f} to {hi:.2f}")
        for k in sorted(alp["k"].unique()):
            g = alp[(alp["k"] == k) & (alp["window"] == risk_model.WINDOW)].set_index("portfolio")
            out = g.index[(g["bias"] < lo) | (g["bias"] > hi)].tolist()
            print(f"  K = {k:2d}, {risk_model.WINDOW} months: test portfolios outside the band: "
                  f"{out or 'none'};  momentum tilt bias {g.loc['tilt_momentum_3_1', 'bias']:.2f}")
        print("  (all test portfolios, K x window: risk_summary_alpha.csv; 'bias' column throughout)")


def strategy_risk():
    header("SLIDE 8: predicted vs realised tracking error of the strategy's own holdings ($1bn)")
    s = read("risk_strategy_te.csv")
    if s is not None:
        show(s.set_index("period"), 4)
    m = merged()
    if m is None:
        return
    print(f"  mean predicted TE (README / slide): {pct(m['predicted_te'].mean())}   "
          f"realised TE after costs, 2001-2020: {pct(np.sqrt(12) * m['active_net'].std())}")
    y = m.groupby(m["month"].dt.year)
    yearly = pd.DataFrame({"predicted_%": 100 * np.sqrt(y["predicted_te"].apply(lambda x: (x ** 2).mean())),
                           "realised_gross_%": 100 * np.sqrt(12) * y["active_gross"].std(),
                           "realised_net_%": 100 * np.sqrt(12) * y["active_net"].std()})
    print("  by calendar year (chart):")
    show(yearly.T, 1)


def fundamental_slide():
    header("SLIDE 9: fundamental risk model (fundamental_results/summary.csv), unconstrained portfolio at 5% TE")
    f = read(os.path.join("fundamental_results", "summary.csv"))
    if f is None:
        return
    u = f[f["portfolio"] == "unconstrained"]
    show(u.pivot(index="k", columns="window", values="bias"), 2)
    print(f"  months in its research sample: {u['months'].max()} (PCA grid: 168), K = 11 is sectors only")


def portfolio_slide():
    header("SLIDE 10: portfolio construction ($1bn, portfolio_diagnostics_aum1e9.csv + practice_results_aum1e9.csv)")
    m = merged()
    if m is None:
        return
    rows = {}
    for label, (lo, hi) in PERIODS.items():
        g = m[(m["month"] >= lo) & (m["month"] <= pd.Timestamp(hi) + pd.offsets.MonthEnd(0))]
        realised = 12 * g["active_gross"].mean()
        rows[label] = {"transfer coefficient": g["transfer_coefficient"].mean(),
                       "active share (engine)": g["active_share"].mean(),
                       "average holdings": g["n_holdings"].mean(),
                       "predicted TE": g["predicted_te"].mean(),
                       "expected alpha, before costs (forecast)": g["expected_alpha"].mean(),
                       "realised active, before costs": realised,
                       "realised / expected": realised / g["expected_alpha"].mean(),
                       "months TE target reached": g["te_target_reached"].mean(),
                       "largest active weight": g["max_active_weight"].max()}
    show(pd.DataFrame(rows), 3)


def tuning_slide():
    header("SLIDE 11: settings tried, research period only (portfolio_tuning_log.csv)")
    t = read("portfolio_tuning_log.csv")
    if t is None:
        return
    cols = ["config", "cost_aversion", "max_turnover", "active_net", "cost", "realised_te", "ir_net", "turnover", "avg_holdings"]
    show(t[cols].set_index("config"), 4)
    years = 14
    print(f"  standard error of an IR over {years} years: about 1/sqrt({years}) = {1 / np.sqrt(years):.2f}")
    ca1, ca8 = t.set_index("config").loc["ca1"], t.set_index("config").loc["ca8"]
    print(f"  cost aversion 1 -> 8: costs {pct(ca1['cost'])} -> {pct(ca8['cost'])} "
          f"(cut by {pct(1 - ca8['cost'] / ca1['cost'], 0)}), turnover {pct(ca1['turnover'], 0)} -> {pct(ca8['turnover'], 0)}")
    print(f"  note: the turnover-cap runs used cost_aversion = {ints(t.loc[t['max_turnover'].notna(), 'cost_aversion'])}")


def backtest_slide():
    header("SLIDES 1, 12 and APPENDIX C: backtest ($1bn, practice_results_aum1e9.csv)")
    r = results()
    if r is None:
        return
    rows = {}
    for label, (lo, hi) in PERIODS.items():
        g = r[(r["month"] >= lo) & (r["month"] <= pd.Timestamp(hi) + pd.offsets.MonthEnd(0))].reset_index(drop=True)
        s = fe.summarise(g, 0)
        rows[label] = {"active before costs": s["active_return_gross_pa"], "costs": s["cost_pa"],
                       "active after costs": s["active_return_net_pa"], "tracking error": s["tracking_error_pa"],
                       "IR after costs": s["information_ratio_net"], "turnover (one-way, a year)": s["turnover_one_way_pa"],
                       "worst drawdown vs benchmark": s["worst_active_drawdown"],
                       "active share": s["avg_active_share"], "average holdings": s["avg_holdings"],
                       "dollars a year on $1bn ($m)": s["active_return_net_pa"] * 1e3}
    show(pd.DataFrame(rows), 4)
    cum = (1 + r["active_net"]).cumprod() - 1
    print(f"  cumulative active after costs (compounded): ends {pct(cum.iloc[-1], 1)}, "
          f"peak {pct(cum.max(), 1)} in {r['month'][cum.idxmax()]:%b %Y}")
    y = r.groupby(r["month"].dt.year)
    yearly = pd.DataFrame({"after costs %": 100 * y["active_net"].apply(lambda x: (1 + x).prod() - 1),
                           "before costs %": 100 * y["active_gross"].apply(lambda x: (1 + x).prod() - 1)})
    print("  by calendar year, compounded (Appendix C):")
    show(yearly.T, 1)


def validation_slide():
    header("SLIDE 13: the one validation look (validation_summary.csv; validation.py does not run twice)")
    v = read("validation_summary.csv")
    if v is not None:
        show(v.set_index("signal"), 3)


def attribution_slide():
    header("SLIDE 15: attribution of active return before costs (attribution_aum1e9.csv)")
    a = read("attribution_aum1e9.csv", index_col=0)
    if a is None:
        return
    rows = {}
    for period, g in a.groupby("period", sort=False):
        c = g["contribution_pa"]
        sec = c[c.index.str.startswith("SEC_")].sum()
        rows[period] = {"unexplained (stock picking)": c["unexplained (alpha)"], "momentum": c["MOM"], "value": c["HML"],
                        "market": c["MKT"], "size": c["SMB"], "sectors": sec,
                        "market, size and sectors": c["MKT"] + c["SMB"] + sec, "total": c.sum(),
                        "t-stat of unexplained": g.loc["unexplained (alpha)", "t_stat"]}
    show(pd.DataFrame(rows), 4)
    F = read("factor_returns_aum1e9.csv", parse_dates=["month"])
    r = results()
    if F is not None and r is not None:
        import attribution
        F = F.set_index("month").drop(columns="rebalance_date")
        act = r.set_index("month")["active_gross"]
        for label, (lo, hi) in PERIODS.items():
            _, s = attribution.attribute(act.loc[lo:hi], F.loc[lo:hi])
            print(f"  {label}: R^2 {s['r_squared']:.2f}, explained {pct(s['explained_pa'])} of {pct(s['active_pa'])} "
                  f"({pct(s['explained_pa'] / s['active_pa'], 0) if s['active_pa'] > 0 else 'n/a'})")


def dollars_slides():
    header("SLIDE 16: road to dollars ($1bn, road_to_dollars_aum1e9.csv)")
    road = read("road_to_dollars_aum1e9.csv", index_col=0)
    if road is not None:
        show(road, 2)
    header("SLIDE 17: capacity (capacity.csv, 2001-2020)")
    cap = read("capacity.csv", index_col=0)
    if cap is not None:
        show(cap, 4)
        print(f"  most dollars among the sizes run: ${cap['dollars_m_pa'].idxmax():g}bn "
              f"(${cap['dollars_m_pa'].max():.0f}m a year); tracking error there {pct(cap.loc[cap['dollars_m_pa'].idxmax(), 'te_pa'], 2)}")


def forecast_slide():
    header("SLIDE 18: inputs to the sealed-test forecast (the forecast itself is the group's judgement)")
    r = results()
    if r is None:
        return
    for label, (lo, hi) in PERIODS.items():
        g = r[(r["month"] >= lo) & (r["month"] <= pd.Timestamp(hi) + pd.offsets.MonthEnd(0))]
        net, te = 12 * g["active_net"].mean(), np.sqrt(12) * g["active_net"].std()
        print(f"  {label:22s} after costs {pct(net):>7s}   TE {pct(te)}   IR {net / te:5.2f}")
    te = np.sqrt(12) * r["active_net"].std()
    se = te / np.sqrt(5)
    print(f"  noise alone in a 5-year average active return at {pct(te)} TE: standard error {pct(se)}"
          f"  -> +/-1 se covers ~68%, +/-2 se ({pct(2 * se)}) ~95%")
    roll = np.sqrt(12) * r["active_net"].rolling(60).std()
    print(f"  realised TE over any 60 months: {pct(roll.min())} to {pct(roll.max())}")
    first = r.head(12)
    print(f"  first 12 months from the benchmark start: realised TE {pct(np.sqrt(12) * first['active_net'].std())}, "
          f"active share month 1 {pct(first['active_share'].iloc[0], 0)} -> month 12 {pct(first['active_share'].iloc[-1], 0)}")


# ------------------------------------------------------------------------------------------
_CACHE = {}


def results():
    if "r" not in _CACHE:
        _CACHE["r"] = read("practice_results_aum1e9.csv", parse_dates=["rebalance_date", "month"])
    return _CACHE["r"]


def merged():
    r = results()
    d = read("portfolio_diagnostics_aum1e9.csv", parse_dates=["date"])
    if r is None or d is None:
        return None
    return r.merge(d.drop(columns=["active_share", "n_holdings", "turnover"]), left_on="rebalance_date", right_on="date")


def slow_section():
    header("SLOW: signal correlations and forecast sizes, rebuilt on 2001-2014 data only (nothing logged)")
    import signals as sg
    data = fe.cut_data(fe.load_data(path("data")), pd.Timestamp("2014-12-31"))
    sigs = sg.all_signals(data)
    mem = sg.members_panel(data)
    start, end = sg.PERIODS["research"]
    dates = [d for d in mem.index if pd.Timestamp(start) <= d <= pd.Timestamp(end)]

    def rank_corr(a, b):
        cs = []
        for d in dates:
            n = mem.columns[mem.loc[d]]
            x, y = sigs[a].loc[d].reindex(n), sigs[b].loc[d].reindex(n)
            ok = x.notna() & y.notna()
            if ok.sum() > 50:
                cs.append(x[ok].rank().corr(y[ok].rank()))
        return np.mean(cs)

    print("  average monthly rank correlation among benchmark members:")
    for a, b in [("forward_earnings_yield", "earnings_yield"), ("momentum_6_1", "momentum_3_1"),
                 ("cash_flow_to_equity", "cash_flow_yield"), ("cash_flow_yield", "earnings_yield"),
                 ("reversal_1m", "momentum_3_1")]:
        print(f"    {a:24s} vs {b:16s} {rank_corr(a, b):5.2f}")

    panels = am.signal_panels(data)
    sizes = []
    for d in dates:
        a = am.alpha(data, d, panels)
        sizes.append({"median": a.abs().median(), "p99": a.abs().quantile(0.99), "max": a.abs().max(),
                      "over_1pct": (a.abs() > 0.01).mean()})
    s = pd.DataFrame(sizes)
    print("  alpha forecasts (monthly units), research period:")
    print(f"    median |alpha| {pct(s['median'].mean(), 3)} a month   99th percentile {pct(s['p99'].mean(), 2)}   "
          f"largest {pct(s['max'].max(), 2)}   share over 1% a month {pct(s['over_1pct'].mean(), 1)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--slow", action="store_true", help="also rebuild signals for correlations and forecast sizes")
    a = p.parse_args()
    settings()
    trials()
    signals_table()
    alpha_slide()
    risk_slides()
    strategy_risk()
    fundamental_slide()
    portfolio_slide()
    tuning_slide()
    backtest_slide()
    validation_slide()
    attribution_slide()
    dollars_slides()
    forecast_slide()
    if a.slow:
        slow_section()
